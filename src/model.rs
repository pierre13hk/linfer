use candle_core::safetensors::load;
use half::{bf16, vec};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json;
use std::mem::size_of;
use std::{fs::File, path::Path};

use crate::error::Result;
use crate::utils::load_tensor;

/// Hyperparameters from the model's `config.json`.
#[derive(Debug, Serialize, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
}

impl Config {
    /// Loads `config.json` from a model directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let file = File::open(dir.join("config.json")).expect("opening config.json");
        let conf: Config = serde_json::from_reader(file).expect("deserializing config.json");
        Ok(conf)
    }
}

/// Token id -> vector lookup table: `model.embed_tokens.weight`, sha:pe `[vocab_size, hidden_size]`.
pub struct Embedding {
    pub lookup_table: Vec<Vec<f32>>,
}

impl Embedding {
    pub fn from_safetensors(tensors: &SafeTensors, config: &Config) -> Result<Self> {
        let name = "model.embed_tokens.weight";
        let weights = load_tensor(tensors, &name)?;
        Ok(Embedding {
            lookup_table: weights,
        })
    }

    /// One row per id, flattened row-major: `ids.len() * hidden_size` floats.
    pub fn forward(&self, ids: &[u32]) -> Vec<f32> {
        let mut res = Vec::new();
        for id in ids {
            let i = *id as usize;
            res.extend(self.lookup_table[i].iter().cloned());
        }
        res
    }
}

/// RMSNorm: rescales each `hidden_size` row by its root mean square, then by a learned weight.
///
/// `out_i = x_i / sqrt(mean(x²) + eps) * weight_i`
pub struct RmsNorm {
    weights: Vec<f32>,
    eps: f64,
}

impl RmsNorm {
    /// Loads the `[hidden_size]` weight tensor `name`, e.g. `model.layers.0.input_layernorm.weight`.
    pub fn from_safetensors(tensors: &SafeTensors, name: &str, config: &Config) -> Result<Self> {
        let weights = load_tensor(tensors, name)?;
        let weights = &weights[0];
        Ok(RmsNorm {
            weights: weights.to_vec(),
            eps: config.rms_norm_eps,
        })
    }

    /// Normalizes each `hidden_size` row of `x` independently. Same length as `x`.s
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut res = Vec::<f32>::new();
        let hidden_size = self.weights.len();
        // One RMS per row: sqrt(mean(x²) + eps).
        let rms: Vec<f32> = x
            .chunks_exact(hidden_size)
            .map(|row| {
                let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / hidden_size as f32;
                (mean_sq + self.eps as f32).sqrt()
            })
            .collect();
        for i in 0..x.len() {
            let tmp = x[i] / rms[i / hidden_size];
            res.push(tmp * self.weights[i % hidden_size]);
        }
        res
    }
}

/// Bias-free linear projection: `y = x · Wᵀ`, weight stored `[out_features, in_features]`.
///
/// Every Llama projection is one of these: q/k/v/o in attention, gate/up/down in the MLP.
pub struct Linear {
    // TODO: the weight, and whatever you need to know its shape.
    linear_weights: Vec<Vec<f32>>,
}

impl Linear {
    /// Loads the `[out_features, in_features]` weight tensor `name`,
    /// e.g. `model.layers.0.self_attn.q_proj.weight`.
    pub fn from_safetensors(tensors: &SafeTensors, name: &str) -> Result<Self> {
        let weights = load_tensor(tensors, name)?;
        Ok(Linear {
            linear_weights: weights.to_vec(),
        })
    }

    pub fn in_features(&self) -> usize {
        self.linear_weights[0].len()
    }

    pub fn out_features(&self) -> usize {
        self.linear_weights.len()
    }

    fn dot(&self, vec1: &Vec<f32>, vec2: &Vec<f32>) -> f32 {
        let mut sum = 0.0;
        for i in 0..self.in_features() {
            sum += vec1[i] * vec2[i];
        }
        sum
    }
    /// `x` is rows of `in_features`, flattened row-major. Returns rows of `out_features`.
    /// Panics if `x.len()` is not a multiple of `in_features`.
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        if x.len() % self.in_features() != 0 {
            panic!("wrong x dimensions in linear.forward")
        } else {
            let in_features = self.in_features();
            let rows = x.len() / in_features;
            let mut res = Vec::<f32>::new();
            for i in 0..rows {
                let row = x[i * in_features..i * in_features + in_features].to_vec();
                for j in 0..self.out_features() {
                    let val = self.dot(&row, &self.linear_weights[j]);
                    res.push(val);
                }
            }
            res
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;
    use crate::{MODEL, download_model, mmap_model};
    use candle_core::{DType, Device, Module, Tensor};
    use std::path::PathBuf;

    const EMBED_TOKENS: &str = "model.embed_tokens.weight";

    async fn model_dir() -> PathBuf {
        download_model(MODEL).await.unwrap()
    }

    fn ours(dir: &PathBuf) -> (Embedding, Config) {
        let config = Config::from_dir(dir).unwrap();
        let mmap = mmap_model(dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let embedding = Embedding::from_safetensors(&tensors, &config).unwrap();
        (embedding, config)
    }

    /// candle's embedding lookup, upcast to f32 and flattened like ours.
    ///
    /// bf16 -> f32 is exact, so results can be compared with `assert_eq!`.
    fn reference_forward(dir: &PathBuf, ids: &[u32]) -> Vec<f32> {
        let device = Device::Cpu;
        let tensors = unsafe {
            candle_core::safetensors::MmapedSafetensors::new(dir.join("model.safetensors"))
        }
        .unwrap();
        let weight = tensors.load(EMBED_TOKENS, &device).unwrap();
        let hidden_size = weight.dim(1).unwrap();
        let embedding = candle_nn::Embedding::new(weight, hidden_size);
        let ids = Tensor::new(ids, &device).unwrap();
        embedding
            .forward(&ids)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    #[tokio::test]
    async fn from_safetensors_loads_every_row_at_full_width() {
        let (embedding, config) = ours(&model_dir().await);
        assert_eq!(embedding.lookup_table.len(), config.vocab_size);
        for (id, row) in embedding.lookup_table.iter().enumerate() {
            assert_eq!(row.len(), config.hidden_size, "row {id}");
        }
    }

    /// The file's first bytes are `f1 bd e4 3c 45 3d`: little-endian bf16
    /// 0xbdf1, 0x3ce4, 0x3d45. Big-endian decoding would give ~1e30 magnitudes.
    #[tokio::test]
    async fn from_safetensors_decodes_first_values_little_endian() {
        let (embedding, _) = ours(&model_dir().await);
        assert_eq!(
            embedding.lookup_table[0][..3],
            [-0.11767578125, 0.02783203125, 0.048095703125]
        );
    }

    /// Rows 1 and the last row catch a wrong row stride or offset.
    #[tokio::test]
    async fn from_safetensors_rows_match_reference() {
        let dir = model_dir().await;
        let (embedding, config) = ours(&dir);
        for id in [0, 1, config.vocab_size - 1] {
            assert_eq!(
                embedding.lookup_table[id],
                reference_forward(&dir, &[id as u32]),
                "row {id}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "only bf16")]
    fn from_safetensors_rejects_non_bf16() {
        let bytes = [0u8; 2 * 3 * 4];
        let view = safetensors::tensor::TensorView::new(Dtype::F32, vec![2, 3], &bytes).unwrap();
        let file = safetensors::serialize([(EMBED_TOKENS, view)], None).unwrap();
        let tensors = SafeTensors::deserialize(&file).unwrap();
        let config: Config = serde_json::from_value(serde_json::json!({
            "hidden_size": 3, "vocab_size": 2, "num_hidden_layers": 1,
            "num_attention_heads": 1, "num_key_value_heads": 1, "intermediate_size": 1,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": true,
        }))
        .unwrap();
        let _ = Embedding::from_safetensors(&tensors, &config);
    }

    #[tokio::test]
    async fn config_matches_config_json() {
        let config = Config::from_dir(&model_dir().await).unwrap();
        assert_eq!(config.hidden_size, 576);
        assert_eq!(config.vocab_size, 49152);
        assert_eq!(config.num_hidden_layers, 30);
        assert_eq!(config.num_attention_heads, 9);
        assert_eq!(config.num_key_value_heads, 3);
        assert_eq!(config.intermediate_size, 1536);
        assert_eq!(config.rms_norm_eps, 1e-5);
        assert_eq!(config.rope_theta, 100000.0);
        assert!(config.tie_word_embeddings);
    }

    #[tokio::test]
    async fn forward_returns_one_row_per_id() {
        let (embedding, config) = ours(&model_dir().await);
        let ids = [1, 2, 3, 4, 5];
        assert_eq!(
            embedding.forward(&ids).len(),
            ids.len() * config.hidden_size
        );
    }

    #[tokio::test]
    async fn forward_of_no_ids_is_empty() {
        let (embedding, _) = ours(&model_dir().await);
        assert!(embedding.forward(&[]).is_empty());
    }

    #[tokio::test]
    async fn repeated_id_gives_identical_rows() {
        let (embedding, config) = ours(&model_dir().await);
        let out = embedding.forward(&[42, 42]);
        let (first, second) = out.split_at(config.hidden_size);
        assert_eq!(first, second);
    }

    #[tokio::test]
    async fn forward_matches_reference_on_prompt() {
        let dir = model_dir().await;
        let (embedding, _) = ours(&dir);
        let ids = Tokenizer::from_dir(&dir)
            .unwrap()
            .encode("The capital of France is");
        assert_eq!(embedding.forward(&ids), reference_forward(&dir, &ids));
    }

    /// First and last rows catch off-by-one errors in row offsets.
    #[tokio::test]
    async fn forward_matches_reference_at_vocab_edges() {
        let dir = model_dir().await;
        let (embedding, config) = ours(&dir);
        let ids = [0, config.vocab_size as u32 - 1];
        assert_eq!(embedding.forward(&ids), reference_forward(&dir, &ids));
    }

    #[tokio::test]
    #[should_panic(expected = "index out of bounds")]
    async fn forward_panics_on_id_out_of_vocab() {
        let (embedding, config) = ours(&model_dir().await);
        embedding.forward(&[config.vocab_size as u32]);
    }

    // ---- RmsNorm ----

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len(), "length");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!((a - e).abs() <= tol, "index {i}: {a} vs {e} (tol {tol})");
        }
    }

    /// An RmsNorm built from an in-memory safetensors file holding `weight` as bf16.
    /// `hidden_size` is `weight.len()`. Weights used here are exact in bf16.
    fn tiny_norm(weight: &[f32], eps: f64) -> RmsNorm {
        let name = "norm.weight";
        let bytes: Vec<u8> = weight
            .iter()
            .flat_map(|w| bf16::from_f32(*w).to_le_bytes())
            .collect();
        let view =
            safetensors::tensor::TensorView::new(Dtype::BF16, vec![weight.len()], &bytes).unwrap();
        let file = safetensors::serialize([(name, view)], None).unwrap();
        let tensors = SafeTensors::deserialize(&file).unwrap();
        let config: Config = serde_json::from_value(serde_json::json!({
            "hidden_size": weight.len(), "vocab_size": 1, "num_hidden_layers": 1,
            "num_attention_heads": 1, "num_key_value_heads": 1, "intermediate_size": 1,
            "rms_norm_eps": eps, "rope_theta": 10000.0, "tie_word_embeddings": true,
        }))
        .unwrap();
        RmsNorm::from_safetensors(&tensors, name, &config).unwrap()
    }

    /// candle's RMSNorm, computed in f32 on our f32 input.
    fn reference_rms_norm(dir: &PathBuf, name: &str, x: &[f32], eps: f64) -> Vec<f32> {
        let device = Device::Cpu;
        let tensors = unsafe {
            candle_core::safetensors::MmapedSafetensors::new(dir.join("model.safetensors"))
        }
        .unwrap();
        let weight = tensors
            .load(name, &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let hidden_size = weight.dim(0).unwrap();
        let x = Tensor::from_slice(x, (x.len() / hidden_size, hidden_size), &device).unwrap();
        candle_nn::ops::rms_norm(&x, &weight, eps as f32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    /// rms([2, -2, 2, -2]) = 2, so a unit weight gives ±1.
    #[test]
    fn rms_norm_scales_row_to_unit_rms() {
        let norm = tiny_norm(&[1.0; 4], 0.0);
        assert_close(
            &norm.forward(&[2.0, -2.0, 2.0, -2.0]),
            &[1.0, -1.0, 1.0, -1.0],
            1e-6,
        );
    }

    #[test]
    fn rms_norm_multiplies_by_weight_per_dimension() {
        let norm = tiny_norm(&[1.0, 2.0, 3.0, 4.0], 0.0);
        assert_close(
            &norm.forward(&[2.0, -2.0, 2.0, -2.0]),
            &[1.0, -2.0, 3.0, -4.0],
            1e-6,
        );
    }

    /// Two rows with very different scales: normalizing the whole buffer at once would fail this.
    #[test]
    fn rms_norm_normalizes_each_row_independently() {
        let norm = tiny_norm(&[1.0; 4], 0.0);
        let x = [2.0, -2.0, 2.0, -2.0, 10.0, 10.0, 10.0, 10.0];
        assert_close(
            &norm.forward(&x),
            &[1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
            1e-6,
        );
    }

    /// x = 1e-3, eps = 1e-6: mean(x²) = 1e-6, so the result is 1e-3 / sqrt(2e-6) = 1/√2.
    /// eps outside the sqrt would give 1e-3 / (1e-3 + 1e-6) ≈ 0.999.
    #[test]
    fn rms_norm_adds_eps_inside_the_sqrt() {
        let norm = tiny_norm(&[1.0; 4], 1e-6);
        let expected = std::f32::consts::FRAC_1_SQRT_2;
        assert_close(&norm.forward(&[1e-3; 4]), &[expected; 4], 1e-5);
    }

    #[test]
    fn rms_norm_of_zero_row_is_zero_not_nan() {
        let norm = tiny_norm(&[1.0; 4], 1e-5);
        assert_eq!(norm.forward(&[0.0; 4]), [0.0; 4]);
    }

    #[test]
    fn rms_norm_of_no_rows_is_empty() {
        let norm = tiny_norm(&[1.0; 4], 1e-5);
        assert!(norm.forward(&[]).is_empty());
    }

    /// The layer-0 norm applied to the embedded prompt, as in the real forward pass.
    #[tokio::test]
    async fn rms_norm_matches_reference_on_embedded_prompt() {
        let dir = model_dir().await;
        let (embedding, config) = ours(&dir);
        let ids = Tokenizer::from_dir(&dir)
            .unwrap()
            .encode("The capital of France is");
        let x = embedding.forward(&ids);
        let name = "model.layers.0.input_layernorm.weight";

        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let norm = RmsNorm::from_safetensors(&tensors, name, &config).unwrap();

        let expected = reference_rms_norm(&dir, name, &x, config.rms_norm_eps);
        assert_close(&norm.forward(&x), &expected, 1e-5);
    }

    /// `model.norm` is the final norm, outside the layers: checks loading works for any name.
    #[tokio::test]
    async fn rms_norm_loads_final_norm() {
        let dir = model_dir().await;
        let (embedding, config) = ours(&dir);
        let x = embedding.forward(&[0, 1, 2]);
        let name = "model.norm.weight";

        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let norm = RmsNorm::from_safetensors(&tensors, name, &config).unwrap();

        let expected = reference_rms_norm(&dir, name, &x, config.rms_norm_eps);
        assert_close(&norm.forward(&x), &expected, 1e-5);
    }

    // ---- Linear ----

    /// A Linear built from an in-memory safetensors file holding `rows` as a bf16
    /// `[out_features, in_features]` weight. Weights used here are exact in bf16.
    fn tiny_linear(rows: &[&[f32]]) -> Linear {
        let name = "proj.weight";
        let shape = vec![rows.len(), rows[0].len()];
        let bytes: Vec<u8> = rows
            .iter()
            .flat_map(|row| row.iter())
            .flat_map(|w| bf16::from_f32(*w).to_le_bytes())
            .collect();
        let view = safetensors::tensor::TensorView::new(Dtype::BF16, shape, &bytes).unwrap();
        let file = safetensors::serialize([(name, view)], None).unwrap();
        let tensors = SafeTensors::deserialize(&file).unwrap();
        Linear::from_safetensors(&tensors, name).unwrap()
    }

    /// candle's Linear (no bias), with the weight upcast to f32 and run on our f32 input.
    fn reference_linear(dir: &PathBuf, name: &str, x: &[f32]) -> Vec<f32> {
        let device = Device::Cpu;
        let tensors = unsafe {
            candle_core::safetensors::MmapedSafetensors::new(dir.join("model.safetensors"))
        }
        .unwrap();
        let weight = tensors
            .load(name, &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let in_features = weight.dim(1).unwrap();
        let x = Tensor::from_slice(x, (x.len() / in_features, in_features), &device).unwrap();
        candle_nn::Linear::new(weight, None)
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    /// A deterministic, non-trivial input of `rows` rows of width `width`.
    fn wavy_input(rows: usize, width: usize) -> Vec<f32> {
        (0..rows * width).map(|i| (i as f32 * 0.37).sin()).collect()
    }

    #[test]
    fn linear_reads_shape_as_out_by_in() {
        let linear = tiny_linear(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]);
        assert_eq!(linear.out_features(), 2);
        assert_eq!(linear.in_features(), 3);
    }

    #[test]
    fn linear_with_identity_weight_returns_input() {
        let linear = tiny_linear(&[&[1.0, 0.0], &[0.0, 1.0]]);
        assert_eq!(linear.forward(&[3.0, -7.0]), [3.0, -7.0]);
    }

    /// W = [[1, 2], [3, 4]], x = [1, 0]: x·Wᵀ = [1, 3]. Computing x·W instead gives [1, 2].
    #[test]
    fn linear_multiplies_by_transposed_weight() {
        let linear = tiny_linear(&[&[1.0, 2.0], &[3.0, 4.0]]);
        assert_eq!(linear.forward(&[1.0, 0.0]), [1.0, 3.0]);
    }

    /// in = 3, out = 2: each output is the dot product of x with one weight row.
    #[test]
    fn linear_projects_to_out_features() {
        let linear = tiny_linear(&[&[1.0, 1.0, 1.0], &[1.0, 0.0, -1.0]]);
        assert_eq!(linear.forward(&[1.0, 2.0, 3.0]), [6.0, -2.0]);
    }

    #[test]
    fn linear_projects_each_row_independently() {
        let linear = tiny_linear(&[&[1.0, 1.0, 1.0], &[1.0, 0.0, -1.0]]);
        let x = [1.0, 2.0, 3.0, 10.0, 0.0, 5.0];
        assert_eq!(linear.forward(&x), [6.0, -2.0, 15.0, 5.0]);
    }

    #[test]
    fn linear_of_no_rows_is_empty() {
        let linear = tiny_linear(&[&[1.0, 2.0], &[3.0, 4.0]]);
        assert!(linear.forward(&[]).is_empty());
    }

    #[test]
    #[should_panic]
    fn linear_panics_on_partial_row() {
        let linear = tiny_linear(&[&[1.0, 2.0], &[3.0, 4.0]]);
        linear.forward(&[1.0, 2.0, 3.0]);
    }

    /// k and v are narrower than q: 3 KV heads vs 9 query heads (grouped-query attention).
    #[tokio::test]
    async fn linear_loads_every_layer0_projection_with_expected_shape() {
        let dir = model_dir().await;
        let config = Config::from_dir(&dir).unwrap();
        let head_dim = config.hidden_size / config.num_attention_heads;
        let kv_width = config.num_key_value_heads * head_dim;
        let (h, i) = (config.hidden_size, config.intermediate_size);
        let expected = [
            ("self_attn.q_proj", h, h),
            ("self_attn.k_proj", h, kv_width),
            ("self_attn.v_proj", h, kv_width),
            ("self_attn.o_proj", h, h),
            ("mlp.gate_proj", h, i),
            ("mlp.up_proj", h, i),
            ("mlp.down_proj", i, h),
        ];

        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        for (proj, in_features, out_features) in expected {
            let name = format!("model.layers.0.{proj}.weight");
            let linear = Linear::from_safetensors(&tensors, &name).unwrap();
            assert_eq!(
                (linear.in_features(), linear.out_features()),
                (in_features, out_features),
                "{name}"
            );
        }
    }

    /// Every layer-0 projection on a synthetic 3-row input, so down_proj gets its 1536-wide rows.
    #[tokio::test]
    async fn linear_matches_reference_for_every_layer0_projection() {
        let dir = model_dir().await;
        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        for proj in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ] {
            let name = format!("model.layers.0.{proj}.weight");
            let linear = Linear::from_safetensors(&tensors, &name).unwrap();
            let x = wavy_input(3, linear.in_features());
            let expected = reference_linear(&dir, &name, &x);
            assert_close(&linear.forward(&x), &expected, 1e-4);
        }
    }

    /// embed -> input_layernorm -> q_proj on the prompt, the start of the real forward pass.
    #[tokio::test]
    async fn linear_matches_reference_on_normed_prompt() {
        let dir = model_dir().await;
        let (embedding, config) = ours(&dir);
        let ids = Tokenizer::from_dir(&dir)
            .unwrap()
            .encode("The capital of France is");

        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let norm =
            RmsNorm::from_safetensors(&tensors, "model.layers.0.input_layernorm.weight", &config)
                .unwrap();
        let x = norm.forward(&embedding.forward(&ids));

        let name = "model.layers.0.self_attn.q_proj.weight";
        let q_proj = Linear::from_safetensors(&tensors, name).unwrap();
        let expected = reference_linear(&dir, name, &x);
        assert_close(&q_proj.forward(&x), &expected, 1e-4);
    }
}
