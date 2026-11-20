use half::bf16;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json;
use std::mem::size_of;
use std::{fs::File, path::Path};

use crate::error::Result;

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
    // TODO: the weights, and whatever you need to index them.
    pub lookup_table: Vec<Vec<f32>>,
}

impl Embedding {
    pub fn from_safetensors(tensors: &SafeTensors, config: &Config) -> Result<Self> {
        let tensor = tensors
            .tensor("model.embed_tokens.weight")
            .expect("failed to get embedding tensor");
        if tensor.dtype() != Dtype::BF16 {
            panic!("only bf16 please :/")
        }
        let tensor_data = tensor.data();
        let tensor_shape = tensor.shape();
        let vocab_sz = tensor_shape[0];
        let hidden_sz = tensor_shape[1];
        let vocab_elem_sz = hidden_sz * size_of::<bf16>();
        let mut lookup_table = Vec::<Vec<f32>>::new();
        for i in 0..vocab_sz {
            let start = i * vocab_elem_sz;
            let raw_data = &tensor_data[start..start + vocab_elem_sz];
            let mut vocab_word_embedding = Vec::<f32>::new();
            for byte_pair in raw_data.as_chunks::<2>().0 {
                vocab_word_embedding.push(bf16::from_le_bytes(*byte_pair).to_f32());
            }
            lookup_table.push(vocab_word_embedding);
        }
        Ok(Embedding { lookup_table })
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
}
