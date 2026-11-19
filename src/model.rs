use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use serde_json;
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

/// Token id -> vector lookup table: `model.embed_tokens.weight`, shape `[vocab_size, hidden_size]`.
pub struct Embedding {
    // TODO: the weights, and whatever you need to index them.
}

impl Embedding {
    pub fn from_safetensors(tensors: &SafeTensors, config: &Config) -> Result<Self> {
        todo!()
    }

    /// One row per id, flattened row-major: `ids.len() * hidden_size` floats.
    pub fn forward(&self, ids: &[u32]) -> Vec<f32> {
        todo!()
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
    #[should_panic]
    async fn forward_panics_on_id_out_of_vocab() {
        let (embedding, config) = ours(&model_dir().await);
        embedding.forward(&[config.vocab_size as u32]);
    }
}
