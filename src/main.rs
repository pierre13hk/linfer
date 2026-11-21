mod error;
mod model;
mod tokenizer;
mod utils;

use crate::error::Result;
use crate::model::{Config, Embedding};
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Ok};
use memmap::{Mmap, MmapOptions};
use safetensors::{self, SafeTensors};
use std::fs::File;
use std::path::PathBuf;

const MODEL: &str = "HuggingFaceTB/SmolLM2-135M";

async fn download_model(name: &str) -> Result<PathBuf> {
    let config = hf_fetch_model::Filter::safetensors().build()?;
    let outcome = hf_fetch_model::download_with_config(name.to_owned(), &config)
        .await
        .with_context(|| format!("downloading model {name}"))?;
    Ok(outcome.into_inner())
}

fn mmap_model(path: &PathBuf) -> Result<Mmap> {
    let mut safetensors = path.clone();
    safetensors.push("model.safetensors");
    let file = File::open(safetensors)?;
    let mmap = unsafe { MmapOptions::new().map(&file).expect("failed to mmap model") };
    Ok(mmap)
}

fn dbg_model(model: SafeTensors) {
    for tensor in model.iter() {
        println!("tensor {}", tensor.0);
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let path = download_model(MODEL).await?;
    println!("model at {}", path.display());
    let mmodel = mmap_model(&path).expect("woops");
    let model =
        safetensors::SafeTensors::deserialize(&mmodel).expect("failed to deserialize model");
    dbg_model(model);
    let tokenizer = Tokenizer::from_dir(&path)?;
    println!("vocab size: {}", tokenizer.vocab_size());

    let prompt = "The capital of France is";
    let ids = tokenizer.encode(prompt);
    println!("{prompt:?} -> {ids:?} -> {:?}", tokenizer.decode(&ids));
    Ok(())
}
