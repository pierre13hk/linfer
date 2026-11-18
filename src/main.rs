mod error;
mod tokenizer;

use crate::error::Result;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Ok};
use memmap::MmapOptions;
use safetensors;
use std::fs::{File, OpenOptions};
use std::path::PathBuf;

const MODEL: &str = "HuggingFaceTB/SmolLM2-135M";

async fn load_model(name: &str) -> Result<PathBuf> {
    let config = hf_fetch_model::Filter::safetensors().build()?;
    let outcome = hf_fetch_model::download_with_config(name.to_owned(), &config)
        .await
        .with_context(|| format!("downloading model {name}"))?;
    Ok(outcome.into_inner())
}

fn dbg_model(path: &PathBuf) -> Result<()> {
    //let file = OpenOptions::new().read(true).open(path)?;
    let mut safetensors = path.clone();
    safetensors.push("model.safetensors");
    let file = File::open(safetensors)?;

    let mmap = unsafe { MmapOptions::new().map(&file).expect("failed to mmap model") };
    let model = safetensors::SafeTensors::deserialize(&mmap).expect("failed to deserialize model");
    print!("printing model");
    for tensor in model.iter() {
        println!("tensor {}", tensor.0);
    }

    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let path = load_model(MODEL).await?;
    println!("model at {}", path.display());
    dbg_model(&path).expect("woops");
    let tokenizer = Tokenizer::from_dir(&path)?;
    println!("vocab size: {}", tokenizer.vocab_size());

    let prompt = "The capital of France is";
    let ids = tokenizer.encode(prompt);
    println!("{prompt:?} -> {ids:?} -> {:?}", tokenizer.decode(&ids));
    Ok(())
}
