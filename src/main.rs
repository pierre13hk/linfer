mod error;
mod tokenizer;

use std::path::PathBuf;

use anyhow::Context;

use crate::error::Result;
use crate::tokenizer::Tokenizer;

const MODEL: &str = "HuggingFaceTB/SmolLM2-135M";

async fn load_model(name: &str) -> Result<PathBuf> {
    let config = hf_fetch_model::Filter::safetensors().build()?;
    let outcome = hf_fetch_model::download_with_config(name.to_owned(), &config)
        .await
        .with_context(|| format!("downloading model {name}"))?;
    Ok(outcome.into_inner())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let path = load_model(MODEL).await?;
    println!("model at {}", path.display());

    let tokenizer = Tokenizer::from_dir(&path)?;
    println!("vocab size: {}", tokenizer.vocab_size());

    let prompt = "The capital of France is";
    let ids = tokenizer.encode(prompt);
    println!("{prompt:?} -> {ids:?} -> {:?}", tokenizer.decode(&ids));
    Ok(())
}
