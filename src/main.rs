mod error;

use std::path::PathBuf;

use anyhow::Context;

use crate::error::Result;

async fn load_model(name: &str) -> Result<PathBuf> {
    let outcome = hf_fetch_model::download(name.to_owned())
        .await
        .with_context(|| format!("downloading model {name}"))?;
    Ok(outcome.into_inner())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let path = load_model("julien-c/dummy-unknown").await?;
    println!("model at {}", path.display());
    Ok(())
}
