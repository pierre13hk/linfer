mod cache;
mod error;
mod model;
mod tokenizer;
mod utils;

use crate::error::Result;
use crate::model::{Config, Model};
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Ok, bail};
use memmap::{Mmap, MmapOptions};
use safetensors::{self, SafeTensors};
use std::fs::File;
use std::path::PathBuf;
use std::time::Instant;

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

fn dbg_model(model: &SafeTensors) {
    for tensor in model.iter() {
        println!("tensor {}", tensor.0);
    }
}

const DEFAULT_PROMPT: &str = "The capital of France is";
const DEFAULT_MAX_NEW_TOKENS: usize = 20;
const USAGE: &str = "usage: linfer [--model NAME] [-n COUNT] [--tensors] [PROMPT...]

  PROMPT         text to continue (default: \"The capital of France is\")
  --model NAME   Hugging Face model to run (default: HuggingFaceTB/SmolLM2-135M)
  -n COUNT       number of tokens to generate (default: 20)
  --tensors      list the tensor names of the model file and exit";

struct Args {
    model: String,
    prompt: String,
    max_new_tokens: usize,
    list_tensors: bool,
}

fn parse_args() -> Result<Args> {
    let mut max_new_tokens = DEFAULT_MAX_NEW_TOKENS;
    let mut list_tensors = false;
    let mut model = MODEL.to_string();
    let mut words = Vec::<String>::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "--tensors" => list_tensors = true,
            "--model" => model = args.next().context("--model needs a name")?,
            "-n" => {
                let count = args.next().context("-n needs a number")?;
                max_new_tokens = count
                    .parse()
                    .with_context(|| format!("-n needs a number, got {count:?}"))?;
            }
            flag if flag.starts_with('-') => bail!("unknown option {flag}\n\n{USAGE}"),
            _ => words.push(arg),
        }
    }
    let prompt = if words.is_empty() {
        DEFAULT_PROMPT.to_string()
    } else {
        words.join(" ")
    };
    Ok(Args {
        model,
        prompt,
        max_new_tokens,
        list_tensors,
    })
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args = parse_args()?;

    let path = download_model(&args.model).await?;
    let mmap = mmap_model(&path)?;
    let tensors = SafeTensors::deserialize(&mmap).context("reading model.safetensors")?;
    if args.list_tensors {
        dbg_model(&tensors);
        return Ok(());
    }

    let start = Instant::now();
    let config = Config::from_dir(&path)?;
    let tokenizer = Tokenizer::from_dir(&path)?;
    let model = Model::from_safetensors(&tensors, &config)?;
    eprintln!("loaded {} in {:.1?}", args.model, start.elapsed());

    let ids = tokenizer.encode(&args.prompt);
    eprintln!("prompt: {} tokens, generating {}", ids.len(), args.max_new_tokens);

    let start = Instant::now();
    let out = model.generate(&ids, args.max_new_tokens);
    let elapsed = start.elapsed();

    println!("{}", tokenizer.decode(&out));
    let tokens_per_second = args.max_new_tokens as f64 / elapsed.as_secs_f64();
    eprintln!(
        "{} tokens in {:.1?} ({:.2} tokens/s)",
        args.max_new_tokens, elapsed, tokens_per_second
    );
    Ok(())
}
