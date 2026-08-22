use candle_core::Device;
use candle_core::safetensors::MmapedSafetensors;
use hf_hub::{HFClientSync, split_id};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let repo_id = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "google-bert/bert-base-uncased".to_string());

    let (owner, name) = split_id(&repo_id);
    let client = HFClientSync::new()?;
    let repo = client.model(owner, name);

    // Handles both layouts: a lone model.safetensors and sharded
    // model-0000N-of-0000M.safetensors. No index.json parsing needed — every
    // shard's own header lists the tensors it holds.
    println!("Downloading {}", repo_id);
    let snapshot = repo
        .snapshot_download()
        .allow_patterns(vec!["*.safetensors".to_string()])
        .send()?;
    println!("Got files");

    let mut shards: Vec<_> = std::fs::read_dir(&snapshot)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    if shards.is_empty() {
        return Err(format!("no .safetensors in {}", snapshot.display()).into());
    }
    shards.sort();
    println!("{} shard(s) in {}", shards.len(), snapshot.display());

    // SAFETY: mmap is unsound if these files are modified while mapped; the
    // hub cache treats downloaded blobs as immutable.
    let weights = unsafe { MmapedSafetensors::multi(&shards)? };

    let mut tensors = weights.tensors();
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    let mut total = 0usize;
    for (name, view) in &tensors {
        total += view.data().len();
        println!("{name}: {:?} {:?}", view.dtype(), view.shape());
    }
    println!(
        "\n{} tensors, {:.2} GiB",
        tensors.len(),
        total as f64 / (1u64 << 30) as f64
    );

    // Nothing above faulted in weight data; this is the first real read.
    let (first, _) = &tensors[0];
    let t = weights.load(first, &Device::Cpu)?;
    println!("loaded {first} -> {:?} {:?}", t.dtype(), t.shape().dims());
    Ok(())
}
