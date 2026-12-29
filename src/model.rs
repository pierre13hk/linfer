use anyhow::Ok;
use candle_nn::kv_cache;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use std::{fs::File, path::Path};

use crate::error::Result;
use crate::utils::{load_tensor, dot};
use crate::cache::{KvCache, LayerCache};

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
    pub fn from_safetensors(tensors: &SafeTensors, _config: &Config) -> Result<Self> {
        let name = "model.embed_tokens.weight";
        let weights = load_tensor(tensors, name)?;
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

    /// `x` is rows of `in_features`, flattened row-major. Returns rows of `out_features`.
    /// Panics if `x.len()` is not a multiple of `in_features`.
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        if !x.len().is_multiple_of(self.in_features()) {
            panic!("wrong x dimensions in linear.forward")
        } else {
            let in_features = self.in_features();
            let rows = x.len() / in_features;
            let mut res = Vec::<f32>::new();
            for i in 0..rows {
                let row = &x[i * in_features..i * in_features + in_features];
                for j in 0..self.out_features() {
                    let val = dot(row, &self.linear_weights[j]);
                    res.push(val);
                }
            }
            res
        }
    }
}

/// SiLU (a.k.a. swish), elementwise: `silu(x) = x * sigmoid(x) = x / (1 + e^-x)`.
///
/// Same length as `x`.
pub fn silu(x: &[f32]) -> Vec<f32> {
    let mut res = Vec::<f32>::new();
    for i in 0..x.len() {
        let e = x[i];
        res.push(e / (1.0 + (-e).exp()));
    }
    res
}

/// The feed-forward half of a decoder layer (SwiGLU):
///
/// `out = down_proj(silu(gate_proj(x)) * up_proj(x))`
///
/// gate and up widen `hidden_size` -> `intermediate_size`, the `*` is elementwise,
/// down narrows back to `hidden_size`.
pub struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Mlp {
    /// Loads `{prefix}.gate_proj.weight`, `{prefix}.up_proj.weight` and `{prefix}.down_proj.weight`,
    /// e.g. `prefix = "model.layers.0.mlp"`.
    pub fn from_safetensors(tensors: &SafeTensors, prefix: &str) -> Result<Self> {
        let load = |proj: &str| Linear::from_safetensors(tensors, &format!("{prefix}.{proj}.weight"));
        Ok(Mlp {
            gate_proj: load("gate_proj")?,
            up_proj: load("up_proj")?,
            down_proj: load("down_proj")?,
        })
    }

    /// `x` is rows of `hidden_size`, flattened row-major. Same length as `x`.
    /// Panics if `x.len()` is not a multiple of `hidden_size`.
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        // Both are rows of `intermediate_size`, in the same order.
        let gate = silu(&self.gate_proj.forward(x));
        let up = self.up_proj.forward(x);
        let mut act = Vec::<f32>::new();
        for i in 0..gate.len() {
            act.push(gate[i] * up[i]);
        }
        self.down_proj.forward(&act)
    }
}

// ---- Attention, step 1: one head, no mask ----

/// Softmax over each `width`-wide row of `x`: `out_j = e^{x_j} / sum_k e^{x_k}`.
///
/// Every row of the result is non-negative and sums to 1. Same length as `x`.
/// A `-inf` score must come out as weight 0 (the causal mask relies on it), and
/// large scores must not overflow to NaN.
pub fn softmax(x: &[f32], width: usize) -> Vec<f32> {
    let mut res = Vec::<f32>::new();
    let row_count = x.len() / width;
    for i in 0..row_count {
        let start = i * width;
        let end = (i + 1) * width;
        let max = x[start..end].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for j in start..end {
            sum += (x[j] - max).exp();
        }
        for j in start..end {
            res.push((x[j] - max).exp() / sum);
        } 
    }
    res
}

/// Scaled dot-product attention for ONE head.
///
/// `k` and `v` are each `n` rows of `head_dim`, flattened row-major; row `j` belongs to
/// token `j`. `q` holds the queries of the LAST `m` of those tokens: all `n` of them
/// without a cache, only the newest one with a cache. Returns `m` rows of `head_dim`:
///
/// ```text
/// scores[i][j]  = (q_i · k_j) / sqrt(head_dim)        [m, n]
/// weights[i]    = softmax(scores[i])                  each row sums to 1
/// out_i         = sum_j weights[i][j] * v_j           [m, head_dim]
/// ```
///
/// Step 2: when `causal` is true, a token may only look at itself and earlier tokens.
/// Query `i` belongs to token `first_query + i`, so every `scores[i][j]` with
/// `j > first_query + i` is replaced by `-inf` before the softmax.
pub fn attend(q: &[f32], k: &[f32], v: &[f32], head_dim: usize, causal: bool) -> Vec<f32> {
    let q = q.to_vec();
    let k = k.to_vec();
    let head_dim_sqrt = (head_dim as f32).sqrt();
    let mut outs = Vec::<f32>::new();
    let n_queries = q.len() / head_dim;
    let n_keys = k.len() / head_dim;
    assert!(n_queries <= n_keys, "attend: more queries than keys");
    // The queries are the last `n_queries` tokens: query `i` is token `first_query + i`.
    let first_query = n_keys - n_queries;
    for i in 0..n_queries {
        let mut row = Vec::<f32>::new();
        for j in 0..n_keys {
            if causal && j > first_query + i {
                row.push(f32::NEG_INFINITY);
            } else {
                let q_slice = &q[(i * head_dim)..(i * head_dim + head_dim)];
                let k_slice = &k[(j * head_dim)..(j * head_dim + head_dim)];
                let res = dot(q_slice, k_slice) / head_dim_sqrt;
                row.push(res);
            }
        }
        let weights_i = softmax(&row, n_keys);
        let mut out_i = vec![0.0; head_dim];
        for j in 0..n_keys {
            let w = weights_i[j];
            let v_j = &v[(j * head_dim)..(j * head_dim + head_dim)];
            for d in 0..head_dim {
                out_i[d] += w * v_j[d];
            }
        }
        outs.append(&mut out_i);
    }
    outs
}

// ---- Attention, step 4: RoPE ----

/// Rotary position embedding: tells attention where each token is by rotating q and k.
///
/// A `head_dim` row is treated as `head_dim / 2` two-dimensional points. Llama pairs
/// dimension `j` with dimension `j + head_dim / 2` (first half with second half, NOT
/// neighbours `2j` and `2j + 1`). The pair `j` of the row at position `p` is rotated by
/// the angle `p * freq_j`, with `freq_j = theta^(-2j / head_dim)`:
///
/// ```text
/// out[j]              = x[j] * cos(angle) - x[j + head_dim/2] * sin(angle)
/// out[j + head_dim/2] = x[j] * sin(angle) + x[j + head_dim/2] * cos(angle)
/// ```
///
/// Pair 0 turns one radian per position; later pairs turn more and more slowly.
pub struct Rope {
    head_dim: usize,
    theta: f64,
}

impl Rope {
    /// `theta` is `rope_theta` from the config; `head_dim` is `hidden_size / num_attention_heads`.
    pub fn new(head_dim: usize, theta: f64) -> Self {
        Self { head_dim, theta }
    }

    /// `x` is rows of `head_dim` for ONE head, flattened row-major; row `i` is the token
    /// at position `position + i`. Same length as `x`.
    ///
    /// `position` is 0 when `x` starts at the beginning of the sequence.
    pub fn forward(&self, x: &[f32], position: usize) -> Vec<f32> {
        let half_head_dim = self.head_dim / 2;
        let mut out = Vec::<f32>::new();
        let row_count = x.len() / self.head_dim;
        for i in 0..row_count {
            let mut row = x[i * self.head_dim..i * self.head_dim + self.head_dim].to_vec();
            for j in 0..half_head_dim {
                let x_coord = row[j];
                let y_coord = row[j + half_head_dim];
                let freq_j = self.theta.powf(-2.0 * (j as f64) / self.head_dim as f64);
                let angle = (position + i) as f64 * freq_j;
                // The angle is computed in f64 for precision; the rotation is done in f32.
                let cos = angle.cos() as f32;
                let sin = angle.sin() as f32;
                let rot_x_coord = x_coord * cos - y_coord * sin;
                let rot_y_coord = x_coord * sin + y_coord * cos;
                row[j] = rot_x_coord;
                row[j + half_head_dim] = rot_y_coord;
            }
            out.extend_from_slice(&row);


        }
        out
    }
}

// ---- Attention, step 3: all the heads ----

/// The attention half of a decoder layer, with grouped-query heads:
///
/// ```text
/// q = q_proj(x)    [n, num_heads    * head_dim]
/// k = k_proj(x)    [n, num_kv_heads * head_dim]
/// v = v_proj(x)    [n, num_kv_heads * head_dim]
/// ```
///
/// Inside a row, the heads sit side by side: head `h` owns columns
/// `h * head_dim .. (h + 1) * head_dim`.
///
/// There are fewer k/v heads than q heads (3 vs 9 in SmolLM2-135M), so each k/v head is
/// shared by `num_heads / num_kv_heads` CONSECUTIVE q heads: q heads 0, 1, 2 use k/v
/// head 0, q heads 3, 4, 5 use k/v head 1, and so on.
///
/// Each q head runs a causal [`attend`] against its k/v head. The per-head results are
/// put back side by side into rows of `hidden_size`, in q head order, and go through
/// `o_proj`.
pub struct Attention {
    // TODO: the four projections, and what you need to split rows into heads.
    hidden_size: usize,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

impl Attention {
    /// Loads `{prefix}.q_proj.weight`, `k_proj`, `v_proj` and `o_proj`,
    /// e.g. `prefix = "model.layers.0.self_attn"`. Head counts come from `config`.
    pub fn from_safetensors(tensors: &SafeTensors, prefix: &str, config: &Config) -> Result<Self> {
        let load = |proj: &str| Linear::from_safetensors(tensors, &format!("{prefix}.{proj}.weight"));
        Ok(Attention{
            hidden_size: config.hidden_size,
            head_dim: config.hidden_size / config.num_attention_heads,
            num_q_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            q: load("q_proj")?,
            k: load("k_proj")?,
            v: load("v_proj")?,
            o: load("o_proj")?,
        })
    }

    /// `x` is rows of `hidden_size`, flattened row-major. Same length as `x`.
    ///
    /// Step 4: when `rope` is given, every head of q and of k is rotated with it after
    /// the projections and before attending. v is never rotated. Passing `None` skips
    /// that, which is what lets step 3 be checked on its own.
    ///
    /// `position` is the position of the first row of `x` in the sequence (0 when `x`
    /// holds the whole sequence).
    ///
    /// With a `cache`, `x` holds only the tokens that were not fed yet. Their keys and
    /// values are added to the cache, and they attend to every token stored in it.
    /// 1: x through each linear layer
    /// 2. Loop over the 3 k/v heads. For k/v head kv, cut its columns out of k and v with extract_head. This gives k_kv and v_kv, each n rows of 64.
    /// 3. Rotate the keys. Apply RoPE to k_kv, starting at position. v_kv is never rotated.
    /// 4. Cache. If there is a cache, append k_kv and v_kv to the rows stored for this layer and head, then use all the stored rows as the keys and values. Without a cache, the keys and values are just k_kv and v_kv.
    /// 5. Loop over the 3 q heads that share this k/v head. Those are heads kv * 3 .. (kv + 1) * 3. For each q head h:
    /// - Cut its columns out of q, giving q_h: n rows of 64.
    /// - Rotate q_h with RoPE, same position.
    /// - Call attend(q_h, keys, values, 64, causal = true), which returns n rows of 64.
    /// - Copy that result into columns h * 64 .. of a combined buffer of n rows of 576.
    /// 6. Output projection. Once all 9 heads have w
    pub fn forward(
        &self,
        x: &[f32],
        rope: Option<&Rope>,
        position: usize,
        mut cache: Option<&mut LayerCache>,
    ) -> Vec<f32> {
        let q = self.q.forward(x);
        let k = self.k.forward(x);
        let v = self.v.forward(x);

        let n = x.len() / self.hidden_size;
        let q_width = self.num_q_heads * self.head_dim;
        let group_size = self.num_q_heads / self.num_kv_heads;
        let mut heads = vec![0.0; n * q_width];

        let kv_head_width = self.num_kv_heads * self.head_dim;
        for h in 0..self.num_kv_heads {
            let mut k_head = extract_head(&k, kv_head_width, h, self.head_dim);
            let mut v_head = extract_head(&v, kv_head_width, h, self.head_dim);
            if let Some(rope) = rope {
                k_head = rope.forward(&k_head, position);
            }
            if let Some(cache) = cache.as_deref_mut() {
                cache.append(h, &k_head, &v_head);
            }
            if let Some(cache) = cache.as_deref_mut() {
                k_head = cache.k(h).to_vec();
                v_head = cache.v(h ).to_vec();
            }
            for q_head_idx in  h * group_size..(h + 1) * group_size {
                let mut q_h = extract_head(&q, q_width, q_head_idx, self.head_dim);
                if let Some(rope) = rope {
                    q_h = rope.forward(&q_h, position);
                }

                let out = attend(&q_h, &k_head, &v_head, self.head_dim, true);
                for i in 0..n {
                    let src = &out[i * self.head_dim..(i + 1) * self.head_dim];
                    let start = i * q_width + q_head_idx * self.head_dim;
                    heads[start..start + self.head_dim].copy_from_slice(src);
                }
            }
        }
        self.o.forward(&heads)
    }
}

/// Pulls one head out of rows where the heads sit side by side.
///
/// `x` is rows of `row_width`; head `h` owns columns `h * head_dim .. (h + 1) * head_dim`
/// of every row. Returns one row of `head_dim` per row of `x`.
fn extract_head(x: &[f32], row_width: usize, h: usize, head_dim: usize) -> Vec<f32> {
    let n = x.len() / row_width;
    let mut res = Vec::<f32>::new();
    for i in 0..n {
        let start = i * row_width + h * head_dim;
        res.extend_from_slice(&x[start..start + head_dim]);
    }
    res
}

// ---- Decoder layer ----

/// One decoder layer: attention, then the MLP, each wrapped in a pre-norm residual.
///
/// ```text
/// h   = x + attention(norm1(x))
/// out = h + mlp(norm2(h))
/// ```
///
/// Each sub-block reads a NORMED copy of the stream, and its result is added to the
/// UN-NORMED stream. The MLP half works on `h`, the stream after attention, not on `x`.
///
/// Under `prefix` (e.g. `model.layers.0`) the tensors are:
///
/// ```text
/// {prefix}.input_layernorm.weight             norm1
/// {prefix}.self_attn.{q,k,v,o}_proj.weight    attention
/// {prefix}.post_attention_layernorm.weight    norm2
/// {prefix}.mlp.{gate,up,down}_proj.weight     mlp
/// ```
pub struct Decoder {
    norm1: RmsNorm,
    norm2: RmsNorm,
    attention: Attention,
    mlp: Mlp,
}

impl Decoder {
    /// Loads the two norms, the attention and the MLP of one layer.
    /// `prefix` has no trailing dot, e.g. `model.layers.0`.
    pub fn from_safetensors(tensors: &SafeTensors, prefix: &str, config: &Config) -> Result<Self> {
        let norm1 = format!("{prefix}.input_layernorm.weight");
        let norm2 = format!("{prefix}.post_attention_layernorm.weight");
        Ok(Self {
            norm1: RmsNorm::from_safetensors(tensors, &norm1, config)?,
            norm2: RmsNorm::from_safetensors(tensors, &norm2, config)?,
            attention: Attention::from_safetensors(tensors, &format!("{prefix}.self_attn"), config)?,
            mlp: Mlp::from_safetensors(tensors, &format!("{prefix}.mlp"))?,
        })
    }

    /// `x` is rows of `hidden_size`, flattened row-major. Same length as `x`.
    ///
    /// `rope` is handed to the attention unchanged: it has no weights, so one `Rope` is
    /// built once and shared by every layer. `position` is the position of the first
    /// row of `x` in the sequence, and `cache` is this layer's k/v store; both are also
    /// handed to the attention unchanged.
    pub fn forward(
        &self,
        x: &[f32],
        rope: Option<&Rope>,
        position: usize,
        cache: Option<&mut LayerCache>,
    ) -> Vec<f32> {
        let norm1 = self.norm1.forward(x);
        let attention = self.attention.forward(&norm1, rope, position, cache);
        let h: Vec<f32> = attention.iter().zip(x).map(|(a, b)| a + b).collect();
        let mlp = self.mlp.forward(&self.norm2.forward(&h));
        h.iter().zip(mlp).map(|(a, b)| a + b).collect()
    }
}

pub struct Model {
    embedding: Embedding,
    decoders: Vec<Decoder>,
    rms: RmsNorm,
    rope: Rope,
}

impl Model {
    /// Loads the embedding, every decoder layer (`model.layers.0`, `model.layers.1`, ...),
    /// and the final norm `model.norm.weight`. Builds the one `Rope` all layers share.
    pub fn from_safetensors(tensors: &SafeTensors, config: &Config) -> Result<Self> {
        let mut decoders = Vec::<Decoder>::new();
        for i in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{i}");
            decoders.push(Decoder::from_safetensors(tensors, &prefix, config)?);
        }
        let head_dim = config.hidden_size / config.num_attention_heads;
        Ok(Self {
            embedding: Embedding::from_safetensors(tensors, config)?,
            decoders,
            rms: RmsNorm::from_safetensors(tensors, "model.norm.weight", config)?,
            rope: Rope::new(head_dim, config.rope_theta),
        })
    }

    /// One row of `hidden_size` per id, for a whole sequence. No cache.
    #[allow(dead_code)] // the uncached reference: only the tests call it
    pub fn forward(&self, ids: &[u32]) -> Vec<f32> {
        self.run(ids, 0, None)
    }

    /// Same rows as [`Model::forward`], but only for the NEW `ids`: the tokens fed by
    /// earlier calls are remembered in `cache`. `position` is how many tokens were fed
    /// before these ones.
    pub fn forward_cached(&self, ids: &[u32], position: usize, cache: &mut KvCache) -> Vec<f32> {
        self.run(ids, position, Some(cache))
    }

    /// An empty cache of the right shape for this model.
    pub fn new_cache(&self) -> KvCache {
        let num_kv_heads = self.decoders.first().map_or(0, |d| d.attention.num_kv_heads);
        KvCache::new(self.decoders.len(), num_kv_heads)
    }

    fn run(&self, ids: &[u32], position: usize, mut cache: Option<&mut KvCache>) -> Vec<f32> {
        let mut x = self.embedding.forward(ids);
        for (i, layer) in self.decoders.iter().enumerate() {
            // Layer `i` gets store number `i`.
            let layer_cache = cache.as_deref_mut().map(|cache| cache.layer(i));
            x = layer.forward(&x, Some(&self.rope), position, layer_cache);
        }
        self.rms.forward(&x)
    }

    /// Scores every token of the vocabulary as the continuation of one position.
    ///
    /// `hidden` is ONE row of `hidden_size`: a row of what [`Model::forward`] returns.
    /// Returns `vocab_size` logits; a higher logit means a more likely next token.
    ///
    /// The embeddings are tied (`tie_word_embeddings`), so there is no separate output
    /// weight: `logits[t] = hidden · embedding_row_t`.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let mut dots = Vec::<f32>::new();
        for token_embedding in &self.embedding.lookup_table {
            dots.push(dot(hidden, token_embedding));
        }
        dots
    }

    /// The most likely token to follow `ids` (greedy decoding).
    ///
    /// Runs [`Model::forward`], takes the LAST row of the result (the position that
    /// predicts what comes next), and returns the [`argmax`] of its [`Model::logits`].
    /// Panics if `ids` is empty.
    #[allow(dead_code)] // the uncached reference: only the tests call it
    pub fn next_token(&self, ids: &[u32]) -> u32 {
        let hidden = self.forward(ids);
        // One row per id, so the row width is the total length over the number of ids.
        let hidden_size = hidden.len() / ids.len();
        let last_row = &hidden[hidden.len() - hidden_size..];
        argmax(&self.logits(last_row))
    }

    /// Extends `ids` by `max_new_tokens` tokens, picking each one like [`Model::next_token`].
    ///
    /// Each new token is appended before predicting the following one. Returns the
    /// prompt ids followed by the new ones: `ids.len() + max_new_tokens` ids.
    ///
    /// The prompt goes through the model once, which fills a k/v cache. After that only
    /// the newest token is fed at each step.
    pub fn generate(&self, ids: &[u32], max_new_tokens: usize) -> Vec<u32> {
        let mut ids = ids.to_vec();
        let mut cache = self.new_cache();
        let hidden_size = self.rms.weights.len();
        // How many ids the model has seen: none at first, then all but the newest.
        let mut fed = 0;
        for _ in 0..max_new_tokens {
            let hidden = self.forward_cached(&ids[fed..], fed, &mut cache);
            fed = ids.len();
            // The last row predicts what comes next.
            let last_row = &hidden[hidden.len() - hidden_size..];
            ids.push(argmax(&self.logits(last_row)));
        }
        ids
    }
}

/// Index of the largest value of `x`, as a token id. The first one wins a tie.
/// Panics if `x` is empty.
pub fn argmax(x: &[f32]) -> u32 {
    if x.is_empty() {
        panic!()
    }
    let mut max = x[0];
    let mut max_index = 0;
    for i in 1..x.len() {
        if x[i] > max {
            max = x[i];
            max_index = i;
        }
    }
    max_index as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;
    use crate::{MODEL, download_model, mmap_model};
    use candle_core::{DType, Device, Module, Tensor};
    use half::bf16;
    use safetensors::Dtype;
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
    fn from_safetensors_rejects_non_float_weights() {
        let bytes = [0u8; 2 * 3 * 8];
        let view = safetensors::tensor::TensorView::new(Dtype::I64, vec![2, 3], &bytes).unwrap();
        let file = safetensors::serialize([(EMBED_TOKENS, view)], None).unwrap();
        let tensors = SafeTensors::deserialize(&file).unwrap();
        let config: Config = serde_json::from_value(serde_json::json!({
            "hidden_size": 3, "vocab_size": 2, "num_hidden_layers": 1,
            "num_attention_heads": 1, "num_key_value_heads": 1, "intermediate_size": 1,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": true,
        }))
        .unwrap();
        assert!(Embedding::from_safetensors(&tensors, &config).is_err());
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

    // ---- silu ----

    const SILU_1: f32 = 0.731_058_6; // 1 * sigmoid(1)
    const SILU_2: f32 = 1.761_594_2; // 2 * sigmoid(2)

    #[test]
    fn silu_of_zero_is_zero() {
        assert_eq!(silu(&[0.0]), [0.0]);
    }

    #[test]
    fn silu_matches_hand_computed_values() {
        assert_close(
            &silu(&[1.0, 2.0, 0.5]),
            &[SILU_1, SILU_2, 0.311_229_68],
            1e-6,
        );
    }

    /// Unlike ReLU, negative inputs give small negative outputs: silu(-1) = -sigmoid(-1).
    #[test]
    fn silu_of_negative_input_is_slightly_negative() {
        assert_close(
            &silu(&[-1.0, -2.0]),
            &[-0.268_941_43, -0.238_405_84],
            1e-6,
        );
    }

    /// sigmoid saturates: silu(x) -> x for large x, -> 0 for very negative x.
    /// A formula that overflows e^x or e^-x to infinity gives NaN at one of these.
    #[test]
    fn silu_saturates_at_extremes_without_nan() {
        assert_close(&silu(&[100.0, -100.0]), &[100.0, 0.0], 1e-6);
    }

    #[test]
    fn silu_is_elementwise_and_keeps_length() {
        assert_close(
            &silu(&[1.0, 0.0, 2.0, 1.0]),
            &[SILU_1, 0.0, SILU_2, SILU_1],
            1e-6,
        );
    }

    #[test]
    fn silu_of_nothing_is_empty() {
        assert!(silu(&[]).is_empty());
    }

    #[test]
    fn silu_matches_reference() {
        let x = wavy_input(4, 50)
            .iter()
            .map(|v| v * 8.0)
            .collect::<Vec<f32>>();
        let expected: Vec<f32> = Tensor::from_slice(&x, x.len(), &Device::Cpu)
            .unwrap()
            .silu()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert_close(&silu(&x), &expected, 1e-5);
    }

    // ---- Mlp ----

    /// An Mlp built from an in-memory safetensors file with prefix `mlp`. Each weight is given
    /// as `[out_features, in_features]` rows: gate and up are `[intermediate, hidden]`,
    /// down is `[hidden, intermediate]`. Weights used here are exact in bf16.
    fn tiny_mlp(gate: &[&[f32]], up: &[&[f32]], down: &[&[f32]]) -> Mlp {
        fn bytes(rows: &[&[f32]]) -> Vec<u8> {
            rows.iter()
                .flat_map(|row| row.iter())
                .flat_map(|w| bf16::from_f32(*w).to_le_bytes())
                .collect()
        }
        let (gate_bytes, up_bytes, down_bytes) = (bytes(gate), bytes(up), bytes(down));
        let view = |rows: &[&[f32]], bytes| {
            let shape = vec![rows.len(), rows[0].len()];
            safetensors::tensor::TensorView::new(Dtype::BF16, shape, bytes).unwrap()
        };
        let file = safetensors::serialize(
            [
                ("mlp.gate_proj.weight", view(gate, &gate_bytes)),
                ("mlp.up_proj.weight", view(up, &up_bytes)),
                ("mlp.down_proj.weight", view(down, &down_bytes)),
            ],
            None,
        )
        .unwrap();
        let tensors = SafeTensors::deserialize(&file).unwrap();
        Mlp::from_safetensors(&tensors, "mlp").unwrap()
    }

    /// candle's Linear + silu, weights upcast to f32, run on our f32 input.
    fn reference_mlp(dir: &PathBuf, prefix: &str, x: &[f32]) -> Vec<f32> {
        let device = Device::Cpu;
        let tensors = unsafe {
            candle_core::safetensors::MmapedSafetensors::new(dir.join("model.safetensors"))
        }
        .unwrap();
        let linear = |proj: &str| {
            let weight = tensors
                .load(&format!("{prefix}.{proj}.weight"), &device)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap();
            candle_nn::Linear::new(weight, None)
        };
        let (gate, up, down) = (linear("gate_proj"), linear("up_proj"), linear("down_proj"));
        let hidden_size = gate.weight().dim(1).unwrap();
        let x = Tensor::from_slice(x, (x.len() / hidden_size, hidden_size), &device).unwrap();
        let act = (gate.forward(&x).unwrap().silu().unwrap() * up.forward(&x).unwrap()).unwrap();
        down.forward(&act)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    /// gate = 1, up = 2, x = 1: silu(1) * 2 ≈ 1.462.
    /// silu on the up branch instead gives 1 * silu(2) ≈ 1.762; silu on neither gives 2.
    #[test]
    fn mlp_applies_silu_to_the_gate_branch_only() {
        let mlp = tiny_mlp(&[&[1.0]], &[&[2.0]], &[&[1.0]]);
        assert_close(&mlp.forward(&[1.0]), &[SILU_1 * 2.0], 1e-6);
    }

    /// gate = 0 gives silu(0) = 0, which zeroes the product whatever up says.
    /// Adding the branches instead of multiplying gives 15.
    #[test]
    fn mlp_closed_gate_blocks_the_up_branch() {
        let mlp = tiny_mlp(&[&[0.0]], &[&[5.0]], &[&[1.0]]);
        assert_eq!(mlp.forward(&[3.0]), [0.0]);
    }

    /// intermediate = 2: activations are [silu(1) * 1, silu(1) * 2], and down = [1, 1] sums them.
    #[test]
    fn mlp_down_proj_combines_intermediate_units() {
        let mlp = tiny_mlp(&[&[1.0], &[1.0]], &[&[1.0], &[2.0]], &[&[1.0, 1.0]]);
        assert_close(&mlp.forward(&[1.0]), &[SILU_1 * 3.0], 1e-6);
    }

    /// Same activations as above, but down = [1, -1]: the units are multiplied pairwise
    /// (gate_i with up_i), not crossed, so the result is silu(1) * (1 - 2).
    #[test]
    fn mlp_pairs_gate_and_up_units_elementwise() {
        let mlp = tiny_mlp(&[&[1.0], &[0.0]], &[&[1.0], &[2.0]], &[&[1.0, -1.0]]);
        assert_close(&mlp.forward(&[1.0]), &[SILU_1], 1e-6);
    }

    /// hidden = 2, intermediate = 3: the output is as wide as the input, not as the middle.
    #[test]
    fn mlp_output_has_hidden_size_width() {
        let wide: &[&[f32]] = &[&[1.0, 0.0], &[0.0, 1.0], &[1.0, 1.0]];
        let mlp = tiny_mlp(wide, wide, &[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]]);
        assert_eq!(mlp.forward(&[1.0, 2.0, 3.0, 4.0]).len(), 4);
    }

    /// All weights 1, so each row maps x -> silu(x) * x.
    #[test]
    fn mlp_transforms_each_row_independently() {
        let mlp = tiny_mlp(&[&[1.0]], &[&[1.0]], &[&[1.0]]);
        assert_close(
            &mlp.forward(&[1.0, 2.0, 0.0]),
            &[SILU_1, SILU_2 * 2.0, 0.0],
            1e-6,
        );
    }

    #[test]
    fn mlp_of_no_rows_is_empty() {
        let mlp = tiny_mlp(&[&[1.0]], &[&[1.0]], &[&[1.0]]);
        assert!(mlp.forward(&[]).is_empty());
    }

    #[test]
    #[should_panic]
    fn mlp_panics_on_partial_row() {
        let wide: &[&[f32]] = &[&[1.0, 0.0], &[0.0, 1.0], &[1.0, 1.0]];
        let mlp = tiny_mlp(wide, wide, &[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]]);
        mlp.forward(&[1.0, 2.0, 3.0]);
    }

    /// embed -> post_attention_layernorm -> mlp on the prompt. The real input also has the
    /// attention output added in, but this has the right shape and scale.
    #[tokio::test]
    async fn mlp_matches_reference_on_normed_prompt() {
        let dir = model_dir().await;
        let (embedding, config) = ours(&dir);
        let ids = Tokenizer::from_dir(&dir)
            .unwrap()
            .encode("The capital of France is");

        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let norm = RmsNorm::from_safetensors(
            &tensors,
            "model.layers.0.post_attention_layernorm.weight",
            &config,
        )
        .unwrap();
        let x = norm.forward(&embedding.forward(&ids));

        let prefix = "model.layers.0.mlp";
        let mlp = Mlp::from_safetensors(&tensors, prefix).unwrap();
        let out = mlp.forward(&x);
        assert_eq!(out.len(), x.len());
        assert_close(&out, &reference_mlp(&dir, prefix, &x), 1e-3);
    }

    /// The last layer on a synthetic input: checks the prefix selects that layer's weights.
    #[tokio::test]
    async fn mlp_loads_last_layer_by_prefix() {
        let dir = model_dir().await;
        let config = Config::from_dir(&dir).unwrap();
        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();

        let prefix = format!("model.layers.{}.mlp", config.num_hidden_layers - 1);
        let mlp = Mlp::from_safetensors(&tensors, &prefix).unwrap();
        let x = wavy_input(3, config.hidden_size);
        assert_close(&mlp.forward(&x), &reference_mlp(&dir, &prefix, &x), 1e-3);
    }

    // ---- Attention, step 1: softmax and one unmasked head ----

    use std::f32::consts::LN_2;

    #[test]
    fn softmax_of_equal_scores_is_uniform() {
        assert_close(&softmax(&[3.0; 4], 4), &[0.25; 4], 1e-6);
    }

    /// e^0 = 1 and e^ln2 = 2, so the weights are 1/3 and 2/3.
    #[test]
    fn softmax_matches_hand_computed_values() {
        assert_close(&softmax(&[0.0, LN_2], 2), &[1.0 / 3.0, 2.0 / 3.0], 1e-6);
    }

    /// Normalizing over the whole slice instead gives 0.2, 0.2, 0.2, 0.4.
    #[test]
    fn softmax_normalizes_each_row_independently() {
        assert_close(
            &softmax(&[0.0, 0.0, 0.0, LN_2], 2),
            &[0.5, 0.5, 1.0 / 3.0, 2.0 / 3.0],
            1e-6,
        );
    }

    /// e^1000 overflows f32 to inf, and inf / inf is NaN.
    #[test]
    fn softmax_of_large_scores_is_not_nan() {
        assert_close(&softmax(&[1000.0, 1000.0], 2), &[0.5, 0.5], 1e-6);
    }

    #[test]
    fn softmax_gives_zero_weight_to_negative_infinity() {
        assert_eq!(softmax(&[0.0, f32::NEG_INFINITY], 2), [1.0, 0.0]);
    }

    #[test]
    fn softmax_of_nothing_is_empty() {
        assert!(softmax(&[], 4).is_empty());
    }

    /// One token can only look at itself, with weight 1, whatever q and k are.
    #[test]
    fn attend_single_token_returns_its_value() {
        let out = attend(&[0.3, -2.0], &[5.0, 1.0], &[7.0, 9.0], 2, false);
        assert_close(&out, &[7.0, 9.0], 1e-6);
    }

    /// q = 0 makes every score 0, so each token gets the plain average of the v rows.
    #[test]
    fn attend_with_zero_query_averages_values() {
        let out = attend(&[0.0; 4], &[1.0, 2.0, 3.0, 4.0], &[1.0, 10.0, 3.0, 20.0], 2, false);
        assert_close(&out, &[2.0, 15.0, 2.0, 15.0], 1e-6);
    }

    /// head_dim = 4, so the scale is 1/2: q · k1 = 2 ln2 becomes ln2 and the weights are
    /// 1/3, 2/3. Without the scale they are 1/5, 4/5 and the output starts with 2.4.
    #[test]
    fn attend_divides_scores_by_sqrt_head_dim() {
        let q = [2.0, 0.0, 0.0, 0.0];
        let k = [0.0, 0.0, 0.0, 0.0, LN_2, 0.0, 0.0, 0.0];
        let v = [0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0];
        let out = attend(&[q, q].concat(), &k, &v, 4, false);
        assert_close(&out, &[2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0], 1e-6);
    }

    /// Token 0 asks loudly (q = 1) and finds token 1 (k = 20); token 1 asks nothing
    /// (q = 0) and averages. Scoring k_i against q_j instead swaps the two rows.
    #[test]
    fn attend_scores_each_query_against_every_key() {
        let out = attend(&[1.0, 0.0], &[0.0, 20.0], &[1.0, 5.0], 1, false);
        assert_close(&out, &[5.0, 3.0], 1e-6);
    }

    #[test]
    fn attend_of_no_tokens_is_empty() {
        assert!(attend(&[], &[], &[], 4, false).is_empty());
    }

    // ---- Attention, step 2: causal mask ----

    /// Token 0 would love to look at token 1 (score 20) but is not allowed to.
    #[test]
    fn attend_causal_first_token_sees_only_itself() {
        let out = attend(&[1.0, 1.0], &[0.0, 20.0], &[1.0, 5.0], 1, true);
        assert_close(&out, &[1.0, 5.0], 1e-6);
    }

    /// The last token is allowed to see everything, so the mask changes nothing for it.
    #[test]
    fn attend_causal_last_token_matches_unmasked() {
        let (q, k, v) = (wavy_input(3, 2), wavy_input(3, 2), wavy_input(3, 2));
        let masked = attend(&q, &k, &v, 2, true);
        let unmasked = attend(&q, &k, &v, 2, false);
        assert_close(&masked[4..], &unmasked[4..], 1e-6);
    }

    /// Replacing the last token must leave the rows of the earlier tokens untouched.
    #[test]
    fn attend_causal_ignores_later_tokens() {
        let (q, k, v) = (wavy_input(3, 2), wavy_input(3, 2), wavy_input(3, 2));
        let before = attend(&q, &k, &v, 2, true);
        let replace_last = |x: &[f32]| [&x[..4], &[9.0, -9.0]].concat();
        let after = attend(&replace_last(&q), &replace_last(&k), &replace_last(&v), 2, true);
        assert_eq!(before[..4], after[..4]);
        assert_ne!(before[4..], after[4..]);
    }

    // ---- Attention, step 3: all the heads ----

    /// An Attention built from an in-memory safetensors file with prefix `attn`. Each weight
    /// is given as `[out_features, in_features]` rows; `hidden_size` is the width of `q`.
    /// Weights used here are exact in bf16.
    fn tiny_attention(
        [q, k, v, o]: [&[&[f32]]; 4],
        num_heads: usize,
        num_kv_heads: usize,
    ) -> Attention {
        fn bytes(rows: &[&[f32]]) -> Vec<u8> {
            rows.iter()
                .flat_map(|row| row.iter())
                .flat_map(|w| bf16::from_f32(*w).to_le_bytes())
                .collect()
        }
        let all_bytes = [bytes(q), bytes(k), bytes(v), bytes(o)];
        let view = |rows: &[&[f32]], bytes| {
            let shape = vec![rows.len(), rows[0].len()];
            safetensors::tensor::TensorView::new(Dtype::BF16, shape, bytes).unwrap()
        };
        let file = safetensors::serialize(
            [
                ("attn.q_proj.weight", view(q, &all_bytes[0])),
                ("attn.k_proj.weight", view(k, &all_bytes[1])),
                ("attn.v_proj.weight", view(v, &all_bytes[2])),
                ("attn.o_proj.weight", view(o, &all_bytes[3])),
            ],
            None,
        )
        .unwrap();
        let tensors = SafeTensors::deserialize(&file).unwrap();
        let config: Config = serde_json::from_value(serde_json::json!({
            "hidden_size": q[0].len(), "vocab_size": 1, "num_hidden_layers": 1,
            "num_attention_heads": num_heads, "num_key_value_heads": num_kv_heads,
            "intermediate_size": 1, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "tie_word_embeddings": true,
        }))
        .unwrap();
        Attention::from_safetensors(&tensors, "attn", &config).unwrap()
    }

    /// cos and sin of `position * freq_j`, each `[n, head_dim / 2]`, as candle's `rope` wants.
    fn rope_tables(n: usize, head_dim: usize, theta: f64) -> (Tensor, Tensor) {
        let half = head_dim / 2;
        let angles: Vec<f32> = (0..n)
            .flat_map(|p| {
                (0..half).map(move |j| {
                    p as f32 * (theta as f32).powf(-2.0 * j as f32 / head_dim as f32)
                })
            })
            .collect();
        let angles = Tensor::from_vec(angles, (n, half), &Device::Cpu).unwrap();
        (angles.cos().unwrap(), angles.sin().unwrap())
    }

    /// Grouped-query causal attention written with candle tensor ops, weights upcast to
    /// f32, run on our f32 input. `rope` switches the rotation of q and k on or off.
    fn reference_attention(
        dir: &PathBuf,
        prefix: &str,
        x: &[f32],
        config: &Config,
        rope: bool,
    ) -> Vec<f32> {
        let device = Device::Cpu;
        let tensors = unsafe {
            candle_core::safetensors::MmapedSafetensors::new(dir.join("model.safetensors"))
        }
        .unwrap();
        let linear = |proj: &str| {
            let weight = tensors
                .load(&format!("{prefix}.{proj}.weight"), &device)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap();
            candle_nn::Linear::new(weight, None)
        };
        let (hidden, heads, kv_heads) = (
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
        );
        let (n, head_dim) = (x.len() / hidden, hidden / heads);
        let x = Tensor::from_slice(x, (n, hidden), &device).unwrap();

        // [n, heads * head_dim] -> [1, heads, n, head_dim]
        let split = |t: Tensor, heads: usize| {
            t.reshape((n, heads, head_dim))
                .unwrap()
                .transpose(0, 1)
                .unwrap()
                .contiguous()
                .unwrap()
                .unsqueeze(0)
                .unwrap()
        };
        let mut q = split(linear("q_proj").forward(&x).unwrap(), heads);
        let mut k = split(linear("k_proj").forward(&x).unwrap(), kv_heads);
        let v = split(linear("v_proj").forward(&x).unwrap(), kv_heads);
        if rope {
            let (cos, sin) = rope_tables(n, head_dim, config.rope_theta);
            q = candle_nn::rotary_emb::rope(&q, &cos, &sin).unwrap();
            k = candle_nn::rotary_emb::rope(&k, &cos, &sin).unwrap();
        }

        // k/v head for each q head: 0, 0, 0, 1, 1, 1, ...
        let kv_of: Vec<u32> = (0..heads).map(|h| (h / (heads / kv_heads)) as u32).collect();
        let kv_of = Tensor::new(kv_of.as_slice(), &device).unwrap();
        let k = k.index_select(&kv_of, 1).unwrap();
        let v = v.index_select(&kv_of, 1).unwrap();

        let mask: Vec<f32> = (0..n * n)
            .map(|i| if i % n > i / n { f32::NEG_INFINITY } else { 0.0 })
            .collect();
        let mask = Tensor::from_vec(mask, (n, n), &device).unwrap();
        let scores = (q.matmul(&k.transpose(2, 3).unwrap()).unwrap() / (head_dim as f64).sqrt())
            .unwrap()
            .broadcast_add(&mask)
            .unwrap();
        let weights = candle_nn::ops::softmax(&scores, 3).unwrap();
        let out = weights
            .matmul(&v)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .transpose(0, 1)
            .unwrap()
            .reshape((n, hidden))
            .unwrap();
        linear("o_proj")
            .forward(&out)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    const IDENTITY_2: &[&[f32]] = &[&[1.0, 0.0], &[0.0, 1.0]];
    const IDENTITY_4: &[&[f32]] = &[
        &[1.0, 0.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0, 0.0],
        &[0.0, 0.0, 1.0, 0.0],
        &[0.0, 0.0, 0.0, 1.0],
    ];

    /// A single token attends to itself with weight 1, so q and k drop out:
    /// v = v_proj([1, 1]) = [3, 7], and o_proj swaps the two.
    #[test]
    fn attention_of_single_token_is_o_proj_of_v_proj() {
        let v: &[&[f32]] = &[&[1.0, 2.0], &[3.0, 4.0]];
        let o: &[&[f32]] = &[&[0.0, 1.0], &[1.0, 0.0]];
        let attention = tiny_attention([IDENTITY_2, IDENTITY_2, v, o], 1, 1);
        assert_close(&attention.forward(&[1.0, 1.0], None, 0, None), &[7.0, 3.0], 1e-6);
    }

    /// 4 q heads over 2 k/v heads, head_dim = 1. v = [5, 7], and each v head serves two
    /// neighbouring q heads: [5, 5, 7, 7]. Cycling through the k/v heads gives [5, 7, 5, 7].
    #[test]
    fn attention_shares_each_kv_head_across_consecutive_q_heads() {
        let kv: &[&[f32]] = &[&[1.0, 0.0, 0.0, 0.0], &[0.0, 1.0, 0.0, 0.0]];
        let attention = tiny_attention([IDENTITY_4, kv, kv, IDENTITY_4], 4, 2);
        let out = attention.forward(&[5.0, 7.0, 0.0, 0.0], None, 0, None);
        assert_close(&out, &[5.0, 5.0, 7.0, 7.0], 1e-6);
    }

    /// 2 heads of head_dim 1 that behave differently on the second token:
    /// head 0 has q = k = x[0], so it scores [0, 400] and copies its own value, 20;
    /// head 1 has q = 0, so it averages the values 2 and 4.
    /// The first token only sees itself: [0, 2].
    #[test]
    fn attention_heads_attend_independently() {
        let first_only: &[&[f32]] = &[&[1.0, 0.0], &[0.0, 0.0]];
        let attention = tiny_attention([first_only, first_only, IDENTITY_2, IDENTITY_2], 2, 2);
        let out = attention.forward(&[0.0, 2.0, 20.0, 4.0], None, 0, None);
        assert_close(&out, &[0.0, 2.0, 20.0, 3.0], 1e-6);
    }

    #[test]
    fn attention_of_no_rows_is_empty() {
        let attention = tiny_attention([IDENTITY_2; 4], 1, 1);
        assert!(attention.forward(&[], None, 0, None).is_empty());
    }

    /// The first layer's real attention input: embed -> input_layernorm on the prompt.
    async fn normed_prompt(dir: &PathBuf) -> (Vec<f32>, Config) {
        let (embedding, config) = ours(dir);
        let ids = Tokenizer::from_dir(dir)
            .unwrap()
            .encode("The capital of France is");
        let mmap = mmap_model(dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let name = "model.layers.0.input_layernorm.weight";
        let norm = RmsNorm::from_safetensors(&tensors, name, &config).unwrap();
        (norm.forward(&embedding.forward(&ids)), config)
    }

    /// Steps 1 to 3 together on real weights, before RoPE exists.
    #[tokio::test]
    async fn attention_matches_reference_without_rope() {
        let dir = model_dir().await;
        let (x, config) = normed_prompt(&dir).await;
        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();

        let prefix = "model.layers.0.self_attn";
        let attention = Attention::from_safetensors(&tensors, prefix, &config).unwrap();
        let out = attention.forward(&x, None, 0, None);
        assert_eq!(out.len(), x.len());
        let expected = reference_attention(&dir, prefix, &x, &config, false);
        assert_close(&out, &expected, 1e-3);
    }

    // ---- Attention, step 4: RoPE ----

    #[test]
    fn rope_leaves_position_zero_unchanged() {
        let rope = Rope::new(4, 10000.0);
        assert_close(&rope.forward(&[1.0, 2.0, 3.0, 4.0], 0), &[1.0, 2.0, 3.0, 4.0], 1e-6);
    }

    /// head_dim = 2 is a single pair with freq 1: position p turns (1, 0) by p radians.
    #[test]
    fn rope_turns_first_pair_one_radian_per_position() {
        let rope = Rope::new(2, 10000.0);
        let out = rope.forward(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0], 0);
        let expected = [1.0, 0.0, 1f32.cos(), 1f32.sin(), 2f32.cos(), 2f32.sin()];
        assert_close(&out, &expected, 1e-6);
    }

    /// Dimension 0 is paired with dimension 2. Pairing neighbours gives [cos 1, sin 1, 0, 0].
    #[test]
    fn rope_pairs_dimension_j_with_j_plus_half() {
        let rope = Rope::new(4, 10000.0);
        let out = rope.forward(&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 0);
        assert_close(&out[4..], &[1f32.cos(), 0.0, 1f32.sin(), 0.0], 1e-6);
    }

    /// head_dim = 4, theta = 100: pair 1 has freq 100^(-2/4) = 0.1.
    #[test]
    fn rope_turns_later_pairs_more_slowly() {
        let rope = Rope::new(4, 100.0);
        let out = rope.forward(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 0);
        assert_close(&out[4..], &[0.0, 0.1f32.cos(), 0.0, 0.1f32.sin()], 1e-6);
    }

    /// Rotations never change lengths.
    #[test]
    fn rope_preserves_the_norm_of_each_row() {
        let x = wavy_input(5, 8);
        let out = Rope::new(8, 10000.0).forward(&x, 0);
        let norm = |row: &[f32]| row.iter().map(|v| v * v).sum::<f32>().sqrt();
        for (row, rotated) in x.chunks_exact(8).zip(out.chunks_exact(8)) {
            assert!((norm(row) - norm(rotated)).abs() < 1e-5);
        }
    }

    /// The point of RoPE: the same q and k vectors score the same whenever they are the
    /// same distance apart (positions 1 and 0 here, then 3 and 2).
    #[test]
    fn rope_dot_product_depends_only_on_relative_position() {
        let rope = Rope::new(4, 100.0);
        let q = rope.forward(&[[0.5, -1.0, 2.0, 0.3]; 4].concat(), 0);
        let k = rope.forward(&[[1.5, 0.7, -0.2, 1.0]; 4].concat(), 0);
        let dot = |i: usize, j: usize| -> f32 {
            (0..4).map(|d| q[i * 4 + d] * k[j * 4 + d]).sum()
        };
        assert!((dot(1, 0) - dot(3, 2)).abs() < 1e-5);
        assert!((dot(1, 0) - dot(3, 0)).abs() > 1e-2);
    }

    #[test]
    fn rope_of_no_rows_is_empty() {
        assert!(Rope::new(4, 10000.0).forward(&[], 0).is_empty());
    }

    #[tokio::test]
    async fn rope_matches_reference() {
        let config = Config::from_dir(&model_dir().await).unwrap();
        let head_dim = config.hidden_size / config.num_attention_heads;
        let (n, x) = (7, wavy_input(7, head_dim));

        let (cos, sin) = rope_tables(n, head_dim, config.rope_theta);
        let x_ref = Tensor::from_slice(&x, (1, 1, n, head_dim), &Device::Cpu).unwrap();
        let expected: Vec<f32> = candle_nn::rotary_emb::rope(&x_ref, &cos, &sin)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let out = Rope::new(head_dim, config.rope_theta).forward(&x, 0);
        assert_close(&out, &expected, 1e-5);
    }

    /// The whole attention block as the model runs it.
    #[tokio::test]
    async fn attention_matches_reference_with_rope() {
        let dir = model_dir().await;
        let (x, config) = normed_prompt(&dir).await;
        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let rope = Rope::new(config.hidden_size / config.num_attention_heads, config.rope_theta);

        let prefix = "model.layers.0.self_attn";
        let attention = Attention::from_safetensors(&tensors, prefix, &config).unwrap();
        let out = attention.forward(&x, Some(&rope), 0, None);
        let expected = reference_attention(&dir, prefix, &x, &config, true);
        assert_close(&out, &expected, 1e-3);

        // RoPE has to matter, or this test is no better than the one without it.
        let without = reference_attention(&dir, prefix, &x, &config, false);
        assert!(out.iter().zip(&without).any(|(a, b)| (a - b).abs() > 1e-2));
    }

    /// The last layer on a synthetic input: checks the prefix selects that layer's weights.
    #[tokio::test]
    async fn attention_loads_last_layer_by_prefix() {
        let dir = model_dir().await;
        let config = Config::from_dir(&dir).unwrap();
        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let rope = Rope::new(config.hidden_size / config.num_attention_heads, config.rope_theta);

        let prefix = format!("model.layers.{}.self_attn", config.num_hidden_layers - 1);
        let attention = Attention::from_safetensors(&tensors, &prefix, &config).unwrap();
        let x = wavy_input(3, config.hidden_size);
        let expected = reference_attention(&dir, &prefix, &x, &config, true);
        assert_close(&attention.forward(&x, Some(&rope), 0, None), &expected, 1e-3);
    }

    // ---- Decoder layer ----

    const ZERO_2: &[&[f32]] = &[&[0.0, 0.0], &[0.0, 0.0]];

    /// A 2 -> 1 -> 2 MLP whose down_proj is zero: it always outputs zeros.
    const SILENT_MLP: [&[&[f32]]; 3] = [&[&[1.0, 1.0]], &[&[1.0, 1.0]], &[&[0.0], &[0.0]]];
    /// gate, up and down are all the identity: `mlp(y) = silu(y) * y`, element by element.
    const SQUARING_MLP: [&[&[f32]]; 3] = [IDENTITY_2, IDENTITY_2, IDENTITY_2];
    /// q, k, v are the identity and o_proj is zero: it always outputs zeros.
    const SILENT_ATTENTION: [&[&[f32]]; 4] = [IDENTITY_2, IDENTITY_2, IDENTITY_2, ZERO_2];
    /// With one token this returns its input; with several it mixes the rows.
    const IDENTITY_ATTENTION: [&[&[f32]]; 4] = [IDENTITY_2, IDENTITY_2, IDENTITY_2, IDENTITY_2];

    /// A one-head Decoder built from an in-memory safetensors file, under the prefix
    /// `layer`. `hidden_size` is `norm1.len()`. `attn` is q, k, v, o; `mlp` is gate, up, down.
    fn tiny_decoder(
        norm1: &[f32],
        norm2: &[f32],
        attn: [&[&[f32]]; 4],
        mlp: [&[&[f32]]; 3],
    ) -> Decoder {
        fn bf16_bytes<'a>(values: impl Iterator<Item = &'a f32>) -> Vec<u8> {
            values
                .flat_map(|w| bf16::from_f32(*w).to_le_bytes())
                .collect()
        }
        let mut named: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for (name, weight) in [("input_layernorm", norm1), ("post_attention_layernorm", norm2)] {
            let shape = vec![weight.len()];
            named.push((format!("layer.{name}.weight"), shape, bf16_bytes(weight.iter())));
        }
        let attn_names = ["q_proj", "k_proj", "v_proj", "o_proj"].map(|p| format!("self_attn.{p}"));
        let mlp_names = ["gate_proj", "up_proj", "down_proj"].map(|p| format!("mlp.{p}"));
        let matrices = attn_names.iter().zip(attn).chain(mlp_names.iter().zip(mlp));
        for (name, rows) in matrices {
            let shape = vec![rows.len(), rows[0].len()];
            let bytes = bf16_bytes(rows.iter().flat_map(|row| row.iter()));
            named.push((format!("layer.{name}.weight"), shape, bytes));
        }
        let views = named.iter().map(|(name, shape, bytes)| {
            let view = safetensors::tensor::TensorView::new(Dtype::BF16, shape.clone(), bytes);
            (name.as_str(), view.unwrap())
        });
        let file = safetensors::serialize(views, None).unwrap();
        let tensors = SafeTensors::deserialize(&file).unwrap();
        let config: Config = serde_json::from_value(serde_json::json!({
            "hidden_size": norm1.len(), "vocab_size": 1, "num_hidden_layers": 1,
            "num_attention_heads": 1, "num_key_value_heads": 1, "intermediate_size": 1,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": true,
        }))
        .unwrap();
        Decoder::from_safetensors(&tensors, "layer", &config).unwrap()
    }

    fn add_rows(a: &[f32], b: &[f32]) -> Vec<f32> {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(a, b)| a + b).collect()
    }

    /// What a layer with these weights must output, assembled from the blocks that
    /// already have their own tests: `h = x + attn(norm1(x))`, `out = h + mlp(norm2(h))`.
    fn decoder_from_blocks(
        norm1: &[f32],
        norm2: &[f32],
        attn: [&[&[f32]]; 4],
        [gate, up, down]: [&[&[f32]]; 3],
        x: &[f32],
        rope: Option<&Rope>,
    ) -> Vec<f32> {
        let attention = tiny_attention(attn, 1, 1);
        let mlp = tiny_mlp(gate, up, down);
        let h = add_rows(x, &attention.forward(&tiny_norm(norm1, 1e-5).forward(x), rope, 0, None));
        add_rows(&h, &mlp.forward(&tiny_norm(norm2, 1e-5).forward(&h)))
    }

    /// With both blocks outputting zeros, only the two residual additions are left.
    #[test]
    fn decoder_with_silent_blocks_returns_input() {
        let decoder = tiny_decoder(&[1.0, 1.0], &[1.0, 1.0], SILENT_ATTENTION, SILENT_MLP);
        let x = [3.0, 4.0, 1.0, -2.0];
        assert_close(&decoder.forward(&x, None, 0, None), &x, 1e-6);
    }

    /// One token attends to itself, so identity attention returns its input: norm1(x).
    /// norm1([2, 2]) = [1, 1], and the layer outputs [2, 2] + [1, 1] = [3, 3].
    /// Skipping the norm gives [4, 4]; adding to the normed x gives [2, 2]; no residual gives [1, 1].
    #[test]
    fn decoder_adds_attention_of_normed_input_to_raw_input() {
        let decoder = tiny_decoder(&[1.0, 1.0], &[1.0, 1.0], IDENTITY_ATTENTION, SILENT_MLP);
        assert_close(&decoder.forward(&[2.0, 2.0], None, 0, None), &[3.0, 3.0], 1e-4);
    }

    /// Attention is silent, so h = x and the output is x + mlp(norm2(x)). The two norms
    /// have different weights: using norm1 in front of the MLP gives another result.
    #[test]
    fn decoder_norms_the_mlp_input_with_the_second_norm() {
        let (norm1, norm2) = ([1.0, 1.0], [2.0, 0.5]);
        let decoder = tiny_decoder(&norm1, &norm2, SILENT_ATTENTION, SQUARING_MLP);
        let x = [3.0, 4.0, 1.0, -2.0];
        let expected = decoder_from_blocks(&norm1, &norm2, SILENT_ATTENTION, SQUARING_MLP, &x, None);
        assert_close(&decoder.forward(&x, None, 0, None), &expected, 1e-5);

        let swapped = decoder_from_blocks(&norm2, &norm1, SILENT_ATTENTION, SQUARING_MLP, &x, None);
        assert!(expected.iter().zip(&swapped).any(|(a, b)| (a - b).abs() > 1e-2));
    }

    /// Both blocks active: the MLP half must start from h, the stream after attention.
    /// Feeding it x, or adding its result to x, gives another result.
    #[test]
    fn decoder_feeds_the_mlp_the_stream_after_attention() {
        let (norm1, norm2) = ([1.0, 1.0], [2.0, 0.5]);
        let decoder = tiny_decoder(&norm1, &norm2, IDENTITY_ATTENTION, SQUARING_MLP);
        let x = [3.0, 4.0, 1.0, -2.0];
        let expected =
            decoder_from_blocks(&norm1, &norm2, IDENTITY_ATTENTION, SQUARING_MLP, &x, None);
        assert_close(&decoder.forward(&x, None, 0, None), &expected, 1e-5);
    }

    /// The layer hands `rope` to its attention, and the rotation changes the result.
    #[test]
    fn decoder_passes_rope_to_the_attention() {
        let (norm1, norm2) = ([1.0, 1.0], [2.0, 0.5]);
        let decoder = tiny_decoder(&norm1, &norm2, IDENTITY_ATTENTION, SQUARING_MLP);
        let rope = Rope::new(2, 10000.0);
        let x = [3.0, 4.0, 1.0, -2.0];
        let blocks = |rope| {
            decoder_from_blocks(&norm1, &norm2, IDENTITY_ATTENTION, SQUARING_MLP, &x, rope)
        };
        let expected = blocks(Some(&rope));
        assert_close(&decoder.forward(&x, Some(&rope), 0, None), &expected, 1e-5);
        assert!(expected.iter().zip(&blocks(None)).any(|(a, b)| (a - b).abs() > 1e-3));
    }

    #[test]
    fn decoder_of_no_rows_is_empty() {
        let decoder = tiny_decoder(&[1.0, 1.0], &[1.0, 1.0], IDENTITY_ATTENTION, SQUARING_MLP);
        assert!(decoder.forward(&[], None, 0, None).is_empty());
    }

    /// One layer written with the candle references of its four blocks, RoPE on.
    fn reference_decoder(dir: &PathBuf, prefix: &str, x: &[f32], config: &Config) -> Vec<f32> {
        let eps = config.rms_norm_eps;
        let norm1 = format!("{prefix}.input_layernorm.weight");
        let norm2 = format!("{prefix}.post_attention_layernorm.weight");
        let normed = reference_rms_norm(dir, &norm1, x, eps);
        let attention =
            reference_attention(dir, &format!("{prefix}.self_attn"), &normed, config, true);
        let h = add_rows(x, &attention);
        let normed = reference_rms_norm(dir, &norm2, &h, eps);
        add_rows(&h, &reference_mlp(dir, &format!("{prefix}.mlp"), &normed))
    }

    /// The first layer on its real input: the embedded prompt, not normed.
    #[tokio::test]
    async fn decoder_matches_reference_on_embedded_prompt() {
        let dir = model_dir().await;
        let (embedding, config) = ours(&dir);
        let ids = Tokenizer::from_dir(&dir)
            .unwrap()
            .encode("The capital of France is");
        let x = embedding.forward(&ids);
        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let rope = Rope::new(config.hidden_size / config.num_attention_heads, config.rope_theta);

        let prefix = "model.layers.0";
        let decoder = Decoder::from_safetensors(&tensors, prefix, &config).unwrap();
        let expected = reference_decoder(&dir, prefix, &x, &config);
        assert_close(&decoder.forward(&x, Some(&rope), 0, None), &expected, 1e-3);
    }

    /// The last layer on a synthetic input: checks the prefix selects that layer's weights.
    #[tokio::test]
    async fn decoder_loads_last_layer_by_prefix() {
        let dir = model_dir().await;
        let config = Config::from_dir(&dir).unwrap();
        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let rope = Rope::new(config.hidden_size / config.num_attention_heads, config.rope_theta);

        let prefix = format!("model.layers.{}", config.num_hidden_layers - 1);
        let decoder = Decoder::from_safetensors(&tensors, &prefix, &config).unwrap();
        let x = wavy_input(3, config.hidden_size);
        let expected = reference_decoder(&dir, &prefix, &x, &config);
        assert_close(&decoder.forward(&x, Some(&rope), 0, None), &expected, 1e-3);
    }

    // ---- Model ----

    /// The weights of one tiny layer: norm1, norm2, attention (q, k, v, o), mlp (gate, up, down).
    type TinyLayer = (&'static [f32], &'static [f32], [&'static [&'static [f32]]; 4], [&'static [&'static [f32]]; 3]);

    const LAYER_A: TinyLayer = (&[1.0, 1.0], &[2.0, 0.5], IDENTITY_ATTENTION, SQUARING_MLP);
    const LAYER_B: TinyLayer = (&[0.5, 2.0], &[1.0, 1.0], IDENTITY_ATTENTION, SILENT_MLP);

    /// Three tokens of hidden_size 2. Values are exact in bf16.
    const TINY_EMBEDDINGS: &[&[f32]] = &[&[3.0, 4.0], &[1.0, -2.0], &[2.0, 2.0]];

    /// A one-head Model built from an in-memory safetensors file, with the real tensor
    /// names. `vocab_size` is `embeddings.len()` and `hidden_size` is `norm.len()`.
    fn tiny_model(embeddings: &[&[f32]], layers: &[TinyLayer], norm: &[f32]) -> Model {
        fn bf16_bytes<'a>(values: impl Iterator<Item = &'a f32>) -> Vec<u8> {
            values
                .flat_map(|w| bf16::from_f32(*w).to_le_bytes())
                .collect()
        }
        let mut named: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut vector = |name: String, weight: &[f32]| {
            named.push((name, vec![weight.len()], bf16_bytes(weight.iter())));
        };
        vector("model.norm.weight".to_string(), norm);
        for (i, (norm1, norm2, _, _)) in layers.iter().enumerate() {
            vector(format!("model.layers.{i}.input_layernorm.weight"), norm1);
            vector(format!("model.layers.{i}.post_attention_layernorm.weight"), norm2);
        }
        let mut matrix = |name: String, rows: &[&[f32]]| {
            let shape = vec![rows.len(), rows[0].len()];
            named.push((name, shape, bf16_bytes(rows.iter().flat_map(|row| row.iter()))));
        };
        matrix("model.embed_tokens.weight".to_string(), embeddings);
        for (i, (_, _, attn, mlp)) in layers.iter().enumerate() {
            for (proj, rows) in ["q_proj", "k_proj", "v_proj", "o_proj"].iter().zip(attn) {
                matrix(format!("model.layers.{i}.self_attn.{proj}.weight"), rows);
            }
            for (proj, rows) in ["gate_proj", "up_proj", "down_proj"].iter().zip(mlp) {
                matrix(format!("model.layers.{i}.mlp.{proj}.weight"), rows);
            }
        }
        let views = named.iter().map(|(name, shape, bytes)| {
            let view = safetensors::tensor::TensorView::new(Dtype::BF16, shape.clone(), bytes);
            (name.as_str(), view.unwrap())
        });
        let file = safetensors::serialize(views, None).unwrap();
        let tensors = SafeTensors::deserialize(&file).unwrap();
        let config: Config = serde_json::from_value(serde_json::json!({
            "hidden_size": norm.len(), "vocab_size": embeddings.len(),
            "num_hidden_layers": layers.len(), "num_attention_heads": 1,
            "num_key_value_heads": 1, "intermediate_size": 1, "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0, "tie_word_embeddings": true,
        }))
        .unwrap();
        Model::from_safetensors(&tensors, &config).unwrap()
    }

    /// What one tiny layer must output, from the blocks that have their own tests.
    fn tiny_layer_output(layer: TinyLayer, x: &[f32], rope: Option<&Rope>) -> Vec<f32> {
        let (norm1, norm2, attn, mlp) = layer;
        decoder_from_blocks(norm1, norm2, attn, mlp, x, rope)
    }

    /// No layers: all that is left is the lookup and the final norm.
    /// norm([-3, -3]) = [-1, -1] and norm([2, 2]) = [1, 1], then times the weight [1, 2].
    #[test]
    fn model_with_no_layers_norms_the_embeddings() {
        let model = tiny_model(&[&[2.0, 2.0], &[-3.0, -3.0]], &[], &[1.0, 2.0]);
        assert_close(&model.forward(&[1, 0]), &[-1.0, -2.0, 1.0, 2.0], 1e-4);
    }

    /// Layer A reads the embeddings, layer B reads layer A's output, then the final norm.
    /// Running B first, or giving both layers the embeddings, gives another result.
    #[test]
    fn model_feeds_each_layer_the_previous_layers_output() {
        let model = tiny_model(TINY_EMBEDDINGS, &[LAYER_A, LAYER_B], &[1.0, 2.0]);
        let rope = Rope::new(2, 10000.0);
        let x: Vec<f32> = TINY_EMBEDDINGS.concat();
        let stack = |first, second| {
            let x = tiny_layer_output(first, &x, Some(&rope));
            let x = tiny_layer_output(second, &x, Some(&rope));
            tiny_norm(&[1.0, 2.0], 1e-5).forward(&x)
        };
        let expected = stack(LAYER_A, LAYER_B);
        assert_close(&model.forward(&[0, 1, 2]), &expected, 1e-5);

        let reversed = stack(LAYER_B, LAYER_A);
        assert!(expected.iter().zip(&reversed).any(|(a, b)| (a - b).abs() > 1e-2));
    }

    /// The model rotates q and k with its own Rope; without it the result is different.
    #[test]
    fn model_applies_rope_in_its_layers() {
        let model = tiny_model(TINY_EMBEDDINGS, &[LAYER_A], &[1.0, 1.0]);
        let rope = Rope::new(2, 10000.0);
        let x: Vec<f32> = TINY_EMBEDDINGS.concat();
        let through = |rope| tiny_norm(&[1.0, 1.0], 1e-5).forward(&tiny_layer_output(LAYER_A, &x, rope));
        let expected = through(Some(&rope));
        assert_close(&model.forward(&[0, 1, 2]), &expected, 1e-5);
        assert!(expected.iter().zip(&through(None)).any(|(a, b)| (a - b).abs() > 1e-3));
    }

    #[test]
    fn model_of_no_ids_is_empty() {
        let model = tiny_model(TINY_EMBEDDINGS, &[LAYER_A], &[1.0, 1.0]);
        assert!(model.forward(&[]).is_empty());
    }

    /// The whole network: candle's embedding, every layer's reference in order, final norm.
    fn reference_model(dir: &PathBuf, ids: &[u32], config: &Config) -> Vec<f32> {
        let mut x = reference_forward(dir, ids);
        for i in 0..config.num_hidden_layers {
            x = reference_decoder(dir, &format!("model.layers.{i}"), &x, config);
        }
        reference_rms_norm(dir, "model.norm.weight", &x, config.rms_norm_eps)
    }

    /// The final hidden states of the prompt, through all the real layers.
    #[tokio::test]
    async fn model_matches_reference_on_prompt() {
        let dir = model_dir().await;
        let config = Config::from_dir(&dir).unwrap();
        let ids = Tokenizer::from_dir(&dir)
            .unwrap()
            .encode("The capital of France is");
        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();

        let model = Model::from_safetensors(&tensors, &config).unwrap();
        let out = model.forward(&ids);
        assert_eq!(out.len(), ids.len() * config.hidden_size);
        assert_close(&out, &reference_model(&dir, &ids, &config), 1e-3);
    }

    // ---- Logits and greedy generation ----

    #[test]
    fn argmax_returns_the_index_of_the_largest_value() {
        assert_eq!(argmax(&[1.0, 5.0, 3.0]), 1);
    }

    /// Starting the search from 0.0 instead of from the first value gives 0 here.
    #[test]
    fn argmax_of_all_negative_values_is_the_least_negative() {
        assert_eq!(argmax(&[-3.0, -2.0, -1.0]), 2);
    }

    #[test]
    fn argmax_of_a_tie_is_the_first_index() {
        assert_eq!(argmax(&[2.0, 7.0, 7.0]), 1);
    }

    #[test]
    #[should_panic]
    fn argmax_of_nothing_panics() {
        argmax(&[]);
    }

    /// One logit per vocabulary row: [2, 5] · [1, 0] = 2, · [0, 1] = 5, · [2, 3] = 19.
    #[test]
    fn logits_dot_the_hidden_row_with_every_embedding_row() {
        let model = tiny_model(&[&[1.0, 0.0], &[0.0, 1.0], &[2.0, 3.0]], &[], &[1.0, 1.0]);
        assert_close(&model.logits(&[2.0, 5.0]), &[2.0, 5.0, 19.0], 1e-6);
    }

    /// A model with no layers, where each token points at the next one:
    /// after token 0 the logits are largest for token 1, after token 1 for token 2,
    /// and token 2 predicts itself.
    ///
    /// ```text
    /// last token   hidden ∝    logits for tokens 0, 1, 2 ∝
    /// 0            [1, 0]      1,  2,  1     -> 1
    /// 1            [2, 1]      2,  5,  6     -> 2
    /// 2            [1, 4]      1,  6, 17     -> 2
    /// ```
    fn chain_model() -> Model {
        tiny_model(&[&[1.0, 0.0], &[2.0, 1.0], &[1.0, 4.0]], &[], &[1.0, 1.0])
    }

    #[test]
    fn next_token_is_the_argmax_of_the_logits() {
        assert_eq!(chain_model().next_token(&[0]), 1);
    }

    /// The prediction comes from the last position. Reading the first row gives 1.
    #[test]
    fn next_token_reads_the_last_position() {
        assert_eq!(chain_model().next_token(&[0, 1]), 2);
    }

    #[test]
    #[should_panic]
    fn next_token_of_no_ids_panics() {
        chain_model().next_token(&[]);
    }

    /// 0 -> 1 -> 2 -> 2. Predicting every token from the prompt alone gives [0, 1, 1, 1].
    #[test]
    fn generate_appends_each_token_before_predicting_the_next() {
        assert_eq!(chain_model().generate(&[0], 3), [0, 1, 2, 2]);
    }

    #[test]
    fn generate_keeps_the_prompt_in_front() {
        assert_eq!(chain_model().generate(&[1, 0], 1), [1, 0, 1]);
    }

    #[test]
    fn generate_of_zero_new_tokens_returns_the_prompt() {
        assert_eq!(chain_model().generate(&[0, 1], 0), [0, 1]);
    }

    /// `hidden · Eᵀ` with candle, on the embedding table upcast to f32.
    fn reference_logits(dir: &PathBuf, hidden: &[f32]) -> Vec<f32> {
        let device = Device::Cpu;
        let tensors = unsafe {
            candle_core::safetensors::MmapedSafetensors::new(dir.join("model.safetensors"))
        }
        .unwrap();
        let weight = tensors
            .load(EMBED_TOKENS, &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let hidden = Tensor::from_slice(hidden, (1, hidden.len()), &device).unwrap();
        hidden
            .matmul(&weight.t().unwrap())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    /// The real vocabulary on a synthetic hidden row: one logit per token, same values.
    #[tokio::test]
    async fn logits_match_reference() {
        let dir = model_dir().await;
        let config = Config::from_dir(&dir).unwrap();
        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let model = Model::from_safetensors(&tensors, &config).unwrap();

        let hidden = wavy_input(1, config.hidden_size);
        let logits = model.logits(&hidden);
        assert_eq!(logits.len(), config.vocab_size);
        assert_close(&logits, &reference_logits(&dir, &hidden), 1e-3);
    }

    /// End to end on the real model: the same next token as the candle reference.
    #[tokio::test]
    async fn next_token_matches_reference_on_prompt() {
        let dir = model_dir().await;
        let config = Config::from_dir(&dir).unwrap();
        let ids = Tokenizer::from_dir(&dir)
            .unwrap()
            .encode("The capital of France is");
        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let model = Model::from_safetensors(&tensors, &config).unwrap();

        let hidden = reference_model(&dir, &ids, &config);
        let last = &hidden[hidden.len() - config.hidden_size..];
        let expected = argmax(&reference_logits(&dir, last));
        assert_eq!(model.next_token(&ids), expected);
    }

    // ---- Ready for a cache: positions and "fewer queries than keys" ----

    #[test]
    fn rope_position_shifts_the_rows() {
        // Row 1 of a sequence starting at 0 is the same token as row 0 of one starting at 1.
        let rope = Rope::new(4, 100.0);
        let rows = [0.5, -1.0, 2.0, 0.3, 1.5, 0.7, -0.2, 1.0];
        let together = rope.forward(&rows, 0);
        let alone = rope.forward(&rows[4..], 1);
        assert_close(&alone, &together[4..], 1e-6);
    }

    #[test]
    fn attend_newest_query_alone_matches_last_row_of_full_run() {
        // What a cache does: only the newest token's query, against every key and value.
        let q = [0.3, -1.0, 2.0, 0.5, -0.7, 1.1];
        let k = [1.0, 0.2, -0.4, 0.9, 0.6, -1.3];
        let v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let full = attend(&q, &k, &v, 2, true);
        let newest = attend(&q[4..], &k, &v, 2, true);
        assert_close(&newest, &full[4..], 1e-6);
    }

    // ---- K/V cache ----

    /// Feeding the ids one at a time through a cache gives the same rows as one
    /// uncached run over the whole sequence.
    #[test]
    fn forward_cached_one_id_at_a_time_matches_forward() {
        let model = tiny_model(TINY_EMBEDDINGS, &[LAYER_A, LAYER_B], &[1.0, 2.0]);
        let ids = [0, 1, 2, 1];
        let mut cache = model.new_cache();
        let mut rows = Vec::new();
        for (position, id) in ids.iter().enumerate() {
            rows.extend(model.forward_cached(&[*id], position, &mut cache));
        }
        assert_close(&rows, &model.forward(&ids), 1e-5);
    }

    /// A prompt fed in one go, then one more id: same rows again.
    #[test]
    fn forward_cached_prompt_then_one_id_matches_forward() {
        let model = tiny_model(TINY_EMBEDDINGS, &[LAYER_A, LAYER_B], &[1.0, 2.0]);
        let mut cache = model.new_cache();
        let mut rows = model.forward_cached(&[2, 0, 1], 0, &mut cache);
        rows.extend(model.forward_cached(&[2], 3, &mut cache));
        assert_close(&rows, &model.forward(&[2, 0, 1, 2]), 1e-5);
    }

    /// The real model: cached generation picks the same tokens as re-running
    /// everything from scratch for each one.
    #[tokio::test]
    async fn generate_matches_uncached_next_token_loop() {
        let dir = model_dir().await;
        let config = Config::from_dir(&dir).unwrap();
        let mmap = mmap_model(&dir).unwrap();
        let tensors = SafeTensors::deserialize(&mmap).unwrap();
        let model = Model::from_safetensors(&tensors, &config).unwrap();
        let prompt = Tokenizer::from_dir(&dir).unwrap().encode("The capital of France is");

        let mut expected = prompt.clone();
        for _ in 0..3 {
            expected.push(model.next_token(&expected));
        }
        assert_eq!(model.generate(&prompt, 3), expected);
    }
}

