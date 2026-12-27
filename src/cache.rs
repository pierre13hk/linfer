//! K/V cache: what the model remembers about the tokens it has already processed,
//! so that each new token only costs one row of work per layer.

/// The memory of one sequence: one [`LayerCache`] per decoder layer.
pub struct KvCache {
    layers: Vec<LayerCache>,
}

impl KvCache {
    /// An empty cache: no token fed yet.
    pub fn new(num_layers: usize, num_kv_heads: usize) -> Self {
        Self {
            layers: (0..num_layers).map(|_| LayerCache::new(num_kv_heads)).collect(),
        }
    }

    /// The store of decoder layer `i`.
    pub fn layer(&mut self, i: usize) -> &mut LayerCache {
        &mut self.layers[i]
    }
}

/// What one decoder layer keeps: for each k/v head, the key rows (already rotated by
/// RoPE) and the value rows of every token fed so far, flattened row-major.
pub struct LayerCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl LayerCache {
    fn new(num_kv_heads: usize) -> Self {
        Self {
            k: vec![Vec::new(); num_kv_heads],
            v: vec![Vec::new(); num_kv_heads],
        }
    }

    /// Adds the key and value rows of the new token(s) for k/v head `head`,
    /// after the rows already stored.
    pub fn append(&mut self, head: usize, k: &[f32], v: &[f32]) {
        self.k[head].extend_from_slice(k);
        self.v[head].extend_from_slice(v);
    }

    /// Every key row stored for k/v head `head`, oldest token first.
    pub fn k(&self, head: usize) -> &[f32] {
        &self.k[head]
    }

    /// Every value row stored for k/v head `head`, oldest token first.
    pub fn v(&self, head: usize) -> &[f32] {
        &self.v[head]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_cache_is_empty() {
        let mut cache = KvCache::new(2, 3);
        assert!(cache.layer(1).k(2).is_empty());
        assert!(cache.layer(1).v(2).is_empty());
    }

    #[test]
    fn append_keeps_rows_in_feeding_order() {
        let mut cache = KvCache::new(1, 1);
        cache.layer(0).append(0, &[1.0, 2.0], &[10.0, 20.0]);
        cache.layer(0).append(0, &[3.0, 4.0], &[30.0, 40.0]);
        assert_eq!(cache.layer(0).k(0), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(cache.layer(0).v(0), &[10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn layers_and_heads_are_stored_separately() {
        let mut cache = KvCache::new(2, 2);
        cache.layer(0).append(1, &[1.0], &[2.0]);
        assert!(cache.layer(0).k(0).is_empty());
        assert!(cache.layer(1).k(1).is_empty());
        assert_eq!(cache.layer(0).k(1), &[1.0]);
    }
}
