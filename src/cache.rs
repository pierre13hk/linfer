//! K/V cache: what the model remembers about the tokens it has already processed,
//! so that each new token only costs one row of work per layer.

use std::{collections::HashMap, hash::Hasher};


/// The memory of one sequence: one [`LayerCache`] per decoder layer.
pub struct KvCache {
    // cache the dot function's output
    pub(crate) cache: HashMap<u64, f32>,
}

impl KvCache {
    /// An empty cache: no token fed yet.
    pub fn new() -> Self {
        Self{
            cache: HashMap::new(),
        }
    }

    pub fn get(&self, a: &[f32], b: &[f32]) -> Option<&f32> {
        let key = self.hash(a, b);
        self.cache.get(&key)
    }

    pub fn put(&mut self, a: &[f32], b: &[f32], val: f32) {
        let key = self.hash(a, b);
        self.cache.insert(key, val);
    }

    fn hash(&self, a: &[f32], b: &[f32]) -> u64 {
        let mut hasher = rustc_hash::FxHasher::default();   // or DefaultHasher, slower
        for s in [a, b] {
            // View the floats as bytes, so the hasher gets one big block per slice.
            let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4)
        };
            hasher.write_usize(s.len());
            hasher.write(bytes);
        }
        hasher.finish()
    }
}
