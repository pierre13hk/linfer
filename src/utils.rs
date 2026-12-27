
use crate::error::Result;
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vaddvq_f32};

pub fn load_tensor(tensors: &SafeTensors, tensor_name: &str) -> Result<Vec<Vec<f32>>> {
    let tensor = tensors
        .tensor(tensor_name)
        .expect("failed to get embedding tensor");
    if tensor.dtype() != Dtype::BF16 {
        panic!("only bf16 please :/")
    }
    let tensor_data = tensor.data();
    let tensor_shape = tensor.shape();
    // todo, manage different shaped tensors other than [1, x], [2, x]?
    let vocab_sz;
    let hidden_sz;
    if tensor_shape.len()  == 1 {
        vocab_sz = 1;
        hidden_sz = tensor_shape[0];
    } else {
        vocab_sz = tensor_shape[0];
        hidden_sz = tensor_shape[1];

    }
    let vocab_elem_sz = hidden_sz * size_of::<bf16>();
    let mut vec_data = Vec::<Vec<f32>>::new();
    for i in 0..vocab_sz {
        let start = i * vocab_elem_sz;
        let raw_data = &tensor_data[start..start + vocab_elem_sz];
        let mut vocab_word_embedding = Vec::<f32>::new();
        for byte_pair in raw_data.as_chunks::<2>().0 {
            vocab_word_embedding.push(bf16::from_le_bytes(*byte_pair).to_f32());
        }
        vec_data.push(vocab_word_embedding);
    }
    Ok(vec_data)
}

/// Dot product of two vectors of the same length.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot of vectors of different lengths");
    let mut sum = unsafe { vdupq_n_f32(0.0) };
    for (ca, cb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let chunk: &[f32] = &ca[0..4];
        let va = unsafe { vld1q_f32(chunk.as_ptr()) };
        let chunk: &[f32] = &cb[0..4];
        let vb = unsafe { vld1q_f32(chunk.as_ptr()) };
        sum = unsafe { vfmaq_f32(sum, va, vb) }
    }
    let mut sum = unsafe {vaddvq_f32(sum) };
    let tail_a = a.chunks_exact(4).remainder();
    let tail_b = b.chunks_exact(4).remainder();
    for (a, b) in tail_a.iter().zip(tail_b) {
        sum += a * b;
    }
    sum
}