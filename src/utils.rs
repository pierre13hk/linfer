
use crate::error::Result;
use anyhow::bail;
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vaddvq_f32};

pub fn load_tensor(tensors: &SafeTensors, tensor_name: &str) -> Result<Vec<Vec<f32>>> {
    let tensor = tensors
        .tensor(tensor_name)
        .expect("failed to get embedding tensor");
    // How many bytes one number takes in the file.
    let dtype = tensor.dtype();
    let elem_sz = match dtype {
        Dtype::BF16 | Dtype::F16 => 2,
        Dtype::F32 => 4,
        other => bail!("tensor {tensor_name}: unsupported dtype {other:?} (bf16, f16 and f32 only)"),
    };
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
    let vocab_elem_sz = hidden_sz * elem_sz;
    let mut vec_data = Vec::<Vec<f32>>::new();
    for i in 0..vocab_sz {
        let start = i * vocab_elem_sz;
        let raw_data = &tensor_data[start..start + vocab_elem_sz];
        // Whatever the file stores, every number is widened to f32.
        let vocab_word_embedding: Vec<f32> = match dtype {
            Dtype::BF16 => raw_data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| bf16::from_le_bytes(*bytes).to_f32())
                .collect(),
            Dtype::F16 => raw_data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| f16::from_le_bytes(*bytes).to_f32())
                .collect(),
            _ => raw_data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect(),
        };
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

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    /// Serializes one `[2, 2]` tensor named "w" and loads it back with `load_tensor`.
    fn load(dtype: Dtype, bytes: &[u8]) -> Result<Vec<Vec<f32>>> {
        let view = TensorView::new(dtype, vec![2, 2], bytes).unwrap();
        let file = safetensors::serialize([("w", view)], None).unwrap();
        load_tensor(&SafeTensors::deserialize(&file).unwrap(), "w")
    }

    // Exactly representable in 16 bits, so every dtype must give back the same values.
    const VALUES: [f32; 4] = [1.0, -2.5, 0.25, 3.0];
    const ROWS: [[f32; 2]; 2] = [[1.0, -2.5], [0.25, 3.0]];

    #[test]
    fn load_tensor_reads_bf16() {
        let bytes: Vec<u8> = VALUES.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()).collect();
        assert_eq!(load(Dtype::BF16, &bytes).unwrap(), ROWS);
    }

    #[test]
    fn load_tensor_reads_f16() {
        let bytes: Vec<u8> = VALUES.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect();
        assert_eq!(load(Dtype::F16, &bytes).unwrap(), ROWS);
    }

    #[test]
    fn load_tensor_reads_f32() {
        let bytes: Vec<u8> = VALUES.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(load(Dtype::F32, &bytes).unwrap(), ROWS);
    }

    #[test]
    fn load_tensor_rejects_other_dtypes() {
        let error = load(Dtype::I64, &[0u8; 4 * 8]).unwrap_err();
        assert!(error.to_string().contains("unsupported dtype"));
    }
}
