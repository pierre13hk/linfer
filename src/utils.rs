use crate::error::Result;
use half::bf16;
use safetensors::{Dtype, SafeTensors};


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
    let mut vocab_sz = 1;
    let mut hidden_sz = tensor_shape[0];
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
