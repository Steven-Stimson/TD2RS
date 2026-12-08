mod npysort;

pub use npysort::numpy_argsort_lengths;

use std::path::Path;
use tract_onnx::prelude::*;

type Runnable = SimplePlan<TypedFact, Box<dyn TypedOp>, TypedModel>;

pub struct OnnxScorer {
    model: Runnable,
}

impl OnnxScorer {
    pub fn embedded() -> Result<Self, String> {
        let bytes = include_bytes!("../assets/psauron_tcn.onnx");
        let mut reader = std::io::Cursor::new(bytes);
        let model = tract_onnx::onnx()
            .model_for_read(&mut reader)
            .map_err(|e| e.to_string())?
            .into_optimized()
            .map_err(|e| e.to_string())?
            .into_runnable()
            .map_err(|e| e.to_string())?;
        Ok(Self { model })
    }

    pub fn new(path: &Path) -> Result<Self, String> {
        let model = tract_onnx::onnx()
            .model_for_path(path)
            .map_err(|e| e.to_string())?
            .into_optimized()
            .map_err(|e| e.to_string())?
            .into_runnable()
            .map_err(|e| e.to_string())?;
        Ok(Self { model })
    }

    pub fn score_batch(&self, sequences: &[Vec<u8>]) -> Result<Vec<f64>, String> {
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        let batch = sequences.len();
        let max_len = sequences.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let mut values = vec![0f32; batch * 21 * max_len];
        for (i, seq) in sequences.iter().enumerate() {
            for (j, aa) in seq.iter().enumerate() {
                let channel = tokenize(*aa)? as usize;
                values[i * 21 * max_len + channel * max_len + j] = 1.0;
            }
            for j in seq.len()..max_len {
                values[i * 21 * max_len + j] = 1.0;
            }
        }
        let input =
            Tensor::from_shape(&[batch, 21, max_len], &values).map_err(|e| e.to_string())?;
        let outputs = self
            .model
            .run(tvec!(input.into()))
            .map_err(|e| e.to_string())?;
        let tensor = &outputs[0];
        let shape = tensor.shape();
        if shape.len() != 3 || shape[1] != 1 || shape[0] != batch || shape[2] != max_len {
            return Err(format!("unexpected ONNX output shape {shape:?}"));
        }
        let logits = tensor.as_slice::<f32>().map_err(|e| e.to_string())?;
        let mut scores = Vec::with_capacity(batch);
        for (i, seq) in sequences.iter().enumerate() {
            let n = seq.len();
            if n == 0 {
                scores.push(f64::NAN);
                continue;
            }
            let start = i * max_len + n.min(101) - 1;
            let end = i * max_len + n;
            scores.push(psauron_score_from_logits(&logits[start..end]));
        }
        Ok(scores)
    }
}

fn psauron_score_from_logits(logits: &[f32]) -> f64 {
    // PSAURON predict() first applies expit to the float32 model output.
    // score_seq() then applies logit to those float32 probabilities, averages
    // with torch.mean(float32), and applies expit once more. The round trip is
    // scientifically visible at saturation (p == 0 or p == 1).
    let mean = logits
        .iter()
        .map(|x| {
            let probability = 1.0f32 / (1.0f32 + (-*x).exp());
            (probability / (1.0f32 - probability)).ln()
        })
        .sum::<f32>()
        / logits.len() as f32;
    let probability = 1.0f32 / (1.0f32 + (-mean).exp());
    probability as f64
}

pub fn tokenize(aa: u8) -> Result<u8, String> {
    Ok(match aa {
        b'L' | b'X' | b'B' | b'U' | b'Z' | b'J' | b'*' | b'.' => 1,
        b'V' => 2,
        b'I' => 3,
        b'M' => 4,
        b'C' => 5,
        b'A' => 6,
        b'G' => 7,
        b'S' => 8,
        b'T' => 9,
        b'P' => 10,
        b'F' => 11,
        b'Y' => 12,
        b'W' => 13,
        b'E' => 14,
        b'D' => 15,
        b'N' => 16,
        b'Q' => 17,
        b'K' => 18,
        b'R' => 19,
        b'H' => 20,
        other => return Err(format!("unknown amino acid {:?}", other as char)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn psauron_probability_roundtrip_includes_saturation() {
        assert_eq!(psauron_score_from_logits(&[100.0, 100.0]), 1.0);
        assert_eq!(psauron_score_from_logits(&[-100.0, -100.0]), 0.0);
        assert_eq!(psauron_score_from_logits(&[0.0, 0.0]), 0.5);
    }

    #[test]
    fn tokenizer_matches_psauron() {
        let alphabet = b"LVIMCAGSTPFYWEDNQKRH";
        let expected = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        ];
        for (aa, expected) in alphabet.iter().zip(expected) {
            assert_eq!(tokenize(*aa).unwrap(), expected);
        }
        for aa in [b'X', b'B', b'U', b'Z', b'J', b'*', b'.'] {
            assert_eq!(tokenize(aa).unwrap(), 1);
        }
        assert!(tokenize(b'?').is_err());
    }
}
