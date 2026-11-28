//! Name-free safetensors reader.
//!
//! Names, dtypes, and shapes are returned as stored. Callers decide which names
//! they understand. [`TensorEntry::upload_f32`] copies an F32 payload.
//! [`MappedCheckpoint`] memory-maps the file and uploads packed dtypes
//! (BF16, U8, F8_E4M3, F32) without expanding them to FP32. The upload
//! stages those bytes; it does not keep a second decoded matrix.
//! [`MappedCheckpoint::read_f32`] widens BF16 to f32 on the host, exactly, for
//! callers that pack their own f32 slabs.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{bail, Result};
use goldy::{Runtime, Tensor, TensorDType, TensorShape};
use safetensors::Dtype;
use safetensors::SafeTensors;

/// One tensor from a safetensors blob.
#[derive(Clone, Debug)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl TensorEntry {
    pub fn is_f32(&self) -> bool {
        self.dtype == "F32"
    }

    /// Upload an F32 tensor. The shape must match the payload length.
    pub fn upload_f32(&self, runtime: &Runtime) -> Result<Tensor> {
        if !self.is_f32() {
            bail!("`{}` is {}, expected F32", self.name, self.dtype);
        }
        if self.data.len() != self.shape.iter().product::<usize>() * 4 {
            bail!("`{}` F32 payload does not match its shape", self.name);
        }
        let dims: Vec<u32> = self
            .shape
            .iter()
            .map(|d| u32::try_from(*d))
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| anyhow::anyhow!("`{}` shape does not fit u32", self.name))?;
        let values: Vec<f32> = self
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let shape = TensorShape::from_dims(&dims)?;
        Ok(Tensor::from_f32(runtime, shape, &values)?)
    }
}

/// Read every tensor. The file is not interpreted as any model's checkpoint.
pub fn read_safetensors(bytes: &[u8]) -> Result<Vec<TensorEntry>> {
    let file =
        SafeTensors::deserialize(bytes).map_err(|err| anyhow::anyhow!("safetensors: {err}"))?;
    let mut out = Vec::new();
    for (name, view) in file.iter() {
        out.push(TensorEntry {
            name: name.to_string(),
            dtype: format!("{:?}", view.dtype()),
            shape: view.shape().to_vec(),
            data: view.data().to_vec(),
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// Dtype name used by [`read_safetensors`] for an F32 tensor.
pub fn f32_dtype_name() -> &'static str {
    let _ = Dtype::F32;
    "F32"
}

/// One tensor inside a [`MappedCheckpoint`]. The payload stays in the mapping.
#[derive(Clone, Debug)]
pub struct MappedTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// A safetensors file mapped once. Tensor payloads are borrowed from the map
/// and uploaded in their stored dtype. BF16, U8, and F8_E4M3 are not expanded.
pub struct MappedCheckpoint {
    mmap: memmap2::Mmap,
    tensors: Vec<MappedTensor>,
    index: HashMap<String, usize>,
}

impl MappedCheckpoint {
    /// Map `path` and read the header. Tensor payloads stay in the mapping
    /// until [`Self::upload`], which stages the stored bytes.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // Read-only map. Callers do not write the file while it is open.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let parsed =
            SafeTensors::deserialize(&mmap).map_err(|err| anyhow::anyhow!("safetensors: {err}"))?;
        let base = mmap.as_ptr() as usize;
        let mut tensors = Vec::new();
        for (name, view) in parsed.iter() {
            let data = view.data();
            let start = data.as_ptr() as usize - base;
            let end = start + data.len();
            if end > mmap.len() {
                bail!("`{name}` extent is outside the mapped file");
            }
            tensors.push(MappedTensor {
                name: name.to_string(),
                dtype: dtype_name(view.dtype()),
                shape: view.shape().to_vec(),
                start,
                end,
            });
        }
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        let index = tensors
            .iter()
            .enumerate()
            .map(|(i, tensor)| (tensor.name.clone(), i))
            .collect();
        Ok(Self {
            mmap,
            tensors,
            index,
        })
    }

    pub fn tensors(&self) -> &[MappedTensor] {
        &self.tensors
    }

    pub fn get(&self, name: &str) -> Result<&MappedTensor> {
        self.index
            .get(name)
            .map(|i| &self.tensors[*i])
            .ok_or_else(|| anyhow::anyhow!("missing tensor `{name}`"))
    }

    /// Packed bytes of one tensor. The length is `numel * dtype size`.
    pub fn bytes(&self, tensor: &MappedTensor) -> &[u8] {
        &self.mmap[tensor.start..tensor.end]
    }

    pub fn bytes_named(&self, name: &str) -> Result<&[u8]> {
        let tensor = self.get(name)?;
        Ok(self.bytes(tensor))
    }

    /// One tensor's values as f32, in stored order. F32 is copied. A BF16 value is
    /// the high half of an f32, so widening it is exact. Dtypes that need a scale
    /// to mean anything (U8 codes, F8_E4M3) are refused.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let tensor = self.get(name)?;
        let bytes = self.bytes(tensor);
        match tensor.dtype.as_str() {
            "F32" => Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            "BF16" => Ok(bytes
                .chunks_exact(2)
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                .collect()),
            other => bail!("`{name}` is {other}; only F32 and BF16 read as f32"),
        }
    }

    /// Upload one tensor in its stored dtype. F32 stays 4 bytes per element,
    /// BF16 stays 2, and U8 / F8_E4M3 stay 1.
    pub fn upload(&self, runtime: &Runtime, name: &str) -> Result<Tensor> {
        let tensor = self.get(name)?;
        let dtype = match tensor.dtype.as_str() {
            "F32" => TensorDType::F32,
            "BF16" => TensorDType::BF16,
            "U8" => TensorDType::U8,
            "F8_E4M3" => TensorDType::F8E4M3,
            "U32" => TensorDType::U32,
            "I32" => TensorDType::I32,
            other => bail!("`{name}` dtype {other} has no packed upload"),
        };
        let dims = tensor
            .shape
            .iter()
            .map(|dim| {
                u32::try_from(*dim).map_err(|_| anyhow::anyhow!("`{name}` shape does not fit u32"))
            })
            .collect::<Result<Vec<_>>>()?;
        let shape = TensorShape::from_dims(&dims)?;
        Ok(Tensor::from_bytes(
            runtime,
            shape,
            dtype,
            self.bytes(tensor),
        )?)
    }
}

fn dtype_name(dtype: Dtype) -> String {
    match dtype {
        Dtype::F32 => "F32".to_string(),
        Dtype::BF16 => "BF16".to_string(),
        Dtype::U8 => "U8".to_string(),
        Dtype::F8_E4M3 => "F8_E4M3".to_string(),
        Dtype::U32 => "U32".to_string(),
        Dtype::I32 => "I32".to_string(),
        other => format!("{other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{serialize, TensorView};

    #[test]
    fn reads_names_shapes_and_f32_bytes_without_a_model_map() {
        let values = [1.0f32, 2.0, 3.0, 4.0];
        let view = TensorView::new(Dtype::F32, vec![2, 2], bytemuck::cast_slice(&values)).unwrap();
        let bytes = serialize([("any.name", view)], None).unwrap();
        let entries = read_safetensors(&bytes).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "any.name");
        assert_eq!(entries[0].shape, vec![2, 2]);
        assert!(entries[0].is_f32());
        assert_eq!(entries[0].data.len(), 16);
    }

    #[test]
    fn mapped_file_keeps_packed_dtypes_at_their_stored_size() {
        let bf16 = [0x80u8, 0x3f, 0x00, 0x40];
        let codes = [0x24u8, 0x10];
        let scales = [0x38u8, 0x38];
        let f32s = [1.0f32, -2.0];
        let views = [
            (
                "linear.weight",
                TensorView::new(Dtype::BF16, vec![2, 1], &bf16).unwrap(),
            ),
            (
                "experts.codes",
                TensorView::new(Dtype::U8, vec![1, 2, 1], &codes).unwrap(),
            ),
            (
                "experts.scale",
                TensorView::new(Dtype::F8_E4M3, vec![1, 2, 1], &scales).unwrap(),
            ),
            (
                "bias",
                TensorView::new(Dtype::F32, vec![2], bytemuck::cast_slice(&f32s)).unwrap(),
            ),
        ];
        let bytes = serialize(views, None).unwrap();
        let path = std::env::temp_dir().join("ammon-packed-checkpoint-test.safetensors");
        std::fs::write(&path, &bytes).unwrap();
        let mapped = MappedCheckpoint::open(&path).unwrap();
        let linear = mapped.get("linear.weight").unwrap();
        assert_eq!(linear.dtype, "BF16");
        assert_eq!(linear.shape, vec![2, 1]);
        assert_eq!(mapped.bytes(linear), &bf16);
        assert_eq!(mapped.bytes_named("experts.codes").unwrap(), &codes);
        assert_eq!(mapped.bytes_named("experts.scale").unwrap(), &scales);
        assert_eq!(mapped.get("experts.scale").unwrap().dtype, "F8_E4M3");
        assert_eq!(mapped.bytes_named("bias").unwrap().len(), 8);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn read_f32_widens_bf16_exactly() {
        // 1.0, -2.0, 0.15625, the BF16 nearest 1/3, +inf, and the smallest subnormal.
        let bits: [u16; 6] = [0x3f80, 0xc000, 0x3e20, 0x3eab, 0x7f80, 0x0001];
        let bf16: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let f32s = [0.5f32, -0.25];
        let codes = [7u8, 9];
        let views = [
            (
                "w.bf16",
                TensorView::new(Dtype::BF16, vec![2, 3], &bf16).unwrap(),
            ),
            (
                "w.f32",
                TensorView::new(Dtype::F32, vec![2], bytemuck::cast_slice(&f32s)).unwrap(),
            ),
            (
                "w.codes",
                TensorView::new(Dtype::U8, vec![2], &codes).unwrap(),
            ),
        ];
        let bytes = serialize(views, None).unwrap();
        let path = std::env::temp_dir().join("ammon-read-f32-test.safetensors");
        std::fs::write(&path, &bytes).unwrap();
        let mapped = MappedCheckpoint::open(&path).unwrap();
        let widened = mapped.read_f32("w.bf16").unwrap();
        assert_eq!(widened[..3], [1.0, -2.0, 0.15625]);
        assert_eq!(widened[3], f32::from_bits(0x3eab_0000));
        assert!((widened[3] - 1.0 / 3.0).abs() < 2e-3);
        assert_eq!(widened[4], f32::INFINITY);
        assert_eq!(widened[5].to_bits(), 0x0001_0000);
        assert_eq!(mapped.read_f32("w.f32").unwrap(), f32s);
        let err = mapped.read_f32("w.codes").unwrap_err();
        assert!(err.to_string().contains("U8"), "{err}");
        let _ = std::fs::remove_file(&path);
    }
}
