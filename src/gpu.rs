//! Goldy device bootstrap for CUDA, Metal, and Vulkan builds.

use anyhow::{Context, Result};
use goldy::{
    BackendType, ComputePartitionSplit, Instance, RequestAdapterOptions, Runtime, RuntimeDescriptor,
};

/// Default [`ComputePartitionSplit`] for backends that re-encode command buffers
/// on replay (`Metal`, `WebGpu`).
///
/// A 64-node head kicks off GPU execution early on multi-hundred-node schemes while
/// keeping compact schemes (`< 128` nodes) in a single command buffer and bounding
/// 1,000-node schemes to 3 command buffers instead of 8 tiny geometric chunks.
pub const REENCODING_OVERLAP_SPLIT: ComputePartitionSplit = ComputePartitionSplit::EncodeOverlap {
    head: 64,
    growth: 4,
};

/// Choose the default compute-partition split for `backend`.
///
/// Backends that re-encode command buffers on replay (`Metal`, `WebGpu`) chunk
/// large pure-compute schedules with [`REENCODING_OVERLAP_SPLIT`] so the GPU
/// starts wave `0..head` while the host encodes later chunks. Backends that
/// replay recorded command buffers natively (`Vulkan`, `Dx12`, `Cuda`) keep the
/// scheme in one command buffer (`ComputePartitionSplit::None`) to avoid
/// redundant queue submissions and timeline-semaphore boundaries.
/// `GOLDY_PARTITION_SPLIT` still overrides this at runtime creation.
pub fn default_partition_split(backend: BackendType) -> ComputePartitionSplit {
    match backend {
        BackendType::Metal | BackendType::WebGpu => REENCODING_OVERLAP_SPLIT,
        _ => ComputePartitionSplit::None,
    }
}

pub fn create_runtime() -> Result<Runtime> {
    let instance = Instance::new().context("create Goldy instance")?;
    let split = default_partition_split(instance.backend_type());
    instance
        .request_adapter(&RequestAdapterOptions::default())
        .context("request GPU adapter")?
        .request_runtime(&RuntimeDescriptor {
            compute_partition_split: Some(split),
            ..RuntimeDescriptor::default()
        })
        .context("request Goldy runtime")
}

/// One command buffer per scheme.
///
/// A serial token cannot overlap its own partitions: the next chunk reads the
/// hidden state the previous chunk writes. One buffer also stays inside the
/// retained frame-table rows. `GOLDY_PARTITION_SPLIT` still overrides this.
pub fn create_serial_runtime() -> Result<Runtime> {
    runtime_with(ComputePartitionSplit::None)
}

fn runtime_with(split: ComputePartitionSplit) -> Result<Runtime> {
    let instance = Instance::new().context("create Goldy instance")?;
    instance
        .request_adapter(&RequestAdapterOptions::default())
        .context("request GPU adapter")?
        .request_runtime(&RuntimeDescriptor {
            compute_partition_split: Some(split),
            ..RuntimeDescriptor::default()
        })
        .context("request Goldy runtime")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_split_uses_encode_overlap_only_for_reencoding_backends() {
        assert_eq!(
            default_partition_split(BackendType::Metal),
            REENCODING_OVERLAP_SPLIT
        );
        assert_eq!(
            default_partition_split(BackendType::WebGpu),
            REENCODING_OVERLAP_SPLIT
        );
        assert_eq!(
            default_partition_split(BackendType::Vulkan),
            ComputePartitionSplit::None
        );
        assert_eq!(
            default_partition_split(BackendType::Dx12),
            ComputePartitionSplit::None
        );
        assert_eq!(
            default_partition_split(BackendType::Cuda),
            ComputePartitionSplit::None
        );
    }
}
