//! Blocks, projections and embeddings over packed BF16 weights. The weights share
//! one BF16 slab and start at odd elements, so every view begins in a word's high
//! half. The CPU reference multiplies by the same values widened to f32.

#![cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]

#[path = "cpu_ref.rs"]
mod cpu_ref;

use ammon::gpu::create_runtime;
use ammon::kernels::DecodeStep;
use ammon::{
    CausalAttentionBlock, CausalAttentionBlockWeights, Embedding, KvCache, Linear, SwiGluBlock,
    SwiGluBlockWeights, DEFAULT_RMS_EPS,
};
use goldy::{BufferKind, Runtime, Scheme, Tensor, TensorDType, TensorShape, TensorView};

fn runtime() -> Runtime {
    create_runtime().expect("goldy runtime")
}

fn step_buf(device: &Runtime, token: u32, position: u32) -> goldy::Buffer {
    device
        .acquire_buffer_with_data(&[DecodeStep { token, position }], BufferKind::Scattered)
        .unwrap()
}

fn read_f32(scheme: &mut Scheme, buf: &goldy::Buffer) -> Vec<f32> {
    let mut sub = scheme.submit().expect("submit");
    let bytes = (&mut sub >> buf).take::<u8>().expect("host take");
    bytemuck::cast_slice(&bytes).to_vec()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Round to the nearest BF16, ties to even.
fn to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Tensors packed into one BF16 buffer after a one-element pad.
struct Bf16Slab {
    halves: Vec<u16>,
    tensors: Vec<(u64, Vec<u32>)>,
}

impl Bf16Slab {
    fn new() -> Self {
        Self {
            halves: vec![0],
            tensors: Vec::new(),
        }
    }

    /// Adds `values` and returns them as the GPU will read them.
    fn push(&mut self, dims: &[u32], values: &[f32]) -> Vec<f32> {
        self.tensors.push((self.halves.len() as u64, dims.to_vec()));
        self.halves.extend(values.iter().map(|&v| to_bf16(v)));
        values
            .iter()
            .map(|&v| f32::from_bits(u32::from(to_bf16(v)) << 16))
            .collect()
    }

    fn upload(&self, device: &Runtime) -> Tensor {
        let bytes: Vec<u8> = self.halves.iter().flat_map(|h| h.to_le_bytes()).collect();
        Tensor::from_bytes(
            device,
            TensorShape::vector(self.halves.len() as u32),
            TensorDType::BF16,
            &bytes,
        )
        .unwrap()
    }

    fn view<'a>(&self, slab: &'a Tensor, index: usize) -> TensorView<'a> {
        let (offset, dims) = &self.tensors[index];
        assert_eq!(offset % 2, 1, "every tensor starts in a word's high half");
        TensorView::packed_at(
            slab.buffer(),
            TensorDType::BF16,
            *offset,
            TensorShape::from_dims(dims).unwrap(),
        )
        .unwrap()
    }
}

fn scaled(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    cpu_ref::pseudo_random(len, seed)
        .into_iter()
        .map(|v| v * scale)
        .collect()
}

#[test]
fn linear_reads_a_bf16_weight_at_an_odd_offset() {
    let device = runtime();
    let ctx = device.create_context().unwrap();
    let (rows, k) = (24usize, 70usize);
    let mut slab = Bf16Slab::new();
    let w = slab.push(
        &[rows as u32, k as u32],
        &cpu_ref::pseudo_random(rows * k, 1),
    );
    let gpu = slab.upload(&device);
    let x_h = cpu_ref::pseudo_random(k, 2);
    let x = Tensor::from_f32(&device, TensorShape::vector(k as u32), &x_h).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(rows as u32), TensorDType::F32).unwrap();
    let linear = Linear::new(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    linear
        .record(&mut scheme, slab.view(&gpu, 0), x.view(), out.view())
        .unwrap();
    cpu_ref::assert_close(
        "bf16 linear",
        &read_f32(&mut scheme, out.buffer()),
        &cpu_ref::gemv(&w, rows, k, &x_h),
    );
}

#[test]
fn linear_rejects_other_weight_dtypes() {
    let device = runtime();
    let ctx = device.create_context().unwrap();
    let codes =
        Tensor::from_bytes(&device, TensorShape::matrix(2, 4), TensorDType::U8, &[0; 8]).unwrap();
    let x = Tensor::zeros(&device, TensorShape::vector(4), TensorDType::F32).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(2), TensorDType::F32).unwrap();
    let linear = Linear::new(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let err = linear
        .record(&mut scheme, codes.view(), x.view(), out.view())
        .err()
        .expect("a U8 weight is refused");
    assert!(err.to_string().contains("not F32 or BF16"), "{err}");
}

/// A BF16 table gathers exactly the widened row, from either half of a word.
#[test]
fn embedding_gathers_bf16_rows() {
    let device = runtime();
    let ctx = device.create_context().unwrap();
    let (vocab, dim) = (7u32, 9u32);
    let mut slab = Bf16Slab::new();
    let table = slab.push(
        &[vocab, dim],
        &cpu_ref::pseudo_random((vocab * dim) as usize, 3),
    );
    let gpu = slab.upload(&device);
    let embedding = Embedding::new(&device).unwrap();
    for token in [0u32, 3, 6] {
        let x = Tensor::zeros(&device, TensorShape::vector(dim), TensorDType::F32).unwrap();
        let step = step_buf(&device, token, 0);
        let mut scheme = Scheme::new(&ctx);
        embedding
            .record(&mut scheme, slab.view(&gpu, 0), &step, x.view())
            .unwrap();
        let row = &table[(token * dim) as usize..((token + 1) * dim) as usize];
        assert_eq!(
            bits(&read_f32(&mut scheme, x.buffer())),
            bits(row),
            "token {token}"
        );
    }
}

/// Grouped-query attention with every projection in one BF16 slab.
#[test]
fn attention_block_reads_bf16_projections() {
    let device = runtime();
    let ctx = device.create_context().unwrap();
    let (q_heads, kv_heads, head, seq, theta) = (4usize, 2usize, 16usize, 12u32, 100_000.0);
    let (hidden, kv_dim) = (q_heads * head, kv_heads * head);
    let block = CausalAttentionBlock::new(&device, hidden as u32, q_heads as u32, seq)
        .unwrap()
        .with_rope_theta(theta)
        .unwrap();
    let cache = KvCache::new(&device, 1, seq, kv_heads as u32, head as u32).unwrap();
    let (h, kv) = (hidden as u32, kv_dim as u32);
    let mut slab = Bf16Slab::new();
    let wq_h = slab.push(&[h, h], &scaled(hidden * hidden, 11, 0.25));
    let wk_h = slab.push(&[kv, h], &scaled(kv_dim * hidden, 12, 0.25));
    let wv_h = slab.push(&[kv, h], &scaled(kv_dim * hidden, 13, 0.25));
    let wo_h = slab.push(&[h, h], &scaled(hidden * hidden, 14, 0.25));
    let gpu = slab.upload(&device);
    let norm_h = cpu_ref::pseudo_random(hidden, 15);
    let norm = Tensor::from_f32(&device, TensorShape::vector(h), &norm_h).unwrap();
    let mut x_host = cpu_ref::pseudo_random(hidden, 16);
    let x = Tensor::from_f32(&device, TensorShape::vector(h), &x_host).unwrap();
    let mut key = vec![0.0_f32; seq as usize * kv_dim];
    let mut value = vec![0.0_f32; seq as usize * kv_dim];
    let weights = CausalAttentionBlockWeights {
        norm: norm.view(),
        query: slab.view(&gpu, 0),
        key: slab.view(&gpu, 1),
        value: slab.view(&gpu, 2),
        output: slab.view(&gpu, 3),
    };
    for pos in 0..seq {
        let step = step_buf(&device, 0, pos);
        let mut scheme = Scheme::new(&ctx);
        block
            .record(
                &mut scheme,
                x.view(),
                weights,
                cache.layer(0).unwrap(),
                &step,
            )
            .unwrap();
        cpu_ref::attention_block_step(
            &mut x_host,
            &norm_h,
            &wq_h,
            &wk_h,
            &wv_h,
            &wo_h,
            &mut key,
            &mut value,
            q_heads,
            kv_heads,
            head,
            pos,
            DEFAULT_RMS_EPS,
            theta,
        );
        cpu_ref::assert_close(
            &format!("bf16 attention pos {pos}"),
            &read_f32(&mut scheme, x.buffer()),
            &x_host,
        );
    }
}

struct SwiGluCase {
    hidden: u32,
    intermediate: u32,
    slab: Bf16Slab,
    gpu: Tensor,
    norm_h: Vec<f32>,
    norm: Tensor,
    widened: [Vec<f32>; 3],
}

fn swiglu_case(device: &Runtime, hidden: u32, intermediate: u32) -> SwiGluCase {
    let (hd, it) = (hidden as usize, intermediate as usize);
    let mut slab = Bf16Slab::new();
    let w1 = slab.push(
        &[intermediate, hidden],
        &cpu_ref::pseudo_random(it * hd, 21),
    );
    let w3 = slab.push(
        &[intermediate, hidden],
        &cpu_ref::pseudo_random(it * hd, 22),
    );
    let w2 = slab.push(
        &[hidden, intermediate],
        &cpu_ref::pseudo_random(hd * it, 23),
    );
    let gpu = slab.upload(device);
    let norm_h = cpu_ref::pseudo_random(hd, 24);
    let norm = Tensor::from_f32(device, TensorShape::vector(hidden), &norm_h).unwrap();
    SwiGluCase {
        hidden,
        intermediate,
        slab,
        gpu,
        norm_h,
        norm,
        widened: [w1, w3, w2],
    }
}

impl SwiGluCase {
    fn weights(&self) -> SwiGluBlockWeights<'_> {
        SwiGluBlockWeights {
            norm: self.norm.view(),
            gate: self.slab.view(&self.gpu, 0),
            up: self.slab.view(&self.gpu, 1),
            down: self.slab.view(&self.gpu, 2),
        }
    }
}

#[test]
fn swiglu_block_reads_bf16_projections() {
    let device = runtime();
    let ctx = device.create_context().unwrap();
    let case = swiglu_case(&device, 24, 40);
    let block = SwiGluBlock::new(&device, case.hidden, case.intermediate).unwrap();
    let x_h = cpu_ref::pseudo_random(case.hidden as usize, 25);
    let x = Tensor::from_f32(&device, TensorShape::vector(case.hidden), &x_h).unwrap();
    let mut scheme = Scheme::new(&ctx);
    block.record(&mut scheme, x.view(), case.weights()).unwrap();
    let [w1, w3, w2] = &case.widened;
    cpu_ref::assert_close(
        "bf16 swiglu block",
        &read_f32(&mut scheme, x.buffer()),
        &cpu_ref::swiglu_block(&x_h, &case.norm_h, w1, w3, w2, DEFAULT_RMS_EPS),
    );
}

/// Submits until the structure has replayed and no fused region is still compiling.
fn settle_fusion(scheme: &mut Scheme) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    loop {
        let _ = scheme.submit().unwrap();
        let report = scheme.fusion_report();
        let open = report
            .regions
            .iter()
            .any(|region| matches!(region.status, goldy::FusionRegionStatus::Compiling));
        if scheme.replay_stats().clean_submits > 0 && !scheme.compiles_pending() && !open {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "fusion did not settle: {report:?}"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Under `MatchRecorded`, automatic fusion over a block with BF16 projections stores
/// what the unfused block stores.
#[test]
fn fused_swiglu_block_with_bf16_projections_matches_unfused_bits() {
    let device = runtime();
    let ctx = device.create_context().unwrap();
    let case = swiglu_case(&device, 64, 96);
    let block = SwiGluBlock::new(&device, case.hidden, case.intermediate).unwrap();
    let x_h = cpu_ref::pseudo_random(case.hidden as usize, 26);
    let run = |fusion: bool| {
        let x = Tensor::from_f32(&device, TensorShape::vector(case.hidden), &x_h).unwrap();
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(fusion);
        block.record(&mut scheme, x.view(), case.weights()).unwrap();
        if fusion {
            settle_fusion(&mut scheme);
        }
        x.buffer().write(0, bytemuck::cast_slice(&x_h)).unwrap();
        bits(&read_f32(&mut scheme, x.buffer()))
    };
    assert_eq!(run(true), run(false));
}
