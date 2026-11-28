//! Prepared kernels shared per [`goldy::Runtime`].
//!
//! Modules record dispatches into a [`goldy::Scheme`]. Exchanges stay on the
//! submitting root; intermediate scratch uses scheme-scoped temporary views
//! ([`goldy::Scheme::temporary_tensor`]) so fused regions elide intermediates
//! into registers and unfused waves pack onto the context's transient pool.

use crate::decode_attn::{
    KvCacheStoreKernel, RelativeAttentionCombineKernel, RelativeAttentionKernel,
    RelativeAttentionPartialKernel,
};
use crate::decode_ops::{
    DynamicShortConvKernel, HeadL2ClipKernel, ShortConvKernel, SigmoidGateKernel, SoftcapKernel,
    SoftcappedSwiGluKernel,
};
use crate::depth::{DepthCopyRowsKernel, DepthMixKernel, DepthStoreKernel};
use crate::kernels::{
    AttentionCombineKernel, AttentionPartialKernel, CacheStoreKernel, EmbedBf16Kernel, EmbedKernel,
    RmsnormInplaceKernel, RmsnormKernel, RmsnormUnweightedInplaceKernel, RmsnormUnweightedKernel,
    RopeLayout, RopeStoreHalvesKernel, RopeStoreKernel, SwigluKernel, TensorKernels,
    ATTENTION_MAX_HEAD, ATTENTION_MAX_SPLITS, ATTENTION_SPLIT,
};
use crate::moe::MoeTopkKernel;
use anyhow::Context;
use goldy::{
    Buffer, GoldyError, Runtime, Scheme, TensorDType, TensorLayout, TensorScalar, TensorShape,
    TensorView,
};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Prepared kernels for one runtime. Used while recording; schemes intern the pipelines.
pub(crate) struct Blocks {
    embed: EmbedKernel,
    embed_bf16: EmbedBf16Kernel,
    #[allow(dead_code)]
    rmsnorm: RmsnormKernel,
    #[allow(dead_code)]
    rmsnorm_inplace: RmsnormInplaceKernel,
    rope_store: RopeStoreKernel,
    rope_store_halves: RopeStoreHalvesKernel,
    cache_store: CacheStoreKernel,
    attention_partial: AttentionPartialKernel,
    attention_combine: AttentionCombineKernel,
    swiglu: SwigluKernel,
    tensors: TensorKernels,
    #[allow(dead_code)]
    rmsnorm_unweighted: RmsnormUnweightedKernel,
    #[allow(dead_code)]
    rmsnorm_unweighted_inplace: RmsnormUnweightedInplaceKernel,
    head_l2_clip: HeadL2ClipKernel,
    #[allow(dead_code)]
    softcap: SoftcapKernel,
    #[allow(dead_code)]
    sigmoid_gate: SigmoidGateKernel,
    #[allow(dead_code)]
    softcapped_swiglu: SoftcappedSwiGluKernel,
    short_conv: ShortConvKernel,
    dynamic_short_conv: DynamicShortConvKernel,
    kv_cache_store: KvCacheStoreKernel,
    /// Serial reference. The recorded path is the split-K pair.
    #[allow(dead_code)]
    relative_attention: RelativeAttentionKernel,
    relative_attention_partial: RelativeAttentionPartialKernel,
    relative_attention_combine: RelativeAttentionCombineKernel,
    moe_topk: MoeTopkKernel,
    depth_store: DepthStoreKernel,
    depth_copy_rows: DepthCopyRowsKernel,
    depth_mix: DepthMixKernel,
}

/// Activation and weight views for one attention block.
pub(crate) struct AttentionSites<'a> {
    pub x: TensorView<'a>,
    pub q_heads: u32,
    pub key: TensorView<'a>,
    pub value: TensorView<'a>,
    pub step: &'a Buffer,
    pub rms: TensorView<'a>,
    pub wq: TensorView<'a>,
    pub wk: TensorView<'a>,
    pub wv: TensorView<'a>,
    pub wo: TensorView<'a>,
    pub eps: f32,
    pub rope_theta: f32,
    pub rope_layout: RopeLayout,
}

/// Activation and weight views for one SwiGLU feed-forward block.
pub(crate) struct FfnSites<'a> {
    pub x: TensorView<'a>,
    pub rms: TensorView<'a>,
    pub w1: TensorView<'a>,
    pub w2: TensorView<'a>,
    pub w3: TensorView<'a>,
    pub eps: f32,
}

impl Blocks {
    pub(crate) fn shared(runtime: &Runtime) -> anyhow::Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let mut cache = cache.lock().expect("blocks cache");
        let key = runtime.substrate_ptr() as usize;
        cache.retain(|(_, weak)| weak.strong_count() > 0);
        if let Some((_, weak)) = cache.iter().find(|(k, _)| *k == key) {
            if let Some(blocks) = weak.upgrade() {
                return Ok(blocks);
            }
        }
        let blocks = Arc::new(Self::prepare(runtime)?);
        cache.push((key, Arc::downgrade(&blocks)));
        Ok(blocks)
    }

    fn prepare(runtime: &Runtime) -> anyhow::Result<Self> {
        Ok(Self {
            embed: EmbedKernel::prepare(runtime).context("prepare embed kernel")?,
            embed_bf16: EmbedBf16Kernel::prepare(runtime).context("prepare embed_bf16 kernel")?,
            rmsnorm: RmsnormKernel::prepare(runtime).context("prepare rmsnorm kernel")?,
            rmsnorm_inplace: RmsnormInplaceKernel::prepare(runtime)
                .context("prepare rmsnorm_inplace kernel")?,
            rope_store: RopeStoreKernel::prepare(runtime).context("prepare rope_store kernel")?,
            rope_store_halves: RopeStoreHalvesKernel::prepare(runtime)
                .context("prepare rope_store_halves kernel")?,
            cache_store: CacheStoreKernel::prepare(runtime)
                .context("prepare cache_store kernel")?,
            attention_partial: AttentionPartialKernel::prepare(runtime)
                .context("prepare attention_partial kernel")?,
            attention_combine: AttentionCombineKernel::prepare(runtime)
                .context("prepare attention_combine kernel")?,
            swiglu: SwigluKernel::prepare(runtime).context("prepare swiglu kernel")?,
            tensors: TensorKernels::prepare(runtime).context("prepare tensor kernels")?,
            rmsnorm_unweighted: RmsnormUnweightedKernel::prepare(runtime)
                .context("prepare rmsnorm_unweighted kernel")?,
            rmsnorm_unweighted_inplace: RmsnormUnweightedInplaceKernel::prepare(runtime)
                .context("prepare rmsnorm_unweighted_inplace kernel")?,
            head_l2_clip: HeadL2ClipKernel::prepare(runtime)
                .context("prepare head_l2_clip kernel")?,
            softcap: SoftcapKernel::prepare(runtime).context("prepare softcap kernel")?,
            sigmoid_gate: SigmoidGateKernel::prepare(runtime)
                .context("prepare sigmoid_gate kernel")?,
            softcapped_swiglu: SoftcappedSwiGluKernel::prepare(runtime)
                .context("prepare softcapped_swiglu kernel")?,
            short_conv: ShortConvKernel::prepare(runtime).context("prepare short_conv kernel")?,
            dynamic_short_conv: DynamicShortConvKernel::prepare(runtime)
                .context("prepare dynamic_short_conv kernel")?,
            kv_cache_store: KvCacheStoreKernel::prepare(runtime)
                .context("prepare kv_cache_store kernel")?,
            relative_attention: RelativeAttentionKernel::prepare(runtime)
                .context("prepare relative_attention kernel")?,
            relative_attention_partial: RelativeAttentionPartialKernel::prepare(runtime)
                .context("prepare relative_attention_partial kernel")?,
            relative_attention_combine: RelativeAttentionCombineKernel::prepare(runtime)
                .context("prepare relative_attention_combine kernel")?,
            moe_topk: MoeTopkKernel::prepare(runtime).context("prepare moe_topk kernel")?,
            depth_store: DepthStoreKernel::prepare(runtime)
                .context("prepare depth_store kernel")?,
            depth_copy_rows: DepthCopyRowsKernel::prepare(runtime)
                .context("prepare depth_copy_rows kernel")?,
            depth_mix: DepthMixKernel::prepare(runtime).context("prepare depth_mix kernel")?,
        })
    }

    /// Token-row gather into `x` from an F32 or packed BF16 `[vocab, dim]` table.
    pub(crate) fn record_embed(
        &self,
        scheme: &mut Scheme,
        table: TensorView<'_>,
        step: &Buffer,
        x: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        match table.dtype() {
            TensorDType::F32 => {
                self.embed
                    .record(scheme, "embed", table, step, x)?
                    .over_tensor(&x);
            }
            TensorDType::BF16 => {
                let shape = table.shape();
                if shape.rank() != 2 || shape.dim(1)? != x.numel_u32() || !table.is_contiguous() {
                    return Err(GoldyError::Validation(
                        "embed: a BF16 table is a packed [vocab, dim] matrix with dim = x.len()"
                            .into(),
                    ));
                }
                let end = table.storage_offset() + table.numel()?;
                let base = u32::try_from(table.storage_offset())
                    .ok()
                    .filter(|_| end <= u64::from(u32::MAX))
                    .ok_or_else(|| {
                        GoldyError::Validation(
                            "embed: the BF16 table does not fit a u32 element index".into(),
                        )
                    })?;
                let words = table.try_buffer().ok_or_else(|| {
                    GoldyError::Validation("embed: a BF16 table lives in a buffer".into())
                })?;
                self.embed_bf16
                    .record(scheme, "embed_bf16", words, step, x, base)?
                    .over_tensor(&x);
            }
            other => {
                return Err(GoldyError::Validation(format!(
                    "embed: table dtype {} is not F32 or BF16",
                    other.name()
                )))
            }
        }
        Ok(())
    }

    /// RMSNorm into `out`, described as tensor operations. The kernel sums the mean
    /// square across 256 lanes, so the description is not exact and fuses only where
    /// contractions may reassociate.
    ///
    /// `weight` is the gain. `None` is the unweighted form (`out = x * rsqrt(mean(x²) + eps)`).
    fn norm(
        &self,
        scheme: &mut Scheme,
        x: TensorView<'_>,
        weight: Option<TensorView<'_>>,
        out: TensorView<'_>,
        eps: f32,
    ) -> Result<(), GoldyError> {
        let node = match weight {
            Some(weight) => self
                .rmsnorm
                .record(scheme, "rmsnorm", x, weight, out, eps)?
                .groups([1, 1, 1])
                .node(),
            None => self
                .rmsnorm_unweighted
                .record(scheme, "rmsnorm", x, out, eps)?
                .groups([1, 1, 1])
                .node(),
        };
        self.tensors.recorder(scheme).describe(node, false, |rec| {
            let square = rec.temporary(x.shape(), TensorDType::F32)?;
            let scale = rec.temporary(TensorShape::vector(1), TensorDType::F32)?;
            rec.mul_into("rms_square", x, x, square)?;
            rec.mean_into("rms_mean", square, 0, scale)?;
            rec.add_scalar_into("rms_eps", scale, eps, scale)?;
            rec.sqrt_into("rms_sqrt", scale, scale)?;
            rec.reciprocal_into("rms_scale", scale, scale)?;
            rec.mul_into("rms_normalize", scale, x, out)?;
            if let Some(weight) = weight {
                rec.mul_into("rms_weight", weight, out, out)?;
            }
            Ok(())
        })
    }

    /// `hb *= silu(hb) * hb2`, described as tensor operations in the kernel's order
    /// so it fuses into the gate and up projections.
    fn record_swiglu(
        &self,
        scheme: &mut Scheme,
        hb: TensorView<'_>,
        hb2: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        let node = self
            .swiglu
            .record(scheme, "swiglu", hb, hb2)?
            .over_tensor(&hb)
            .node();
        self.tensors.recorder(scheme).describe(node, true, |rec| {
            let gate = rec.temporary(hb.shape(), TensorDType::F32)?;
            rec.neg_into("silu_neg", hb, gate)?;
            rec.exp_into("silu_exp", gate, gate)?;
            rec.add_scalar_into("silu_denominator", gate, 1.0, gate)?;
            rec.reciprocal_into("silu_reciprocal", gate, gate)?;
            rec.mul_into("silu", hb, gate, gate)?;
            rec.mul_into("swiglu", gate, hb2, hb)
        })
    }

    /// RMSNorm, Q/K/V, RoPE, attention, output projection, residual into `x`.
    pub(crate) fn record_attention(
        &self,
        scheme: &mut Scheme,
        sites: AttentionSites<'_>,
    ) -> Result<(), GoldyError> {
        let hidden = sites.x.numel_u32();
        let head = sites.key.shape().dim(2)?;
        let q_heads = sites.q_heads;
        let q_dim = q_heads * head;
        let kv_dim = sites.wk.shape().dim(0)?;
        if sites.wv.shape().dim(0)? != kv_dim {
            return Err(GoldyError::Validation(
                "attention: wk and wv row counts differ".into(),
            ));
        }
        if kv_dim > q_dim || kv_dim % 2 != 0 {
            return Err(GoldyError::Validation(
                "attention: kv width must be even and no wider than q".into(),
            ));
        }
        if head % 2 != 0 {
            return Err(GoldyError::Validation(format!(
                "attention: RoPE turns lane pairs, so head size {head} must be even"
            )));
        }
        let kv_heads = sites.key.shape().dim(1)?;
        if kv_heads == 0 || kv_dim != kv_heads * head || q_heads % kv_heads != 0 {
            return Err(GoldyError::Validation(format!(
                "attention: {q_heads} query heads over {kv_heads} cache heads of {head} \
                 need a kv projection of {} rows and whole query groups; wk has {kv_dim} rows",
                kv_heads * head
            )));
        }
        if hidden < kv_dim {
            return Err(GoldyError::Validation(
                "attention: hidden width is shorter than the kv projection".into(),
            ));
        }
        if head > ATTENTION_MAX_HEAD {
            return Err(GoldyError::Validation(format!(
                "attention: head size {head} exceeds {ATTENTION_MAX_HEAD}"
            )));
        }
        let splits = attention_splits(sites.key.shape().dim(0)?);
        let f = TensorDType::F32;
        let xb = scheme.temporary_tensor(TensorShape::vector(hidden), f)?;
        let xb2 = scheme.temporary_tensor(TensorShape::vector(hidden), f)?;
        let q = scheme.temporary_tensor(TensorShape::matrix(q_heads, head), f)?;
        let v = scheme.temporary_tensor(TensorShape::vector(kv_dim), f)?;
        let partial =
            scheme.temporary_tensor(TensorShape::from_dims(&[q_heads, splits, head + 2])?, f)?;
        let q_flat = q.reshape(&[q_dim])?;
        let xb_heads = xb.reshape(&[q_heads, head])?;
        let proj = xb2.narrow(0, 0, kv_dim)?;

        self.norm(scheme, sites.x, Some(sites.rms), xb, sites.eps)?;
        self.tensors
            .linear_into(scheme, "wq", sites.wq, xb, q_flat)?;
        self.tensors.linear_into(scheme, "wk", sites.wk, xb, proj)?;
        self.tensors.linear_into(scheme, "wv", sites.wv, xb, v)?;
        let rope = match sites.rope_layout {
            RopeLayout::AdjacentPairs => self.rope_store.record(
                scheme,
                "rope",
                q,
                proj,
                sites.key,
                sites.step,
                sites.rope_theta,
            )?,
            RopeLayout::SplitHalves => self.rope_store_halves.record(
                scheme,
                "rope",
                q,
                proj,
                sites.key,
                sites.step,
                sites.rope_theta,
            )?,
        };
        rope.over_1d((q_dim / 2).max(1));
        self.cache_store
            .record(scheme, "wv_store", v, sites.value, sites.step)?
            .over_1d(kv_dim);
        self.attention_partial
            .record(
                scheme,
                "attn_partial",
                q,
                sites.key,
                sites.value,
                partial,
                sites.step,
            )?
            .groups([q_heads * splits, 1, 1]);
        self.attention_combine
            .record(scheme, "attn_combine", partial, xb_heads, sites.step)?
            .groups([q_heads, 1, 1]);
        self.tensors.linear_into(scheme, "wo", sites.wo, xb, xb2)?;
        self.tensors
            .add_into(scheme, "residual", sites.x, xb2, sites.x)?;
        Ok(())
    }

    /// RMSNorm, SwiGLU, down projection, residual into `x`.
    pub(crate) fn record_ffn(
        &self,
        scheme: &mut Scheme,
        sites: FfnSites<'_>,
    ) -> Result<(), GoldyError> {
        let hidden = sites.x.numel_u32();
        let inter = sites.w1.shape().dim(0)?;
        let f = TensorDType::F32;
        let xb = scheme.temporary_tensor(TensorShape::vector(hidden), f)?;
        let hb = scheme.temporary_tensor(TensorShape::vector(inter), f)?;
        let hb2 = scheme.temporary_tensor(TensorShape::vector(inter), f)?;

        self.norm(scheme, sites.x, Some(sites.rms), xb, sites.eps)?;
        self.tensors.linear_into(scheme, "w1", sites.w1, xb, hb)?;
        self.tensors.linear_into(scheme, "w3", sites.w3, xb, hb2)?;
        self.record_swiglu(scheme, hb, hb2)?;
        self.tensors.linear_into(scheme, "w2", sites.w2, hb, xb)?;
        self.tensors
            .add_into(scheme, "residual", sites.x, xb, sites.x)?;
        Ok(())
    }

    /// `out = x * rsqrt(mean(x²) + eps) * weight`. Tensor algebra, so fusion can
    /// see it. `weight` is `None` for the unweighted form.
    pub(crate) fn record_rmsnorm(
        &self,
        scheme: &mut Scheme,
        x: TensorView<'_>,
        weight: Option<TensorView<'_>>,
        out: TensorView<'_>,
        eps: f32,
    ) -> Result<(), GoldyError> {
        let mut rec = self.tensors.recorder(scheme);
        let square = rec.temporary(x.shape(), TensorDType::F32)?;
        let scale = rec.temporary(TensorShape::vector(1), TensorDType::F32)?;
        rec.mul_into("rms_square", x, x, square)?;
        rec.mean_into("rms_mean", square, 0, scale)?;
        rec.add_scalar_into("rms_eps", scale, eps, scale)?;
        rec.sqrt_into("rms_sqrt", scale, scale)?;
        rec.reciprocal_into("rms_scale", scale, scale)?;
        rec.mul_into("rms_normalize", scale, x, out)?;
        if let Some(weight) = weight {
            rec.mul_into("rms_weight", weight, out, out)?;
        }
        Ok(())
    }

    /// [`Self::record_rmsnorm`] into a temporary tensor, then copied back over `x`.
    pub(crate) fn record_rmsnorm_inplace(
        &self,
        scheme: &mut Scheme,
        x: TensorView<'_>,
        weight: Option<TensorView<'_>>,
        eps: f32,
    ) -> Result<(), GoldyError> {
        let tmp = scheme.temporary_tensor(x.shape(), TensorDType::F32)?;
        self.record_rmsnorm(scheme, x, weight, tmp, eps)?;
        self.tensors.recorder(scheme).copy("rms_inplace", tmp, x)
    }

    /// `out = weight @ x`; `weight` is F32 or BF16.
    pub(crate) fn record_linear(
        &self,
        scheme: &mut Scheme,
        label: &str,
        weight: TensorView<'_>,
        x: TensorView<'_>,
        out: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        self.tensors.linear_into(scheme, label, weight, x, out)
    }

    pub(crate) fn record_nvfp4_indexed(
        &self,
        scheme: &mut Scheme,
        label: &str,
        codes: TensorView<'_>,
        scales: TensorView<'_>,
        factors: TensorView<'_>,
        ids: TensorView<'_>,
        slot: u32,
        x: TensorView<'_>,
        out: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        self.tensors.recorder(scheme).matmul_block_scaled_into(
            label,
            goldy::BlockScaled {
                codes,
                scales,
                elems: goldy::ops::PackedElem::E2M1,
                scale: goldy::ops::PackedScale::E4M3,
                block: [1, 16],
                global: Some(factors),
            },
            x,
            Some((ids, slot)),
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_head_l2_clip(
        &self,
        scheme: &mut Scheme,
        x: TensorView<'_>,
        scale: TensorView<'_>,
        out: TensorView<'_>,
        step: &Buffer,
        threshold: f32,
        alpha: f32,
        floor: f32,
        use_scale: u32,
    ) -> Result<(), GoldyError> {
        let heads = x.shape().dim(0)?;
        if heads == 0 {
            return Err(GoldyError::Validation(
                "l2 clip: heads must be non-zero".into(),
            ));
        }
        let node = self
            .head_l2_clip
            .record(
                scheme, "l2_clip", x, scale, out, step, threshold, alpha, floor, use_scale,
            )?
            .groups([heads, 1, 1])
            .node();
        let position = TensorView::new(
            step,
            TensorLayout::packed(TensorDType::U32, TensorShape::vector(1), 1)?,
        )?;
        // The kernel sums each head across 256 lanes, so the sequential sum is not its order.
        self.tensors.recorder(scheme).describe(node, false, |rec| {
            let y = if use_scale != 0 {
                let scaled = rec.temporary(x.shape(), TensorDType::F32)?;
                rec.mul_into("l2_scale", x, scale, scaled)?;
                scaled
            } else {
                x
            };
            let square = rec.temporary(x.shape(), TensorDType::F32)?;
            let f = rec.temporary(TensorShape::matrix(heads, 1), TensorDType::F32)?;
            rec.mul_into("l2_square", y, y, square)?;
            rec.sum_into("l2_sum", square, 1, f)?;
            rec.sqrt_into("l2_norm", f, f)?;
            rec.add_scalar_into("l2_eps", f, crate::decode_ops::L2_CLIP_NORM_EPS, f)?;
            rec.reciprocal_into("l2_inverse", f, f)?;
            rec.mul_scalar_into("l2_ratio", f, threshold, f)?;
            rec.min_scalar_into("l2_factor", f, 1.0, f)?;
            if alpha != 0.0 {
                let t = rec.temporary(TensorShape::vector(1), TensorDType::F32)?;
                rec.cast_into("l2_position", position, t)?;
                rec.add_scalar_into("l2_next", t, 1.0, t)?;
                rec.div_scalar_into("l2_per_floor", t, floor, t)?;
                rec.max_scalar_into("l2_at_least_one", t, 1.0, t)?;
                rec.log_into("l2_log", t, t)?;
                rec.mul_scalar_into("l2_alpha", t, alpha, t)?;
                rec.add_scalar_into("l2_log_scale", t, 1.0, t)?;
                rec.mul_into("l2_log_factor", f, t, f)?;
            }
            rec.mul_into("l2_clip", y, f, out)
        })
    }

    /// `out = cap * tanh(x / cap)`. A unit cap is one tanh and takes no scratch;
    /// any other cap divides, takes the tanh, and multiplies through temporary views.
    pub(crate) fn record_softcap(
        &self,
        scheme: &mut Scheme,
        x: TensorView<'_>,
        out: TensorView<'_>,
        cap: f32,
    ) -> Result<(), GoldyError> {
        let mut rec = self.tensors.recorder(scheme);
        if cap == 1.0 {
            return rec.tanh_into("softcap", x, out);
        }
        let scaled = rec.temporary(x.shape(), TensorDType::F32)?;
        let curved = rec.temporary(x.shape(), TensorDType::F32)?;
        rec.div_scalar_into("softcap_div", x, cap, scaled)?;
        rec.tanh_into("softcap_tanh", scaled, curved)?;
        rec.mul_scalar_into("softcap", curved, cap, out)
    }

    /// `values *= sigmoid(logits)`.
    pub(crate) fn record_sigmoid_gate(
        &self,
        scheme: &mut Scheme,
        values: TensorView<'_>,
        logits: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        let mut rec = self.tensors.recorder(scheme);
        let gate = rec.temporary(values.shape(), TensorDType::F32)?;
        rec.sigmoid_into("sigmoid_gate", logits, gate)?;
        rec.mul_into("sigmoid_gate_mul", values, gate, values)
    }

    /// Intermediates share the gate's shape, so a `[slots, cols]` gate stays one op each.
    pub(crate) fn record_softcapped_swiglu(
        &self,
        scheme: &mut Scheme,
        gate: TensorView<'_>,
        up: TensorView<'_>,
        out: TensorView<'_>,
        gate_cap: f32,
        up_cap: f32,
    ) -> Result<(), GoldyError> {
        let shape = gate.shape();
        let f = TensorDType::F32;
        let cap_g = scheme.temporary_tensor(shape, f)?;
        let cap_u = scheme.temporary_tensor(shape, f)?;
        self.record_softcap(scheme, gate, cap_g, gate_cap)?;
        self.record_softcap(scheme, up, cap_u, up_cap)?;
        let mut rec = self.tensors.recorder(scheme);
        let sigmoid = rec.temporary(shape, f)?;
        let gated = rec.temporary(shape, f)?;
        rec.sigmoid_into("swiglu_sigmoid", gate, sigmoid)?;
        rec.mul_into("swiglu_sig", cap_g, sigmoid, gated)?;
        rec.mul_into("swiglu", gated, cap_u, out)
    }

    pub(crate) fn record_short_conv(
        &self,
        scheme: &mut Scheme,
        x: TensorView<'_>,
        weight: TensorView<'_>,
        state: TensorView<'_>,
        out: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        self.short_conv
            .record(scheme, "short_conv", x, weight, state, out)?
            .over_tensor(&x);
        Ok(())
    }

    pub(crate) fn record_dynamic_short_conv(
        &self,
        scheme: &mut Scheme,
        x: TensorView<'_>,
        static_weight: TensorView<'_>,
        taps: TensorView<'_>,
        state: TensorView<'_>,
        out: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        self.dynamic_short_conv
            .record(
                scheme,
                "dynamic_short_conv",
                x,
                static_weight,
                taps,
                state,
                out,
            )?
            .over_tensor(&x);
        Ok(())
    }

    /// Causal convolution over the cyclic window `state` at position `step`, as
    /// tensor operations: the row dot, the skip connection, and the scale.
    pub(crate) fn record_short_conv_at(
        &self,
        scheme: &mut Scheme,
        x: TensorView<'_>,
        weight: TensorView<'_>,
        state: TensorView<'_>,
        step: &Buffer,
        out: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        let kernel = state.shape().dim(1)?;
        let position = TensorView::new(
            step,
            TensorLayout::packed(TensorDType::U32, TensorShape::vector(1), 1)?,
        )?;
        let mut rec = self.tensors.recorder(scheme);
        let dot = rec.temporary(x.shape(), TensorDType::F32)?;
        let summed = rec.temporary(x.shape(), TensorDType::F32)?;
        rec.cyclic_dot_at("short_conv", x, weight, state, position, dot)?;
        rec.add_into("short_conv_skip", dot, x, summed)?;
        rec.div_scalar_into(
            "short_conv_scale",
            summed,
            ((kernel as f32) + 1.0).sqrt(),
            out,
        )
    }

    /// Dynamic causal convolution over the cyclic window `state` at position `step`,
    /// as tensor operations. Weight column `kernel - 1 - lag` is
    /// `static_weight[lag] + taps[head, lag]`, so the row dot reads the newest
    /// value against tap 0, the same lag order as the authored kernel.
    pub(crate) fn record_dynamic_short_conv_at(
        &self,
        scheme: &mut Scheme,
        x: TensorView<'_>,
        static_weight: TensorView<'_>,
        taps: TensorView<'_>,
        state: TensorView<'_>,
        step: &Buffer,
        out: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        let channels = x.shape().dim(0)?;
        let kernel = state.shape().dim(1)?;
        let heads = taps.shape().dim(0)?;
        if static_weight.shape().dims() != [kernel, channels]
            || taps.shape().dims() != [heads, kernel]
            || heads == 0
            || channels % heads != 0
        {
            return Err(GoldyError::Validation(
                "dynamic conv: static weight is [kernel, channels] and taps [heads, kernel]".into(),
            ));
        }
        let head_dim = channels / heads;
        let position = TensorView::new(
            step,
            TensorLayout::packed(TensorDType::U32, TensorShape::vector(1), 1)?,
        )?;
        let rows = [heads, head_dim];
        let rows_shape = TensorShape::matrix(heads, head_dim);
        let x = x.reshape(&rows)?;
        let state = state.reshape(&[heads, head_dim, kernel])?;
        let out = out.reshape(&rows)?;
        let mut rec = self.tensors.recorder(scheme);
        let weight = rec.temporary(
            TensorShape::from_dims(&[kernel, heads, head_dim])?,
            TensorDType::F32,
        )?;
        let dot = rec.temporary(rows_shape, TensorDType::F32)?;
        let summed = rec.temporary(rows_shape, TensorDType::F32)?;
        rec.cyclic_store_at("short_conv_store", x, state, position)?;
        for lag in 0..kernel {
            let column = weight.narrow(0, kernel - 1 - lag, 1)?.reshape(&rows)?;
            let fixed = static_weight.narrow(0, lag, 1)?.reshape(&rows)?;
            let tap = taps.narrow(1, lag, 1)?;
            rec.add_into("short_conv_weight", fixed, tap, column)?;
        }
        let window = weight.permute(&[1, 2, 0])?;
        rec.cyclic_window_dot_at("short_conv_dot", window, state, position, dot)?;
        rec.add_into("short_conv_skip", dot, x, summed)?;
        rec.div_scalar_into(
            "short_conv_scale",
            summed,
            (2.0 * (kernel as f32) + 1.0).sqrt(),
            out,
        )
    }

    pub(crate) fn record_add(
        &self,
        scheme: &mut Scheme,
        label: &str,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        self.tensors.add_into(scheme, label, a, b, out)
    }

    /// `out = weight[ids[slot]] @ x`. The slab is read in place.
    pub(crate) fn record_indexed_matmul(
        &self,
        scheme: &mut Scheme,
        label: &str,
        weight: TensorView<'_>,
        x: TensorView<'_>,
        ids: TensorView<'_>,
        slot: u32,
        out: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        self.tensors
            .recorder(scheme)
            .matmul_indexed_into(label, weight, x, ids, slot, out)
    }

    /// `count` ids from `slot`. `out` is `[count * rows]`. `x_stride == 0` shares `x`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_indexed_matmul_batch(
        &self,
        scheme: &mut Scheme,
        label: &str,
        weight: TensorView<'_>,
        x: TensorView<'_>,
        ids: TensorView<'_>,
        slot: u32,
        count: u32,
        x_stride: u32,
        out: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        self.tensors
            .recorder(scheme)
            .matmul_indexed_batch_into(label, weight, x, ids, slot, count, x_stride, out)
    }

    pub(crate) fn tensor_recorder<'a>(
        &'a self,
        scheme: &'a mut Scheme,
    ) -> goldy::TensorRecorder<'a> {
        self.tensors.recorder(scheme)
    }

    pub(crate) fn record_kv_cache_store(
        &self,
        scheme: &mut Scheme,
        k: TensorView<'_>,
        v: TensorView<'_>,
        key_cache: TensorView<'_>,
        value_cache: TensorView<'_>,
        step: &Buffer,
        window: u32,
    ) -> Result<(), GoldyError> {
        let node = self
            .kv_cache_store
            .record(
                scheme,
                "kv_cache_store",
                k,
                v,
                key_cache,
                value_cache,
                step,
                window,
            )?
            .over_tensor(&k)
            .node();
        let position = TensorView::new(
            step,
            TensorLayout::packed(TensorDType::U32, TensorShape::vector(1), 1)?,
        )?;
        let keys = key_cache.permute(&[1, 2, 0])?;
        let values = value_cache.permute(&[1, 2, 0])?;
        self.tensors.recorder(scheme).describe(node, true, |rec| {
            // A full cache skips positions past its allocation, which a cyclic store would wrap.
            if window == 0 {
                rec.store_at("kv_store_key", k, keys, position)?;
                rec.store_at("kv_store_value", v, values, position)
            } else {
                rec.cyclic_store_at("kv_store_key", k, keys, position)?;
                rec.cyclic_store_at("kv_store_value", v, values, position)
            }
        })
    }

    /// Serial reference for [`Self::record_relative_attention_partial`]. Not used
    /// on the recorded path.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn record_relative_attention(
        &self,
        scheme: &mut Scheme,
        q: TensorView<'_>,
        key_cache: TensorView<'_>,
        value_cache: TensorView<'_>,
        rel: TensorView<'_>,
        sink: TensorView<'_>,
        out: TensorView<'_>,
        step: &Buffer,
        scale: f32,
        window: u32,
    ) -> Result<(), GoldyError> {
        let q_heads = q.shape().dim(0)?;
        self.relative_attention
            .record(
                scheme,
                "relative_attention",
                q,
                key_cache,
                value_cache,
                rel,
                sink,
                out,
                step,
                scale,
                window,
            )?
            .groups([q_heads, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_relative_attention_partial(
        &self,
        scheme: &mut Scheme,
        q: TensorView<'_>,
        key_cache: TensorView<'_>,
        value_cache: TensorView<'_>,
        rel: TensorView<'_>,
        partial: TensorView<'_>,
        step: &Buffer,
        scale: f32,
        window: u32,
    ) -> Result<(), GoldyError> {
        let q_heads = q.shape().dim(0)?;
        let splits = partial.shape().dim(1)?;
        self.relative_attention_partial
            .record(
                scheme,
                "relative_attention_partial",
                q,
                key_cache,
                value_cache,
                rel,
                partial,
                step,
                scale,
                window,
            )?
            .groups([q_heads * splits, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_relative_attention_combine(
        &self,
        scheme: &mut Scheme,
        partial: TensorView<'_>,
        sink: TensorView<'_>,
        out: TensorView<'_>,
        step: &Buffer,
        window: u32,
        capacity: u32,
    ) -> Result<(), GoldyError> {
        let q_heads = out.shape().dim(0)?;
        let splits = partial.shape().dim(1)?;
        let head = out.shape().dim(1)?;
        let node = self
            .relative_attention_combine
            .record(
                scheme,
                "relative_attention_combine",
                partial,
                sink,
                out,
                step,
                window,
                capacity,
            )?
            .groups([q_heads, 1, 1])
            .node();
        // Every split holds a defined (sum, max, weight) triple: unused splits store the
        // identity, so the combine is a fixed reduction over the split axis. The kernel
        // reads only the live prefix, and the identity adds nothing to it.
        let acc = partial.narrow(2, 0, head)?;
        let maxes = partial.narrow(2, head, 1)?;
        let weights = partial.narrow(2, head + 1, 1)?;
        let sink = sink.reshape(&[q_heads, 1, 1])?;
        // The kernel sums splits across lanes, so the sequential sums are not its order.
        self.tensors.recorder(scheme).describe(node, false, |rec| {
            let f = TensorDType::F32;
            let per_split = |len| TensorShape::from_dims(&[q_heads, splits, len]);
            let per_head = |len| TensorShape::from_dims(&[q_heads, 1, len]);
            let shift = rec.temporary(per_split(1)?, f)?;
            let weighted = rec.temporary(per_split(1)?, f)?;
            let scaled = rec.temporary(per_split(head)?, f)?;
            let numer = rec.temporary(per_head(head)?, f)?;
            let top = rec.temporary(per_head(1)?, f)?;
            let denom = rec.temporary(per_head(1)?, f)?;
            let sink_weight = rec.temporary(per_head(1)?, f)?;
            rec.max_reduce_into("combine_max", maxes, 1, top)?;
            rec.max_into("combine_sink_max", top, sink, top)?;
            rec.sub_into("combine_shift", maxes, top, shift)?;
            rec.exp_into("combine_scale", shift, shift)?;
            rec.mul_into("combine_scaled", acc, shift, scaled)?;
            rec.sum_into("combine_numer", scaled, 1, numer)?;
            rec.mul_into("combine_weighted", weights, shift, weighted)?;
            rec.sum_into("combine_denom", weighted, 1, denom)?;
            rec.sub_into("combine_sink_shift", sink, top, sink_weight)?;
            rec.exp_into("combine_sink_scale", sink_weight, sink_weight)?;
            rec.add_into("combine_norm", denom, sink_weight, denom)?;
            rec.div_into(
                "combine_out",
                numer.reshape(&[q_heads, head])?,
                denom.reshape(&[q_heads, 1])?,
                out,
            )
        })
    }

    pub(crate) fn record_moe_topk(
        &self,
        scheme: &mut Scheme,
        logits: TensorView<'_>,
        bias: TensorView<'_>,
        ids: TensorView<'_>,
        weights: TensorView<'_>,
        route_scale: f32,
    ) -> Result<(), GoldyError> {
        self.moe_topk
            .record(scheme, "moe_topk", logits, bias, ids, weights, route_scale)?
            .groups([1, 1, 1]);
        Ok(())
    }

    pub(crate) fn record_depth_store(
        &self,
        scheme: &mut Scheme,
        src: TensorView<'_>,
        tape: TensorView<'_>,
        slot: u32,
    ) -> Result<(), GoldyError> {
        let node = self
            .depth_store
            .record(scheme, "depth_store", src, tape, slot)?
            .over_tensor(&src)
            .node();
        if slot < tape.shape().dim(0)? {
            let dst = tape.narrow(0, slot, 1)?.reshape(src.shape().dims())?;
            self.tensors
                .recorder(scheme)
                .describe(node, true, |rec| rec.copy("depth_store", src, dst))?;
        }
        Ok(())
    }

    pub(crate) fn record_depth_copy_rows(
        &self,
        scheme: &mut Scheme,
        src: TensorView<'_>,
        dst: TensorView<'_>,
        src_slot: u32,
        n: u32,
    ) -> Result<(), GoldyError> {
        let hidden = src.shape().dim(1)?;
        let node = self
            .depth_copy_rows
            .record(scheme, "depth_copy", src, dst, src_slot, n)?
            .over_1d(n.saturating_mul(hidden).max(1))
            .node();
        if n > 0 && src_slot.saturating_add(n) <= src.shape().dim(0)? && n <= dst.shape().dim(0)? {
            let src_rows = src.narrow(0, src_slot, n)?;
            let dst_rows = dst.narrow(0, 0, n)?;
            self.tensors
                .recorder(scheme)
                .describe(node, true, |rec| rec.copy("depth_copy", src_rows, dst_rows))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_depth_mix(
        &self,
        scheme: &mut Scheme,
        blocks: TensorView<'_>,
        partial: TensorView<'_>,
        queries: TensorView<'_>,
        out: TensorView<'_>,
        n_blocks: u32,
        eps: f32,
        scale: f32,
    ) -> Result<(), GoldyError> {
        let n_queries = queries.shape().dim(0)?;
        if n_queries == 0 {
            return Err(GoldyError::Validation(
                "depth mix needs at least one query".into(),
            ));
        }
        if n_blocks + 1 > crate::depth::DEPTH_MAX_KEYS {
            return Err(GoldyError::Validation(
                "depth mix has more keys than DEPTH_MAX_KEYS".into(),
            ));
        }
        self.depth_mix
            .record(
                scheme,
                "depth_mix",
                blocks,
                partial,
                queries,
                out,
                n_blocks,
                eps,
                scale,
            )?
            .groups([n_queries, 1, 1]);
        Ok(())
    }

    pub(crate) fn record_zero(
        &self,
        scheme: &mut Scheme,
        label: &str,
        tensor: TensorView<'_>,
    ) -> Result<(), GoldyError> {
        self.tensors
            .recorder(scheme)
            .fill(label, tensor, TensorScalar::F32(0.0))
    }
}

/// Flash-decoding splits covering `seq_len` cached positions.
pub(crate) fn attention_splits(seq_len: u32) -> u32 {
    seq_len
        .div_ceil(ATTENTION_SPLIT)
        .max(1)
        .min(ATTENTION_MAX_SPLITS)
}

static CACHE: OnceLock<Mutex<Vec<(usize, Weak<Blocks>)>>> = OnceLock::new();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_splits_cap_a_long_context() {
        assert_eq!(attention_splits(8), 1);
        assert_eq!(attention_splits(64), 8);
        assert_eq!(attention_splits(256), 32);
        assert_eq!(attention_splits(8_192), 32);
    }

    use goldy::{Tensor, TensorDType, TensorShape};

    #[test]
    fn fused_unweighted_rmsnorm_uses_configured_eps() {
        let runtime = crate::gpu::create_runtime().expect("goldy runtime");
        let ctx = runtime.create_context().unwrap();
        let blocks = Blocks::prepare(&runtime).unwrap();
        let eps = 1.0e-2_f32;
        let x_host = [0.25_f32, -0.5, 0.75, 0.1];
        let x = Tensor::from_f32(&runtime, TensorShape::vector(4), &x_host).unwrap();
        let out = Tensor::zeros(&runtime, TensorShape::vector(4), TensorDType::F32).unwrap();
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(true);
        blocks
            .norm(&mut scheme, x.view(), None, out.view(), eps)
            .unwrap();
        let mut sub = scheme.submit().unwrap();
        let bytes = (&mut sub >> out.buffer()).take::<u8>().unwrap();
        let got: Vec<f32> = bytemuck::cast_slice(&bytes).to_vec();
        let mean = x_host
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            / x_host.len() as f64;
        let inv = 1.0 / (mean + f64::from(eps)).sqrt();
        for (i, v) in x_host.iter().enumerate() {
            let want = (f64::from(*v) * inv) as f32;
            let err = (got[i] - want).abs();
            let tol = 1e-5 + 1e-4 * want.abs();
            assert!(
                err <= tol,
                "unweighted fused [{i}] = {}, reference {want}, err {err}",
                got[i]
            );
        }
    }
}
