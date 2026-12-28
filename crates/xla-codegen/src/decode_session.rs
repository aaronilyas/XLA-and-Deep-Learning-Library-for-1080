//! Persistent prefix-cached, streaming autoregressive [`DecodeSession`] for
//! [`Transformer4BitEngine`].
//!
//! # Zero-Allocation Streaming Inference
//! - Allocates a single persistent FP16 KV-cache [`VramArena`] upfront at session creation
//!   (`n_layers * 2 * align256(max_kv_len * n_kv_heads * head_dim * 2)` bytes) — performing
//!   **zero** `cudaMalloc` / `cudaFree` calls during `prefill`, `step`, `truncate`, or
//!   `compact_suffix`.
//! - Automatically reuses the longest common prefix (LCP) of previously cached prompt/response
//!   tokens across multi-turn conversations, only running chunked causal prefill over the
//!   uncached delta via [`crate::ChunkedCausalAttnGqaF16KvKernel`].
//! - Runs the `1 x V` Q4 LM head **only** on the final token of a prefill and on each
//!   autoregressive decode step, returning exact raw-logit (`T = 1.0`) log-probability and
//!   Shannon entropy alongside each streamed token.

use std::time::Instant;

use xla_runtime::{BufferSlice, DeviceContext, VramArena, DEFAULT_ALIGN};

use crate::error::{CodegenError, Result};
use crate::transformer::Transformer4BitEngine;

const RNG_SEED_MIX: u64 = 0xA076_1D64_78BD_642F;

#[inline]
fn align_up_256(v: usize) -> usize {
    (v + (DEFAULT_ALIGN - 1)) & !(DEFAULT_ALIGN - 1)
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Token sampling configuration for [`DecodeSession::step`].
#[derive(Debug, Clone, PartialEq)]
pub struct SampleConfig {
    /// Softmax sampling temperature (`0.0` = deterministic greedy argmax).
    pub temperature: f32,
    /// Top-k candidate cutoff (`0` disables top-k filtering).
    pub top_k: usize,
    /// Nucleus top-p cumulative probability cutoff in `(0.0, 1.0]` (`1.0` disables top-p).
    pub top_p: f32,
    /// Min-p probability cutoff in `[0.0, 1.0]` (`0.0` disables min-p; when `> 0.0`, filters
    /// tokens whose softmax probability is `< min_p * max_prob`).
    pub min_p: f32,
    /// Repetition penalty (`1.0` disables; `> 1.0` penalizes previously seen tokens).
    pub repetition_penalty: f32,
    /// Token IDs that mark [`DecodeStepOutput::is_stop`] = `true` once sampled.
    pub stop_token_ids: Vec<u32>,
    /// Deterministic PRNG seed used to initialize sampling at the start of a turn.
    pub seed: u64,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 50,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            stop_token_ids: Vec::new(),
            seed: 42,
        }
    }
}

impl SampleConfig {
    /// Greedy decoding preset (`temperature = 0.0`).
    #[inline]
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            stop_token_ids: Vec::new(),
            seed: 0,
        }
    }

    /// Validates all sampling hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(CodegenError::InvalidConfig(format!(
                "SampleConfig temperature must be finite and >= 0.0, got {}",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(CodegenError::InvalidConfig(format!(
                "SampleConfig top_p must be finite and in (0.0, 1.0], got {}",
                self.top_p
            )));
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err(CodegenError::InvalidConfig(format!(
                "SampleConfig min_p must be finite and in [0.0, 1.0], got {}",
                self.min_p
            )));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(CodegenError::InvalidConfig(format!(
                "SampleConfig repetition_penalty must be finite and > 0.0, got {}",
                self.repetition_penalty
            )));
        }
        Ok(())
    }
}

/// Statistics returned by [`DecodeSession::prefill`] and [`DecodeSession::compact_suffix`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefillStats {
    /// Total tokens in the target prompt.
    pub prompt_tokens: usize,
    /// Number of prefix tokens reused directly from the persistent FP16 KV cache.
    pub reused_tokens: usize,
    /// Number of uncached delta tokens newly prefilled into the KV cache.
    pub prefilled_tokens: usize,
    /// Resulting active KV-cache length after prefill.
    pub kv_len: usize,
    /// Wall-clock prefill duration in milliseconds.
    pub prefill_ms: f64,
}

/// Output produced by a single [`DecodeSession::step`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeStepOutput {
    /// Sampled token ID.
    pub token_id: u32,
    /// Exact raw-logit (`T = 1.0`) `log_softmax(z)[token_id]` computed in FP64.
    pub logprob: f32,
    /// Exact raw-logit (`T = 1.0`) Shannon entropy `-sum_v p_v * ln(p_v)` computed in FP64.
    pub entropy: f32,
    /// `true` if `token_id` is contained in `sample_cfg.stop_token_ids`.
    pub is_stop: bool,
    /// Active materialized KV-cache length after this step.
    pub kv_len: usize,
}

/// Pure-CPU token sampler computing exact FP64 raw-logit (`T = 1.0`) `logprob` and Shannon
/// `entropy`, with optional `repetition_penalty`, `temperature`, `top_k`, `min_p`, and `top_p`.
///
/// Returns `(token_id, exact_raw_logprob, exact_raw_entropy)`.
pub fn sample_from_logits(
    raw_logits: &[f32],
    cached_tokens: &[u32],
    generated_history: &[u32],
    cfg: &SampleConfig,
    rng_state: &mut u64,
) -> (u32, f32, f32) {
    let v = raw_logits.len();
    debug_assert!(v > 0);

    // 1. Exact FP64 raw-logit (T = 1.0) log-normalizer and Shannon entropy:
    //    H = -sum p_i ln(p_i) = sum p_i * (log_norm - z_i) >= 0 (strictly non-negative terms).
    let mut raw_max = f64::NEG_INFINITY;
    for &z in raw_logits {
        let z64 = z as f64;
        if z64 > raw_max {
            raw_max = z64;
        }
    }
    let mut raw_sum_exp = 0.0f64;
    let mut weighted_z_shift = 0.0f64;
    for &z in raw_logits {
        let dz = (z as f64) - raw_max;
        let e = dz.exp();
        raw_sum_exp += e;
        weighted_z_shift += e * dz;
    }
    let log_sum_exp = raw_sum_exp.ln();
    let raw_log_norm = raw_max + log_sum_exp;
    // H = log_sum_exp - E_p[z - raw_max] (non-negative, cancellation-free)
    let raw_entropy = (log_sum_exp - weighted_z_shift / raw_sum_exp).max(0.0) as f32;

    // 2. Optional repetition penalty over deduplicated union of cached_tokens + generated_history
    let mut penalized: Vec<f32>;
    let work_logits: &[f32] = if (cfg.repetition_penalty - 1.0).abs() > 1e-6 {
        penalized = raw_logits.to_vec();
        let pen = cfg.repetition_penalty;
        let mut seen: Vec<u32> = Vec::with_capacity(cached_tokens.len() + generated_history.len());
        seen.extend_from_slice(cached_tokens);
        seen.extend_from_slice(generated_history);
        seen.sort_unstable();
        seen.dedup();
        for tok in seen {
            if let Some(slot) = penalized.get_mut(tok as usize) {
                if *slot > 0.0 {
                    *slot /= pen;
                } else {
                    *slot *= pen;
                }
            }
        }
        &penalized
    } else {
        raw_logits
    };

    // 3. Greedy path (`temperature == 0.0`)
    if cfg.temperature <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &z) in work_logits.iter().enumerate() {
            if z > best_val {
                best_val = z;
                best_idx = i;
            }
        }
        let lp = (raw_logits[best_idx] as f64 - raw_log_norm) as f32;
        return (best_idx as u32, lp, raw_entropy);
    }

    // 4. Temperature scaling + top-k + min-p + top-p sampling
    let inv_t = 1.0f64 / (cfg.temperature as f64);
    let mut max_scaled = f64::NEG_INFINITY;
    for &z in work_logits {
        let s = (z as f64) * inv_t;
        if s > max_scaled {
            max_scaled = s;
        }
    }

    let mut cands: Vec<(u32, f64)> = if cfg.top_k > 0 && cfg.top_k < v {
        let mut all: Vec<(u32, f64)> = work_logits
            .iter()
            .enumerate()
            .map(|(i, &z)| (i as u32, (z as f64) * inv_t))
            .collect();
        let k = cfg.top_k;
        all.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        all.truncate(k);
        all
    } else {
        let thresh = max_scaled - 20.0;
        let mut kept: Vec<(u32, f64)> = work_logits
            .iter()
            .enumerate()
            .filter_map(|(i, &z)| {
                let s = (z as f64) * inv_t;
                if s >= thresh {
                    Some((i as u32, s))
                } else {
                    None
                }
            })
            .collect();
        if kept.is_empty() {
            kept.push((0, max_scaled));
        }
        kept
    };

    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let top_s = cands[0].1;
    let mut probs: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
    let mut sum_p = 0.0f64;
    for &(id, s) in &cands {
        let p = (s - top_s).exp();
        sum_p += p;
        probs.push((id, p));
    }

    // Min-p filtering: keep tokens with softmax_prob >= min_p * max_prob.
    // Because `probs` is sorted descending with `probs[0].1 == 1.0` (unnormalized max),
    // `(p / sum_p) >= min_p * (probs[0].1 / sum_p)` is algebraically identical to
    // `p >= min_p * probs[0].1`.
    if cfg.min_p > 0.0 {
        let min_p_thresh = (cfg.min_p as f64) * probs[0].1;
        let mut keep_n = 0usize;
        for &(_, p) in &probs {
            if p >= min_p_thresh {
                keep_n += 1;
            } else {
                break;
            }
        }
        probs.truncate(keep_n.max(1));
        sum_p = probs.iter().map(|&(_, p)| p).sum();
    }

    // Nucleus top-p filtering
    if cfg.top_p < 1.0 {
        let cutoff = (cfg.top_p as f64) * sum_p;
        let mut cum = 0.0f64;
        let mut keep_n = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep_n += 1;
            if cum >= cutoff {
                break;
            }
        }
        probs.truncate(keep_n.max(1));
        sum_p = probs.iter().map(|&(_, p)| p).sum();
    }

    let u = ((splitmix64_next(rng_state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let target = u * sum_p;
    let mut acc = 0.0f64;
    let mut chosen = probs.last().unwrap().0;
    for &(id, p) in &probs {
        acc += p;
        if acc >= target {
            chosen = id;
            break;
        }
    }
    let lp = (raw_logits[chosen as usize] as f64 - raw_log_norm) as f32;
    (chosen, lp, raw_entropy)
}

/// Persistent prefix-cached, streaming autoregressive decode session backed by a single upfront
/// FP16 KV-cache [`VramArena`].
pub struct DecodeSession {
    kv_arena: VramArena,
    k_caches: Vec<BufferSlice>,
    v_caches: Vec<BufferSlice>,
    kv_cache_bytes: usize,

    cached_tokens: Vec<u32>,
    kv_len: usize,
    max_kv_len: usize,
    pinned_prefix_len: usize,
    last_logits: Vec<f32>,
    has_last_logits: bool,
    pending_token: Option<u32>,
    rng_state: u64,
    rng_seeded_explicitly: bool,
    generated_history: Vec<u32>,

    // Architectural fingerprint verified against `engine.config()` on every call.
    n_layers: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    d_model: usize,
    qk_norm: bool,
}

impl DecodeSession {
    /// Allocates a persistent FP16 KV-cache [`VramArena`] sized for `max_kv_len` positions
    /// matching `engine`'s architecture.
    pub fn new(
        ctx: &DeviceContext,
        engine: &Transformer4BitEngine,
        max_kv_len: usize,
    ) -> Result<Self> {
        if max_kv_len == 0 {
            return Err(CodegenError::InvalidConfig(
                "DecodeSession::new requires max_kv_len > 0".into(),
            ));
        }
        let cfg = engine.config();
        let per_layer_bytes = max_kv_len
            .checked_mul(cfg.n_kv_heads)
            .and_then(|x| x.checked_mul(cfg.head_dim))
            .and_then(|x| x.checked_mul(2))
            .ok_or_else(|| CodegenError::InvalidConfig("DecodeSession KV layer byte overflow".into()))?;
        let aligned_layer_bytes = align_up_256(per_layer_bytes);
        let total_kv_bytes = cfg
            .n_layers
            .checked_mul(2)
            .and_then(|x| x.checked_mul(aligned_layer_bytes))
            .ok_or_else(|| CodegenError::InvalidConfig("DecodeSession KV total byte overflow".into()))?;

        let mut kv_arena = VramArena::new(ctx, total_kv_bytes)?;
        let mut k_caches = Vec::with_capacity(cfg.n_layers);
        let mut v_caches = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            k_caches.push(kv_arena.alloc_aligned(per_layer_bytes)?);
            v_caches.push(kv_arena.alloc_aligned(per_layer_bytes)?);
        }

        Ok(Self {
            kv_arena,
            k_caches,
            v_caches,
            kv_cache_bytes: total_kv_bytes,
            cached_tokens: Vec::with_capacity(max_kv_len),
            kv_len: 0,
            max_kv_len,
            pinned_prefix_len: 0,
            last_logits: vec![0.0f32; cfg.vocab_size],
            has_last_logits: false,
            pending_token: None,
            rng_state: RNG_SEED_MIX,
            rng_seeded_explicitly: false,
            generated_history: Vec::new(),
            n_layers: cfg.n_layers,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
            qk_norm: cfg.qk_norm,
        })
    }

    fn verify_engine(&self, engine: &Transformer4BitEngine) -> Result<()> {
        let cfg = engine.config();
        if cfg.n_layers != self.n_layers
            || cfg.n_heads != self.n_heads
            || cfg.n_kv_heads != self.n_kv_heads
            || cfg.head_dim != self.head_dim
            || cfg.vocab_size != self.vocab_size
            || cfg.d_model != self.d_model
            || cfg.qk_norm != self.qk_norm
        {
            return Err(CodegenError::InvalidConfig(format!(
                "DecodeSession architecture mismatch: session has (L={}, H={}, H_kv={}, D_h={}, V={}, D={}, qk_norm={}), engine has (L={}, H={}, H_kv={}, D_h={}, V={}, D={}, qk_norm={})",
                self.n_layers,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                self.vocab_size,
                self.d_model,
                self.qk_norm,
                cfg.n_layers,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                cfg.vocab_size,
                cfg.d_model,
                cfg.qk_norm,
            )));
        }
        Ok(())
    }

    /// Prefills `prompt_tokens` into the persistent KV cache with automatic LCP prefix reuse.
    ///
    /// - If `prompt_tokens` is a 100% cache hit (`lcp == prompt_tokens.len() == self.kv_len` and
    ///   `self.has_last_logits`), returns immediately with `prefilled_tokens = 0`.
    /// - Otherwise reuses `reuse = lcp.min(prompt_tokens.len().saturating_sub(1))` tokens and
    ///   prefills `delta = &prompt_tokens[reuse..]` in chunks of
    ///   `chunk_size.unwrap_or(engine.config().seq_len).clamp(1, engine.config().seq_len)`.
    /// - Runs the `1 x V` Q4 LM head **only** on the final token of the final chunk.
    pub fn prefill(
        &mut self,
        engine: &mut Transformer4BitEngine,
        ctx: &DeviceContext,
        prompt_tokens: &[u32],
        chunk_size: Option<usize>,
    ) -> Result<PrefillStats> {
        let t0 = Instant::now();
        self.verify_engine(engine)?;

        if prompt_tokens.is_empty() {
            return Err(CodegenError::InvalidLaunch(
                "DecodeSession::prefill requires non-empty prompt_tokens".into(),
            ));
        }
        if prompt_tokens.len() > self.max_kv_len {
            return Err(CodegenError::InvalidLaunch(format!(
                "DecodeSession::prefill prompt_tokens.len() ({}) exceeds max_kv_len ({})",
                prompt_tokens.len(),
                self.max_kv_len
            )));
        }
        let v_u32 = self.vocab_size as u32;
        if let Some(&bad) = prompt_tokens.iter().find(|&&id| id >= v_u32) {
            return Err(CodegenError::InvalidLaunch(format!(
                "DecodeSession::prefill token_id {bad} >= vocab_size {v_u32}"
            )));
        }

        // Clear any unmaterialized pending token from a previous turn; `cached_tokens[..kv_len]`
        // are the exact materialized KV positions.
        self.pending_token = None;
        self.generated_history.clear();

        let lcp = longest_common_prefix(&self.cached_tokens[..self.kv_len], prompt_tokens);

        // 100% cache hit: exact sequence already materialized AND last_logits are fresh.
        if lcp == prompt_tokens.len() && lcp == self.kv_len && self.has_last_logits {
            return Ok(PrefillStats {
                prompt_tokens: prompt_tokens.len(),
                reused_tokens: lcp,
                prefilled_tokens: 0,
                kv_len: self.kv_len,
                prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        // Reuse up to `prompt_tokens.len() - 1` so we always compute fresh `last_logits`
        // for the final prompt token.
        let reuse = lcp.min(prompt_tokens.len().saturating_sub(1));
        self.kv_len = reuse;
        self.cached_tokens.truncate(reuse);
        self.has_last_logits = false;

        let delta = &prompt_tokens[reuse..];
        let max_chunk = engine.config().seq_len.max(1);
        let eff_chunk = chunk_size.unwrap_or(max_chunk).clamp(1, max_chunk);

        let mut offset = 0usize;
        while offset < delta.len() {
            let cur_t = (delta.len() - offset).min(eff_chunk);
            let is_last = offset + cur_t == delta.len();
            let cur_pos = self.kv_len;
            let chunk_tokens = &delta[offset..offset + cur_t];

            engine.run_kv_forward_chunk(
                ctx,
                &self.kv_arena,
                &self.k_caches,
                &self.v_caches,
                chunk_tokens,
                cur_pos,
                self.max_kv_len,
                if is_last {
                    Some(&mut self.last_logits)
                } else {
                    None
                },
            )?;

            self.cached_tokens.extend_from_slice(chunk_tokens);
            self.kv_len += cur_t;
            offset += cur_t;
        }

        self.has_last_logits = true;

        Ok(PrefillStats {
            prompt_tokens: prompt_tokens.len(),
            reused_tokens: reuse,
            prefilled_tokens: delta.len(),
            kv_len: self.kv_len,
            prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Generates and streams the next token from the persistent KV-cached state.
    ///
    /// - If a previous non-stop token is pending, advances the KV cache by 1 token first
    ///   (erroring if `kv_len >= max_kv_len`) and updates `last_logits`.
    /// - Samples using `sample_cfg` (`repetition_penalty`, `temperature`, `top_k`, `min_p`,
    ///   `top_p`), computing exact raw-logit (`T = 1.0`) `logprob` and Shannon `entropy`.
    pub fn step(
        &mut self,
        engine: &mut Transformer4BitEngine,
        ctx: &DeviceContext,
        sample_cfg: &SampleConfig,
    ) -> Result<DecodeStepOutput> {
        self.verify_engine(engine)?;
        sample_cfg.validate()?;

        if !self.has_last_logits {
            return Err(CodegenError::InvalidLaunch(
                "DecodeSession::step called before prefill() (or after reset()/truncate())".into(),
            ));
        }

        if self.generated_history.is_empty() && !self.rng_seeded_explicitly {
            self.rng_state = sample_cfg.seed ^ RNG_SEED_MIX;
        }

        if let Some(tok) = self.pending_token.take() {
            if self.kv_len >= self.max_kv_len {
                self.pending_token = Some(tok);
                return Err(CodegenError::InvalidLaunch(format!(
                    "DecodeSession KV cache full: kv_len ({}) >= max_kv_len ({})",
                    self.kv_len, self.max_kv_len
                )));
            }
            let cur_pos = self.kv_len;
            let one_tok = [tok];
            engine.run_kv_forward_chunk(
                ctx,
                &self.kv_arena,
                &self.k_caches,
                &self.v_caches,
                &one_tok,
                cur_pos,
                self.max_kv_len,
                Some(&mut self.last_logits),
            )?;
            self.cached_tokens.push(tok);
            self.kv_len += 1;
        }

        let (token_id, logprob, entropy) = sample_from_logits(
            &self.last_logits,
            &self.cached_tokens[..self.kv_len],
            &self.generated_history,
            sample_cfg,
            &mut self.rng_state,
        );
        self.rng_seeded_explicitly = false;

        let is_stop = sample_cfg.stop_token_ids.contains(&token_id);
        self.generated_history.push(token_id);
        if !is_stop {
            self.pending_token = Some(token_id);
        }

        Ok(DecodeStepOutput {
            token_id,
            logprob,
            entropy,
            is_stop,
            kv_len: self.kv_len,
        })
    }

    /// Explicitly sets the deterministic sampling PRNG seed.
    #[inline]
    pub fn reset_seed(&mut self, seed: u64) {
        self.rng_state = seed ^ RNG_SEED_MIX;
        self.rng_seeded_explicitly = true;
    }

    /// Clears all cached token state, pinned prefix, logits, and pending token without freeing
    /// the underlying persistent KV-cache [`VramArena`].
    pub fn reset(&mut self) {
        self.cached_tokens.clear();
        self.kv_len = 0;
        self.pinned_prefix_len = 0;
        self.has_last_logits = false;
        self.pending_token = None;
        self.generated_history.clear();
        self.rng_seeded_explicitly = false;
    }

    /// Truncates the active KV cache to `new_len` tokens.
    ///
    /// Returns an error if `new_len > self.kv_len` or `new_len < self.pinned_prefix_len`.
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.kv_len {
            return Err(CodegenError::InvalidLaunch(format!(
                "DecodeSession::truncate new_len ({new_len}) exceeds current kv_len ({})",
                self.kv_len
            )));
        }
        if new_len < self.pinned_prefix_len {
            return Err(CodegenError::InvalidLaunch(format!(
                "DecodeSession::truncate new_len ({new_len}) is below pinned_prefix_len ({}); call set_pinned_prefix_len() or reset() first",
                self.pinned_prefix_len
            )));
        }
        if new_len < self.kv_len {
            self.cached_tokens.truncate(new_len);
            self.kv_len = new_len;
            self.has_last_logits = false;
        }
        self.pending_token = None;
        self.generated_history.clear();
        Ok(())
    }

    /// Marks the first `len` cached tokens as a pinned prefix preserved across `truncate` and
    /// `compact_suffix` (clamped to `max_kv_len`).
    #[inline]
    pub fn set_pinned_prefix_len(&mut self, len: usize) {
        self.pinned_prefix_len = len.min(self.max_kv_len);
    }

    /// Returns the currently configured pinned prefix length.
    #[inline]
    pub fn pinned_prefix_len(&self) -> usize {
        self.pinned_prefix_len
    }

    /// Preserves the pinned prefix `cached_tokens[..keep]` (`keep = pinned_prefix_len.min(kv_len)`),
    /// discards all suffix KV entries `[keep..kv_len)`, and prefills `new_tokens` immediately
    /// after position `keep` without recomputing the pinned prefix's KV cache.
    pub fn compact_suffix(
        &mut self,
        engine: &mut Transformer4BitEngine,
        ctx: &DeviceContext,
        new_tokens: &[u32],
        chunk_size: Option<usize>,
    ) -> Result<PrefillStats> {
        self.verify_engine(engine)?;
        let keep = self.pinned_prefix_len.min(self.kv_len);
        let total_len = keep.checked_add(new_tokens.len()).ok_or_else(|| {
            CodegenError::InvalidLaunch("DecodeSession::compact_suffix length overflow".into())
        })?;
        if total_len == 0 {
            return Err(CodegenError::InvalidLaunch(
                "DecodeSession::compact_suffix requires pinned_prefix_len > 0 or non-empty new_tokens".into(),
            ));
        }
        if total_len > self.max_kv_len {
            return Err(CodegenError::InvalidLaunch(format!(
                "DecodeSession::compact_suffix total length ({total_len} = pinned {keep} + suffix {}) exceeds max_kv_len ({})",
                new_tokens.len(),
                self.max_kv_len
            )));
        }
        let v_u32 = self.vocab_size as u32;
        if let Some(&bad) = new_tokens.iter().find(|&&id| id >= v_u32) {
            return Err(CodegenError::InvalidLaunch(format!(
                "DecodeSession::compact_suffix token_id {bad} >= vocab_size {v_u32}"
            )));
        }

        let mut full = Vec::with_capacity(total_len);
        full.extend_from_slice(&self.cached_tokens[..keep]);
        full.extend_from_slice(new_tokens);

        // Explicitly discard old suffix KV positions [keep..kv_len) so the pinned prefix is
        // reused cleanly and `new_tokens` is freshly prefilled at `[keep..keep+new_tokens.len())`.
        self.cached_tokens.truncate(keep);
        self.kv_len = keep;
        self.has_last_logits = false;
        self.pending_token = None;
        self.generated_history.clear();

        self.prefill(engine, ctx, &full, chunk_size)
    }

    /// Total persistent VRAM bytes allocated for this session's FP16 KV cache.
    #[inline]
    pub fn kv_cache_bytes(&self) -> usize {
        self.kv_cache_bytes
    }

    /// Number of materialized token positions currently stored in the KV cache.
    #[inline]
    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    /// Maximum KV-cache sequence length capacity of this session.
    #[inline]
    pub fn max_kv_len(&self) -> usize {
        self.max_kv_len
    }

    /// Slice of materialized token IDs currently stored in the KV cache (`len == kv_len()`).
    #[inline]
    pub fn cached_tokens(&self) -> &[u32] {
        &self.cached_tokens[..self.kv_len]
    }

    /// Returns `true` if `last_logits` holds fresh logits for the current KV frontier.
    #[inline]
    pub fn has_last_logits(&self) -> bool {
        self.has_last_logits
    }

    /// Returns the most recent `[vocab_size]` FP32 logits if available.
    #[inline]
    pub fn last_logits(&self) -> Option<&[f32]> {
        if self.has_last_logits {
            Some(&self.last_logits)
        } else {
            None
        }
    }
}

// ============================================================================
// Pure-CPU Unit Tests
// ============================================================================

#[cfg(test)]
pub mod cpu_tests {
    use super::*;

    #[test]
    fn sample_config_validation_rules() {
        SampleConfig::default().validate().unwrap();
        SampleConfig::greedy().validate().unwrap();

        let bad_temp = SampleConfig {
            temperature: -0.1,
            ..SampleConfig::default()
        };
        assert!(bad_temp.validate().is_err());

        let bad_top_p = SampleConfig {
            top_p: 0.0,
            ..SampleConfig::default()
        };
        assert!(bad_top_p.validate().is_err());

        let bad_min_p = SampleConfig {
            min_p: 1.1,
            ..SampleConfig::default()
        };
        assert!(bad_min_p.validate().is_err());

        let bad_rep = SampleConfig {
            repetition_penalty: 0.0,
            ..SampleConfig::default()
        };
        assert!(bad_rep.validate().is_err());
    }

    #[test]
    fn min_p_sampling_strictly_filters_low_prob_tokens_and_preserves_valid_ones() {
        // Construct logits at T=1.0:
        // tok 0: logit 0.0 -> exp(0) = 1.0 (max)
        // tok 1: logit -0.5 -> exp(-0.5) ~= 0.6065 (>= 0.25 * 1.0 -> KEPT)
        // tok 2: logit -2.0 -> exp(-2.0) ~= 0.1353 (<  0.25 * 1.0 -> FILTERED)
        // tok 3: logit -3.0 -> exp(-3.0) ~= 0.0498 (<  0.25 * 1.0 -> FILTERED)
        let logits = [0.0f32, -0.5, -2.0, -3.0];
        let cfg = SampleConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.25,
            repetition_penalty: 1.0,
            stop_token_ids: Vec::new(),
            seed: 123,
        };
        cfg.validate().unwrap();

        let mut rng_state = cfg.seed ^ RNG_SEED_MIX;
        let mut counts = [0usize; 4];
        for _ in 0..2000 {
            let (tok, lp, ent) = sample_from_logits(&logits, &[], &[], &cfg, &mut rng_state);
            assert!(tok <= 1, "min_p=0.25 must never sample token {tok}");
            counts[tok as usize] += 1;

            // Verify exact FP64 raw-logit logprob & entropy
            let z_sum: f64 = logits.iter().map(|&z| (z as f64).exp()).sum();
            let expected_lp = ((logits[tok as usize] as f64) - z_sum.ln()) as f32;
            assert!((lp - expected_lp).abs() < 1e-6);
            let expected_ent: f32 = logits
                .iter()
                .map(|&z| {
                    let p = (z as f64).exp() / z_sum;
                    -p * p.ln()
                })
                .sum::<f64>() as f32;
            assert!((ent - expected_ent).abs() < 1e-6);
        }
        // Both kept tokens should be sampled frequently
        assert!(counts[0] > 900 && counts[1] > 500, "counts={counts:?}");
        assert_eq!(counts[2], 0);
        assert_eq!(counts[3], 0);

        // Edge case: min_p = 1.0 keeps only the top-1 token (or exact ties)
        let cfg_strict = SampleConfig {
            min_p: 1.0,
            ..cfg
        };
        let mut rng2 = 77u64;
        for _ in 0..50 {
            let (tok, _, _) = sample_from_logits(&logits, &[], &[], &cfg_strict, &mut rng2);
            assert_eq!(tok, 0);
        }
    }

    #[test]
    fn greedy_repetition_penalty_and_deterministic_seeding() {
        let logits = [1.0f32, 2.0, 1.5, -1.0];
        let greedy = SampleConfig::greedy();
        let mut rng = 0u64;
        let (tok, lp, ent) = sample_from_logits(&logits, &[], &[], &greedy, &mut rng);
        assert_eq!(tok, 1);
        assert!(lp < 0.0 && ent > 0.0);

        // Repetition penalty on token 1 pushes token 2 above token 1 (2.0 / 2.0 = 1.0 < 1.5)
        let greedy_pen = SampleConfig {
            repetition_penalty: 2.0,
            ..SampleConfig::greedy()
        };
        let (tok_pen, lp_pen, _) = sample_from_logits(&logits, &[1], &[], &greedy_pen, &mut rng);
        assert_eq!(tok_pen, 2);
        // Returned logprob is ALWAYS raw-logit (T=1.0) even under repetition penalty
        let z_sum: f64 = logits.iter().map(|&z| (z as f64).exp()).sum();
        let exp_lp2 = (1.5f64 - z_sum.ln()) as f32;
        assert!((lp_pen - exp_lp2).abs() < 1e-6);

        // Deterministic reproducibility across identical seeds
        let sto = SampleConfig {
            temperature: 0.9,
            top_k: 4,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.1,
            stop_token_ids: Vec::new(),
            seed: 9999,
        };
        let mut r1 = sto.seed ^ RNG_SEED_MIX;
        let mut r2 = sto.seed ^ RNG_SEED_MIX;
        for _ in 0..100 {
            assert_eq!(
                sample_from_logits(&logits, &[0], &[3], &sto, &mut r1),
                sample_from_logits(&logits, &[0], &[3], &sto, &mut r2),
            );
        }
    }

    #[test]
    fn lcp_helper_edge_cases() {
        assert_eq!(longest_common_prefix(&[], &[]), 0);
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1, 2, 3]), 3);
        assert_eq!(longest_common_prefix(&[1, 2, 3, 4], &[1, 2, 9]), 2);
        assert_eq!(longest_common_prefix(&[5, 6], &[1, 2]), 0);
    }
}
