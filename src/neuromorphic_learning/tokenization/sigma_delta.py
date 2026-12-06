"""Sigma-Delta event-driven spatio-temporal tokenizer (WP3)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.evaluation.tokens import TokenizationOutput, TokenStatsAccumulator
from neuromorphic_learning.tokenization.base import BaseEventTokenizer


class SigmaDeltaTokenizer(BaseEventTokenizer):
    """Asynchronous innovation/residual-triggered Sigma-Delta event tokenizer.

    Maintains a leaky or pure-integrator input trace ``r_s`` and residual
    ``delta_s = r_s - z_hat_{m-1}`` (or soft-resetting accumulator), emitting a
    token whenever ``||delta_s||_p >= threshold`` (or any channel exceeds
    ``threshold`` under ``per_channel`` norm).

    Supports both:
    - ``mode="vectorized"``: fine micro-slice processing (e.g., ``step_us=500.0``)
      using sparse indexed event accumulation without dense 700-channel matmuls.
    - ``mode="event_by_event"``: exact unique-timestamp event-by-event reference.
    """

    def __init__(
        self,
        input_channels: int = 700,
        token_dim: int | None = None,
        threshold: float = 80.0,
        norm_type: str = "l1",
        tau_r_us: float | None = None,
        step_us: float = 500.0,
        reset_mode: str = "error_feedback",
        binary_output: bool = True,
        max_tokens: int | None = 256,
        learnable_proj: bool = False,
        mode: str = "vectorized",
    ) -> None:
        eff_dim = int(token_dim) if token_dim is not None else int(input_channels)
        super().__init__(
            input_channels=input_channels,
            token_dim=eff_dim,
            encoder_type="sigma_delta",
            is_graded=not bool(binary_output),
        )
        if norm_type not in ("l1", "l2", "linf", "per_channel"):
            raise ValueError(f"Unsupported norm_type '{norm_type}'")
        if reset_mode not in ("error_feedback", "soft_reset"):
            raise ValueError(f"Unsupported reset_mode '{reset_mode}'")
        if mode not in ("vectorized", "event_by_event"):
            raise ValueError(f"Unsupported mode '{mode}'")

        self.threshold = float(threshold)
        self.norm_type = str(norm_type)
        self.tau_r_us = float(tau_r_us) if tau_r_us is not None and math.isfinite(float(tau_r_us)) else None
        self.step_us = float(step_us)
        self.reset_mode = str(reset_mode)
        self.binary_output = bool(binary_output)
        self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self.learnable_proj = bool(learnable_proj)
        self.mode = str(mode)

        self.use_identity_proj = (self.token_dim == self.input_channels) and (not self.learnable_proj)
        if not self.use_identity_proj:
            # Event-indexed weight table W_in^T of shape (input_channels, token_dim)
            scale = 1.0 / math.sqrt(float(self.input_channels))
            weight = torch.randn(self.input_channels, self.token_dim) * scale
            if self.learnable_proj:
                self.weight_table = nn.Parameter(weight)
            else:
                self.register_buffer("weight_table", weight)

    def _compute_norm(self, delta: torch.Tensor) -> torch.Tensor:
        if self.norm_type == "l1":
            return delta.abs().sum(dim=-1)
        if self.norm_type == "l2":
            norm_val: torch.Tensor = torch.linalg.vector_norm(delta, ord=2, dim=-1)
            return norm_val
        # "linf" or "per_channel"
        return delta.abs().amax(dim=-1)

    def _quantize_emission(self, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(emitted_token, feedback_subtraction)`` for triggering samples."""
        if not self.binary_output:
            return delta, delta
        if self.norm_type == "per_channel":
            token = (delta >= self.threshold).to(delta.dtype)
            return token, token * self.threshold
        # Binary channel spike mask for population-norm triggers (L1/L2/Linf)
        token = (delta >= 1.0).to(delta.dtype)
        # Fallback if fractional projected weights are below 1.0
        empty_trig = token.sum(dim=-1) == 0
        if bool(empty_trig.any().item()):
            top_idx = delta.argmax(dim=-1)
            fallback = torch.zeros_like(token)
            fallback.scatter_(1, top_idx.unsqueeze(-1), 1.0)
            token = torch.where(empty_trig.unsqueeze(-1), fallback, token)
            fb = torch.where(empty_trig.unsqueeze(-1), delta, token)
        else:
            fb = token
        if self.reset_mode == "soft_reset":
            return token, delta
        return token, fb

    def estimate_step_ops(
        self,
        raw_event_counts: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> tuple[float, float]:
        mean_ev = float(raw_event_counts.to(torch.float64).mean().item()) if raw_event_counts.numel() > 0 else 0.0
        mean_tok = float(token_lengths.to(torch.float64).mean().item()) if token_lengths.numel() > 0 else 0.0
        if self.use_identity_proj:
            # 1 sparse channel accumulate per incoming event + residual feedback per emitted token
            ac_ops = mean_ev + mean_tok * float(self.token_dim) * 0.1
            mac_ops = 0.0 if self.tau_r_us is None else mean_tok * float(self.token_dim)
        else:
            # Binary input spike indexes weight_table row -> D_tok ACs per event (0 dense input MACs)
            ac_ops = mean_ev * float(self.token_dim)
            mac_ops = 0.0 if self.tau_r_us is None else mean_tok * float(self.token_dim)
        return ac_ops, mac_ops

    def _accumulate_step_inputs(
        self,
        t_us: torch.Tensor,
        x: torch.Tensor,
        p: torch.Tensor,
        counts: torch.Tensor,
        durs: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Scatter packed raw events into sparse micro-slices ``(B, S_max, D_tok)``."""
        bs = int(counts.shape[0])
        device = t_us.device
        step_us = max(1.0, self.step_us)

        max_dur = float(durs.max().item()) if durs.numel() > 0 else step_us
        n_steps = max(1, int(math.ceil(max_dur / step_us)) + 1)
        # Bound memory on extreme synthetic outliers while preserving normal SHD (<3000 steps)
        n_steps = min(n_steps, 4096)

        grid = torch.zeros((bs, n_steps, self.token_dim), dtype=torch.float32, device=device)
        if int(t_us.numel()) == 0:
            return grid, n_steps

        batch_ids = torch.repeat_interleave(torch.arange(bs, device=device, dtype=torch.long), counts)
        step_ids = torch.floor(t_us.to(torch.float64) / step_us).to(torch.long).clamp(min=0, max=n_steps - 1)
        vals = p.to(torch.float32)

        if self.use_identity_proj:
            flat_idx = (batch_ids * n_steps + step_ids) * self.token_dim + x.to(torch.long)
            grid.view(-1).index_add_(0, flat_idx, vals)
        else:
            # Sparse indexed lookup: only touches active event rows of weight_table
            w_rows = self.weight_table[x.to(torch.long)] * vals.unsqueeze(-1)
            flat_step = batch_ids * n_steps + step_ids
            grid.view(bs * n_steps, self.token_dim).index_add_(0, flat_step, w_rows)

        return grid, n_steps

    def _forward_vectorized_l1_fast(
        self,
        grid: torch.Tensor,
        n_steps: int,
        counts: torch.Tensor,
        durs: torch.Tensor,
        cap: int,
    ) -> TokenizationOutput:
        """Exact fast L1 error-feedback path for non-negative pure integration."""
        bs = int(grid.shape[0])
        device = grid.device
        r_all = torch.cumsum(grid, dim=1)  # (B, S, D)
        r_sum = r_all.sum(dim=-1)  # (B, S) monotonic non-decreasing

        tokens_buf = torch.zeros((bs, cap, self.token_dim), dtype=grid.dtype, device=device)
        ts_buf = torch.zeros((bs, cap), dtype=torch.float64, device=device)
        lengths_out = torch.zeros((bs,), dtype=torch.long, device=device)
        z_hat = torch.zeros((bs, self.token_dim), dtype=grid.dtype, device=device)
        min_s = torch.zeros((bs,), dtype=torch.long, device=device)
        b_idx = torch.arange(bs, device=device)

        for k in range(cap):
            target_sum = z_hat.sum(dim=-1, keepdim=True) + self.threshold
            s_hit = torch.searchsorted(r_sum, target_sum, right=False).squeeze(-1)
            s_hit = torch.maximum(s_hit, min_s)
            valid = s_hit < n_steps
            if not bool(valid.any().item()):
                break
            s_safe = s_hit.clamp(max=n_steps - 1)
            delta = r_all[b_idx, s_safe, :] - z_hat
            valid = valid & (delta.abs().sum(dim=-1) >= self.threshold)
            if not bool(valid.any().item()):
                break

            em, fb = self._quantize_emission(delta)
            v_mask = valid.unsqueeze(-1).to(grid.dtype)
            tokens_buf[:, k, :] = em * v_mask
            ts_buf[:, k] = (s_safe + 1).to(torch.float64) * self.step_us * valid.to(torch.float64)
            lengths_out = lengths_out + valid.to(torch.long)
            if self.reset_mode == "error_feedback":
                z_hat = z_hat + fb * v_mask
            else:
                z_hat = torch.where(valid.unsqueeze(-1), r_all[b_idx, s_safe, :], z_hat)
            min_s = torch.where(valid, s_safe + 1, torch.full_like(min_s, n_steps))

        actual_k_max = max(1, int(lengths_out.max().item()))
        return self._finalize_output(
            tokens=tokens_buf[:, :actual_k_max],
            token_lengths=lengths_out,
            token_timestamps_us=ts_buf[:, :actual_k_max],
            raw_event_counts=counts,
            durations_us=durs,
            max_possible_tokens=n_steps,
            max_tokens=cap,
            metadata={
                "mode": "vectorized",
                "step_us": self.step_us,
                "threshold": self.threshold,
                "norm_type": self.norm_type,
                "tau_r_us": self.tau_r_us,
                "reset_mode": self.reset_mode,
                "binary_output": self.binary_output,
            },
        )

    def _forward_vectorized(
        self,
        t_us: torch.Tensor,
        x: torch.Tensor,
        p: torch.Tensor,
        counts: torch.Tensor,
        durs: torch.Tensor,
        max_tokens: int | None,
    ) -> TokenizationOutput:
        bs = int(counts.shape[0])
        device = t_us.device
        grid, n_steps = self._accumulate_step_inputs(t_us, x, p, counts, durs)

        cap = max_tokens if max_tokens is not None else (self.max_tokens or n_steps)
        cap = max(1, int(cap))

        if (
            self.tau_r_us is None
            and self.norm_type == "l1"
            and self.use_identity_proj
            and bool((p >= 0).all().item())
        ):
            return self._forward_vectorized_l1_fast(grid, n_steps, counts, durs, cap)

        tokens_out = torch.zeros((bs, cap, self.token_dim), dtype=torch.float32, device=device)
        ts_out = torch.zeros((bs, cap), dtype=torch.float64, device=device)
        lengths_out = torch.zeros((bs,), dtype=torch.long, device=device)

        r_state = torch.zeros((bs, self.token_dim), dtype=torch.float32, device=device)
        z_hat = torch.zeros((bs, self.token_dim), dtype=torch.float32, device=device)
        decay = math.exp(-self.step_us / self.tau_r_us) if self.tau_r_us is not None else 1.0

        # Active step mask skips completely empty slices across the batch
        step_has_events = grid.abs().sum(dim=(0, 2)) > 0
        active_steps = torch.nonzero(step_has_events, as_tuple=False).reshape(-1).tolist()

        batch_range = torch.arange(bs, device=device)
        prev_s = -1
        for s in active_steps:
            gap = s - prev_s
            if decay != 1.0 and gap > 0:
                step_decay = decay**gap
                r_state = r_state * step_decay
                if self.reset_mode == "soft_reset":
                    z_hat = z_hat * step_decay
            prev_s = s

            r_state = r_state + grid[:, s, :]
            delta = r_state - z_hat if self.reset_mode == "error_feedback" else r_state
            norms = self._compute_norm(delta)
            trig = (norms >= self.threshold) & (lengths_out < cap)
            if bool(trig.any().item()):
                trig_idx = batch_range[trig]
                emitted, fb = self._quantize_emission(delta[trig_idx])
                slot = lengths_out[trig_idx]
                tokens_out[trig_idx, slot] = emitted
                ts_out[trig_idx, slot] = float((s + 1) * self.step_us)
                lengths_out[trig_idx] = slot + 1
                if self.reset_mode == "error_feedback":
                    z_hat[trig_idx] = z_hat[trig_idx] + fb
                else:
                    r_state[trig_idx] = r_state[trig_idx] - fb

        actual_k_max = max(1, int(lengths_out.max().item()))
        return self._finalize_output(
            tokens=tokens_out[:, :actual_k_max],
            token_lengths=lengths_out,
            token_timestamps_us=ts_out[:, :actual_k_max],
            raw_event_counts=counts,
            durations_us=durs,
            max_possible_tokens=n_steps,
            max_tokens=cap,
            metadata={
                "mode": "vectorized",
                "step_us": self.step_us,
                "threshold": self.threshold,
                "norm_type": self.norm_type,
                "tau_r_us": self.tau_r_us,
                "reset_mode": self.reset_mode,
                "binary_output": self.binary_output,
            },
        )

    def _forward_event_by_event(
        self,
        t_us: torch.Tensor,
        x: torch.Tensor,
        p: torch.Tensor,
        counts: torch.Tensor,
        durs: torch.Tensor,
        max_tokens: int | None,
    ) -> TokenizationOutput:
        bs = int(counts.shape[0])
        device = t_us.device
        cap = max_tokens if max_tokens is not None else (self.max_tokens or 256)
        cap = max(1, int(cap))

        sample_tokens: list[list[torch.Tensor]] = []
        sample_ts: list[list[float]] = []
        lengths = torch.zeros((bs,), dtype=torch.long, device=device)

        offset = 0
        counts_list = counts.detach().cpu().tolist()
        max_unique_groups = 1

        for b in range(bs):
            n_ev = int(counts_list[b])
            if n_ev == 0:
                sample_tokens.append([])
                sample_ts.append([])
                continue

            t_b = t_us[offset : offset + n_ev].to(torch.float64)
            x_b = x[offset : offset + n_ev].to(torch.long)
            p_b = p[offset : offset + n_ev].to(torch.float32)
            offset += n_ev

            unique_ts, inverse_idx = torch.unique_consecutive(t_b, return_inverse=True)
            n_groups = int(unique_ts.shape[0])
            max_unique_groups = max(max_unique_groups, n_groups)

            r_state = torch.zeros((self.token_dim,), dtype=torch.float32, device=device)
            z_hat = torch.zeros((self.token_dim,), dtype=torch.float32, device=device)
            toks_b: list[torch.Tensor] = []
            ts_b: list[float] = []
            prev_t = float(unique_ts[0].item())

            for g in range(n_groups):
                cur_t = float(unique_ts[g].item())
                dt = max(0.0, cur_t - prev_t)
                if self.tau_r_us is not None and dt > 0.0:
                    r_state = r_state * math.exp(-dt / self.tau_r_us)
                prev_t = cur_t

                mask = inverse_idx == g
                xg = x_b[mask]
                pg = p_b[mask]
                if self.use_identity_proj:
                    r_state.index_add_(0, xg, pg)
                else:
                    r_state = r_state + (self.weight_table[xg] * pg.unsqueeze(-1)).sum(dim=0)

                delta = (r_state - z_hat) if self.reset_mode == "error_feedback" else r_state
                norm_val = float(self._compute_norm(delta.unsqueeze(0)).item())
                if norm_val >= self.threshold and len(toks_b) < cap:
                    emitted, fb = self._quantize_emission(delta.unsqueeze(0))
                    toks_b.append(emitted.squeeze(0))
                    ts_b.append(cur_t)
                    if self.reset_mode == "error_feedback":
                        z_hat = z_hat + fb.squeeze(0)
                    else:
                        r_state = r_state - fb.squeeze(0)

            sample_tokens.append(toks_b)
            sample_ts.append(ts_b)
            lengths[b] = len(toks_b)

        k_max = max(1, int(lengths.max().item()))
        tokens_out = torch.zeros((bs, k_max, self.token_dim), dtype=torch.float32, device=device)
        ts_out = torch.zeros((bs, k_max), dtype=torch.float64, device=device)
        for b in range(bs):
            k = len(sample_tokens[b])
            if k > 0:
                tokens_out[b, :k] = torch.stack(sample_tokens[b], dim=0)
                ts_out[b, :k] = torch.tensor(sample_ts[b], dtype=torch.float64, device=device)

        return self._finalize_output(
            tokens=tokens_out,
            token_lengths=lengths,
            token_timestamps_us=ts_out,
            raw_event_counts=counts,
            durations_us=durs,
            max_possible_tokens=max_unique_groups,
            max_tokens=cap,
            metadata={
                "mode": "event_by_event",
                "threshold": self.threshold,
                "norm_type": self.norm_type,
                "tau_r_us": self.tau_r_us,
                "reset_mode": self.reset_mode,
                "binary_output": self.binary_output,
            },
        )

    def forward(
        self,
        events: torch.Tensor | RawEventBatch,
        event_counts: torch.Tensor | None = None,
        durations_us: torch.Tensor | None = None,
        *,
        max_tokens: int | None = None,
    ) -> TokenizationOutput:
        t_us, x, p, counts, durs = self._unpack_inputs(events, event_counts, durations_us)
        if self.mode == "event_by_event":
            return self._forward_event_by_event(t_us, x, p, counts, durs, max_tokens=max_tokens)
        return self._forward_vectorized(t_us, x, p, counts, durs, max_tokens=max_tokens)


@torch.no_grad()
def calibrate_sigma_delta_threshold(
    val_dataloader: Any,
    target_tokens: float,
    input_channels: int = 700,
    token_dim: int | None = None,
    norm_type: str = "l1",
    tau_r_us: float | None = None,
    step_us: float = 500.0,
    reset_mode: str = "error_feedback",
    binary_output: bool = True,
    max_tokens: int = 256,
    device: str = "cuda",
    tolerance_frac: float = 0.05,
    max_iters: int = 18,
    low_thresh: float = 5.0,
    high_thresh: float = 2000.0,
) -> dict[str, Any]:
    """Calibrate Sigma-Delta threshold strictly on validation batches via binary search."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    cached_batches = [b.to(dev) if isinstance(b, RawEventBatch) else b for b in val_dataloader]

    def _eval_thresh(theta: float) -> dict[str, Any]:
        tok = SigmaDeltaTokenizer(
            input_channels=input_channels,
            token_dim=token_dim,
            threshold=theta,
            norm_type=norm_type,
            tau_r_us=tau_r_us,
            step_us=step_us,
            reset_mode=reset_mode,
            binary_output=binary_output,
            max_tokens=max_tokens,
        ).to(dev)
        acc = TokenStatsAccumulator(encoder_type="sigma_delta")
        for b in cached_batches:
            acc.update(tok(b))
        return acc.compute()

    lo, hi = float(low_thresh), float(high_thresh)
    best_theta = lo
    best_stats = _eval_thresh(lo)
    best_err = abs(best_stats["mean_tokens_per_sample"] - target_tokens)

    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        stats = _eval_thresh(mid)
        mean_k = float(stats["mean_tokens_per_sample"])
        err = abs(mean_k - target_tokens)
        if err < best_err:
            best_err = err
            best_theta = mid
            best_stats = stats
        if err <= target_tokens * tolerance_frac:
            break
        # Monotonic decreasing: higher threshold -> fewer tokens
        if mean_k > target_tokens:
            lo = mid
        else:
            hi = mid

    dist = best_stats["token_count_distribution"]
    return {
        "target_token_budget": float(target_tokens),
        "calibrated_threshold": float(best_theta),
        "actual_mean_tokens": float(dist["mean"]),
        "median_tokens": float(dist["median"]),
        "std_tokens": float(dist["std"]),
        "p95_tokens": float(dist["p95"]),
        "min_tokens": int(dist["min"]),
        "max_tokens": int(dist["max"]),
        "relative_error": float(abs(dist["mean"] - target_tokens) / max(1.0, target_tokens)),
        "calibration_split": "validation_only",
    }
