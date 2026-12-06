"""WP1.1 tests for static GradedQuantizer calibration, checkpoint persistence, and CPU/CUDA parity."""

from __future__ import annotations

import copy
import faulthandler
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from neuromorphic_learning.data.base import RawEventBatch, sparse_event_collate
from neuromorphic_learning.evaluation.phase4.checkpoint_validation import (
    calibrate_and_save_checkpoint,
    load_and_verify_checkpoint,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import VariableDtSpikingSSM
from neuromorphic_learning.tokenization.graded import (
    GradedQuantizer,
    GradedSpikeTokenizer,
    calibrate_graded_quantizers,
    has_calibrated_graded_quantizers,
    iter_graded_quantizers,
)
from neuromorphic_learning.tokenization.sigma_delta import SigmaDeltaTokenizer


def _make_synthetic_raw_dataset(
    n_samples: int,
    *,
    amplitude_scale: float = 1.0,
    seed: int = 0,
) -> list[tuple[dict[str, object], int]]:
    rng = torch.Generator().manual_seed(seed)
    items: list[tuple[dict[str, object], int]] = []
    for idx in range(n_samples):
        n_ev = 24
        t_us = torch.sort(torch.randint(500, 25000, (n_ev,), generator=rng)).values.numpy()
        x = torch.randint(0, 16, (n_ev,), generator=rng).numpy()
        p = (torch.ones(n_ev, dtype=torch.float32) * float(amplitude_scale)).numpy()
        items.append(({"t_us": t_us, "x": x, "p": p, "duration_us": 26000.0}, idx % 4))
    return items


class TestWP11StaticGradedQuantizer(unittest.TestCase):
    """Comprehensive tests for WP1.1 static GradedQuantizer scales in FP32 eval."""

    def _build_graded_pipeline(
        self,
        *,
        seed: int = 42,
        input_channels: int = 16,
        d_model: int = 16,
        num_classes: int = 4,
        qat_enabled: bool = True,
    ) -> tuple[GradedSpikeTokenizer, VariableDtSpikingSSM]:
        torch.manual_seed(seed)
        base_tok = SigmaDeltaTokenizer(
            input_channels=input_channels,
            token_dim=input_channels,
            threshold=3.0,
            norm_type="l1",
            reset_mode="soft_reset",
            step_us=500.0,
            binary_output=False,
            max_tokens=64,
        )
        tok = GradedSpikeTokenizer(
            base_tokenizer=base_tok,
            payload_bits=8,
            symmetric=True,
            qat_enabled=True,
        )
        model = VariableDtSpikingSSM(
            input_dim=input_channels,
            d_model=d_model,
            num_classes=num_classes,
            state_dim=8,
            num_layers=2,
            dropout=0.0,
            discretization="dirac",
            spiking_mode="parallel_no_reset",
            output_mode="graded_8bit",
            qat_enabled=qat_enabled,
        )
        return tok, model

    def test_c1_calibration_validation_only_reproducible_batch_independent_and_preserves_weights(
        self,
    ) -> None:
        val_items = _make_synthetic_raw_dataset(8, amplitude_scale=1.0, seed=10)
        test_items = _make_synthetic_raw_dataset(4, amplitude_scale=40.0, seed=99)

        def _make_loader(items: list[tuple[dict[str, object], int]], bs: int, shuffle: bool = False) -> torch.utils.data.DataLoader[RawEventBatch]:
            return torch.utils.data.DataLoader(
                items,  # type: ignore[arg-type]
                batch_size=bs,
                shuffle=shuffle,
                num_workers=0,
                collate_fn=lambda b: sparse_event_collate(b, num_channels=16),
            )

        def _cal_with_loader(
            bs: int, shuffle: bool = False, *, qat_enabled: bool = False
        ) -> tuple[dict[str, dict[str, object]], dict[str, torch.Tensor]]:
            tok, model = self._build_graded_pipeline(seed=42, qat_enabled=qat_enabled)
            before_params = {k: v.detach().clone() for k, v in model.named_parameters()}
            loader = _make_loader(val_items, bs=bs, shuffle=shuffle)

            def _fwd(batch: RawEventBatch) -> torch.Tensor:
                to = tok(batch, max_tokens=64)
                sl = to.token_lengths.clamp(min=1, max=max(1, int(to.tokens.shape[1])))
                return model.forward_with_stats(
                    to.tokens,
                    lengths=sl,
                    timestamps_us=to.token_timestamps_us,
                    durations_us=to.sample_durations_us,
                ).logits

            stats = calibrate_graded_quantizers((tok, model), loader, _fwd, require_static_eval=True)
            for k, p in model.named_parameters():
                self.assertTrue(torch.equal(before_params[k], p.detach()), f"Calibration altered param {k}")
            return stats, {k: v.detach().clone() for k, v in model.state_dict().items()}

        # Without per-batch 16-bit state fake-quant, calibration is batch-partitioning invariant to float32 tolerance
        stats_bs4, _ = _cal_with_loader(bs=4, shuffle=False, qat_enabled=False)
        stats_bs4_repeat, _ = _cal_with_loader(bs=4, shuffle=False, qat_enabled=False)
        stats_bs1, _ = _cal_with_loader(bs=1, shuffle=False, qat_enabled=False)
        stats_bs3_shuf, _ = _cal_with_loader(bs=3, shuffle=True, qat_enabled=False)

        self.assertEqual(len(stats_bs4), 3)
        for q_name, entry in stats_bs4.items():
            amax = float(entry["static_amax"])  # type: ignore[arg-type]
            self.assertTrue(torch.isfinite(torch.tensor(amax)))
            self.assertGreater(amax, 0.0)
            self.assertEqual(amax, float(stats_bs4_repeat[q_name]["static_amax"]))  # type: ignore[arg-type]
            self.assertAlmostEqual(amax, float(stats_bs1[q_name]["static_amax"]), places=5)  # type: ignore[arg-type]
            self.assertAlmostEqual(amax, float(stats_bs3_shuf[q_name]["static_amax"]), places=5)  # type: ignore[arg-type]

        # With QAT enabled (16-bit ste_complex_fake_quant on states), tokenizer is exact and backbone is within 1e-3
        qat_bs4, _ = _cal_with_loader(bs=4, shuffle=False, qat_enabled=True)
        qat_bs4_repeat, _ = _cal_with_loader(bs=4, shuffle=False, qat_enabled=True)
        qat_bs1, _ = _cal_with_loader(bs=1, shuffle=False, qat_enabled=True)
        self.assertEqual(qat_bs4["module_0.quantizer"]["static_amax"], qat_bs1["module_0.quantizer"]["static_amax"])
        for q_name, entry in qat_bs4.items():
            amax_q = float(entry["static_amax"])  # type: ignore[arg-type]
            self.assertEqual(amax_q, float(qat_bs4_repeat[q_name]["static_amax"]))  # type: ignore[arg-type]
            self.assertAlmostEqual(amax_q, float(qat_bs1[q_name]["static_amax"]), places=3)  # type: ignore[arg-type]

        # Test split outlier must never enter calibration when calibrating on validation split only
        tok_v, _ = self._build_graded_pipeline(seed=42)
        val_loader = _make_loader(val_items, bs=4)
        calibrate_graded_quantizers(tok_v, val_loader, lambda b: tok_v(b, max_tokens=64))
        tok_amax_val_only = float(tok_v.quantizer.static_amax.item())

        test_loader = _make_loader(test_items, bs=4)
        tok_v.eval()
        with torch.no_grad():
            for tb in test_loader:
                out_t = tok_v(tb, max_tokens=64)
                # Static clamp keeps quantized test activations bounded by validation-calibrated static_amax
                self.assertLessEqual(float(out_t.tokens.abs().max().item()), tok_amax_val_only + 1e-5)
        self.assertEqual(float(tok_v.quantizer.static_amax.item()), tok_amax_val_only)

    def test_c2_train_dynamic_vs_eval_static_and_uncalibrated_error(self) -> None:
        # Strict uncalibrated eval error (including all-zero tensor)
        q_strict = GradedQuantizer(bits=8, symmetric=True, require_static_eval=True).eval()
        with self.assertRaises(RuntimeError):
            q_strict(torch.tensor([[0.0, 1.0, -2.0]]))
        with self.assertRaises(RuntimeError):
            q_strict(torch.zeros((1, 4)))

        # Calibrate on small range [-2.0, 2.0]
        q = GradedQuantizer(bits=8, symmetric=True)
        q.eval()
        q.begin_calibration()
        q(torch.tensor([[0.0, 1.5, -2.0, 0.0]]))
        q.end_calibration()
        q.set_require_static_eval(True)
        self.assertTrue(q.is_calibrated)
        self.assertAlmostEqual(float(q.static_amax.item()), 2.0, places=6)

        # Eval mode must use static_amax=2.0 (clamping 50.0 -> 2.0) and never overwrite static_amax
        x_outlier = torch.tensor([[0.0, 50.0, -50.0, 1.0]], requires_grad=True)
        y_eval_1 = q(x_outlier)
        y_eval_2 = q(x_outlier)
        y_eval_scaled = q(x_outlier * 3.0)
        self.assertAlmostEqual(float(y_eval_1[0, 1].item()), 2.0, places=5)
        self.assertAlmostEqual(float(y_eval_1[0, 2].item()), -2.0, places=5)
        self.assertEqual(float(y_eval_1[0, 0].item()), 0.0)
        self.assertTrue(torch.equal(y_eval_1.detach(), y_eval_2.detach()))
        self.assertAlmostEqual(float(y_eval_scaled[0, 1].item()), 2.0, places=5)
        self.assertAlmostEqual(float(y_eval_scaled[0, 2].item()), -2.0, places=5)
        self.assertAlmostEqual(float(q.static_amax.item()), 2.0, places=6)

        # Training mode must still use dynamic per-batch amax and STE gradient flow
        q.train()
        y_train = q(x_outlier)
        self.assertAlmostEqual(float(y_train[0, 1].item()), 50.0, places=4)
        y_train.sum().backward()
        self.assertIsNotNone(x_outlier.grad)
        self.assertTrue(torch.allclose(x_outlier.grad, torch.ones_like(x_outlier)))
        self.assertAlmostEqual(float(q.static_amax.item()), 2.0, places=6)

        # Asymmetric static calibration path
        q_asym = GradedQuantizer(bits=8, symmetric=False, require_static_eval=True).eval()
        q_asym.begin_calibration()
        q_asym(torch.tensor([[0.0, 1.0, 3.0]]))
        q_asym(torch.tensor([[2.0, 5.0, 0.0]]))
        q_asym.end_calibration()
        self.assertAlmostEqual(float(q_asym.static_x_min.item()), 1.0, places=6)
        self.assertAlmostEqual(float(q_asym.static_x_max.item()), 5.0, places=6)
        y_asym = q_asym(torch.tensor([[0.0, 100.0, -10.0]]))
        self.assertEqual(float(y_asym[0, 0].item()), 0.0)
        self.assertAlmostEqual(float(y_asym[0, 1].item()), 5.0, places=4)
        self.assertAlmostEqual(float(y_asym[0, 2].item()), 1.0, places=4)

    def test_c3_checkpoint_serialization_restoration_and_legacy_handling(self) -> None:
        val_items = _make_synthetic_raw_dataset(8, amplitude_scale=1.0, seed=5)
        val_loader = torch.utils.data.DataLoader(
            val_items,  # type: ignore[arg-type]
            batch_size=4,
            shuffle=False,
            num_workers=0,
            collate_fn=lambda b: sparse_event_collate(b, num_channels=16),
        )
        tok, model = self._build_graded_pipeline(seed=7)

        # Buffers must appear in state_dict
        model_sd = model.state_dict()
        tok_sd = tok.state_dict()
        self.assertIn("blocks.0.neuron.graded_quantizer.static_amax", model_sd)
        self.assertIn("blocks.0.neuron.graded_quantizer.static_calibrated", model_sd)
        self.assertIn("quantizer.static_amax", tok_sd)
        self.assertIn("quantizer.static_calibrated", tok_sd)

        cfg = {
            "reproducibility": {"seed": 7},
            "tokenizer": {"name": "graded_spike", "payload_bits": 8, "target_tokens": 64, "threshold": 3.0},
            "model": {
                "architecture": "variable_dt_spiking_ssm",
                "d_model": 16,
                "state_dim": 8,
                "num_layers": 2,
                "dropout": 0.0,
                "discretization": "dirac",
                "spiking_mode": "parallel_no_reset",
                "output_mode": "graded_8bit",
                "qat_enabled": True,
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            legacy_ckpt = tmp_dir / "legacy_best_model.pt"
            cal_ckpt = tmp_dir / "calibrated_best_model.pt"

            # Simulate a pre-WP1.1 legacy checkpoint (strip static_* buffers)
            legacy_sd = {
                k: v
                for k, v in model_sd.items()
                if not k.endswith((".static_amax", ".static_x_min", ".static_x_max", ".static_calibrated"))
            }
            torch.save(
                {"epoch": 5, "model_state_dict": legacy_sd, "best_val_acc": 0.75, "config": cfg, "seed": 7},
                legacy_ckpt,
            )

            # Strict static loading must reject legacy checkpoint explicitly
            with self.assertRaises(ValueError):
                load_and_verify_checkpoint(
                    legacy_ckpt,
                    input_dim=16,
                    num_classes=4,
                    expected_budget=64,
                    expected_graded_bits=8,
                    require_static_calibration=True,
                )

            # Compatibility load marks legacy_uncalibrated_checkpoint=True and graded_quantizer_static_calibrated=False
            _, _, legacy_info = load_and_verify_checkpoint(
                legacy_ckpt,
                input_dim=16,
                num_classes=4,
                expected_budget=64,
                expected_graded_bits=8,
                require_static_calibration=False,
                allow_legacy_uncalibrated=True,
            )
            self.assertTrue(legacy_info["legacy_uncalibrated_checkpoint"])
            self.assertFalse(legacy_info["graded_quantizer_static_calibrated"])

            # Refuse overwriting source checkpoint in-place by default
            with self.assertRaises(ValueError):
                calibrate_and_save_checkpoint(
                    legacy_ckpt,
                    legacy_ckpt,
                    val_loader,
                    input_dim=16,
                    num_classes=4,
                    expected_budget=64,
                    expected_graded_bits=8,
                )

            # Calibrate and persist calibrated checkpoint
            cal_res = calibrate_and_save_checkpoint(
                legacy_ckpt,
                cal_ckpt,
                val_loader,
                input_dim=16,
                num_classes=4,
                expected_budget=64,
                expected_graded_bits=8,
            )
            self.assertTrue(cal_res["weights_identical_to_source"])
            self.assertTrue(cal_ckpt.is_file())

            # Restore calibrated checkpoint strictly
            restored_m, restored_tok, ver = load_and_verify_checkpoint(
                cal_ckpt,
                input_dim=16,
                num_classes=4,
                expected_budget=64,
                expected_graded_bits=8,
                require_static_calibration=True,
            )
            self.assertTrue(ver["graded_quantizer_static_calibrated"])
            self.assertFalse(ver["legacy_uncalibrated_checkpoint"])
            self.assertTrue(ver["has_tokenizer_state_dict"])
            self.assertTrue(has_calibrated_graded_quantizers(restored_m))
            self.assertTrue(has_calibrated_graded_quantizers(restored_tok))

            # Compare restored model outputs vs freshly calibrated in-memory model
            # (using matching threshold=114.1015625 from load_and_verify_checkpoint)
            fresh_m, fresh_tok, _ = load_and_verify_checkpoint(
                legacy_ckpt,
                input_dim=16,
                num_classes=4,
                expected_budget=64,
                expected_graded_bits=8,
            )
            calibrate_graded_quantizers(
                (fresh_tok, fresh_m),
                val_loader,
                lambda b: fresh_m.forward_with_stats(
                    (to := fresh_tok(b, max_tokens=64)).tokens,
                    lengths=to.token_lengths.clamp(min=1, max=max(1, int(to.tokens.shape[1]))),
                    timestamps_us=to.token_timestamps_us,
                    durations_us=to.sample_durations_us,
                ),
            )
            for (_, q1), (_, q2) in zip(
                iter_graded_quantizers((fresh_tok, fresh_m)),
                iter_graded_quantizers((restored_tok, restored_m)),
                strict=True,
            ):
                self.assertEqual(float(q1.static_amax.item()), float(q2.static_amax.item()))

            test_batch = next(iter(val_loader))
            with torch.no_grad():
                to_f = fresh_tok(test_batch, max_tokens=64)
                to_r = restored_tok(test_batch, max_tokens=64)
                self.assertTrue(torch.equal(to_f.tokens, to_r.tokens))
                sl = to_f.token_lengths.clamp(min=1, max=max(1, int(to_f.tokens.shape[1])))
                lg_f = fresh_m(to_f.tokens, lengths=sl, timestamps_us=to_f.token_timestamps_us)
                lg_r = restored_m(to_r.tokens, lengths=sl, timestamps_us=to_r.token_timestamps_us)
                self.assertTrue(torch.equal(lg_f, lg_r))

    def test_c4_batch_arrangement_invariance_under_static_eval(self) -> None:
        val_items = _make_synthetic_raw_dataset(6, amplitude_scale=1.0, seed=11)
        val_loader = torch.utils.data.DataLoader(
            val_items,  # type: ignore[arg-type]
            batch_size=3,
            shuffle=False,
            num_workers=0,
            collate_fn=lambda b: sparse_event_collate(b, num_channels=16),
        )
        tok, model = self._build_graded_pipeline(seed=21)
        calibrate_graded_quantizers(
            (tok, model),
            val_loader,
            lambda b: model.forward_with_stats(
                (to := tok(b, max_tokens=64)).tokens,
                lengths=to.token_lengths.clamp(min=1, max=max(1, int(to.tokens.shape[1]))),
                timestamps_us=to.token_timestamps_us,
                durations_us=to.sample_durations_us,
            ),
            require_static_eval=True,
        )
        tok.eval()
        model.eval()

        sample_a = _make_synthetic_raw_dataset(1, amplitude_scale=1.0, seed=101)[0]
        sample_big = _make_synthetic_raw_dataset(1, amplitude_scale=50.0, seed=102)[0]
        b_single = sparse_event_collate([sample_a], num_channels=16)
        b_mixed = sparse_event_collate([sample_a, sample_big], num_channels=16)

        with torch.no_grad():
            to_single = tok(b_single, max_tokens=64)
            to_mixed = tok(b_mixed, max_tokens=64)
            k_a = int(to_single.token_lengths[0].item())
            self.assertEqual(k_a, int(to_mixed.token_lengths[0].item()))
            self.assertLess(
                float((to_single.tokens[0, :k_a] - to_mixed.tokens[0, :k_a]).abs().max().item()),
                1e-6,
            )

            sl_single = to_single.token_lengths.clamp(min=1, max=max(1, int(to_single.tokens.shape[1])))
            sl_mixed = to_mixed.token_lengths.clamp(min=1, max=max(1, int(to_mixed.tokens.shape[1])))
            lg_single = model(to_single.tokens, lengths=sl_single, timestamps_us=to_single.token_timestamps_us)
            lg_mixed = model(to_mixed.tokens, lengths=sl_mixed, timestamps_us=to_mixed.token_timestamps_us)
            self.assertLess(float((lg_single[0] - lg_mixed[0]).abs().max().item()), 1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device not available")
    def test_c4_cpu_cuda_buffer_transfer_and_scale_parity(self) -> None:
        val_items = _make_synthetic_raw_dataset(6, amplitude_scale=1.0, seed=31)
        val_loader = torch.utils.data.DataLoader(
            val_items,  # type: ignore[arg-type]
            batch_size=3,
            shuffle=False,
            num_workers=0,
            collate_fn=lambda b: sparse_event_collate(b, num_channels=16),
        )
        tok, model = self._build_graded_pipeline(seed=33)
        calibrate_graded_quantizers(
            (tok, model),
            val_loader,
            lambda b: model.forward_with_stats(
                (to := tok(b, max_tokens=64)).tokens,
                lengths=to.token_lengths.clamp(min=1, max=max(1, int(to.tokens.shape[1]))),
                timestamps_us=to.token_timestamps_us,
                durations_us=to.sample_durations_us,
            ),
            require_static_eval=True,
        )
        cpu_scales = [float(q.static_amax.item()) for _, q in iter_graded_quantizers((tok, model))]

        tok_cuda = copy.deepcopy(tok).to("cuda")
        model_cuda = copy.deepcopy(model).to("cuda")
        for (_, q), expected in zip(iter_graded_quantizers((tok_cuda, model_cuda)), cpu_scales, strict=True):
            self.assertEqual(q.static_amax.device.type, "cuda")
            self.assertTrue(q.is_calibrated)
            self.assertEqual(float(q.static_amax.item()), expected)

        batch_cpu = next(iter(val_loader))
        batch_cuda = batch_cpu.to("cuda")
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # Pytest's faulthandler on Windows intercepts benign Win32 0xc0000008 handles inside CUDA/NVRTC JIT
        re_enable_faulthandler = sys.platform == "win32" and faulthandler.is_enabled()
        if re_enable_faulthandler:
            faulthandler.disable()
        try:
            with torch.no_grad():
                tok_cpu_out = tok(batch_cpu, max_tokens=64)
                tok_cuda_out = tok_cuda(batch_cuda, max_tokens=64)
                self.assertTrue(torch.allclose(tok_cpu_out.tokens, tok_cuda_out.tokens.cpu(), atol=1e-6))

                sl_cpu = tok_cpu_out.token_lengths.clamp(min=1, max=max(1, int(tok_cpu_out.tokens.shape[1])))
                sl_cuda = tok_cuda_out.token_lengths.clamp(min=1, max=max(1, int(tok_cuda_out.tokens.shape[1])))
                lg_cpu = model(tok_cpu_out.tokens, lengths=sl_cpu, timestamps_us=tok_cpu_out.token_timestamps_us)
                lg_cuda = model_cuda(tok_cuda_out.tokens, lengths=sl_cuda, timestamps_us=tok_cuda_out.token_timestamps_us)
                self.assertEqual(lg_cpu.argmax(dim=-1).tolist(), lg_cuda.cpu().argmax(dim=-1).tolist())
        finally:
            if re_enable_faulthandler:
                faulthandler.enable()
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


if __name__ == "__main__":
    unittest.main()
