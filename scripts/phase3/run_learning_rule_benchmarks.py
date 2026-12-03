"""WP4 Alternative Learning-Rule Benchmark & Gate G3 Evaluation Runner (Phase 3)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neuromorphic_learning.data.datasets.phase3.token_cache import (  # noqa: E402
    FrozenTokenDataset,
    build_frozen_token_datamodule,
)
from neuromorphic_learning.data.datasets.shd import build_shd_datamodule  # noqa: E402
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics  # noqa: E402
from neuromorphic_learning.evaluation.phase3.learning_rule_metrics import (  # noqa: E402
    profile_training_step_peak_memory,
)
from neuromorphic_learning.models.spiking_ssm.variable_dt_ssm import (  # noqa: E402
    VariableDtSpikingSSM,
)
from neuromorphic_learning.training.continual_learning import (  # noqa: E402
    build_split_shd_task_loaders,
    run_split_shd_continual_benchmark,
)
from neuromorphic_learning.training.eprop import (  # noqa: E402
    EPropSpikingSequenceModel,
    train_eprop_epoch,
)
from neuromorphic_learning.training.predictive_coding import (  # noqa: E402
    HybridLocalPCReadout,
    TemporalSpikingPCN,
    train_pcn_epoch,
)
from neuromorphic_learning.training.tbptt import (  # noqa: E402
    forward_variable_dt_ssm_chunked_tbptt,
    train_tbptt_epoch,
)
from neuromorphic_learning.utils.reproducibility import set_seed  # noqa: E402
from scripts.phase3.run_sequence_benchmarks import _load_frozen_tokenizer  # noqa: E402


@torch.no_grad()
def _eval_frozen_loader(model: Any, loader: Any, device: torch.device) -> float:
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        b_dev = batch.to(device)
        safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
        if getattr(model, "supports_timestamps", False):
            out = model.forward_with_stats(
                b_dev.tokens, lengths=safe_l, timestamps_us=b_dev.token_timestamps_us
            )
        else:
            out = model.forward_with_stats(b_dev.tokens, lengths=safe_l)
        y_pred.extend(out.logits.argmax(-1).cpu().tolist())
        y_true.extend(b_dev.targets.cpu().tolist())
    return float(compute_classification_metrics(y_true, y_pred, include_confusion_matrix=False)["accuracy"])


def _run_tbptt_job(
    cached_dm: Any,
    input_dim: int,
    num_classes: int,
    chunk_size: int,
    seed: int,
    epochs: int,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    if (out_dir / "summary.json").is_file():
        return json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    model = VariableDtSpikingSSM(
        input_dim=input_dim,
        d_model=128,
        num_classes=num_classes,
        state_dim=64,
        num_layers=2,
        dropout=0.1,
        spiking_mode="parallel_no_reset",
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    tr_loader = cached_dm.train_dataloader()
    va_loader = cached_dm.val_dataloader()
    te_loader = cached_dm.test_dataloader()

    best_val = -1.0
    best_state: dict[str, Any] | None = None
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        ep_res = train_tbptt_epoch(model, tr_loader, optimizer, criterion, device, chunk_size=chunk_size)
        val_acc = _eval_frozen_loader(model, va_loader, device)
        history.append({"epoch": ep, **ep_res, "val_accuracy": val_acc})
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    if best_state is not None:
        model.load_state_dict(best_state)
    test_acc = _eval_frozen_loader(model, te_loader, device)
    summary = {
        "rule": f"tbptt_w{chunk_size}",
        "chunk_size": chunk_size,
        "seed": seed,
        "params": model.count_parameters(),
        "best_val_accuracy": best_val,
        "test_accuracy": test_acc,
        "peak_train_gpu_bytes": peak_mem,
        "duration_sec": time.perf_counter() - t0,
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _run_eprop_job(
    cached_dm: Any,
    input_dim: int,
    num_classes: int,
    feedback_mode: str,
    seed: int,
    epochs: int,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    if (out_dir / "summary.json").is_file():
        return json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    model = EPropSpikingSequenceModel(
        input_dim=input_dim,
        d_model=128,
        num_classes=num_classes,
        feedback_mode=feedback_mode,
        use_recurrent=True,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    tr_loader = cached_dm.train_dataloader()
    va_loader = cached_dm.val_dataloader()
    te_loader = cached_dm.test_dataloader()

    best_val = -1.0
    best_state: dict[str, Any] | None = None
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        ep_res = train_eprop_epoch(model, tr_loader, optimizer, device)
        val_acc = _eval_frozen_loader(model, va_loader, device)
        history.append({"epoch": ep, **ep_res, "val_accuracy": val_acc})
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    if best_state is not None:
        model.load_state_dict(best_state)
    test_acc = _eval_frozen_loader(model, te_loader, device)
    summary = {
        "rule": f"eprop_{feedback_mode}",
        "feedback_mode": feedback_mode,
        "seed": seed,
        "params": model.count_parameters(),
        "best_val_accuracy": best_val,
        "test_accuracy": test_acc,
        "peak_train_gpu_bytes": peak_mem,
        "duration_sec": time.perf_counter() - t0,
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _run_pcn_job(
    cached_dm: Any,
    input_dim: int,
    num_classes: int,
    variant: str,
    k_settle: int,
    seed: int,
    epochs: int,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    if (out_dir / "summary.json").is_file():
        return json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    if variant == "d1":
        model: TemporalSpikingPCN | HybridLocalPCReadout = TemporalSpikingPCN(
            input_dim=input_dim, d_model=128, num_classes=num_classes, k_settle=k_settle
        ).to(device)
        ro_opt = None
    else:
        model = HybridLocalPCReadout(
            input_dim=input_dim, d_model=128, num_classes=num_classes, k_settle=k_settle
        ).to(device)
        ro_opt = torch.optim.AdamW(model.readout.parameters(), lr=2e-3, weight_decay=1e-4)

    tr_loader = cached_dm.train_dataloader()
    va_loader = cached_dm.val_dataloader()
    te_loader = cached_dm.test_dataloader()

    best_val = -1.0
    best_state: dict[str, Any] | None = None
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        ep_res = train_pcn_epoch(model, tr_loader, device, readout_optimizer=ro_opt)
        val_acc = _eval_frozen_loader(model, va_loader, device)
        history.append({"epoch": ep, **ep_res, "val_accuracy": val_acc})
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    if best_state is not None:
        model.load_state_dict(best_state)
    test_acc = _eval_frozen_loader(model, te_loader, device)
    summary = {
        "rule": f"pcn_{variant}_ksettle{k_settle}",
        "variant": variant,
        "k_settle": k_settle,
        "seed": seed,
        "params": model.count_parameters(),
        "best_val_accuracy": best_val,
        "test_accuracy": test_acc,
        "peak_train_gpu_bytes": peak_mem,
        "duration_sec": time.perf_counter() - t0,
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_memory_scaling_benchmark(device: torch.device) -> dict[str, Any]:
    """Measure peak single-step training GPU VRAM across K in {16, 64, 128, 256, 512}."""
    results: dict[str, Any] = {}
    bsz, d_in, d_h, n_cls = 16, 700, 128, 20
    criterion = nn.CrossEntropyLoss()

    for k_len in (16, 64, 128, 256, 512):
        x = torch.randn(bsz, k_len, d_in, device=device)
        lengths = torch.full((bsz,), k_len, dtype=torch.long, device=device)
        ts = torch.cumsum(torch.full((bsz, k_len), 5000.0, device=device, dtype=torch.float64), dim=1)
        y = torch.randint(0, n_cls, (bsz,), device=device)

        m_bptt = VariableDtSpikingSSM(d_in, d_h, n_cls, state_dim=64, num_layers=2).to(device)
        m_eprop = EPropSpikingSequenceModel(d_in, d_h, n_cls).to(device)
        m_pcn = TemporalSpikingPCN(d_in, d_h, n_cls, k_settle=5).to(device)

        def _step_bptt(
            m: VariableDtSpikingSSM = m_bptt,
            x_b: torch.Tensor = x,
            l_b: torch.Tensor = lengths,
            t_b: torch.Tensor = ts,
            y_b: torch.Tensor = y,
        ) -> None:
            m.zero_grad(set_to_none=True)
            out = m.forward_with_stats(x_b, lengths=l_b, timestamps_us=t_b)
            criterion(out.logits, y_b).backward()

        def _step_tbptt(
            m: VariableDtSpikingSSM = m_bptt,
            x_b: torch.Tensor = x,
            l_b: torch.Tensor = lengths,
            t_b: torch.Tensor = ts,
            y_b: torch.Tensor = y,
        ) -> None:
            m.zero_grad(set_to_none=True)
            forward_variable_dt_ssm_chunked_tbptt(m, x_b, l_b, t_b, y_b, criterion, chunk_size=16)

        def _step_eprop(
            m: EPropSpikingSequenceModel = m_eprop,
            x_b: torch.Tensor = x,
            l_b: torch.Tensor = lengths,
            t_b: torch.Tensor = ts,
            y_b: torch.Tensor = y,
        ) -> None:
            m.compute_eprop_gradients_stepwise(x_b, l_b, t_b, y_b)

        def _step_pcn(
            m: TemporalSpikingPCN = m_pcn,
            x_b: torch.Tensor = x,
            l_b: torch.Tensor = lengths,
            t_b: torch.Tensor = ts,
            y_b: torch.Tensor = y,
        ) -> None:
            m.local_hebbian_step(x_b, l_b, t_b, y_b)

        results[f"K_{k_len}"] = {
            "sg_bptt_bytes": profile_training_step_peak_memory(_step_bptt, device),
            "tbptt_w16_bytes": profile_training_step_peak_memory(_step_tbptt, device),
            "eprop_bytes": profile_training_step_peak_memory(_step_eprop, device),
            "pcn_d1_bytes": profile_training_step_peak_memory(_step_pcn, device),
        }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 WP4 learning-rule benchmarks.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["tbptt", "eprop", "pcn", "split_shd", "memory_scaling", "all"],
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--budget", type=int, default=None, help="Override token budget for tbptt/pcn/split_shd.")
    parser.add_argument("--windows", type=int, nargs="+", default=[8, 16, 32, 64], help="TBPTT chunk sizes.")
    parser.add_argument(
        "--eprop-targets",
        nargs="+",
        default=["sigma_delta:16", "alif:64", "sigma_delta:100"],
        help="Tokenizer:budget pairs for e-prop stage.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_dm = build_shd_datamodule(
        data_root=Path("data"),
        batch_size=32,
        eval_batch_size=64,
        val_fraction=0.1,
        seed=42,
        use_disk_cache=True,
        representation_mode="raw_events",
    )

    def _get_cached_dm(tok_name: str, budget: int, seed_tok: int = 42) -> Any:
        tok, _ = _load_frozen_tokenizer(tok_name, budget, seed_tok)
        tag = f"shd_{tok_name}_k{budget}_s{seed_tok if tok_name == 'alif' else 42}"
        return build_frozen_token_datamodule(
            raw_dm=raw_dm,
            tokenizer=tok,
            cache_dir=Path("data/processed/phase3_token_caches"),
            cache_tag=tag,
            device=str(device),
            max_tokens=256,
            seed=42,
        )

    stages = ["tbptt", "eprop", "pcn", "split_shd", "memory_scaling"] if args.stage == "all" else [args.stage]

    for st in stages:
        if st == "tbptt":
            tbptt_k = int(args.budget or 64)
            dm_tbptt = _get_cached_dm("sigma_delta", tbptt_k)
            for w in args.windows:
                for s in args.seeds:
                    res = _run_tbptt_job(
                        dm_tbptt, 700, 20, chunk_size=w, seed=s, epochs=args.epochs,
                        out_dir=Path(f"results/phase-3/raw/wp4_learning/tbptt/sd_k{tbptt_k}_w{w}/seed_{s}"),
                        device=device,
                    )
                    print(f"[TBPTT K={tbptt_k} W={w} s={s}] test_acc={res['test_accuracy']:.4f} mem_MB={res['peak_train_gpu_bytes']/1e6:.1f}", flush=True)

        elif st == "eprop":
            for spec in args.eprop_targets:
                tok_name, b_str = spec.split(":", 1)
                budget = int(b_str)
                for fb in ("symmetric", "random"):
                    for s in args.seeds:
                        dm = _get_cached_dm(tok_name, budget, seed_tok=s)
                        in_dim = 128 if tok_name == "alif" else 700
                        res = _run_eprop_job(
                            dm, in_dim, 20, feedback_mode=fb, seed=s, epochs=args.epochs,
                            out_dir=Path(f"results/phase-3/raw/wp4_learning/eprop/{tok_name}_k{budget}_{fb}/seed_{s}"),
                            device=device,
                        )
                        print(f"[e-prop {tok_name} K={budget} {fb} s={s}] test_acc={res['test_accuracy']:.4f} mem_MB={res['peak_train_gpu_bytes']/1e6:.1f}", flush=True)

        elif st == "pcn":
            pcn_k = int(args.budget or 64)
            dm_pcn = _get_cached_dm("sigma_delta", pcn_k)
            for k_set in (5, 10, 20):
                for s in args.seeds:
                    res_d1 = _run_pcn_job(
                        dm_pcn, 700, 20, variant="d1", k_settle=k_set, seed=s, epochs=args.epochs,
                        out_dir=Path(f"results/phase-3/raw/wp4_learning/pcn/d1_sd_k{pcn_k}_ksettle{k_set}/seed_{s}"),
                        device=device,
                    )
                    print(f"[PCN-D1 K={pcn_k} K_settle={k_set} s={s}] test_acc={res_d1['test_accuracy']:.4f}", flush=True)
            for s in args.seeds:
                res_d2 = _run_pcn_job(
                    dm_pcn, 700, 20, variant="d2", k_settle=10, seed=s, epochs=args.epochs,
                    out_dir=Path(f"results/phase-3/raw/wp4_learning/pcn/d2_sd_k{pcn_k}_ksettle10/seed_{s}"),
                    device=device,
                )
                print(f"[PCN-D2 K={pcn_k} K_settle=10 s={s}] test_acc={res_d2['test_accuracy']:.4f}", flush=True)

        elif st == "split_shd":
            cl_k = int(args.budget or 64)
            dm_cl = _get_cached_dm("sigma_delta", cl_k)
            assert isinstance(dm_cl.train_dataset, FrozenTokenDataset)
            assert isinstance(dm_cl.test_dataset, FrozenTokenDataset)
            for s in args.seeds:
                loaders = build_split_shd_task_loaders(dm_cl.train_dataset, dm_cl.test_dataset, batch_size=32, seed=s)
                rules: list[tuple[str, Any]] = [
                    ("sg_bptt", VariableDtSpikingSSM(700, 128, 20, state_dim=64, num_layers=2)),
                    ("eprop", EPropSpikingSequenceModel(700, 128, 20, feedback_mode="symmetric")),
                    ("pcn_d1", TemporalSpikingPCN(700, 128, 20, k_settle=10)),
                    ("pcn_d2", HybridLocalPCReadout(700, 128, 20, k_settle=10)),
                ]
                for r_name, mod in rules:
                    set_seed(s)
                    out_p = Path(f"results/phase-3/raw/wp4_learning/split_shd/sd_k{cl_k}/{r_name}/seed_{s}/continual.json")
                    if out_p.is_file():
                        continue
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    cl = run_split_shd_continual_benchmark(mod, r_name, loaders, device=device, epochs_per_task=4)
                    cl["budget"] = cl_k
                    out_p.write_text(json.dumps(cl, indent=2), encoding="utf-8")
                    print(
                        f"[Split-SHD K={cl_k} {r_name} s={s}] final_avg={cl['final_average_accuracy']:.4f} "
                        f"BWT={cl['backward_transfer_bwt']:.4f}",
                        flush=True,
                    )

        elif st == "memory_scaling":
            mem_res = run_memory_scaling_benchmark(device)
            out_p = Path("results/phase-3/manifests/wp4_memory_scaling.json")
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(mem_res, indent=2), encoding="utf-8")
            print(json.dumps(mem_res, indent=2), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
