"""Aggregate Phase 2 tokenizer experiments, generate Pareto plots, and overlay Phase 1 controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neuromorphic_learning.evaluation.embeddings import summarize_token_budget_curve

PHASE1_SHD_REF_CSV = Path("results/phase-1/shd_multi_seed/aggregated_comparison.csv")


def _safe_get(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
        if cur is None:
            return default
    return cur


def collect_phase2_runs(experiments_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan ``experiments/phase-2`` for completed, failed, and incomplete runs."""
    completed_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []

    run_dirs = sorted({p.parent for p in experiments_dir.rglob("config.resolved.yaml")})
    for run_dir in run_dirs:
        status_path = run_dir / "run_status.json"
        summary_path = run_dir / "training_summary.json"
        bench_path = run_dir / "benchmark_report.json"

        status_data = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
        state = str(status_data.get("state", "UNKNOWN"))

        if not summary_path.is_file() or not bench_path.is_file() or state != "COMPLETED":
            status_rows.append(
                {
                    "run_dir": str(run_dir),
                    "run_id": status_data.get("run_id", run_dir.name),
                    "state": state if state != "COMPLETED" else "INCOMPLETE_MISSING_BENCHMARK",
                    "last_completed_epoch": status_data.get("last_completed_epoch", 0),
                }
            )
            continue

        train_data = json.loads(summary_path.read_text(encoding="utf-8"))
        bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
        cfg_text = (run_dir / "config.resolved.yaml").read_text(encoding="utf-8")
        # Extract target_tokens from resolved YAML or folder name if available
        import yaml

        cfg_data = yaml.safe_load(cfg_text) or {}
        tok_cfg = cfg_data.get("tokenizer", {})
        target_tokens = tok_cfg.get("target_tokens")
        if target_tokens is None and isinstance(tok_cfg.get("base_tokenizer"), dict):
            target_tokens = tok_cfg["base_tokenizer"].get("target_tokens")
        if target_tokens is None and "n_time_bins" in tok_cfg:
            target_tokens = tok_cfg.get("n_time_bins")
        if target_tokens is None:
            for part in run_dir.parts:
                if part.startswith("budget_"):
                    try:
                        target_tokens = float(part.split("_", 1)[1])
                    except ValueError:
                        pass

        tok_stats = bench_data.get("token_statistics", {})
        tok_dist = tok_stats.get("token_count_distribution", {})
        iti = tok_stats.get("inter_token_interval_us", {})
        tok_cost = tok_stats.get("tokenizer_computational_cost", {})
        synops = bench_data.get("synaptic_operations", {})
        cb = synops.get("cost_breakdown", {})
        energy = bench_data.get("energy_estimated", {})
        eb = energy.get("component_breakdown", {})
        lat = bench_data.get("latency_and_throughput", {})
        mem = bench_data.get("memory_footprint", {})
        spk = bench_data.get("spike_statistics", {})
        emb = bench_data.get("embedding_quality", {})
        t_emb = bench_data.get("tokenizer_embedding_quality", {})
        temp = bench_data.get("temporal_sensitivity", {})
        jitter_sweep = temp.get("jitter_sweep_us", {})
        quant = bench_data.get("quantization_sensitivity", {})

        tok_name = str(
            bench_data.get("tokenizer") or train_data.get("tokenizer") or tok_cfg.get("name", "unknown")
        )
        # Preserve directory group tag (e.g. ablations) when distinguishing variants
        rel_parts = run_dir.relative_to(experiments_dir).parts
        variant_group = rel_parts[0] if len(rel_parts) >= 2 else tok_name

        row = {
            "run_id": train_data["run_id"],
            "variant_group": variant_group,
            "tokenizer": tok_name,
            "dataset": train_data["dataset"],
            "backbone": train_data["model_architecture"],
            "seed": int(train_data["seed"]),
            "target_tokens": float(target_tokens) if target_tokens is not None else float(tok_stats.get("mean_tokens_per_sample", 100.0)),
            "is_graded": bool(tok_stats.get("is_graded", False)),
            "params": int(train_data["parameter_count"]),
            "val_acc": float(train_data["best_val_accuracy"]),
            "test_acc": float(bench_data["task_performance"]["accuracy"]),
            "test_f1_macro": float(bench_data["task_performance"]["f1_macro"]),
            "train_dur_s": float(train_data["duration_sec"]),
            "train_gpu_mb": float(train_data.get("training_peak_gpu_allocated_bytes", 0)) / (1024**2),
            "infer_gpu_mb": float(mem.get("inference_peak_gpu_allocated_bytes", 0)) / (1024**2),
            "mean_tokens": tok_stats.get("mean_tokens_per_sample"),
            "std_tokens": tok_dist.get("std"),
            "median_tokens": tok_dist.get("median"),
            "p95_tokens": tok_dist.get("p95"),
            "tokens_per_sec": tok_stats.get("average_tokens_per_sec"),
            "emission_rate_per_event": tok_stats.get("token_emission_rate_per_event"),
            "iti_mean_us": iti.get("mean_delta_t_us"),
            "iti_median_us": iti.get("median_delta_t_us"),
            "token_sparsity": tok_stats.get("token_sparsity"),
            "compression_ratio": tok_stats.get("event_to_token_compression_ratio"),
            "spike_sparsity": spk.get("spike_sparsity") if spk.get("available") else None,
            "tok_ac_ops": tok_cost.get("effective_ac_ops_per_sample", _safe_get(cb, "frontend", "ac_ops_per_sample", default=0.0)),
            "tok_mac_ops": tok_cost.get("dense_mac_ops_per_sample", 0.0),
            "frontend_ac_ops": _safe_get(cb, "frontend", "ac_ops_per_sample", default=0.0),
            "frontend_mac_ops": _safe_get(cb, "frontend", "mac_ops_per_sample", default=0.0),
            "backbone_ac_ops": _safe_get(cb, "backbone", "ac_ops_per_sample", default=0.0),
            "backbone_mac_ops": _safe_get(cb, "backbone", "mac_ops_per_sample", default=0.0),
            "head_mac_ops": _safe_get(cb, "head", "mac_ops_per_sample", default=0.0),
            "total_ac_ops": synops.get("effective_ac_ops_per_sample", 0.0),
            "total_mac_ops": synops.get("effective_mac_ops_per_sample", 0.0),
            "total_ops": synops.get("total_effective_ops_per_sample", 0.0),
            "est_energy_uj": energy.get("estimated_total_energy_uj", 0.0),
            "frontend_energy_uj": _safe_get(eb, "frontend", "estimated_total_energy_uj", default=0.0),
            "backbone_energy_uj": _safe_get(eb, "backbone", "estimated_total_energy_uj", default=0.0),
            "single_e2e_lat_ms": _safe_get(lat, "single_sample", "end_to_end", "mean_ms"),
            "single_tok_lat_ms": _safe_get(lat, "single_sample", "tokenizer", "mean_ms"),
            "single_bb_lat_ms": _safe_get(lat, "single_sample", "model_inference", "mean_ms"),
            "batch_e2e_lat_ms": _safe_get(lat, "batched", "end_to_end", "mean_ms"),
            "batch_sps": _safe_get(lat, "batched", "samples_per_sec"),
            "bb_probe_val_acc": _safe_get(emb, "frozen_linear_probe", "validation", "accuracy"),
            "bb_probe_test_acc": _safe_get(emb, "frozen_linear_probe", "accuracy"),
            "bb_svd_rank": _safe_get(emb, "dimensionality", "effective_rank"),
            "bb_pca95_dim": _safe_get(emb, "dimensionality", "pca_dim_95_variance"),
            "bb_fisher_ratio": _safe_get(emb, "separability", "fisher_discriminant_ratio"),
            "bb_silhouette": _safe_get(emb, "separability", "silhouette_score"),
            "tok_probe_test_acc": _safe_get(t_emb, "frozen_linear_probe", "accuracy"),
            "tok_svd_rank": _safe_get(t_emb, "dimensionality", "effective_rank"),
            "tok_fisher_ratio": _safe_get(t_emb, "separability", "fisher_discriminant_ratio"),
            "tok_silhouette": _safe_get(t_emb, "separability", "silhouette_score"),
            "shuffle_10ms_acc_drop": _safe_get(temp, "temporal_shuffle", "accuracy_drop"),
            "jitter_500us_acc_drop": _safe_get(jitter_sweep, "500", "accuracy_drop"),
            "jitter_2000us_acc_drop": _safe_get(jitter_sweep, "2000", "accuracy_drop"),
            "jitter_10000us_acc_drop": _safe_get(jitter_sweep, "10000", "accuracy_drop"),
            "quant_fp32_acc": _safe_get(quant, "fp32", "accuracy"),
            "quant_fp16_acc": _safe_get(quant, "fp16", "accuracy"),
            "quant_int16_acc": _safe_get(quant, "int16_simulated", "accuracy"),
            "quant_int8_acc": _safe_get(quant, "int8_simulated", "accuracy"),
            "quant_int4_acc": _safe_get(quant, "int4_simulated", "accuracy"),
        }
        completed_rows.append(row)
        status_rows.append({"run_dir": str(run_dir), "run_id": train_data["run_id"], "state": "COMPLETED"})

    return completed_rows, status_rows


def _plot_pareto_curves(agg_df: pd.DataFrame, phase1_df: pd.DataFrame | None, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    groups = sorted(agg_df["variant_group"].unique())
    markers = ["o", "s", "^", "D", "v", "P", "X"]

    def _save(fig: plt.Figure, fname: str) -> None:
        out_p = fig_dir / fname
        fig.tight_layout()
        fig.savefig(out_p, dpi=180)
        plt.close(fig)
        generated.append(str(out_p))

    # 1. Test Acc & Linear Probe Acc vs Mean Tokens/Sample
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, grp in enumerate(groups):
        sub = agg_df[agg_df["variant_group"] == grp].sort_values("mean_tokens_mean")
        m = markers[i % len(markers)]
        axes[0].errorbar(
            sub["mean_tokens_mean"],
            sub["test_acc_mean"],
            yerr=sub["test_acc_std"].fillna(0.0),
            marker=m,
            capsize=3,
            label=grp,
        )
        if sub["bb_probe_test_acc_mean"].notna().any():
            axes[1].errorbar(
                sub["mean_tokens_mean"],
                sub["bb_probe_test_acc_mean"],
                yerr=sub["bb_probe_test_acc_std"].fillna(0.0),
                marker=m,
                capsize=3,
                label=grp,
            )
    axes[0].set_title("SHD Test Accuracy vs. Mean Tokens/Sample")
    axes[0].set_xlabel("Mean Emitted Tokens / Sample")
    axes[0].set_ylabel("Test Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Frozen Linear-Probe Accuracy vs. Mean Tokens/Sample")
    axes[1].set_xlabel("Mean Emitted Tokens / Sample")
    axes[1].set_ylabel("Linear-Probe Test Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    _save(fig, "pareto_embedding_quality_vs_tokens.png")

    # 2. Test Accuracy vs Estimated Energy (uJ) with Phase 1 overlays
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for i, grp in enumerate(groups):
        sub = agg_df[agg_df["variant_group"] == grp].sort_values("est_energy_uj_mean")
        ax.errorbar(
            sub["est_energy_uj_mean"],
            sub["test_acc_mean"],
            yerr=sub["test_acc_std"].fillna(0.0),
            marker=markers[i % len(markers)],
            capsize=3,
            label=f"Phase2: {grp}",
        )
    if phase1_df is not None and not phase1_df.empty:
        for _, p1 in phase1_df.iterrows():
            ax.scatter(
                [p1["est_energy_uj_mean"]],
                [p1["test_acc_mean"]],
                marker="*",
                s=130,
                label=f"Phase1 Ref: {p1['model']}",
            )
    ax.set_title("SHD Test Accuracy vs. Analytical Energy (Horowitz 45nm Proxy)")
    ax.set_xlabel("Estimated Total Energy per Sample (uJ, is_estimated=True)")
    ax.set_ylabel("Test Accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")
    _save(fig, "pareto_accuracy_vs_energy.png")

    # 3. Linear-Probe Accuracy vs Tokenizer Compute Cost
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for i, grp in enumerate(groups):
        sub = agg_df[agg_df["variant_group"] == grp].sort_values("frontend_total_ops_mean")
        if sub["bb_probe_test_acc_mean"].notna().any():
            ax.plot(
                sub["frontend_total_ops_mean"] / 1e6,
                sub["bb_probe_test_acc_mean"],
                marker=markers[i % len(markers)],
                label=grp,
            )
    ax.set_title("Linear-Probe Accuracy vs. Front-End Ops/Sample")
    ax.set_xlabel("Front-End Operations / Sample (Millions)")
    ax.set_ylabel("Frozen Linear-Probe Test Accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, "pareto_probe_vs_frontend_ops.png")

    # 4. Fisher Discriminant Ratio vs Token Rate (tokens/s)
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for i, grp in enumerate(groups):
        sub = agg_df[agg_df["variant_group"] == grp].sort_values("tokens_per_sec_mean")
        if sub["bb_fisher_ratio_mean"].notna().any():
            ax.plot(
                sub["tokens_per_sec_mean"],
                sub["bb_fisher_ratio_mean"],
                marker=markers[i % len(markers)],
                label=grp,
            )
    ax.set_title("Backbone Fisher Discriminant Ratio vs. Token Rate")
    ax.set_xlabel("Average Token Generation Rate (tokens/s)")
    ax.set_ylabel("Fisher Discriminant Ratio")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, "pareto_fisher_vs_token_rate.png")

    # 5. Token/Spike Sparsity vs Accuracy
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for i, grp in enumerate(groups):
        sub = agg_df[agg_df["variant_group"] == grp]
        if sub["spike_sparsity_mean"].notna().any():
            ax.scatter(
                sub["spike_sparsity_mean"],
                sub["test_acc_mean"],
                marker=markers[i % len(markers)],
                s=65,
                label=grp,
            )
    ax.set_title("Downstream Spike Sparsity vs. Test Accuracy")
    ax.set_xlabel("Downstream Spike Sparsity")
    ax.set_ylabel("Test Accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, "pareto_sparsity_vs_accuracy.png")

    # 6. Quantization Retention (FP32, FP16, INT16, INT8, INT4)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    q_cols = [
        ("FP32", "quant_fp32_acc_mean"),
        ("FP16", "quant_fp16_acc_mean"),
        ("INT16 (sim)", "quant_int16_acc_mean"),
        ("INT8 (sim)", "quant_int8_acc_mean"),
        ("INT4 (sim)", "quant_int4_acc_mean"),
    ]
    x_pos = list(range(len(q_cols)))
    for i, grp in enumerate(groups):
        sub = agg_df[agg_df["variant_group"] == grp].sort_values("mean_tokens_mean")
        rep = sub.iloc[-1]
        vals = [rep.get(col) for _, col in q_cols]
        if any(pd.notna(v) for v in vals):
            ax.plot(x_pos, vals, marker=markers[i % len(markers)], label=f"{grp} (K={rep['target_tokens']:.0f})")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for lbl, _ in q_cols])
    ax.set_title("Quantization Sensitivity & Graded Payload Precision")
    ax.set_ylabel("Test Accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, "quantization_sensitivity.png")

    return generated


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate Phase 2 tokenizer experiments and plots.")
    parser.add_argument("--experiments-dir", default="experiments/phase-2")
    parser.add_argument("--out-dir", default="results/phase-2")
    parser.add_argument("--phase1-csv", default=str(PHASE1_SHD_REF_CSV))
    args = parser.parse_args()

    exp_dir = Path(args.experiments_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    completed_rows, status_rows = collect_phase2_runs(exp_dir)
    status_path = out_dir / "experiment_status_audit.json"
    status_path.write_text(json.dumps(status_rows, indent=2), encoding="utf-8")

    if not completed_rows:
        print("No completed Phase 2 runs found.")
        return 1

    df = pd.DataFrame(completed_rows)
    df["frontend_total_ops"] = df["frontend_ac_ops"].fillna(0.0) + df["frontend_mac_ops"].fillna(0.0)
    per_run_csv = out_dir / "per_run_results.csv"
    df.to_csv(per_run_csv, index=False)

    agg = (
        df.groupby(["variant_group", "tokenizer", "target_tokens"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            params=("params", "first"),
            val_acc_mean=("val_acc", "mean"),
            val_acc_std=("val_acc", "std"),
            test_acc_mean=("test_acc", "mean"),
            test_acc_std=("test_acc", "std"),
            test_f1_mean=("test_f1_macro", "mean"),
            mean_tokens_mean=("mean_tokens", "mean"),
            mean_tokens_std=("mean_tokens", "std"),
            median_tokens_mean=("median_tokens", "mean"),
            p95_tokens_mean=("p95_tokens", "mean"),
            tokens_per_sec_mean=("tokens_per_sec", "mean"),
            emission_rate_mean=("emission_rate_per_event", "mean"),
            iti_mean_us=("iti_mean_us", "mean"),
            token_sparsity_mean=("token_sparsity", "mean"),
            spike_sparsity_mean=("spike_sparsity", "mean"),
            frontend_ac_ops_mean=("frontend_ac_ops", "mean"),
            frontend_mac_ops_mean=("frontend_mac_ops", "mean"),
            frontend_total_ops_mean=("frontend_total_ops", "mean"),
            backbone_ac_ops_mean=("backbone_ac_ops", "mean"),
            backbone_mac_ops_mean=("backbone_mac_ops", "mean"),
            total_ops_mean=("total_ops", "mean"),
            est_energy_uj_mean=("est_energy_uj", "mean"),
            est_energy_uj_std=("est_energy_uj", "std"),
            single_e2e_lat_ms_mean=("single_e2e_lat_ms", "mean"),
            batch_sps_mean=("batch_sps", "mean"),
            infer_gpu_mb_mean=("infer_gpu_mb", "mean"),
            bb_probe_val_acc_mean=("bb_probe_val_acc", "mean"),
            bb_probe_test_acc_mean=("bb_probe_test_acc", "mean"),
            bb_probe_test_acc_std=("bb_probe_test_acc", "std"),
            bb_svd_rank_mean=("bb_svd_rank", "mean"),
            bb_pca95_dim_mean=("bb_pca95_dim", "mean"),
            bb_fisher_ratio_mean=("bb_fisher_ratio", "mean"),
            bb_silhouette_mean=("bb_silhouette", "mean"),
            tok_probe_test_acc_mean=("tok_probe_test_acc", "mean"),
            tok_fisher_ratio_mean=("tok_fisher_ratio", "mean"),
            shuffle_10ms_acc_drop_mean=("shuffle_10ms_acc_drop", "mean"),
            jitter_500us_acc_drop_mean=("jitter_500us_acc_drop", "mean"),
            jitter_2000us_acc_drop_mean=("jitter_2000us_acc_drop", "mean"),
            jitter_10000us_acc_drop_mean=("jitter_10000us_acc_drop", "mean"),
            quant_fp32_acc_mean=("quant_fp32_acc", "mean"),
            quant_fp16_acc_mean=("quant_fp16_acc", "mean"),
            quant_int16_acc_mean=("quant_int16_acc", "mean"),
            quant_int8_acc_mean=("quant_int8_acc", "mean"),
            quant_int4_acc_mean=("quant_int4_acc", "mean"),
        )
    )
    agg_csv = out_dir / "aggregated_comparison.csv"
    agg.to_csv(agg_csv, index=False)

    # Structure token-budget Pareto curves via summarize_token_budget_curve()
    curves: dict[str, Any] = {}
    for grp, sub in agg.groupby("variant_group"):
        pts = []
        for _, r in sub.iterrows():
            pts.append(
                {
                    "token_budget": float(r["target_tokens"]),
                    "mean_tokens_per_sample": float(r["mean_tokens_mean"]),
                    "test_accuracy": float(r["test_acc_mean"]),
                    "test_accuracy_std": float(r["test_acc_std"]) if pd.notna(r["test_acc_std"]) else 0.0,
                    "frozen_probe_accuracy": float(r["bb_probe_test_acc_mean"]) if pd.notna(r["bb_probe_test_acc_mean"]) else None,
                    "fisher_discriminant_ratio": float(r["bb_fisher_ratio_mean"]) if pd.notna(r["bb_fisher_ratio_mean"]) else None,
                    "synops_total_per_sample": float(r["total_ops_mean"]),
                    "estimated_total_energy_uj": float(r["est_energy_uj_mean"]),
                }
            )
        curves[str(grp)] = summarize_token_budget_curve(pts)
    (out_dir / "token_budget_curves.json").write_text(json.dumps(curves, indent=2), encoding="utf-8")

    # Markdown summary table
    md_cols = [
        "variant_group",
        "tokenizer",
        "target_tokens",
        "n_seeds",
        "mean_tokens_mean",
        "val_acc_mean",
        "test_acc_mean",
        "test_acc_std",
        "bb_probe_test_acc_mean",
        "bb_fisher_ratio_mean",
        "frontend_ac_ops_mean",
        "frontend_mac_ops_mean",
        "est_energy_uj_mean",
    ]
    lines = [
        "| " + " | ".join(md_cols) + " |",
        "| " + " | ".join(["---"] * len(md_cols)) + " |",
    ]
    for _, row in agg.iterrows():
        vals = [f"{row[c]:.4f}" if isinstance(row[c], float) and pd.notna(row[c]) else str(row[c]) for c in md_cols]
        lines.append("| " + " | ".join(vals) + " |")
    (out_dir / "aggregated_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    p1_path = Path(args.phase1_csv)
    phase1_df = pd.read_csv(p1_path) if p1_path.is_file() else None
    figs = _plot_pareto_curves(agg, phase1_df, out_dir / "figures")
    print(f"Aggregated {len(df)} completed Phase 2 runs ({len(agg)} operating points) -> {agg_csv}")
    print(f"Generated {len(figs)} Pareto figures in {out_dir / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
