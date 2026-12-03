"""Aggregate Phase 3 experimental results, compute multi-seed stats, and plot figures (WP8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _safe_load(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def collect_wp2_wp3_runs(raw_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for bench_p in sorted(raw_root.rglob("benchmark_report.json")):
        run_dir = bench_p.parent
        # Skip smoke runs from verified multi-seed tables
        if "smoke" in run_dir.parts:
            continue
        bench = _safe_load(bench_p)
        summary = _safe_load(run_dir / "training_summary.json")
        quant = _safe_load(run_dir / "phase3_quantization.json")
        rob = _safe_load(run_dir / "phase3_temporal_robustness.json")
        sram = _safe_load(run_dir / "phase3_sram.json")
        mode_c = _safe_load(run_dir / "phase3_mode_c_reset.json")
        if bench is None or summary is None:
            continue

        rel_parts = run_dir.relative_to(raw_root).parts
        stage = rel_parts[0] if len(rel_parts) > 0 else "unknown"
        group_tag = "/".join(rel_parts[:-1]) if len(rel_parts) > 1 else run_dir.name

        tok_stats = bench.get("token_statistics", {})
        syn = bench.get("synaptic_operations", {})
        cb = syn.get("cost_breakdown", {})
        energy = bench.get("energy_estimated", {})
        lat = bench.get("latency", {})
        mem = bench.get("memory", {})
        spk = bench.get("spike_sparsity", {})

        row: dict[str, Any] = {
            "stage": stage,
            "group": group_tag,
            "run_id": summary.get("run_id"),
            "seed": summary.get("seed"),
            "dataset": summary.get("dataset"),
            "tokenizer": summary.get("tokenizer"),
            "architecture": summary.get("model_architecture"),
            "params": summary.get("parameter_count"),
            "val_acc": summary.get("best_val_accuracy"),
            "test_acc": bench.get("task_performance", {}).get("accuracy"),
            "test_f1": bench.get("task_performance", {}).get("f1_macro"),
            "train_dur_s": summary.get("duration_sec"),
            "train_gpu_mb": (summary.get("peak_train_gpu_allocated_bytes", 0) or 0) / (1024**2),
            "infer_gpu_mb": (mem.get("inference_peak_gpu_allocated_bytes", 0) or 0) / (1024**2),
            "mean_tokens": tok_stats.get("mean_tokens_per_sample"),
            "iti_mean_us": tok_stats.get("inter_token_interval_us", {}).get("mean_delta_t_us"),
            "spike_sparsity": spk.get("spike_sparsity") if spk.get("available") else None,
            "frontend_ac_ops": cb.get("frontend", {}).get("ac_ops_per_sample"),
            "frontend_mac_ops": cb.get("frontend", {}).get("mac_ops_per_sample"),
            "backbone_ac_ops": cb.get("backbone", {}).get("ac_ops_per_sample"),
            "backbone_mac_ops": cb.get("backbone", {}).get("mac_ops_per_sample"),
            "total_ac_ops": syn.get("effective_ac_ops_per_sample"),
            "total_mac_ops": syn.get("effective_mac_ops_per_sample"),
            "exp_ops_per_sample": syn.get("exp_ops_per_sample"),
            "est_energy_uj": energy.get("estimated_total_energy_uj"),
            "single_e2e_lat_ms": lat.get("single_sample", {}).get("end_to_end", {}).get("mean_ms"),
            "batch_sps": lat.get("batched", {}).get("samples_per_sec"),
            "sram_kb": sram.get("estimated_total_sram_kb") if sram else None,
        }
        if quant:
            row["q_fp32_acc"] = quant.get("fp32", {}).get("accuracy")
            row["q_int16_ret"] = quant.get("int16_uniform", {}).get("retention_pct")
            row["q_int8_mix_ret"] = quant.get("int8_w_int16_state_mixed", {}).get("retention_pct")
            row["q_int8_unif_ret"] = quant.get("int8_uniform", {}).get("retention_pct")
            row["q_int4_ret"] = quant.get("int4_stress_test", {}).get("retention_pct")
        if rob and rob.get("available"):
            row["rob_base_acc"] = rob.get("baseline_accuracy")
            row["rob_speed_05x_acc"] = rob.get("speed_scaling", {}).get("0.50x", {}).get("accuracy")
            row["rob_speed_20x_acc"] = rob.get("speed_scaling", {}).get("2.00x", {}).get("accuracy")
            row["rob_jit_2ms_acc"] = rob.get("jitter_us", {}).get("2000", {}).get("accuracy")
            row["rob_jit_10ms_acc"] = rob.get("jitter_us", {}).get("10000", {}).get("accuracy")
            dt_ab = rob.get("delta_t_ablation", {})
            row["rob_dt_true_acc"] = dt_ab.get("true_delta_t", {}).get("accuracy")
            row["rob_dt_shuf_acc"] = dt_ab.get("shuffled_delta_t", {}).get("accuracy")
            row["rob_dt_mean_acc"] = dt_ab.get("constant_mean_delta_t", {}).get("accuracy")
            row["rob_dt_unif_acc"] = dt_ab.get("uniform_reference", {}).get("accuracy")
        if mode_c:
            mc = mode_c.get("mode_c", {})
            row["mode_c_pred_agree"] = mc.get("prediction_agreement")
            row["mode_c_par_ms"] = mc.get("parallel_latency_ms")
            row["mode_c_seq_ms"] = mc.get("sequential_latency_ms")

        rows.append(row)
    return pd.DataFrame(rows)


def collect_wp4_runs(raw_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    wp4_dir = raw_root / "wp4_learning"
    sup_rows: list[dict[str, Any]] = []
    cl_rows: list[dict[str, Any]] = []
    if not wp4_dir.exists():
        return pd.DataFrame(), pd.DataFrame()

    for sum_p in sorted(wp4_dir.rglob("summary.json")):
        d = _safe_load(sum_p)
        if d is None:
            continue
        rel = sum_p.parent.relative_to(wp4_dir).parts
        group = "/".join(rel[:-1])
        sup_rows.append(
            {
                "group": group,
                "rule": d.get("rule"),
                "seed": d.get("seed"),
                "params": d.get("params"),
                "best_val_acc": d.get("best_val_accuracy"),
                "test_acc": d.get("test_accuracy"),
                "peak_train_gpu_mb": (d.get("peak_train_gpu_bytes", 0) or 0) / (1024**2),
                "duration_sec": d.get("duration_sec"),
            }
        )

    for cl_p in sorted((wp4_dir / "split_shd").rglob("continual.json")) if (wp4_dir / "split_shd").exists() else []:
        d = _safe_load(cl_p)
        if d is None:
            continue
        seed_str = cl_p.parent.name.replace("seed_", "")
        cl_rows.append(
            {
                "rule": d.get("learning_rule"),
                "budget": d.get("budget", 64),
                "seed": int(seed_str) if seed_str.isdigit() else seed_str,
                "final_avg_acc": d.get("final_average_accuracy"),
                "avg_incremental_acc": d.get("average_incremental_accuracy"),
                "bwt": d.get("backward_transfer_bwt"),
                "forgetting": d.get("mean_forgetting"),
            }
        )
    return pd.DataFrame(sup_rows), pd.DataFrame(cl_rows)


def aggregate_dataframe(df: pd.DataFrame, group_col: str = "group") -> pd.DataFrame:
    if df.empty:
        return df
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "seed"]
    agg_rows: list[dict[str, Any]] = []
    for grp, sub in df.groupby(group_col, sort=True):
        row: dict[str, Any] = {group_col: grp, "n_seeds": len(sub)}
        for c in num_cols:
            vals = sub[c].dropna().to_numpy(dtype=float)
            if vals.size > 0:
                row[f"{c}_mean"] = float(np.mean(vals))
                row[f"{c}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        agg_rows.append(row)
    return pd.DataFrame(agg_rows)


def make_figures(df_agg: pd.DataFrame, df_wp4_agg: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not df_agg.empty:
        # 1. WP2 SigmaDelta token budget curve: VariableDtSpikingSSM vs TimeConditionedS5 vs S5Baseline
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for arch, label, marker in [
            ("variable_dt_spiking_ssm", "VariableDtSpikingSSM (ZOH)", "o"),
            ("time_conditioned_s5", "TimeConditionedS5 (ZOH ANN)", "s"),
            ("s5", "S5Baseline (Uniform Discrete)", "^"),
            ("spiking_ssm_log_dt", "SpikingSSMBaseline + log_dt", "D"),
        ]:
            pts = []
            for k in (16, 32, 64, 100, 128):
                g_name = f"wp2_shd/sigma_delta_k{k}/{arch}"
                sub = df_agg[df_agg["group"] == g_name]
                if not sub.empty:
                    pts.append(
                        (
                            float(sub.iloc[0]["mean_tokens_mean"]),
                            float(sub.iloc[0]["test_acc_mean"]) * 100.0,
                            float(sub.iloc[0].get("test_acc_std", 0.0)) * 100.0,
                        )
                    )
            if pts:
                xs, ys, es = zip(*sorted(pts), strict=False)
                ax.errorbar(xs, ys, yerr=es, marker=marker, capsize=3, linewidth=2, label=label)
        ax.set_xlabel("Mean Emitted Tokens / Sample (SHD)")
        ax.set_ylabel("SHD Test Accuracy (%)")
        ax.set_title("WP2 Variable-Δt Sequence Modelling vs. Discrete & Log-Δt Controls")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "wp2_token_budget_pareto.png", dpi=180)
        plt.close(fig)

    if not df_wp4_agg.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        for _, r in df_wp4_agg.iterrows():
            x = float(r.get("peak_train_gpu_mb_mean", 0.0))
            y = float(r.get("test_acc_mean", 0.0)) * 100.0
            ax.scatter([x], [y], s=70)
            ax.annotate(str(r["group"]).split("/")[-1], (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("Peak Training GPU VRAM (MiB)")
        ax.set_ylabel("SHD Test Accuracy (%)")
        ax.set_title("WP4 Learning Rules: Accuracy vs. Peak Training VRAM")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "wp4_learning_rule_pareto.png", dpi=180)
        plt.close(fig)

    if not df_agg.empty:
        # 2. WP3 Discretization ablation bar chart (SigmaDelta K=64)
        disc_tags = [
            ("wp3_ablations/discretization/k64_zoh", "ZOH"),
            ("wp3_ablations/discretization/k64_dirac", "Dirac"),
            ("wp3_ablations/discretization/k64_bilinear", "Bilinear"),
            ("wp3_ablations/discretization/k64_euler", "Euler"),
        ]
        labels, means, stds = [], [], []
        for g_name, lbl in disc_tags:
            sub = df_agg[df_agg["group"] == g_name]
            if not sub.empty:
                labels.append(lbl)
                means.append(float(sub.iloc[0]["test_acc_mean"]) * 100.0)
                stds.append(float(sub.iloc[0].get("test_acc_std", 0.0)) * 100.0)
        if labels:
            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            ax.bar(labels, means, yerr=stds, capsize=4, alpha=0.88)
            ax.set_ylabel("SHD Test Accuracy (%)")
            ax.set_title("WP3 Continuous-Time Discretization (SigmaDelta K=64)")
            ax.set_ylim(min(means) - 8.0, min(100.0, max(means) + 5.0))
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(fig_dir / "wp3_discretization_ablation.png", dpi=180)
            plt.close(fig)

        # 3. WP3 Delta-t & Speed-scaling causal intervention on SigmaDelta K=16
        pert_models = [
            ("s5", "S5Baseline"),
            ("spiking_ssm_log_dt", "SpikingSSM+logΔt"),
            ("time_conditioned_s5", "TimeConditionedS5"),
            ("variable_dt_spiking_ssm", "VariableDtSpikingSSM"),
        ]
        pert_cols = [
            ("rob_dt_true_acc_mean", "True Δt"),
            ("rob_dt_shuf_acc_mean", "Shuffled Δt"),
            ("rob_dt_unif_acc_mean", "Uniform Δt"),
            ("rob_speed_05x_acc_mean", "0.5x Speed"),
            ("rob_speed_20x_acc_mean", "2.0x Speed"),
        ]
        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        x_idx = np.arange(len(pert_cols))
        width = 0.19
        plotted = False
        for i, (arch, lbl) in enumerate(pert_models):
            sub = df_agg[df_agg["group"] == f"wp2_shd/sigma_delta_k16/{arch}"]
            if sub.empty:
                continue
            vals = [float(sub.iloc[0].get(c, np.nan)) * 100.0 for c, _ in pert_cols]
            if not all(np.isnan(vals)):
                ax.bar(x_idx + (i - 1.5) * width, vals, width=width, label=lbl)
                plotted = True
        if plotted:
            ax.set_xticks(x_idx)
            ax.set_xticklabels([lbl for _, lbl in pert_cols])
            ax.set_ylabel("SHD Test Accuracy (%)")
            ax.set_title("WP3 Temporal Perturbation & Speed-Scaling Interventions (SigmaDelta K=16)")
            ax.legend(fontsize=8)
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(fig_dir / "wp3_temporal_perturbations.png", dpi=180)
        plt.close(fig)


def main() -> int:
    raw_root = Path("results/phase-3/raw")
    agg_dir = Path("results/phase-3/aggregated")
    fig_dir = Path("results/phase-3/figures")
    agg_dir.mkdir(parents=True, exist_ok=True)

    df_runs = collect_wp2_wp3_runs(raw_root)
    df_agg = aggregate_dataframe(df_runs, "group")
    if not df_runs.empty:
        df_runs.to_csv(agg_dir / "wp2_wp3_per_run_results.csv", index=False)
        df_agg.to_csv(agg_dir / "wp2_wp3_aggregated.csv", index=False)

    df_wp4, df_cl = collect_wp4_runs(raw_root)
    df_wp4_agg = aggregate_dataframe(df_wp4, "group")
    df_cl_agg = aggregate_dataframe(df_cl, "rule")
    if not df_wp4.empty:
        df_wp4.to_csv(agg_dir / "wp4_per_run_results.csv", index=False)
        df_wp4_agg.to_csv(agg_dir / "wp4_aggregated.csv", index=False)
    if not df_cl.empty:
        df_cl.to_csv(agg_dir / "wp4_split_shd_per_run.csv", index=False)
        df_cl_agg.to_csv(agg_dir / "wp4_split_shd_aggregated.csv", index=False)

    make_figures(df_agg, df_wp4_agg, fig_dir)

    print(
        json.dumps(
            {
                "wp2_wp3_runs": int(len(df_runs)),
                "wp2_wp3_groups": int(len(df_agg)),
                "wp4_supervised_runs": int(len(df_wp4)),
                "wp4_continual_runs": int(len(df_cl)),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    main()
