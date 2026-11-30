"""Generate Phase 1 baseline comparison plots using Matplotlib and Seaborn."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot Phase 1 multi-seed baseline metrics.")
    parser.add_argument("--experiments-dir", default="experiments/phase-1/shd_multi_seed")
    parser.add_argument("--per-run-csv", default="results/phase-1/shd_multi_seed/per_run_results.csv")
    parser.add_argument("--out-dir", default="results/phase-1/figures")
    parser.add_argument("--title-prefix", default="SHD")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.per_run_csv)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

    # 1. Test accuracy comparison (multi-seed)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    order = (
        df.groupby("model")["test_acc"].mean().sort_values(ascending=False).index.tolist()
    )
    sns.barplot(data=df, x="model", y="test_acc", order=order, errorbar="sd", capsize=0.15, ax=ax)
    sns.stripplot(data=df, x="model", y="test_acc", order=order, color="black", size=5, ax=ax)
    ax.set_title(f"{args.title_prefix}: Multi-Seed Test Accuracy (3 seeds)")
    ax.set_ylabel("Test Accuracy")
    ax.set_xlabel("Baseline Architecture")
    ax.set_ylim(0.0, 1.0)
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.title_prefix.lower()}_test_accuracy.png", dpi=200)
    plt.close(fig)

    # 2. Accuracy vs. Estimated Operation Energy (log scale)
    agg = (
        df.groupby("model", as_index=False)
        .agg(
            test_acc=("test_acc", "mean"),
            test_acc_std=("test_acc", "std"),
            est_energy_uj=("est_energy_uj", "mean"),
            params=("params", "first"),
        )
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for _, row in agg.iterrows():
        ax.errorbar(
            row["est_energy_uj"],
            row["test_acc"],
            yerr=row["test_acc_std"],
            fmt="o",
            markersize=9,
            capsize=4,
            label=f"{row['model']} ({int(row['params']//1000)}k)",
        )
    ax.set_xscale("log")
    ax.set_title(f"{args.title_prefix}: Test Accuracy vs. Estimated Op Energy (45nm CMOS Proxy)")
    ax.set_xlabel("Estimated Operation Energy per Sample (uJ, log scale — analytical proxy)")
    ax.set_ylabel("Mean Test Accuracy")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.title_prefix.lower()}_accuracy_vs_estimated_energy.png", dpi=200)
    plt.close(fig)

    # 3. Quantization sensitivity across models (from seed_42 benchmark reports)
    q_rows = []
    exp_root = Path(args.experiments_dir)
    for bench_path in sorted(exp_root.rglob("seed_42/benchmark_report.json")):
        data = json.loads(bench_path.read_text(encoding="utf-8"))
        arch = data["model_architecture"]
        q = data.get("quantization_sensitivity", {})
        for mode_key, label in (
            ("fp32", "FP32"),
            ("fp16", "FP16"),
            ("int8_simulated", "INT8 (sim)"),
            ("int4_simulated", "INT4 (sim)"),
        ):
            if q.get(mode_key, {}).get("supported"):
                q_rows.append(
                    {"model": arch, "precision": label, "accuracy": q[mode_key]["accuracy"]}
                )

    if q_rows:
        q_df = pd.DataFrame(q_rows)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        sns.lineplot(data=q_df, x="precision", y="accuracy", hue="model", marker="o", ax=ax)
        ax.set_title(f"{args.title_prefix}: Preliminary Quantization Sensitivity (Seed 42)")
        ax.set_ylabel("Test Accuracy")
        ax.set_xlabel("Weight / Execution Precision")
        ax.set_ylim(0.0, 1.0)
        fig.tight_layout()
        fig.savefig(out_dir / f"{args.title_prefix.lower()}_quantization_sensitivity.png", dpi=200)
        plt.close(fig)

    print(f"Saved figures to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
