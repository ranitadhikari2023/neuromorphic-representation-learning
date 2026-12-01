"""Temporal representation and embedding quality evaluation interfaces for Phase 2 readiness.

Supports evaluating frozen embeddings, geometric separability, class-wise
distributions, temporal timing sensitivity, and token-budget representation curves
without fabricating unrun Phase 2 experimental results.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score

from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics
from neuromorphic_learning.models.base import BaseSequenceModel


def _to_numpy_2d(embeddings: np.ndarray | torch.Tensor) -> np.ndarray:
    arr = embeddings.detach().cpu().numpy() if isinstance(embeddings, torch.Tensor) else np.asarray(embeddings)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D embeddings (N, D), got shape {arr.shape}")
    return arr


def _to_numpy_1d(labels: Sequence[int] | np.ndarray | torch.Tensor) -> np.ndarray:
    arr = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    return np.asarray(arr, dtype=np.int64).reshape(-1)


@torch.no_grad()
def collect_model_embeddings(
    model: BaseSequenceModel,
    dataloader: Any,
    device: torch.device | str = "cpu",
    max_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect pooled embeddings and labels from a ``BaseSequenceModel``."""
    dev = torch.device(device)
    model.eval()
    model.to(dev)

    embeds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for b_idx, batch in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x, y, lengths = batch
        z = model.extract_embeddings(x.to(dev), lengths=lengths.to(dev))
        embeds.append(z.detach().cpu().numpy())
        targets.append(y.detach().cpu().numpy())

    if not embeds:
        raise ValueError("Cannot collect embeddings from an empty DataLoader.")
    return np.concatenate(embeds, axis=0), np.concatenate(targets, axis=0)


def compute_embedding_dimensionality(embeddings: np.ndarray | torch.Tensor) -> dict[str, Any]:
    """Summarize nominal dimensionality, effective SVD rank, and 95% variance rank."""
    z = _to_numpy_2d(embeddings)
    n_samples, dim = z.shape
    norms = np.linalg.norm(z, axis=1)
    centered = z - z.mean(axis=0, keepdims=True)
    singular_vals = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    var = singular_vals**2
    total_var = float(var.sum())

    if total_var <= 1e-12:
        eff_rank = 0.0
        pca_dim_95 = 0
    else:
        probs = var / total_var
        nonzero = probs[probs > 1e-12]
        entropy = float(-np.sum(nonzero * np.log(nonzero)))
        eff_rank = float(np.exp(entropy))
        cum_var = np.cumsum(probs)
        pca_dim_95 = int(np.searchsorted(cum_var, 0.95) + 1)

    return {
        "num_samples": int(n_samples),
        "embedding_dim": int(dim),
        "effective_rank": eff_rank,
        "pca_dim_95_variance": min(int(dim), pca_dim_95),
        "mean_l2_norm": float(norms.mean()),
        "std_l2_norm": float(norms.std()),
    }


def compute_classwise_embedding_stats(
    embeddings: np.ndarray | torch.Tensor,
    labels: Sequence[int] | np.ndarray | torch.Tensor,
) -> dict[str, Any]:
    """Compute per-class sample counts, norm statistics, intra-class spread, and centroid margins."""
    z = _to_numpy_2d(embeddings)
    y = _to_numpy_1d(labels)
    if z.shape[0] != y.shape[0]:
        raise ValueError(f"Mismatched sample count: {z.shape[0]} embeddings vs {y.shape[0]} labels")

    classes = np.unique(y)
    centroids: dict[int, np.ndarray] = {}
    per_class: dict[str, Any] = {}

    for cls in classes:
        cls_int = int(cls)
        mask = y == cls
        z_c = z[mask]
        centroid = z_c.mean(axis=0)
        centroids[cls_int] = centroid
        norms = np.linalg.norm(z_c, axis=1)
        dists_to_centroid = np.linalg.norm(z_c - centroid, axis=1)
        per_class[str(cls_int)] = {
            "count": int(mask.sum()),
            "norm_mean": float(norms.mean()),
            "norm_std": float(norms.std()),
            "intra_class_rms_spread": float(np.sqrt(np.mean(dists_to_centroid**2))),
        }

    if len(classes) >= 2:
        centroid_mat = np.stack([centroids[int(c)] for c in classes], axis=0)
        diffs = centroid_mat[:, None, :] - centroid_mat[None, :, :]
        pairwise = np.linalg.norm(diffs, axis=-1)
        np.fill_diagonal(pairwise, np.inf)
        nearest_dists = pairwise.min(axis=1)
        for idx, cls in enumerate(classes):
            per_class[str(int(cls))]["nearest_other_centroid_distance"] = float(nearest_dists[idx])

    return {
        "num_classes": int(len(classes)),
        "per_class": per_class,
    }


def compute_embedding_separability(
    embeddings: np.ndarray | torch.Tensor,
    labels: Sequence[int] | np.ndarray | torch.Tensor,
) -> dict[str, Any]:
    """Compute intra/inter-class cosine similarity, Fisher ratio, and Silhouette score."""
    z = _to_numpy_2d(embeddings)
    y = _to_numpy_1d(labels)
    if z.shape[0] != y.shape[0]:
        raise ValueError(f"Mismatched sample count: {z.shape[0]} embeddings vs {y.shape[0]} labels")

    classes = np.unique(y)
    if len(classes) < 2:
        return {
            "available": False,
            "reason": "Separability metrics require at least 2 distinct classes.",
        }

    norms = np.linalg.norm(z, axis=1, keepdims=True)
    z_norm = z / np.maximum(norms, 1e-12)
    global_mean = z.mean(axis=0)

    centroids: list[np.ndarray] = []
    centroids_norm: list[np.ndarray] = []
    intra_cos_vals: list[float] = []
    intra_dist_vals: list[float] = []
    scatter_within = 0.0
    scatter_between = 0.0

    for cls in classes:
        mask = y == cls
        z_c = z[mask]
        z_cn = z_norm[mask]
        c_mean = z_c.mean(axis=0)
        centroids.append(c_mean)
        c_norm_vec = c_mean / max(float(np.linalg.norm(c_mean)), 1e-12)
        centroids_norm.append(c_norm_vec)

        cos_to_c = z_cn @ c_norm_vec
        dist_to_c = np.linalg.norm(z_c - c_mean, axis=1)
        intra_cos_vals.append(float(cos_to_c.mean()))
        intra_dist_vals.append(float(dist_to_c.mean()))
        scatter_within += float(np.sum((z_c - c_mean) ** 2))
        scatter_between += float(mask.sum()) * float(np.sum((c_mean - global_mean) ** 2))

    c_mat = np.stack(centroids, axis=0)
    cn_mat = np.stack(centroids_norm, axis=0)
    triu_idx = np.triu_indices(len(classes), k=1)
    inter_cos = (cn_mat @ cn_mat.T)[triu_idx]
    inter_dist = np.linalg.norm(c_mat[:, None, :] - c_mat[None, :, :], axis=-1)[triu_idx]

    sil: float | None = None
    if z.shape[0] > len(classes):
        try:
            sil = float(silhouette_score(z, y, metric="euclidean"))
        except Exception:
            sil = None

    return {
        "available": True,
        "mean_intra_class_cosine_similarity": float(np.mean(intra_cos_vals)),
        "mean_inter_centroid_cosine_similarity": float(np.mean(inter_cos)),
        "mean_intra_class_distance": float(np.mean(intra_dist_vals)),
        "mean_inter_centroid_distance": float(np.mean(inter_dist)),
        "fisher_discriminant_ratio": float(scatter_between / max(scatter_within, 1e-12)),
        "silhouette_score": sil,
    }


def evaluate_frozen_linear_probe(
    train_embeddings: np.ndarray | torch.Tensor,
    train_labels: Sequence[int] | np.ndarray | torch.Tensor,
    eval_embeddings: np.ndarray | torch.Tensor,
    eval_labels: Sequence[int] | np.ndarray | torch.Tensor,
    seed: int = 42,
    max_iter: int = 500,
    c_reg: float = 1.0,
) -> dict[str, Any]:
    """Train a deterministic linear classifier on frozen embeddings and evaluate accuracy/F1."""
    z_tr = _to_numpy_2d(train_embeddings)
    y_tr = _to_numpy_1d(train_labels)
    z_ev = _to_numpy_2d(eval_embeddings)
    y_ev = _to_numpy_1d(eval_labels)

    if len(np.unique(y_tr)) < 2:
        return {
            "available": False,
            "reason": "Frozen linear probe requires at least 2 classes in training split.",
        }

    clf = LogisticRegression(
        C=float(c_reg),
        max_iter=int(max_iter),
        random_state=int(seed),
    )
    clf.fit(z_tr, y_tr)
    preds = clf.predict(z_ev)
    metrics = compute_classification_metrics(y_ev, preds, include_confusion_matrix=False)
    return {
        "available": True,
        "probe_type": "logistic_regression_frozen",
        "c_regularization": float(c_reg),
        "seed": int(seed),
        "train_samples": int(z_tr.shape[0]),
        "eval_samples": int(z_ev.shape[0]),
        "accuracy": float(metrics["accuracy"]),
        "f1_macro": float(metrics["f1_macro"]),
    }


@torch.no_grad()
def evaluate_temporal_sensitivity(
    model: BaseSequenceModel,
    dataloader: Any,
    device: torch.device | str = "cpu",
    jitter_std_steps: float = 1.0,
    seed: int = 42,
    max_batches: int | None = 10,
) -> dict[str, Any]:
    """Measure task and embedding sensitivity to temporal order permutation and frame jitter.

    Perturbs the temporal axis within valid sequence lengths ``lengths``:
    - ``temporal_shuffle``: randomly permutes timesteps inside ``[0, length)``.
    - ``temporal_jitter``: shifts frames per sample by rounded Gaussian step jitter.
    """
    dev = torch.device(device)
    model.eval()
    model.to(dev)
    gen = torch.Generator().manual_seed(int(seed))

    orig_correct = 0
    shuf_correct = 0
    jit_correct = 0
    total_samples = 0

    cos_shuf: list[torch.Tensor] = []
    cos_jit: list[torch.Tensor] = []
    l2_shuf: list[torch.Tensor] = []
    l2_jit: list[torch.Tensor] = []
    has_embeddings = True

    for b_idx, batch in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x, y, lengths = batch
        x_dev = x.to(dev)
        y_dev = y.to(dev)
        len_dev = lengths.to(dev)
        bsz, t_max = int(x_dev.shape[0]), int(x_dev.shape[1])

        x_shuf = x_dev.clone()
        x_jit = torch.zeros_like(x_dev)
        shifts = torch.round(torch.randn(bsz, generator=gen) * float(jitter_std_steps)).to(torch.long)

        for i in range(bsz):
            v_len = int(max(1, min(t_max, int(lengths[i].item()))))
            perm = torch.randperm(v_len, generator=gen, device=dev)
            x_shuf[i, :v_len] = x_dev[i, perm]

            shift = int(shifts[i].item())
            if shift == 0:
                x_jit[i, :v_len] = x_dev[i, :v_len]
            elif shift > 0 and shift < v_len:
                x_jit[i, shift:v_len] = x_dev[i, : v_len - shift]
            elif shift < 0 and (-shift) < v_len:
                x_jit[i, : v_len + shift] = x_dev[i, -shift:v_len]

        out_orig = model.forward_with_stats(x_dev, lengths=len_dev)
        out_shuf = model.forward_with_stats(x_shuf, lengths=len_dev)
        out_jit = model.forward_with_stats(x_jit, lengths=len_dev)

        orig_correct += int((out_orig.logits.argmax(dim=-1) == y_dev).sum().item())
        shuf_correct += int((out_shuf.logits.argmax(dim=-1) == y_dev).sum().item())
        jit_correct += int((out_jit.logits.argmax(dim=-1) == y_dev).sum().item())
        total_samples += bsz

        if has_embeddings:
            try:
                z_orig = model.extract_embeddings(x_dev, lengths=len_dev)
                z_shuf = model.extract_embeddings(x_shuf, lengths=len_dev)
                z_jit = model.extract_embeddings(x_jit, lengths=len_dev)
                cos_shuf.append(torch.nn.functional.cosine_similarity(z_orig, z_shuf, dim=-1).cpu())
                cos_jit.append(torch.nn.functional.cosine_similarity(z_orig, z_jit, dim=-1).cpu())
                l2_shuf.append(torch.linalg.vector_norm(z_orig - z_shuf, dim=-1).cpu())
                l2_jit.append(torch.linalg.vector_norm(z_orig - z_jit, dim=-1).cpu())
            except NotImplementedError:
                has_embeddings = False

    if total_samples == 0:
        return {"available": False, "reason": "Empty dataloader."}

    orig_acc = orig_correct / total_samples
    shuf_acc = shuf_correct / total_samples
    jit_acc = jit_correct / total_samples
    result: dict[str, Any] = {
        "available": True,
        "samples_evaluated": int(total_samples),
        "jitter_std_steps": float(jitter_std_steps),
        "original_accuracy": float(orig_acc),
        "temporal_shuffle": {
            "accuracy": float(shuf_acc),
            "accuracy_drop": float(orig_acc - shuf_acc),
            "embedding_cosine_similarity": float(torch.cat(cos_shuf).mean().item()) if has_embeddings else None,
            "embedding_l2_drift": float(torch.cat(l2_shuf).mean().item()) if has_embeddings else None,
        },
        "temporal_jitter": {
            "accuracy": float(jit_acc),
            "accuracy_drop": float(orig_acc - jit_acc),
            "embedding_cosine_similarity": float(torch.cat(cos_jit).mean().item()) if has_embeddings else None,
            "embedding_l2_drift": float(torch.cat(l2_jit).mean().item()) if has_embeddings else None,
        },
    }
    return result


def evaluate_embedding_quality(
    embeddings: np.ndarray | torch.Tensor,
    labels: Sequence[int] | np.ndarray | torch.Tensor,
    train_embeddings: np.ndarray | torch.Tensor | None = None,
    train_labels: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute a unified embedding quality report (dimensionality, separability, class stats, probe)."""
    report: dict[str, Any] = {
        "available": True,
        "dimensionality": compute_embedding_dimensionality(embeddings),
        "separability": compute_embedding_separability(embeddings, labels),
        "classwise_distribution": compute_classwise_embedding_stats(embeddings, labels),
    }
    if train_embeddings is not None and train_labels is not None:
        report["frozen_linear_probe"] = evaluate_frozen_linear_probe(
            train_embeddings=train_embeddings,
            train_labels=train_labels,
            eval_embeddings=embeddings,
            eval_labels=labels,
            seed=seed,
        )
    else:
        report["frozen_linear_probe"] = {
            "available": False,
            "reason": "Provide train_embeddings and train_labels to evaluate a frozen linear probe.",
        }
    return report


def summarize_token_budget_curve(operating_points: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Structure representation quality vs. token budget vs. compute Pareto operating points."""
    sorted_pts = sorted(
        [dict(pt) for pt in operating_points],
        key=lambda p: float(p.get("mean_tokens_per_sample", p.get("token_budget", 0.0))),
    )
    return {
        "num_operating_points": len(sorted_pts),
        "operating_points": sorted_pts,
        "axes": {
            "x_token_rate": "mean_tokens_per_sample / average_tokens_per_sec",
            "y_embedding_quality": "accuracy / frozen_probe_accuracy / fisher_discriminant_ratio",
            "z_compute_cost": "synops_total_per_sample / estimated_total_energy_uj",
        },
    }
