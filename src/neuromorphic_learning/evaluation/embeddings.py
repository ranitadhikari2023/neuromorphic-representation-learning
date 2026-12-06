"""Temporal representation and embedding quality evaluation interfaces for Phase 2 readiness.

Supports evaluating frozen embeddings, geometric separability, class-wise
distributions, temporal timing sensitivity, and token-budget representation curves
without fabricating unrun Phase 2 experimental results.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from neuromorphic_learning.data.base import RawEventBatch
from neuromorphic_learning.evaluation.accuracy import compute_classification_metrics
from neuromorphic_learning.models.base import (
    BaseSequenceModel,
    RawEventSequenceModel,
    TimestampedSequenceModel,
)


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
        if isinstance(batch, RawEventBatch):
            z = cast(RawEventSequenceModel, model).extract_embeddings(batch.to(dev))
            y = batch.targets
        else:
            x, y, lengths = batch
            z = model.extract_embeddings(x.to(dev), lengths=lengths.to(dev))
        embeds.append(z.detach().cpu().numpy())
        targets.append(y.detach().cpu().numpy())

    if not embeds:
        raise ValueError("Cannot collect embeddings from an empty DataLoader.")
    return np.concatenate(embeds, axis=0), np.concatenate(targets, axis=0)


@torch.no_grad()
def collect_tokenizer_embeddings(
    model: Any,
    dataloader: Any,
    device: torch.device | str = "cpu",
    max_batches: int | None = None,
    pooling: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Collect length-masked pooled tokenizer-level embeddings before the downstream backbone."""
    if not hasattr(model, "extract_tokenizer_embeddings"):
        raise NotImplementedError(f"{type(model).__name__} does not expose extract_tokenizer_embeddings().")
    dev = torch.device(device)
    model.eval()
    model.to(dev)

    embeds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for b_idx, batch in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break
        if isinstance(batch, RawEventBatch):
            z = model.extract_tokenizer_embeddings(batch.to(dev), pooling=pooling)
            y = batch.targets
        else:
            x, y, lengths = batch
            z = model.extract_tokenizer_embeddings(x.to(dev), lengths=lengths.to(dev), pooling=pooling)
        embeds.append(z.detach().cpu().numpy())
        targets.append(y.detach().cpu().numpy())

    if not embeds:
        raise ValueError("Cannot collect tokenizer embeddings from an empty DataLoader.")
    return np.concatenate(embeds, axis=0), np.concatenate(targets, axis=0)


@torch.no_grad()
def collect_backbone_and_tokenizer_embeddings(
    model: Any,
    dataloader: Any,
    device: torch.device | str = "cpu",
    max_batches: int | None = None,
    pooling: str = "mean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect backbone embeddings, tokenizer embeddings, and labels in a single pass."""
    from neuromorphic_learning.models.base import pool_sequence
    from neuromorphic_learning.models.tokenized_pipeline import TokenizedSequenceClassifier

    if not isinstance(model, TokenizedSequenceClassifier):
        z_bb_arr, y_arr = collect_model_embeddings(model, dataloader, device=device, max_batches=max_batches)
        z_tok_arr, _ = collect_tokenizer_embeddings(model, dataloader, device=device, max_batches=max_batches, pooling=pooling)
        return z_bb_arr, z_tok_arr, y_arr

    dev = torch.device(device)
    model.eval()
    model.to(dev)

    bb_embeds: list[np.ndarray] = []
    tok_embeds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for b_idx, batch in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break
        if isinstance(batch, RawEventBatch):
            b_dev = batch.to(dev)
            tok_out = model.tokenizer(b_dev, max_tokens=model.max_tokens)
            y = b_dev.targets
        else:
            x, y, lengths = batch
            tok_out = model._tokenize(x.to(dev), lengths=lengths.to(dev))
        safe_lengths = tok_out.token_lengths.clamp(min=1, max=max(1, int(tok_out.tokens.shape[1])))
        if getattr(model.backbone, "supports_timestamps", False):
            z_bb = cast(TimestampedSequenceModel, model.backbone).extract_embeddings(
                tok_out.tokens,
                lengths=safe_lengths,
                timestamps_us=tok_out.token_timestamps_us,
                durations_us=tok_out.sample_durations_us,
            )
        else:
            z_bb = model.backbone.extract_embeddings(tok_out.tokens, lengths=safe_lengths)
        z_tok = pool_sequence(tok_out.tokens, lengths=safe_lengths, mode=pooling)
        bb_embeds.append(z_bb.detach().cpu().numpy())
        tok_embeds.append(z_tok.detach().cpu().numpy())
        targets.append(y.detach().cpu().numpy())

    if not bb_embeds:
        raise ValueError("Cannot collect embeddings from an empty DataLoader.")
    return np.concatenate(bb_embeds, axis=0), np.concatenate(tok_embeds, axis=0), np.concatenate(targets, axis=0)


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
    max_iter: int = 1000,
    c_reg: float = 1.0,
    standardize: bool = True,
    val_embeddings: np.ndarray | torch.Tensor | None = None,
    val_labels: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    c_grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Train a deterministic linear classifier on frozen train embeddings and evaluate.

    Fits ``StandardScaler`` (when ``standardize=True``) and ``LogisticRegression``
    strictly on ``train_embeddings``. If ``val_embeddings`` and ``val_labels`` are
    provided, optionally tunes ``C`` across ``c_grid`` on the validation split only
    and reports validation and evaluation metrics separately.
    """
    z_tr = _to_numpy_2d(train_embeddings)
    y_tr = _to_numpy_1d(train_labels)
    z_ev = _to_numpy_2d(eval_embeddings)
    y_ev = _to_numpy_1d(eval_labels)

    if len(np.unique(y_tr)) < 2:
        return {
            "available": False,
            "reason": "Frozen linear probe requires at least 2 classes in training split.",
        }

    if standardize:
        scaler = StandardScaler()
        z_tr_scaled = scaler.fit_transform(z_tr)
        z_ev_scaled = scaler.transform(z_ev)
    else:
        scaler = None
        z_tr_scaled = z_tr
        z_ev_scaled = z_ev

    chosen_c = float(c_reg)
    val_metrics_report: dict[str, Any] | None = None
    if val_embeddings is not None and val_labels is not None:
        z_va = _to_numpy_2d(val_embeddings)
        y_va = _to_numpy_1d(val_labels)
        z_va_scaled = scaler.transform(z_va) if scaler is not None else z_va

        candidates = [float(c) for c in c_grid] if c_grid else [float(c_reg)]
        best_clf: LogisticRegression | None = None
        best_val_acc = -1.0
        best_val_metrics: dict[str, Any] = {}
        for cand_c in candidates:
            cand_clf = LogisticRegression(
                C=cand_c,
                max_iter=int(max_iter),
                random_state=int(seed),
            )
            cand_clf.fit(z_tr_scaled, y_tr)
            val_preds = cand_clf.predict(z_va_scaled)
            val_m = compute_classification_metrics(y_va, val_preds, include_confusion_matrix=False)
            if float(val_m["accuracy"]) > best_val_acc:
                best_val_acc = float(val_m["accuracy"])
                best_clf = cand_clf
                best_val_metrics = val_m
                chosen_c = cand_c
        assert best_clf is not None
        clf = best_clf
        val_metrics_report = {
            "val_samples": int(z_va.shape[0]),
            "accuracy": float(best_val_metrics["accuracy"]),
            "f1_macro": float(best_val_metrics["f1_macro"]),
        }
    else:
        clf = LogisticRegression(
            C=chosen_c,
            max_iter=int(max_iter),
            random_state=int(seed),
        )
        clf.fit(z_tr_scaled, y_tr)

    preds = clf.predict(z_ev_scaled)
    metrics = compute_classification_metrics(y_ev, preds, include_confusion_matrix=False)
    result: dict[str, Any] = {
        "available": True,
        "probe_type": "logistic_regression_frozen",
        "standardized": bool(standardize),
        "c_regularization": float(chosen_c),
        "tuned_on_validation": bool(val_embeddings is not None and c_grid is not None and len(c_grid) > 1),
        "seed": int(seed),
        "train_samples": int(z_tr.shape[0]),
        "eval_samples": int(z_ev.shape[0]),
        "accuracy": float(metrics["accuracy"]),
        "f1_macro": float(metrics["f1_macro"]),
    }
    if val_metrics_report is not None:
        result["validation"] = val_metrics_report
    return result


def perturb_raw_event_batch(
    batch: RawEventBatch,
    mode: str,
    sigma_us: float = 0.0,
    window_us: float = 10000.0,
    generator: torch.Generator | None = None,
) -> RawEventBatch:
    """Perturb raw microsecond timestamps per sample and re-sort monotonically.

    Modes:
    - ``jitter``: adds Gaussian timestamp noise ``N(0, sigma_us^2)``, clamps to
      ``[0, max_t]``, and re-sorts events monotonically per sample.
    - ``local_shuffle``: randomly permutes timestamps within ``window_us`` bins
      and re-sorts events monotonically per sample.
    """
    offsets = batch.offsets().cpu().tolist()
    t_cpu = batch.t_us.detach().cpu().to(torch.float64)
    x_cpu = batch.x.detach().cpu()
    p_cpu = batch.p.detach().cpu()
    durs_cpu = batch.durations_us.detach().cpu().to(torch.float64)

    t_out: list[torch.Tensor] = []
    x_out: list[torch.Tensor] = []
    p_out: list[torch.Tensor] = []
    new_durs: list[float] = []

    for b in range(batch.batch_size):
        start, end = int(offsets[b]), int(offsets[b + 1])
        t_b = t_cpu[start:end].clone()
        x_b = x_cpu[start:end].clone()
        p_b = p_cpu[start:end].clone()
        dur_b = float(durs_cpu[b].item())
        n_ev = int(t_b.numel())

        if n_ev > 0:
            t_cap = max(dur_b, float(t_b.max().item()))
            if mode == "jitter":
                if sigma_us > 0.0:
                    noise = torch.randn(n_ev, generator=generator, dtype=torch.float64) * float(sigma_us)
                    t_b = torch.clamp(t_b + noise, min=0.0, max=t_cap)
            elif mode == "local_shuffle":
                win = max(1.0, float(window_us))
                bins = torch.floor(t_b / win).to(torch.long)
                for b_id in torch.unique(bins):
                    mask = bins == b_id
                    cnt = int(mask.sum().item())
                    if cnt > 1:
                        perm = torch.randperm(cnt, generator=generator)
                        t_b[mask] = t_b[mask][perm]
            else:
                raise ValueError(f"Unsupported raw-event perturbation mode: {mode}")

            order = torch.argsort(t_b, stable=True)
            t_b = t_b[order]
            x_b = x_b[order]
            p_b = p_b[order]
            dur_b = max(dur_b, float(t_b[-1].item()), 1.0)

        t_out.append(t_b)
        x_out.append(x_b)
        p_out.append(p_b)
        new_durs.append(dur_b)

    t_all = torch.cat(t_out, dim=0)
    x_all = torch.cat(x_out, dim=0)
    p_all = torch.cat(p_out, dim=0)
    events = torch.stack([t_all, x_all.to(torch.float64), p_all.to(torch.float64)], dim=-1)
    return RawEventBatch(
        events=events,
        t_us=t_all,
        x=x_all,
        p=p_all,
        event_counts=batch.event_counts.detach().cpu().clone(),
        durations_us=torch.tensor(new_durs, dtype=torch.float64),
        targets=batch.targets.detach().cpu().clone(),
    )


@torch.no_grad()
def evaluate_raw_event_temporal_sensitivity(
    model: BaseSequenceModel,
    dataloader: Any,
    device: torch.device | str = "cpu",
    jitter_sigmas_us: Sequence[float] = (500.0, 1000.0, 2000.0, 5000.0, 10000.0),
    local_shuffle_window_us: float = 10000.0,
    seed: int = 42,
    max_batches: int | None = 10,
) -> dict[str, Any]:
    """Measure accuracy and embedding sensitivity to microsecond jitter and local shuffling."""
    dev = torch.device(device)
    model.eval()
    model.to(dev)
    gen = torch.Generator().manual_seed(int(seed))

    sigmas = [float(s) for s in jitter_sigmas_us]
    orig_correct = 0
    shuf_correct = 0
    jit_correct: dict[float, int] = {s: 0 for s in sigmas}
    total_samples = 0

    cos_shuf: list[torch.Tensor] = []
    l2_shuf: list[torch.Tensor] = []
    cos_jit: dict[float, list[torch.Tensor]] = {s: [] for s in sigmas}
    l2_jit: dict[float, list[torch.Tensor]] = {s: [] for s in sigmas}
    has_embeddings = True

    for b_idx, batch in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break
        if not isinstance(batch, RawEventBatch):
            raise TypeError("evaluate_raw_event_temporal_sensitivity requires RawEventBatch batches.")

        b_dev = batch.to(dev)
        y_dev = b_dev.targets
        bsz = b_dev.batch_size
        raw_model = cast(RawEventSequenceModel, model)
        out_orig = raw_model.forward_with_stats(b_dev)
        orig_correct += int((out_orig.logits.argmax(dim=-1) == y_dev).sum().item())
        total_samples += bsz

        z_orig: torch.Tensor | None = None
        if has_embeddings:
            try:
                z_orig = raw_model.extract_embeddings(b_dev)
            except NotImplementedError:
                has_embeddings = False

        shuf_batch = perturb_raw_event_batch(
            batch, mode="local_shuffle", window_us=local_shuffle_window_us, generator=gen
        ).to(dev)
        out_shuf = raw_model.forward_with_stats(shuf_batch)
        shuf_correct += int((out_shuf.logits.argmax(dim=-1) == y_dev).sum().item())
        if has_embeddings and z_orig is not None:
            z_shuf = raw_model.extract_embeddings(shuf_batch)
            cos_shuf.append(torch.nn.functional.cosine_similarity(z_orig, z_shuf, dim=-1).cpu())
            l2_shuf.append(torch.linalg.vector_norm(z_orig - z_shuf, dim=-1).cpu())

        for sigma in sigmas:
            jit_batch = perturb_raw_event_batch(batch, mode="jitter", sigma_us=sigma, generator=gen).to(dev)
            out_jit = raw_model.forward_with_stats(jit_batch)
            jit_correct[sigma] += int((out_jit.logits.argmax(dim=-1) == y_dev).sum().item())
            if has_embeddings and z_orig is not None:
                z_jit = raw_model.extract_embeddings(jit_batch)
                cos_jit[sigma].append(torch.nn.functional.cosine_similarity(z_orig, z_jit, dim=-1).cpu())
                l2_jit[sigma].append(torch.linalg.vector_norm(z_orig - z_jit, dim=-1).cpu())

    if total_samples == 0:
        return {"available": False, "reason": "Empty dataloader."}

    orig_acc = orig_correct / total_samples
    shuf_acc = shuf_correct / total_samples
    jitter_sweep: dict[str, Any] = {}
    for sigma in sigmas:
        j_acc = jit_correct[sigma] / total_samples
        jitter_sweep[str(int(sigma))] = {
            "sigma_us": sigma,
            "accuracy": float(j_acc),
            "accuracy_drop": float(orig_acc - j_acc),
            "embedding_cosine_similarity": float(torch.cat(cos_jit[sigma]).mean().item()) if has_embeddings else None,
            "embedding_l2_drift": float(torch.cat(l2_jit[sigma]).mean().item()) if has_embeddings else None,
        }

    default_key = str(int(sigmas[0])) if sigmas else None
    return {
        "available": True,
        "perturbation_scope": "raw_microsecond_events",
        "samples_evaluated": int(total_samples),
        "local_shuffle_window_us": float(local_shuffle_window_us),
        "original_accuracy": float(orig_acc),
        "temporal_shuffle": {
            "accuracy": float(shuf_acc),
            "accuracy_drop": float(orig_acc - shuf_acc),
            "embedding_cosine_similarity": float(torch.cat(cos_shuf).mean().item()) if has_embeddings else None,
            "embedding_l2_drift": float(torch.cat(l2_shuf).mean().item()) if has_embeddings else None,
        },
        "temporal_jitter": jitter_sweep[default_key] if default_key is not None else {},
        "jitter_sweep_us": jitter_sweep,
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
    """Measure task and embedding sensitivity to temporal order permutation and jitter."""
    first_batch = next(iter(dataloader), None)
    if first_batch is None:
        return {"available": False, "reason": "Empty dataloader."}
    if isinstance(first_batch, RawEventBatch):
        return evaluate_raw_event_temporal_sensitivity(
            model=model,
            dataloader=dataloader,
            device=device,
            seed=seed,
            max_batches=max_batches,
        )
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
    val_embeddings: np.ndarray | torch.Tensor | None = None,
    val_labels: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    seed: int = 42,
    c_grid: Sequence[float] | None = None,
    standardize: bool = True,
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
            val_embeddings=val_embeddings,
            val_labels=val_labels,
            seed=seed,
            c_grid=c_grid,
            standardize=standardize,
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
