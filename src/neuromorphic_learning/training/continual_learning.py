"""Split-SHD class-incremental continual learning benchmark (4 tasks x 5 classes) (WP4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from neuromorphic_learning.data.datasets.phase3.token_cache import (
    FrozenTokenDataset,
    frozen_token_collate,
)
from neuromorphic_learning.training.eprop import EPropSpikingSequenceModel, train_eprop_epoch
from neuromorphic_learning.training.predictive_coding import (
    HybridLocalPCReadout,
    TemporalSpikingPCN,
    train_pcn_epoch,
)
from neuromorphic_learning.utils.reproducibility import make_torch_generator, seed_worker

SPLIT_SHD_TASKS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),
    (5, 6, 7, 8, 9),
    (10, 11, 12, 13, 14),
    (15, 16, 17, 18, 19),
)


def build_split_shd_task_loaders(
    train_ds: FrozenTokenDataset,
    test_ds: FrozenTokenDataset,
    batch_size: int = 32,
    seed: int = 42,
    task_groups: tuple[tuple[int, ...], ...] = SPLIT_SHD_TASKS,
) -> list[tuple[DataLoader[Any], DataLoader[Any], tuple[int, ...]]]:
    """Partition FrozenTokenDataset into sequential class-disjoint tasks."""
    tr_labels = train_ds.targets.numpy()
    te_labels = test_ds.targets.numpy()
    loaders: list[tuple[DataLoader[Any], DataLoader[Any], tuple[int, ...]]] = []

    for task_id, cls_tuple in enumerate(task_groups):
        tr_idx = np.where(np.isin(tr_labels, cls_tuple))[0].tolist()
        te_idx = np.where(np.isin(te_labels, cls_tuple))[0].tolist()
        tr_loader = DataLoader(
            Subset(train_ds, tr_idx),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=frozen_token_collate,
            worker_init_fn=seed_worker,
            generator=make_torch_generator(seed + task_id),
        )
        te_loader = DataLoader(
            Subset(test_ds, te_idx),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=frozen_token_collate,
        )
        loaders.append((tr_loader, te_loader, cls_tuple))
    return loaders


def compute_continual_learning_metrics(acc_matrix: list[list[float]]) -> dict[str, Any]:
    """Compute Average Incremental Accuracy, Backward Transfer (BWT), and Forgetting.

    Sign Convention (Lopez-Paz & Ranzato, 2017):
    ``BWT = (1 / (T - 1)) * sum_{j=0}^{T-2} (R_{T-1, j} - R_{j, j})``.
    Negative BWT indicates catastrophic forgetting; positive BWT indicates backward gain.
    """
    n_tasks = len(acc_matrix)
    final_row = acc_matrix[-1]
    avg_final_acc = float(np.mean(final_row))
    avg_incremental = float(np.mean([np.mean(acc_matrix[t][: t + 1]) for t in range(n_tasks)]))

    if n_tasks < 2:
        bwt = 0.0
        forgetting = 0.0
    else:
        bwt_vals = [acc_matrix[-1][j] - acc_matrix[j][j] for j in range(n_tasks - 1)]
        bwt = float(np.mean(bwt_vals))
        fgt_vals = [max(acc_matrix[t][j] for t in range(j, n_tasks)) - acc_matrix[-1][j] for j in range(n_tasks - 1)]
        forgetting = float(np.mean(fgt_vals))

    return {
        "bwt_sign_convention": "R_{T,j} - R_{j,j} (negative = forgetting, positive = backward improvement)",
        "num_tasks": n_tasks,
        "accuracy_matrix": acc_matrix,
        "final_average_accuracy": avg_final_acc,
        "average_incremental_accuracy": avg_incremental,
        "backward_transfer_bwt": bwt,
        "mean_forgetting": forgetting,
    }


@torch.no_grad()
def _eval_task_acc(model: Any, loader: DataLoader[Any], device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        b_dev = batch.to(device)
        safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
        if getattr(model, "supports_timestamps", False):
            out = model.forward_with_stats(
                b_dev.tokens, lengths=safe_l, timestamps_us=b_dev.token_timestamps_us
            )
        else:
            out = model.forward_with_stats(b_dev.tokens, lengths=safe_l)
        correct += int((out.logits.argmax(-1) == b_dev.targets).sum().item())
        total += int(b_dev.targets.shape[0])
    return float(correct / max(1, total))


def run_split_shd_continual_benchmark(
    model: Any,
    rule_name: str,
    task_loaders: list[tuple[DataLoader[Any], DataLoader[Any], tuple[int, ...]]],
    device: torch.device,
    epochs_per_task: int = 3,
    lr: float = 1e-3,
) -> dict[str, Any]:
    """Sequentially train a model across Split-SHD tasks and measure BWT & forgetting."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_tasks = len(task_loaders)
    acc_matrix: list[list[float]] = []

    for _t_idx, (tr_loader, _, _) in enumerate(task_loaders):
        for _ in range(epochs_per_task):
            if rule_name == "eprop":
                assert isinstance(model, EPropSpikingSequenceModel)
                train_eprop_epoch(model, tr_loader, optimizer, device=device)
            elif rule_name in ("pcn_d1", "pcn_d2"):
                assert isinstance(model, (TemporalSpikingPCN, HybridLocalPCReadout))
                ro_opt = optimizer if isinstance(model, HybridLocalPCReadout) else None
                train_pcn_epoch(model, tr_loader, device=device, readout_optimizer=ro_opt)
            else:
                model.train()
                for batch in tr_loader:
                    b_dev = batch.to(device)
                    safe_l = b_dev.token_lengths.clamp(min=1, max=max(1, int(b_dev.tokens.shape[1])))
                    optimizer.zero_grad(set_to_none=True)
                    if getattr(model, "supports_timestamps", False):
                        out = model.forward_with_stats(
                            b_dev.tokens, lengths=safe_l, timestamps_us=b_dev.token_timestamps_us
                        )
                    else:
                        out = model.forward_with_stats(b_dev.tokens, lengths=safe_l)
                    loss = criterion(out.logits, b_dev.targets)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

        row = [_eval_task_acc(model, task_loaders[j][1], device) for j in range(n_tasks)]
        acc_matrix.append(row)

    metrics = compute_continual_learning_metrics(acc_matrix)
    metrics["learning_rule"] = rule_name
    metrics["epochs_per_task"] = epochs_per_task
    return metrics
