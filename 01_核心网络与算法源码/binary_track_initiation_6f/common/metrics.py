from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    split: str
    objective: str
    metrics: dict[str, float]
    sweep: list[dict[str, float]]


def binary_initiation_metrics(scores: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    score_tensor = scores.detach().cpu().float()
    label_tensor = labels.detach().cpu().float()
    pred = score_tensor >= float(threshold)
    truth = label_tensor > 0.5
    tp = int((pred & truth).sum().item())
    fp = int((pred & ~truth).sum().item())
    fn = int((~pred & truth).sum().item())
    tn = int((~pred & ~truth).sum().item())
    positive_total = tp + fn
    false_total = fp + tn
    predicted_total = tp + fp
    precision = tp / max(predicted_total, 1)
    pt = tp / max(positive_total, 1)
    pf_paper = fp / max(predicted_total, 1)
    fpr_candidate = fp / max(false_total, 1)
    fdr = fp / max(predicted_total, 1)
    f1 = 2.0 * precision * pt / max(precision + pt, 1.0e-12)
    return {
        "threshold": float(threshold),
        "TP": float(tp),
        "FP": float(fp),
        "FN": float(fn),
        "TN": float(tn),
        "Pt": pt,
        "TDR": pt,
        "Pf_paper": pf_paper,
        "FDR": fdr,
        "FPR_candidate": fpr_candidate,
        "precision": precision,
        "F1": f1,
    }


def choose_validation_threshold(scores: torch.Tensor, labels: torch.Tensor, objective: str = "f1") -> ThresholdSelection:
    if objective.lower() != "f1":
        raise ValueError(f"Unsupported threshold objective: {objective}")
    s = scores.detach().cpu().double().reshape(-1)
    y = (labels.detach().cpu().float().reshape(-1) > 0.5)
    n = int(s.numel())
    if n == 0:
        m = binary_initiation_metrics(scores, labels, 0.5)
        return ThresholdSelection(0.5, "val", objective, m, [m])
    order = torch.argsort(s, descending=True)
    s_sorted = s[order]
    y_sorted = y[order].to(torch.int64)
    pos_total = int(y_sorted.sum().item())
    neg_total = n - pos_total

    diff = torch.nonzero(s_sorted[:-1] > s_sorted[1:], as_tuple=False).reshape(-1)
    mid_th = 0.5 * (s_sorted[diff] + s_sorted[diff + 1])
    thresholds = torch.cat([
        (s_sorted[-1] - 1.0).unsqueeze(0),
        mid_th.flip(0),
        (s_sorted[0] + 1.0).unsqueeze(0),
    ])
    tp_cum = torch.cumsum(y_sorted, dim=0)
    pred_tot = torch.cat([
        torch.tensor([n], dtype=torch.int64),
        (diff + 1).flip(0),
        torch.tensor([0], dtype=torch.int64),
    ]).double()
    tp = torch.cat([
        torch.tensor([pos_total], dtype=torch.int64),
        tp_cum[diff].flip(0),
        torch.tensor([0], dtype=torch.int64),
    ]).double()
    fp = pred_tot - tp
    prec = tp / pred_tot.clamp_min(1.0)
    pt = tp / max(float(pos_total), 1.0)
    pf_paper = fp / pred_tot.clamp_min(1.0)
    fpr_cand = fp / max(float(neg_total), 1.0)
    f1 = 2.0 * prec * pt / (prec + pt).clamp_min(1e-12)

    f1_l, pt_l, pf_l, fpr_l = f1.tolist(), pt.tolist(), pf_paper.tolist(), fpr_cand.tolist()
    max_f1 = max(f1_l)
    best_i = 0
    best_key = (-1.0, -1.0, -1.0, -1.0)
    for i, v in enumerate(f1_l):
        if v >= max_f1 - 1e-12:
            key = (v, pt_l[i], -pf_l[i], -fpr_l[i])
            if key > best_key:
                best_key = key
                best_i = i
    best_th = float(thresholds[best_i].item())
    best_m = binary_initiation_metrics(scores, labels, best_th)
    return ThresholdSelection(best_th, "val", objective, best_m, [best_m])


def choose_best_f1_threshold(scores: torch.Tensor, labels: torch.Tensor) -> tuple[float, list[dict[str, float]]]:
    selection = choose_validation_threshold(scores, labels, objective="f1")
    return selection.threshold, selection.sweep
