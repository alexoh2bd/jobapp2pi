"""
Within- and between-class trace statistics for embedding matrices (e.g. ImageNet val).

For each class y with enough samples, we form the class covariance C_y (unbiased,
matching ``numpy.cov``). The *within-class* scalar is the **unweighted** mean of
``trace(C_y)`` over classes with n_y >= 2.

The *between-class* scalar is ``trace(Cov(M))`` where rows of M are class means
``mu_y`` (one row per class with at least one sample). Classes with no samples are
dropped from M.

**Sanity check (SIGReg / isotropy):** If pooled embeddings are approximately
``N(0, I)``, then ``trace(Cov(Z)) ≈ d``. The sum ``within + between`` uses the
**unweighted** definitions above and is **not** guaranteed to equal ``d`` or
``trace(Cov(Z))`` exactly; compare magnitudes rather than expecting equality.
Weighted within/between (law of total covariance) aligns with ``trace(Cov(Z))``.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np


def compute_within_between_traces(
    z: np.ndarray,
    labels: np.ndarray,
    *,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Compute unweighted mean within-class trace and between-class trace of class means.

    Parameters
    ----------
    z
        Embeddings of shape ``(N, d)``.
    labels
        Integer class indices, shape ``(N,)``, in ``[0, num_classes-1]`` if
        ``num_classes`` is given; otherwise inferred as ``max(labels) + 1``.
    num_classes
        If set, loop ``y = 0 .. num_classes - 1``. Otherwise ``K = max(labels) + 1``.

    Returns
    -------
    dict with keys:
        ``within``, ``between``, ``sum_wb``, ``d``, ``N``, ``K``,
        ``num_classes_with_ge2`` (count used for within average),
        ``num_classes_with_ge1`` (rows used for between),
        ``trace_cov_total`` (``trace(Cov(Z))`` over all N points),
        ``per_class_n`` (length-K array of counts),
    """
    z = np.asarray(z, dtype=np.float64)
    labels = np.asarray(labels).reshape(-1)
    if z.shape[0] != len(labels):
        raise ValueError(f"z rows ({z.shape[0]}) must match labels ({len(labels)})")
    if z.ndim != 2:
        raise ValueError(f"z must be 2D (N, d), got shape {z.shape}")

    N, d = z.shape
    if num_classes is None:
        K = int(labels.max()) + 1
    else:
        K = int(num_classes)

    traces_w: list[float] = []
    mus: list[np.ndarray] = []
    per_class_n = np.zeros(K, dtype=np.int64)

    for y in range(K):
        idx = np.flatnonzero(labels == y)
        n_y = int(idx.size)
        per_class_n[y] = n_y
        if n_y == 0:
            mus.append(np.full(d, np.nan))
            continue
        zy = z[idx]
        mu_y = zy.mean(axis=0)
        mus.append(mu_y)
        if n_y >= 2:
            cy = np.cov(zy, rowvar=False)
            traces_w.append(float(np.trace(cy)))

    if not traces_w:
        within = float("nan")
    else:
        within = float(np.mean(traces_w))

    m = np.stack(mus, axis=0)
    valid = np.isfinite(m).all(axis=1)
    mu_valid = m[valid]
    n_between = int(mu_valid.shape[0])
    if n_between <= 1:
        between = float("nan")
    else:
        cov_between = np.cov(mu_valid, rowvar=False)
        between = float(np.trace(cov_between))

    sum_wb = within + between if np.isfinite(within) and np.isfinite(between) else float("nan")

    if N <= 1:
        trace_cov_total = float("nan")
    else:
        cov_all = np.cov(z, rowvar=False)
        trace_cov_total = float(np.trace(cov_all))

    return {
        "within": within,
        "between": between,
        "sum_wb": sum_wb,
        "d": d,
        "N": N,
        "K": K,
        "num_classes_with_ge2": len(traces_w),
        "num_classes_with_ge1": n_between,
        "trace_cov_total": trace_cov_total,
        "per_class_n": per_class_n,
    }


def _load_array(path: str) -> np.ndarray:
    path_lower = path.lower()
    if path_lower.endswith(".pt") or path_lower.endswith(".pth"):
        import torch

        t = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(t, dict) and "z" in t:
            t = t["z"]
        arr = t.detach().cpu().numpy() if hasattr(t, "numpy") else np.asarray(t)
    else:
        arr = np.load(path, allow_pickle=False)
    return np.asarray(arr, dtype=np.float64)


def _load_labels(path: str) -> np.ndarray:
    path_lower = path.lower()
    if path_lower.endswith(".pt") or path_lower.endswith(".pth"):
        import torch

        t = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(t, dict) and "labels" in t:
            t = t["labels"]
        arr = t.detach().cpu().numpy() if hasattr(t, "numpy") else np.asarray(t)
    else:
        arr = np.load(path, allow_pickle=False)
    return np.asarray(arr).reshape(-1).astype(np.int64, copy=False)


def _rel_err(x: float, target: float) -> float:
    if not np.isfinite(x) or target == 0:
        return float("nan")
    return abs(x - target) / abs(target)


def _wandb_metrics(out: dict[str, Any]) -> dict[str, float]:
    """Scalar dict for wandb.log (finite values only where possible)."""
    d = float(out["d"])
    sum_wb = out["sum_wb"]
    ttot = out["trace_cov_total"]
    m: dict[str, float] = {
        "cov/N": float(out["N"]),
        "cov/d": d,
        "cov/K": float(out["K"]),
        "cov/within_class_trace": float(out["within"]),
        "cov/between_class_trace": float(out["between"]),
        "cov/within_plus_between": float(sum_wb),
        "cov/trace_cov_total": float(ttot),
        "cov/num_classes_n_ge_2": float(out["num_classes_with_ge2"]),
        "cov/num_classes_n_ge_1": float(out["num_classes_with_ge1"]),
    }
    re_sum = _rel_err(sum_wb, d)
    re_tot = _rel_err(ttot, d)
    if np.isfinite(re_sum):
        m["cov/rel_err_within_plus_between_vs_d"] = float(re_sum)
    if np.isfinite(re_tot):
        m["cov/rel_err_trace_cov_vs_d"] = float(re_tot)
    return m


def _print_report(out: dict[str, Any]) -> None:
    d = out["d"]
    within = out["within"]
    between = out["between"]
    sum_wb = out["sum_wb"]
    ttot = out["trace_cov_total"]

    print(f"N = {out['N']}, d = {d}, K (num_classes) = {out['K']}")
    print(f"Classes with n_y >= 2 (within average): {out['num_classes_with_ge2']}")
    print(f"Classes with n_y >= 1 (between rows): {out['num_classes_with_ge1']}")
    print(f"within_class_trace (mean_y trace(C_y)): {within:.6g}")
    print(f"between_class_trace (trace Cov of mu_y's)): {between:.6g}")
    print(f"within + between = {sum_wb:.6g}")
    print(f"d (target if SIGReg isotropy): {d}")
    print(f"|(within+between) - d| / d = {_rel_err(sum_wb, float(d)):.6g}")
    print(f"trace(Cov(Z)) over all points: {ttot:.6g}")
    print(f"|trace(Cov(Z)) - d| / d = {_rel_err(ttot, float(d)):.6g}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Within/between class trace decomposition for embeddings (e.g. ImageNet val)."
    )
    p.add_argument("--z", required=True, help="Path to .npy or .pt tensor (N, d)")
    p.add_argument("--labels", required=True, help="Path to .npy or .pt tensor (N,)")
    p.add_argument(
        "--num_classes",
        type=int,
        default=None,
        help="Explicit K (default: max(labels)+1)",
    )
    p.add_argument(
        "--no_wandb",
        action="store_true",
        help="Disable Weights & Biases logging",
    )
    p.add_argument("--wandb_project", default="application-to-pi")
    p.add_argument("--wandb_run_name", default=None)
    p.add_argument(
        "--wandb_tags",
        default=None,
        help="Comma-separated tags for the wandb run",
    )
    args = p.parse_args(argv)

    z = _load_array(args.z)
    labels = _load_labels(args.labels)
    out = compute_within_between_traces(z, labels, num_classes=args.num_classes)
    _print_report(out)

    if not args.no_wandb:
        import wandb

        tags = None
        if args.wandb_tags:
            tags = [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
        config = {
            "z_path": args.z,
            "labels_path": args.labels,
            "num_classes": args.num_classes,
        }
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            tags=tags,
            config=config,
        )
        try:
            wandb.log(_wandb_metrics(out))
        finally:
            wandb.finish()

    return 0


if __name__ == "__main__":
    sys.exit(main())
