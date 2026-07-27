#!/usr/bin/env python3
"""Recompute AtomNet-style logAUC and adjusted-logAUC from raw selected50 predictions.

This script is intended for the epoch-5 active+inactive selected50 evaluation.
It deliberately ignores any previously reported ``logauc`` or ``adjusted_logauc``
columns and recomputes metrics from ``y_true`` and ``score_active``.

Metric definition
-----------------
For each GP, build the ROC curve, linearly interpolate TPR on 10,000
log-spaced FPR points from 0.001 to 1, and integrate against log10(FPR),
normalized by the log-width. Using the same numerical grid for the random
diagonal gives

    random_curve_area = 0.1446200682256393

and AtomNet-style adjusted-logAUC is

    adjusted_logAUC = logAUC - random_area

No additional division by ``1 - random_area`` is applied.

The script saves machine-readable per-GP and global summaries, a definition
audit against any existing per-GP table, hashes, and a concise text summary.
It performs no training and is lightweight enough for a login-node CPU run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

LOGGER = logging.getLogger("recompute_atomnet_logauc")

GP_CANDIDATES = ("gp", "gene_prefix", "target_gp", "target")
LABEL_CANDIDATES = ("y_true", "label", "y", "selected50_label")
SCORE_CANDIDATES = (
    "score_active",
    "prob_active",
    "p_active",
    "score",
    "y_score",
    "prediction",
)
ROW_ID_CANDIDATES = ("row_i", "row_id", "sample_id", "index")


@dataclass(frozen=True)
class InputAudit:
    predictions: str
    sha256: str
    n_rows: int
    n_pos: int
    n_neg: int
    n_gp: int
    gp_column: str
    label_column: str
    score_column: str
    row_id_column: str | None
    duplicate_row_ids: int
    missing_gp: int
    missing_label: int
    missing_score: int
    nonfinite_score: int
    score_min: float
    score_max: float


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_column(
    columns: Iterable[str],
    explicit: str | None,
    candidates: Sequence[str],
    role: str,
    required: bool = True,
) -> str | None:
    available = list(columns)
    lookup = {str(column).strip().lower(): str(column) for column in available}
    if explicit:
        if explicit not in available:
            raise ValueError(
                f"Requested {role} column {explicit!r} is absent. "
                f"Available columns: {available}"
            )
        return explicit
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    if required:
        raise ValueError(
            f"Could not resolve {role} column. Tried {list(candidates)}. "
            f"Available columns: {available}"
        )
    return None


def read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    name = path.name.lower()
    if ".tsv" in name or name.endswith(".txt"):
        return pd.read_csv(path, sep="\t", low_memory=False)
    return pd.read_csv(path, low_memory=False)


def trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """NumPy-version-compatible trapezoidal integration."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def random_logauc_area(min_fpr: float = 1e-3, n_grid: int = 10_000) -> float:
    grid = np.logspace(math.log10(min_fpr), 0.0, n_grid)
    return trapezoid(grid, np.log10(grid)) / (-math.log10(min_fpr))


def consolidate_roc(fpr: np.ndarray, tpr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse duplicate FPR values, retaining the maximum attainable TPR."""
    table = pd.DataFrame({"fpr": fpr, "tpr": tpr})
    table = table.groupby("fpr", as_index=False, sort=True)["tpr"].max()
    return table["fpr"].to_numpy(float), table["tpr"].to_numpy(float)


def atomnet_logauc(
    y_true: np.ndarray,
    score: np.ndarray,
    min_fpr: float = 1e-3,
    n_grid: int = 10_000,
) -> tuple[float, float]:
    """Return (logAUC, AtomNet adjusted-logAUC) for FPR [min_fpr, 1].

    TPR is linearly interpolated as a function of ordinary FPR on a fixed
    10,000-point logarithmic grid. This makes the interpolation and numerical
    integration policy explicit and reproducible; with min_fpr=0.001 it gives
    random_curve_area=0.1446200682256393.
    """
    y_true = np.asarray(y_true, dtype=np.int8)
    score = np.asarray(score, dtype=float)
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return math.nan, math.nan
    if not (0.0 < min_fpr < 1.0):
        raise ValueError("min_fpr must be strictly between 0 and 1")
    if n_grid < 100:
        raise ValueError("n_grid must be at least 100")
    if not np.isfinite(score).all():
        raise ValueError("Scores contain NaN or infinity")

    fpr, tpr, _ = roc_curve(y_true, score, drop_intermediate=False)
    fpr, tpr = consolidate_roc(fpr, tpr)

    grid = np.logspace(math.log10(min_fpr), 0.0, n_grid)
    tpr_grid = np.interp(grid, fpr, tpr)
    log_grid = np.log10(grid)
    log_width = -math.log10(min_fpr)
    log_auc = trapezoid(tpr_grid, log_grid) / log_width
    random_area = trapezoid(grid, log_grid) / log_width

    adjusted = log_auc - random_area
    return log_auc, adjusted


def safe_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return math.nan
    return float(roc_auc_score(y_true, score))


def metric_row(y_true: np.ndarray, score: np.ndarray, min_fpr: float) -> dict[str, float | int]:
    log_auc, adjusted = atomnet_logauc(y_true, score, min_fpr=min_fpr)
    return {
        "n": int(len(y_true)),
        "n_pos": int(np.sum(y_true == 1)),
        "n_neg": int(np.sum(y_true == 0)),
        "auc": safe_auc(y_true, score),
        "logauc_001_1": log_auc,
        "adjusted_logauc_001_1": adjusted,
    }


def compute_per_gp(data: pd.DataFrame, min_fpr: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for gp, group in data.groupby("gp", sort=True, observed=True):
        y_true = group["y_true"].to_numpy(np.int8)
        score = group["score_active"].to_numpy(float)
        row: dict[str, object] = {"gp": str(gp)}
        row.update(metric_row(y_true, score, min_fpr=min_fpr))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("gp").reset_index(drop=True)


def summarize_global(data: pd.DataFrame, per_gp: pd.DataFrame, min_fpr: float) -> pd.DataFrame:
    y_true = data["y_true"].to_numpy(np.int8)
    score = data["score_active"].to_numpy(float)
    pooled = metric_row(y_true, score, min_fpr=min_fpr)
    adjusted = per_gp["adjusted_logauc_001_1"]
    auc = per_gp["auc"]
    row = {
        "n": int(len(data)),
        "n_pos": int((data["y_true"] == 1).sum()),
        "n_neg": int((data["y_true"] == 0).sum()),
        "n_gp": int(per_gp["gp"].nunique()),
        "auc_global_pooled": pooled["auc"],
        "logauc_001_1_global_pooled": pooled["logauc_001_1"],
        "adjusted_logauc_001_1_global_pooled": pooled["adjusted_logauc_001_1"],
        "mean_auc": float(auc.mean()),
        "median_auc": float(auc.median()),
        "mean_adjlogauc": float(adjusted.mean()),
        "median_adjlogauc": float(adjusted.median()),
        "n_auc_gt_0.5": int((auc > 0.5).sum()),
        "n_auc_gt_0.6": int((auc > 0.6).sum()),
        "n_auc_gt_0.7": int((auc > 0.7).sum()),
        "n_auc_gt_0.8": int((auc > 0.8).sum()),
        "n_auc_gt_0.9": int((auc > 0.9).sum()),
        "n_adj_gt_0.0": int((adjusted > 0.0).sum()),
        "n_adj_gt_0.1": int((adjusted > 0.1).sum()),
        "n_adj_gt_0.2": int((adjusted > 0.2).sum()),
        "n_adj_gt_0.3": int((adjusted > 0.3).sum()),
        "n_adj_gt_0.4": int((adjusted > 0.4).sum()),
        "min_fpr": float(min_fpr),
        "max_fpr": 1.0,
        "random_curve_area": random_logauc_area(min_fpr=min_fpr, n_grid=10_000),
        "adjustment_formula": "adjusted_logAUC = logAUC - random_curve_area",
        "additional_normalization": False,
        "integration_policy": "linear TPR interpolation on 10,000 log-spaced FPR points",
    }
    return pd.DataFrame([row])


def audit_existing_metrics(existing_path: Path, corrected: pd.DataFrame) -> pd.DataFrame:
    existing = read_table(existing_path)
    gp_col = resolve_column(existing.columns, None, GP_CANDIDATES, "existing GP")
    log_col = resolve_column(
        existing.columns,
        None,
        ("logauc_001_1", "logauc", "log_auc"),
        "existing logAUC",
        required=False,
    )
    adj_col = resolve_column(
        existing.columns,
        None,
        ("adjusted_logauc_001_1", "adjusted_logauc", "adjlogauc"),
        "existing adjusted-logAUC",
        required=False,
    )
    if log_col is None and adj_col is None:
        raise ValueError(
            f"Existing metric table has neither logAUC nor adjusted-logAUC: {existing_path}"
        )
    keep = [gp_col]
    rename = {gp_col: "gp"}
    if log_col is not None:
        keep.append(log_col)
        rename[log_col] = "existing_logauc"
    if adj_col is not None:
        keep.append(adj_col)
        rename[adj_col] = "existing_adjusted_logauc"
    existing = existing[keep].rename(columns=rename)
    existing["gp"] = existing["gp"].astype(str)
    merged = corrected.merge(existing, on="gp", how="outer", validate="one_to_one")
    if "existing_logauc" in merged:
        merged["delta_corrected_minus_existing_logauc"] = (
            merged["logauc_001_1"] - merged["existing_logauc"]
        )
    if "existing_adjusted_logauc" in merged:
        merged["delta_corrected_minus_existing_adjusted"] = (
            merged["adjusted_logauc_001_1"] - merged["existing_adjusted_logauc"]
        )
    return merged.sort_values("gp").reset_index(drop=True)


def run_self_test() -> None:
    min_fpr = 1e-3
    random_area = random_logauc_area(min_fpr=min_fpr, n_grid=10_000)

    # Perfect ordering: normalized logAUC=1; adjusted=1-random_area.
    y = np.array([1, 1, 0, 0], dtype=np.int8)
    score = np.array([0.9, 0.8, 0.2, 0.1], dtype=float)
    log_auc, adjusted = atomnet_logauc(y, score, min_fpr=min_fpr)
    if not math.isclose(log_auc, 1.0, rel_tol=0, abs_tol=1e-12):
        raise AssertionError(f"Perfect-order logAUC failed: {log_auc}")
    if not math.isclose(adjusted, 1.0 - random_area, rel_tol=0, abs_tol=1e-12):
        raise AssertionError(f"Perfect-order adjusted-logAUC failed: {adjusted}")

    # Fully tied scores trace the random diagonal; adjusted should be ~0.
    y = np.array([1, 0, 1, 0, 1, 0], dtype=np.int8)
    score = np.ones_like(y, dtype=float)
    log_auc, adjusted = atomnet_logauc(y, score, min_fpr=min_fpr)
    if not math.isclose(log_auc, random_area, rel_tol=0, abs_tol=1e-12):
        raise AssertionError(f"Tied-score random logAUC failed: {log_auc}")
    if not math.isclose(adjusted, 0.0, rel_tol=0, abs_tol=1e-12):
        raise AssertionError(f"Tied-score adjusted-logAUC failed: {adjusted}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="Raw predictions TSV/TSV.GZ")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--gp-col")
    parser.add_argument("--label-col")
    parser.add_argument("--score-col")
    parser.add_argument("--row-id-col")
    parser.add_argument("--existing-per-gp", help="Optional old reducer per-GP table for audit")
    parser.add_argument("--min-fpr", type=float, default=1e-3)
    parser.add_argument("--expected-n", type=int, default=90968)
    parser.add_argument("--expected-pos", type=int, default=2700)
    parser.add_argument("--expected-neg", type=int, default=88268)
    parser.add_argument("--expected-gp", type=int, default=50)
    parser.add_argument("--self-test", action="store_true", help="Run metric unit tests before analysis")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    failed_path = out / "RUN_FAILED.json"

    try:
        if args.self_test:
            run_self_test()
            LOGGER.info("Metric self-test: PASS")

        predictions = Path(args.predictions).expanduser().resolve()
        raw = read_table(predictions)
        gp_col = resolve_column(raw.columns, args.gp_col, GP_CANDIDATES, "GP")
        label_col = resolve_column(raw.columns, args.label_col, LABEL_CANDIDATES, "label")
        score_col = resolve_column(raw.columns, args.score_col, SCORE_CANDIDATES, "score")
        row_id_col = resolve_column(
            raw.columns,
            args.row_id_col,
            ROW_ID_CANDIDATES,
            "row ID",
            required=False,
        )

        data = pd.DataFrame(
            {
                "gp": raw[gp_col].astype(str).str.strip(),
                "y_true": pd.to_numeric(raw[label_col], errors="coerce"),
                "score_active": pd.to_numeric(raw[score_col], errors="coerce"),
            }
        )
        if row_id_col is not None:
            data["row_id"] = raw[row_id_col].astype(str)

        duplicate_row_ids = int(data["row_id"].duplicated().sum()) if "row_id" in data else 0
        audit = InputAudit(
            predictions=str(predictions),
            sha256=sha256_file(predictions),
            n_rows=int(len(data)),
            n_pos=int((data["y_true"] == 1).sum()),
            n_neg=int((data["y_true"] == 0).sum()),
            n_gp=int(data["gp"].nunique(dropna=True)),
            gp_column=str(gp_col),
            label_column=str(label_col),
            score_column=str(score_col),
            row_id_column=str(row_id_col) if row_id_col is not None else None,
            duplicate_row_ids=duplicate_row_ids,
            missing_gp=int((data["gp"] == "").sum() + data["gp"].isna().sum()),
            missing_label=int(data["y_true"].isna().sum()),
            missing_score=int(data["score_active"].isna().sum()),
            nonfinite_score=int((~np.isfinite(data["score_active"].to_numpy(float))).sum()),
            score_min=float(data["score_active"].min()),
            score_max=float(data["score_active"].max()),
        )
        (out / "input_audit.json").write_text(
            json.dumps(asdict(audit), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        expected = {
            "n_rows": args.expected_n,
            "n_pos": args.expected_pos,
            "n_neg": args.expected_neg,
            "n_gp": args.expected_gp,
        }
        observed = {
            "n_rows": audit.n_rows,
            "n_pos": audit.n_pos,
            "n_neg": audit.n_neg,
            "n_gp": audit.n_gp,
        }
        mismatches = {
            key: {"observed": observed[key], "expected": expected[key]}
            for key in expected
            if observed[key] != expected[key]
        }
        if mismatches:
            raise ValueError(f"Frozen selected50 count mismatch: {mismatches}")
        if audit.missing_gp or audit.missing_label or audit.missing_score or audit.nonfinite_score:
            raise ValueError(f"Missing/non-finite values in predictions: {asdict(audit)}")
        if audit.duplicate_row_ids:
            raise ValueError(f"Duplicate row IDs detected: {audit.duplicate_row_ids}")
        labels = set(data["y_true"].astype(int).unique().tolist())
        if labels != {0, 1}:
            raise ValueError(f"Labels must be exactly {{0,1}}, observed {sorted(labels)}")
        data["y_true"] = data["y_true"].astype(np.int8)

        per_gp = compute_per_gp(data, min_fpr=args.min_fpr)
        global_summary = summarize_global(data, per_gp, min_fpr=args.min_fpr)
        per_gp.to_csv(out / "active_inactive_per_gp_atomnet_corrected.tsv", sep="\t", index=False)
        global_summary.to_csv(
            out / "active_inactive_global_atomnet_corrected.tsv", sep="\t", index=False
        )

        if args.existing_per_gp:
            existing_path = Path(args.existing_per_gp).expanduser().resolve()
            audit_table = audit_existing_metrics(existing_path, per_gp)
            audit_table.to_csv(out / "existing_metric_definition_audit.tsv", sep="\t", index=False)

        row = global_summary.iloc[0]
        summary_lines = [
            "Corrected AtomNet-style active+inactive selected50 metrics",
            "=========================================================",
            f"Input: {predictions}",
            f"Rows / positives / negatives / GP: {int(row['n'])} / {int(row['n_pos'])} / {int(row['n_neg'])} / {int(row['n_gp'])}",
            "Definition: integrate TPR vs log10(FPR) on FPR [0.001, 1], then subtract 0.1446200682256393.",
            "No division by (1-random_area).",
            "",
            f"Pooled AUC: {row['auc_global_pooled']:.10f}",
            f"Pooled logAUC: {row['logauc_001_1_global_pooled']:.10f}",
            f"Pooled adjusted-logAUC: {row['adjusted_logauc_001_1_global_pooled']:.10f}",
            f"Mean GP AUC: {row['mean_auc']:.10f}",
            f"Median GP AUC: {row['median_auc']:.10f}",
            f"Mean GP adjusted-logAUC: {row['mean_adjlogauc']:.10f}",
            f"Median GP adjusted-logAUC: {row['median_adjlogauc']:.10f}",
            "",
            f"AUC > 0.7 / 0.8 / 0.9: {int(row['n_auc_gt_0.7'])} / {int(row['n_auc_gt_0.8'])} / {int(row['n_auc_gt_0.9'])}",
            f"Adjusted-logAUC > 0.1 / 0.2 / 0.3 / 0.4: {int(row['n_adj_gt_0.1'])} / {int(row['n_adj_gt_0.2'])} / {int(row['n_adj_gt_0.3'])} / {int(row['n_adj_gt_0.4'])}",
        ]
        (out / "CORRECTED_SUMMARY.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

        run_complete = {
            "status": "PASS",
            "metric": "AtomNet-style adjusted-logAUC",
            "formula": "adjusted_logAUC = logAUC_[FPR 0.001,1] - 0.1446200682256393",
            "input": asdict(audit),
            "outputs": {
                "per_gp": str(out / "active_inactive_per_gp_atomnet_corrected.tsv"),
                "global": str(out / "active_inactive_global_atomnet_corrected.tsv"),
                "summary": str(out / "CORRECTED_SUMMARY.txt"),
            },
        }
        (out / "RUN_COMPLETE.json").write_text(
            json.dumps(run_complete, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if failed_path.exists():
            failed_path.unlink()
        LOGGER.info("Completed successfully: %s", out)
        print("\n".join(summary_lines))
        return 0

    except Exception as exc:  # noqa: BLE001 - CLI boundary should write diagnostics
        failure = {"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)}
        failed_path.write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
        LOGGER.exception("Recalculation failed")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
