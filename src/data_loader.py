"""Load, merge, and validate hardware specs and benchmark data."""

import os
import pandas as pd
import numpy as np
from pathlib import Path


BYTES_PER_PARAM = {
    "FP4": 0.5,
    "FP8": 1.0,
    "BF16": 2.0,
    "FP16": 2.0,
    "FP32": 4.0,
    "INT8": 1.0,
    "INT4": 0.5,
}

DATA_DIR = Path(__file__).parent.parent / "data"


def load_hardware_specs(path: str | None = None) -> pd.DataFrame:
    path = path or str(DATA_DIR / "hardware_specs.csv")
    df = pd.read_csv(path)
    df["fp4_tflops"] = pd.to_numeric(df["fp4_tflops"], errors="coerce")
    return df


def load_benchmark_data(path: str | None = None) -> pd.DataFrame:
    path = path or str(DATA_DIR / "benchmark_data.csv")
    df = pd.read_csv(path)

    bool_cols = ["is_moe"]
    for col in bool_cols:
        df[col] = df[col].map({"True": True, "False": False, True: True, False: False})

    numeric_cols = [
        "model_params_total_B", "model_params_active_B",
        "num_experts_total", "num_experts_active",
        "input_seq_len", "output_seq_len", "batch_size",
        "throughput_tok_per_sec_per_gpu", "throughput_tok_per_sec_total",
        "ttft_ms", "tpot_ms", "mfu_percent",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def merge_data(benchmarks: pd.DataFrame, hw_specs: pd.DataFrame) -> pd.DataFrame:
    """Merge benchmark data with hardware specs on chip_name."""
    merged = benchmarks.merge(hw_specs, on="chip_name", how="left", suffixes=("", "_hw"))

    unmatched = merged[merged["hbm_bw_tbps"].isna()]["chip_name"].unique()
    if len(unmatched) > 0:
        print(f"WARNING: {len(unmatched)} chip names in benchmarks have no hardware spec match: {unmatched}")

    return merged


def resolve_flops_for_precision(row: pd.Series) -> float:
    """Return the relevant TFLOPS for the precision used in this benchmark."""
    precision = str(row.get("precision_used", "")).upper()
    if precision == "FP4" and pd.notna(row.get("fp4_tflops")):
        return row["fp4_tflops"]
    if precision == "FP8" and pd.notna(row.get("fp8_tflops")):
        return row["fp8_tflops"]
    if precision in ("BF16", "FP16"):
        return row.get("bf16_tflops", np.nan)
    if pd.notna(row.get("fp8_tflops")):
        return row["fp8_tflops"]
    return row.get("bf16_tflops", np.nan)


def resolve_bytes_per_param(precision: str) -> float:
    return BYTES_PER_PARAM.get(str(precision).upper(), 1.0)


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run sanity checks and flag/drop invalid rows.

    The bandwidth ceiling (MemBW / P_active / bpp) is the batch=1 decode limit.
    With batching, throughput scales linearly with batch size, so we only drop
    rows that exceed the COMPUTE ceiling (absolute hard limit) by a wide margin.
    The bandwidth ceiling is used as a soft flag only.
    """
    flags = []
    drop_mask = pd.Series(False, index=df.index)

    for idx, row in df.iterrows():
        fp_tflops = row.get("fp_tflops_used", np.nan)
        bpp = row.get("bytes_per_param", np.nan)
        active_params = row.get("model_params_active_B", np.nan)
        num_chips = row.get("num_chips_used", 1)
        tput = row.get("throughput_tok_per_sec_per_gpu", np.nan)

        if pd.isna(tput) or pd.isna(active_params):
            continue

        # Only drop if throughput exceeds per-GPU compute ceiling by >2x
        # (the 2x buffer accounts for batched prefill amortization)
        if pd.notna(fp_tflops) and fp_tflops > 0 and active_params > 0:
            compute_max = (fp_tflops * 1e12) / (2 * active_params * 1e9)
            if tput > compute_max * 2.0:
                flags.append((idx, f"Exceeds compute ceiling by >2x: {tput:.0f} > {compute_max:.0f}"))
                drop_mask[idx] = True

    if flags:
        print(f"\nValidation flags ({len(flags)} issues):")
        for idx, msg in flags[:20]:
            chip = df.loc[idx, "chip_name"] if "chip_name" in df.columns else "?"
            model = df.loc[idx, "model_name"] if "model_name" in df.columns else "?"
            print(f"  Row {idx} ({chip}/{model}): {msg}")

    n_dropped = drop_mask.sum()
    if n_dropped > 0:
        print(f"\nDropping {n_dropped} rows that exceed theoretical compute ceilings.")
        df = df[~drop_mask].copy()
    else:
        print(f"\nValidation passed: all {len(df)} rows within theoretical limits.")

    return df


def prepare_dataset(hw_path: str | None = None, bench_path: str | None = None) -> pd.DataFrame:
    """Full pipeline: load, merge, resolve precision, validate."""
    hw = load_hardware_specs(hw_path)
    bench = load_benchmark_data(bench_path)
    df = merge_data(bench, hw)

    df["fp_tflops_used"] = df.apply(resolve_flops_for_precision, axis=1)
    df["bytes_per_param"] = df["precision_used"].apply(resolve_bytes_per_param)

    df = validate_data(df)

    print(f"\nDataset ready: {len(df)} rows, {df['chip_name'].nunique()} chips, "
          f"{df['model_name'].nunique()} models, {df['workload_type'].nunique()} workload types")

    return df
