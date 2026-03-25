"""Compute derived features from merged hardware + benchmark data."""

import numpy as np
import pandas as pd


def _impute_batch_size(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing batch sizes from workload type and throughput context.

    Batch size is critical for roofline modeling but often unreported.
    We infer it from the operating regime:
    - decode_only single-GPU: typically batch=1
    - offline_throughput: large batches chosen for max throughput
    - server_latency: moderate batches balancing throughput and latency
    - mixed: moderate batches
    """
    df = df.copy()
    has_batch = df["batch_size"].notna()

    for idx in df.index[~has_batch]:
        row = df.loc[idx]
        wt = row["workload_type"]
        n_chips = row["num_chips_used"]
        p_active = row["model_params_active_B"]
        bpp = row["bytes_per_param"]
        memcap = row["hbm_cap_gb"]

        # Estimate max batch from memory: batch <= (MemCap - model_weights) / kv_per_token
        # Simplified: available_mem ~= memcap * n_chips - p_total * bpp
        avail_mem_gb = memcap * n_chips - row["model_params_total_B"] * bpp
        avail_mem_gb = max(avail_mem_gb, memcap * 0.1)

        if wt == "decode_only" and n_chips == 1:
            df.loc[idx, "batch_size"] = 1.0
        elif wt == "decode_only":
            df.loc[idx, "batch_size"] = max(1.0, min(32.0, n_chips * 4))
        elif wt == "prefill_only":
            df.loc[idx, "batch_size"] = max(1.0, min(64.0, avail_mem_gb / 2))
        elif wt == "offline_throughput":
            # Offline maximizes batch: estimate from throughput relative to batch=1 ceiling
            bw_ceil_b1 = (row["hbm_bw_tbps"] * 1e12) / (p_active * 1e9 * bpp) if p_active > 0 and bpp > 0 else 1
            tput = row.get("throughput_tok_per_sec_per_gpu", 0)
            if bw_ceil_b1 > 0 and tput > 0:
                estimated_batch = max(1.0, tput / max(bw_ceil_b1, 1.0))
                df.loc[idx, "batch_size"] = min(estimated_batch, 512.0)
            else:
                df.loc[idx, "batch_size"] = 64.0
        elif wt == "server_latency":
            df.loc[idx, "batch_size"] = max(16.0, min(128.0, n_chips * 16))
        elif wt == "mixed":
            df.loc[idx, "batch_size"] = max(8.0, min(128.0, n_chips * 8))
        else:
            df.loc[idx, "batch_size"] = 16.0

    return df


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all derived feature columns to the dataset."""
    df = df.copy()
    df = _impute_batch_size(df)

    df["ridge_point"] = np.where(
        df["hbm_bw_tbps"] > 0,
        (df["fp_tflops_used"] * 1e12) / (df["hbm_bw_tbps"] * 1e12),
        np.nan,
    )

    df["weight_load_time_ms"] = np.where(
        (df["hbm_bw_tbps"] > 0) & (df["model_params_active_B"] > 0),
        (df["model_params_active_B"] * 1e9 * df["bytes_per_param"])
        / (df["hbm_bw_tbps"] * 1e12)
        * 1000,
        np.nan,
    )

    df["compute_time_per_token_ms"] = np.where(
        (df["fp_tflops_used"] > 0) & (df["model_params_active_B"] > 0),
        (2 * df["model_params_active_B"] * 1e9)
        / (df["fp_tflops_used"] * 1e12)
        * 1000,
        np.nan,
    )

    df["domain_total_mem_gb"] = df["hbm_cap_gb"] * df["scaleup_domain_size"]
    df["domain_total_bw_tbps"] = df["hbm_bw_tbps"] * df["num_chips_used"]
    df["domain_total_flops"] = df["fp_tflops_used"] * df["num_chips_used"]

    df["compute_ceiling_tok_per_s"] = np.where(
        df["model_params_active_B"] > 0,
        (df["fp_tflops_used"] * 1e12) / (2 * df["model_params_active_B"] * 1e9),
        np.nan,
    )

    # Bandwidth ceiling at batch=1 (single-stream decode limit)
    df["bandwidth_ceiling_b1_tok_per_s"] = np.where(
        (df["model_params_active_B"] > 0) & (df["bytes_per_param"] > 0),
        (df["hbm_bw_tbps"] * 1e12) / (df["model_params_active_B"] * 1e9 * df["bytes_per_param"]),
        np.nan,
    )

    # Batched bandwidth ceiling: with batch tokens in flight, throughput scales linearly
    batch = df["batch_size"].fillna(1).clip(lower=1)
    df["bandwidth_ceiling_tok_per_s"] = df["bandwidth_ceiling_b1_tok_per_s"] * batch

    # Effective ceiling is min(compute, batched_bandwidth)
    df["theoretical_max_tok_per_s"] = np.minimum(
        df["compute_ceiling_tok_per_s"],
        df["bandwidth_ceiling_tok_per_s"],
    )

    # Estimated arithmetic intensity based on batch size
    # decode AI ~= 2*batch, prefill AI ~= 2*seq_len
    conditions = [
        df["workload_type"].isin(["decode_only"]),
        df["workload_type"].isin(["prefill_only"]),
    ]
    choices_ai = [
        2 * df["batch_size"].fillna(1),
        2 * df["input_seq_len"].fillna(512),
    ]
    df["est_arithmetic_intensity"] = np.select(
        conditions, choices_ai, default=2 * df["batch_size"].fillna(16)
    )

    df["binding_ratio"] = np.where(
        df["ridge_point"] > 0,
        df["est_arithmetic_intensity"] / df["ridge_point"],
        np.nan,
    )

    df["is_compute_bound"] = df["binding_ratio"] >= 1.0

    df["hw_utilization"] = np.where(
        df["theoretical_max_tok_per_s"] > 0,
        df["throughput_tok_per_sec_per_gpu"] / df["theoretical_max_tok_per_s"],
        np.nan,
    )

    # MoE dispatch overhead proxy: experts_total / experts_active scales communication
    df["moe_dispatch_factor"] = np.where(
        df["is_moe"] == True,  # noqa: E712
        df["num_experts_total"].fillna(1) / df["num_experts_active"].fillna(1),
        1.0,
    )

    # Communication volume proxy (bytes per token over interconnect)
    # For TP: ~2 * P_active * bpp / num_chips (allreduce)
    # For MoE EP: ~9x higher per SGLang analysis
    df["comm_bytes_per_token_est"] = np.where(
        df["is_moe"] == True,  # noqa: E712
        9 * 2 * df["model_params_active_B"] * 1e9 * df["bytes_per_param"] / df["num_chips_used"],
        2 * df["model_params_active_B"] * 1e9 * df["bytes_per_param"] / df["num_chips_used"],
    )

    # Network ceiling (tokens/s limited by interconnect)
    df["network_ceiling_tok_per_s"] = np.where(
        df["comm_bytes_per_token_est"] > 0,
        (df["scaleup_bw_tbps"] * 1e12) / df["comm_bytes_per_token_est"],
        np.nan,
    )

    # Which resource is the binding constraint?
    ceilings = df[["compute_ceiling_tok_per_s", "bandwidth_ceiling_tok_per_s", "network_ceiling_tok_per_s"]].copy()
    ceiling_names = ["compute", "bandwidth", "network"]
    df["binding_constraint"] = ceilings.idxmin(axis=1).map({
        "compute_ceiling_tok_per_s": "compute",
        "bandwidth_ceiling_tok_per_s": "bandwidth",
        "network_ceiling_tok_per_s": "network",
    })

    return df


def get_inference_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to inference-only rows with per-GPU throughput."""
    mask = (
        df["workload_type"].isin(["offline_throughput", "server_latency", "decode_only", "prefill_only", "mixed"])
        & df["throughput_tok_per_sec_per_gpu"].notna()
        & (df["throughput_tok_per_sec_per_gpu"] > 0)
    )
    return df[mask].copy()


def get_training_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to training rows with MFU."""
    mask = (
        (df["workload_type"] == "training")
        & df["mfu_percent"].notna()
        & (df["mfu_percent"] > 0)
    )
    return df[mask].copy()


def prepare_model_features(df: pd.DataFrame, include_batch: bool = True) -> pd.DataFrame:
    """Build feature matrix for model fitting. Returns only rows with all required features."""
    required = [
        "fp_tflops_used", "hbm_bw_tbps", "scaleup_bw_tbps",
        "hbm_cap_gb", "model_params_active_B", "bytes_per_param",
        "throughput_tok_per_sec_per_gpu",
    ]
    if include_batch:
        required.append("batch_size")

    clean = df.dropna(subset=required).copy()

    for col in required:
        clean = clean[clean[col] > 0]

    return clean
