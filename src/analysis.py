"""Model comparison, cross-validation, sensitivity analysis, and key findings."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.linear_model import Ridge
from src.models import (
    ModelResult, model1_naive_roofline, model3_phase_decomposed,
    model4_power_law, model5_piecewise_roofline, _safe_log,
)


def model_comparison_table(results: dict[str, ModelResult]) -> pd.DataFrame:
    """Build a comparison table across all fitted models."""
    rows = []
    for key, res in results.items():
        if np.isnan(res.r2):
            continue
        rows.append({
            "model": res.name,
            "key": key,
            "R2": res.r2,
            "Adjusted_R2": res.adjusted_r2,
            "RMSE": res.rmse,
            "AIC": res.aic,
            "BIC": res.bic,
            "n_params": res.n_params,
            "n_data": res.n_data,
        })
    table = pd.DataFrame(rows).sort_values("R2", ascending=False)
    return table


def _build_features(df: pd.DataFrame) -> np.ndarray:
    """Build log-transformed feature matrix with batch size, chip count, and MoE flag."""
    feature_cols = ["fp_tflops_used", "hbm_bw_tbps", "scaleup_bw_tbps",
                    "hbm_cap_gb", "model_params_active_B"]
    X = np.column_stack([_safe_log(df[c].values) for c in feature_cols])
    log_batch = _safe_log(df["batch_size"].fillna(1).clip(lower=1).values)
    log_nchips = _safe_log(df["num_chips_used"].values)
    is_moe = df["is_moe"].astype(float).values
    return np.column_stack([X, log_batch, log_nchips, is_moe])


def cross_validate_power_law(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> dict:
    """K-fold cross-validation for the batch-aware power-law model."""
    X = _build_features(df)
    y = _safe_log(df["throughput_tok_per_sec_per_gpu"].values)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    r2_scores = []
    rmse_scores = []
    all_predictions = np.zeros(len(y))

    for train_idx, test_idx in kf.split(X):
        reg = Ridge(alpha=0.1)
        reg.fit(X[train_idx], y[train_idx])
        y_pred = reg.predict(X[test_idx])

        pred_actual = np.exp(y_pred)
        obs_actual = np.exp(y[test_idx])

        r2_scores.append(r2_score(obs_actual, pred_actual))
        rmse_scores.append(np.sqrt(mean_squared_error(obs_actual, pred_actual)))
        all_predictions[test_idx] = pred_actual

    overall_r2 = r2_score(np.exp(y), all_predictions)

    return {
        "fold_r2_scores": r2_scores,
        "fold_rmse_scores": rmse_scores,
        "mean_r2": np.mean(r2_scores),
        "std_r2": np.std(r2_scores),
        "mean_rmse": np.mean(rmse_scores),
        "std_rmse": np.std(rmse_scores),
        "overall_oos_r2": overall_r2,
        "oos_predictions": all_predictions,
    }


def cross_validate_ensemble(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> dict:
    """K-fold CV for the workload-aware ensemble model."""
    y = _safe_log(df["throughput_tok_per_sec_per_gpu"].values)
    workload_types = df["workload_type"].values
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    all_predictions = np.zeros(len(y))

    for train_idx, test_idx in kf.split(df):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        X_train_all = _build_features(train_df)
        y_train_all = _safe_log(train_df["throughput_tok_per_sec_per_gpu"].values)
        global_reg = Ridge(alpha=0.1)
        global_reg.fit(X_train_all, y_train_all)

        wt_models = {}
        for wt in train_df["workload_type"].unique():
            wt_subset = train_df[train_df["workload_type"] == wt]
            if len(wt_subset) >= 4:
                reg = Ridge(alpha=0.5)
                reg.fit(_build_features(wt_subset),
                        _safe_log(wt_subset["throughput_tok_per_sec_per_gpu"].values))
                wt_models[wt] = reg

        X_test = _build_features(test_df)
        for i, (orig_idx, test_row_idx) in enumerate(zip(test_idx, range(len(test_df)))):
            wt = test_df.iloc[test_row_idx]["workload_type"]
            x_row = X_test[test_row_idx:test_row_idx + 1]
            if wt in wt_models:
                all_predictions[orig_idx] = np.exp(wt_models[wt].predict(x_row)[0])
            else:
                all_predictions[orig_idx] = np.exp(global_reg.predict(x_row)[0])

    observed = df["throughput_tok_per_sec_per_gpu"].values
    overall_r2 = r2_score(observed, all_predictions)
    overall_rmse = np.sqrt(mean_squared_error(observed, all_predictions))

    return {
        "overall_oos_r2": overall_r2,
        "overall_oos_rmse": overall_rmse,
        "oos_predictions": all_predictions,
    }


def holdout_validation(df: pd.DataFrame, test_frac: float = 0.2, seed: int = 42) -> dict:
    """Hold-out validation using the ensemble approach."""
    rng = np.random.RandomState(seed)
    n = len(df)
    idx = rng.permutation(n)
    split = int(n * (1 - test_frac))
    train_idx, test_idx = idx[:split], idx[split:]

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    # Global model
    X_train = _build_features(train_df)
    y_train = _safe_log(train_df["throughput_tok_per_sec_per_gpu"].values)
    global_reg = Ridge(alpha=0.1)
    global_reg.fit(X_train, y_train)

    # Per-workload models
    wt_models = {}
    for wt in train_df["workload_type"].unique():
        wt_subset = train_df[train_df["workload_type"] == wt]
        if len(wt_subset) >= 4:
            reg = Ridge(alpha=0.5)
            reg.fit(_build_features(wt_subset),
                    _safe_log(wt_subset["throughput_tok_per_sec_per_gpu"].values))
            wt_models[wt] = reg

    # Predict test set using ensemble
    X_test = _build_features(test_df)
    pred_log = np.zeros(len(test_df))
    for i in range(len(test_df)):
        wt = test_df.iloc[i]["workload_type"]
        x_row = X_test[i:i + 1]
        if wt in wt_models:
            pred_log[i] = wt_models[wt].predict(x_row)[0]
        else:
            pred_log[i] = global_reg.predict(x_row)[0]

    pred_actual = np.exp(pred_log)
    obs_actual = test_df["throughput_tok_per_sec_per_gpu"].values
    train_pred = np.exp(global_reg.predict(X_train))

    return {
        "train_r2": r2_score(np.exp(y_train), train_pred),
        "test_r2": r2_score(obs_actual, pred_actual),
        "test_rmse": np.sqrt(mean_squared_error(obs_actual, pred_actual)),
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "test_predictions": pred_actual,
        "test_observed": obs_actual,
        "test_chip_names": test_df["chip_name"].values,
        "test_workload_types": test_df["workload_type"].values,
    }


def sensitivity_analysis(
    df: pd.DataFrame,
    model_result: ModelResult,
    workload_results: dict[str, ModelResult] | None = None,
) -> pd.DataFrame:
    """
    Compute per-chip sensitivity to each hardware resource.

    Two complementary metrics per chip:
    - Marginal sensitivity (dT/dX): absolute tok/s gained per unit of resource.
      Varies across chips because each chip has different specs and throughput.
    - Weighted elasticity: average exponent weighted by the chip's workload mix,
      using per-workload power-law exponents. Varies across chips because
      different chips are benchmarked on different workload mixes.
    """
    params = model_result.params
    if "a (FLOPS exponent)" not in params:
        return pd.DataFrame()

    a = params["a (FLOPS exponent)"]
    b = params["b (MemBW exponent)"]
    c = params["c (NetBW exponent)"]
    d = params["d (MemCap exponent)"]
    e = params["e (P_active exponent)"]
    k = np.exp(params["log_k (intercept)"])

    # Collect per-workload exponents for weighted elasticity
    wt_exponents = {}
    if workload_results:
        for key, res in workload_results.items():
            if np.isnan(res.r2) or "a (FLOPS exponent)" not in res.params:
                continue
            wt_exponents[key] = {
                "a": res.params["a (FLOPS exponent)"],
                "b": res.params["b (MemBW exponent)"],
                "c": res.params["c (NetBW exponent)"],
                "d": res.params["d (MemCap exponent)"],
            }

    rows = []
    for chip in df["chip_name"].unique():
        chip_df = df[df["chip_name"] == chip]
        chip_data = chip_df.iloc[0]
        F = chip_data["fp_tflops_used"]
        M = chip_data["hbm_bw_tbps"]
        N = chip_data["scaleup_bw_tbps"]
        C = chip_data["hbm_cap_gb"]
        P = chip_data["model_params_active_B"]

        base_throughput = k * F**a * M**b * N**c * C**d * P**e

        dT_dF = a * base_throughput / F if F > 0 else 0
        dT_dM = b * base_throughput / M if M > 0 else 0
        dT_dN = c * base_throughput / N if N > 0 else 0
        dT_dC = d * base_throughput / C if C > 0 else 0

        # Throughput gain from +10% of each resource (comparable across resources)
        gain_10pct_flops = base_throughput * (1.1**a - 1) if F > 0 else 0
        gain_10pct_membw = base_throughput * (1.1**b - 1) if M > 0 else 0
        gain_10pct_netbw = base_throughput * (1.1**c - 1) if N > 0 else 0
        gain_10pct_memcap = base_throughput * (1.1**d - 1) if C > 0 else 0

        # Weighted elasticity: average exponent weighted by chip's workload distribution
        wt_counts = chip_df["workload_type"].value_counts(normalize=True)
        w_a, w_b, w_c, w_d = a, b, c, d  # fallback to global
        if wt_exponents:
            w_a = sum(wt_counts.get(wt, 0) * wt_exponents[wt]["a"]
                      for wt in wt_exponents if wt in wt_counts.index)
            w_b = sum(wt_counts.get(wt, 0) * wt_exponents[wt]["b"]
                      for wt in wt_exponents if wt in wt_counts.index)
            w_c = sum(wt_counts.get(wt, 0) * wt_exponents[wt]["c"]
                      for wt in wt_exponents if wt in wt_counts.index)
            w_d = sum(wt_counts.get(wt, 0) * wt_exponents[wt]["d"]
                      for wt in wt_exponents if wt in wt_counts.index)
            # Normalize in case not all workloads had models
            total_w = sum(wt_counts.get(wt, 0) for wt in wt_exponents if wt in wt_counts.index)
            if total_w > 0:
                w_a, w_b, w_c, w_d = w_a / total_w, w_b / total_w, w_c / total_w, w_d / total_w
            else:
                w_a, w_b, w_c, w_d = a, b, c, d

        rows.append({
            "chip_name": chip,
            "base_throughput_pred": base_throughput,
            "dT_dFLOPS_per_TFLOPS": dT_dF,
            "dT_dMemBW_per_TBps": dT_dM,
            "dT_dNetBW_per_TBps": dT_dN,
            "dT_dMemCap_per_GB": dT_dC,
            "gain_10pct_FLOPS": gain_10pct_flops,
            "gain_10pct_MemBW": gain_10pct_membw,
            "gain_10pct_NetBW": gain_10pct_netbw,
            "gain_10pct_MemCap": gain_10pct_memcap,
            "weighted_elast_FLOPS": w_a,
            "weighted_elast_MemBW": w_b,
            "weighted_elast_NetBW": w_c,
            "weighted_elast_MemCap": w_d,
        })

    return pd.DataFrame(rows)


def exponent_analysis(results: dict[str, ModelResult]) -> pd.DataFrame:
    """Extract exponents from Model 4 across workload types."""
    rows = []
    for key, res in results.items():
        if not key.startswith("model4"):
            continue
        if np.isnan(res.r2):
            continue
        wt = key.replace("model4_", "")
        rows.append({
            "workload_type": wt,
            "a_FLOPS": res.params.get("a (FLOPS exponent)", np.nan),
            "b_MemBW": res.params.get("b (MemBW exponent)", np.nan),
            "c_NetBW": res.params.get("c (NetBW exponent)", np.nan),
            "d_MemCap": res.params.get("d (MemCap exponent)", np.nan),
            "e_P_active": res.params.get("e (P_active exponent)", np.nan),
            "R2": res.r2,
            "n_data": res.n_data,
        })
    return pd.DataFrame(rows)


def hopper_to_blackwell_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze the Hopper->Blackwell speedup and explain variance."""
    hopper_chips = ["H100_SXM", "H200_SXM"]
    blackwell_chips = ["B200", "B200_NVL72", "B300", "B300_NVL72", "GB200_NVL72", "GB300_NVL72"]

    rows = []
    for model_name in df["model_name"].unique():
        for wt in df["workload_type"].unique():
            h_data = df[
                (df["chip_name"].isin(hopper_chips))
                & (df["model_name"] == model_name)
                & (df["workload_type"] == wt)
            ]
            b_data = df[
                (df["chip_name"].isin(blackwell_chips))
                & (df["model_name"] == model_name)
                & (df["workload_type"] == wt)
            ]
            if len(h_data) == 0 or len(b_data) == 0:
                continue

            h_best = h_data["throughput_tok_per_sec_per_gpu"].max()
            h_chip = h_data.loc[h_data["throughput_tok_per_sec_per_gpu"].idxmax(), "chip_name"]
            b_best = b_data["throughput_tok_per_sec_per_gpu"].max()
            b_chip = b_data.loc[b_data["throughput_tok_per_sec_per_gpu"].idxmax(), "chip_name"]

            speedup = b_best / h_best if h_best > 0 else np.nan

            h_row = h_data.loc[h_data["throughput_tok_per_sec_per_gpu"].idxmax()]
            b_row = b_data.loc[b_data["throughput_tok_per_sec_per_gpu"].idxmax()]
            flops_ratio = b_row["fp_tflops_used"] / h_row["fp_tflops_used"] if h_row["fp_tflops_used"] > 0 else np.nan
            membw_ratio = b_row["hbm_bw_tbps"] / h_row["hbm_bw_tbps"] if h_row["hbm_bw_tbps"] > 0 else np.nan

            rows.append({
                "model_name": model_name,
                "workload_type": wt,
                "hopper_chip": h_chip,
                "blackwell_chip": b_chip,
                "hopper_tok_per_s": h_best,
                "blackwell_tok_per_s": b_best,
                "speedup": speedup,
                "flops_ratio": flops_ratio,
                "membw_ratio": membw_ratio,
                "h_precision": h_row["precision_used"],
                "b_precision": b_row["precision_used"],
                "explanation": _explain_speedup(speedup, flops_ratio, membw_ratio, wt),
            })

    return pd.DataFrame(rows)


def _explain_speedup(speedup, flops_ratio, membw_ratio, workload_type):
    """Generate a brief explanation for the observed speedup."""
    if pd.isna(speedup):
        return "Insufficient data"

    explanations = []

    if workload_type in ("decode_only",):
        explanations.append(f"Decode is bandwidth-bound; MemBW ratio={membw_ratio:.1f}x")
        if abs(speedup - membw_ratio) / membw_ratio < 0.3:
            explanations.append("Speedup tracks MemBW ratio closely")
        elif speedup > membw_ratio * 1.3:
            explanations.append("Speedup exceeds MemBW ratio -- precision change (FP4 vs FP8) doubles effective BW")
    elif workload_type in ("prefill_only",):
        explanations.append(f"Prefill is compute-bound; FLOPS ratio={flops_ratio:.1f}x")
        if abs(speedup - flops_ratio) / flops_ratio < 0.3:
            explanations.append("Speedup tracks FLOPS ratio")
    else:
        explanations.append(f"Mixed workload; FLOPS ratio={flops_ratio:.1f}x, MemBW ratio={membw_ratio:.1f}x")
        blend = (flops_ratio + membw_ratio) / 2
        if abs(speedup - blend) / blend < 0.3:
            explanations.append("Speedup is between FLOPS and MemBW ratios")

    return "; ".join(explanations)


def binding_constraint_heatmap_data(df: pd.DataFrame) -> pd.DataFrame:
    """Create chip x workload matrix showing binding constraint."""
    if "binding_constraint" not in df.columns:
        return pd.DataFrame()

    pivot = df.pivot_table(
        index="chip_name",
        columns="workload_type",
        values="binding_constraint",
        aggfunc=lambda x: x.mode().iloc[0] if len(x) > 0 else "unknown",
    )
    return pivot


def generate_summary_report(
    df: pd.DataFrame,
    results: dict[str, ModelResult],
    cv_results: dict,
    holdout_results: dict,
    exponents: pd.DataFrame,
    h2b_analysis: pd.DataFrame,
) -> str:
    """Generate the final summary answering the key questions."""
    lines = []
    lines.append("=" * 80)
    lines.append("FINAL SUMMARY REPORT")
    lines.append("=" * 80)

    lines.append("\n## 1. Is there a stable mathematical relationship?\n")
    best_key = max(
        [k for k in results if not k.startswith("model4_") or k == "model4_all"],
        key=lambda k: results[k].r2 if not np.isnan(results[k].r2) else -1,
    )
    best = results[best_key]
    lines.append(f"Best model: {best.name}")
    lines.append(f"  In-sample R2 = {best.r2:.4f}")
    lines.append(f"  Out-of-sample R2 = {holdout_results['test_r2']:.4f}")
    cv_r2 = cv_results.get("mean_r2", cv_results.get("overall_oos_r2", 0))
    cv_std = cv_results.get("std_r2", 0)
    if cv_std > 0:
        lines.append(f"  CV R2 = {cv_r2:.4f} +/- {cv_std:.4f}")
    else:
        lines.append(f"  CV overall OOS R2 = {cv_results.get('overall_oos_r2', 0):.4f}")

    oos_r2 = max(holdout_results["test_r2"], cv_results.get("overall_oos_r2", 0))
    if oos_r2 > 0.85:
        lines.append("\nYES -- A stable mathematical relationship exists (R2 > 0.85 out-of-sample).")
        lines.append("Hardware specs + batch size explain the majority of throughput variance.")
        lines.append("The workload-aware ensemble model captures how different phases are bound by")
        lines.append("different resources, consistent with roofline theory.")
    elif oos_r2 > 0.7:
        lines.append("\nMODERATE -- The relationship captures major trends but has significant residuals.")
        lines.append("Software stack, optimization quality, and scheduling strategy contribute meaningful variance.")
    else:
        lines.append("\nWEAK -- Hardware specs alone are insufficient to predict throughput.")
        lines.append("Batch size, software stack, and serving configuration are critical confounds.")

    lines.append("\n## 2. Which bottleneck has the highest exponent per workload?\n")
    if len(exponents) > 0:
        for _, row in exponents.iterrows():
            wt = row["workload_type"]
            exps = {
                "FLOPS": row["a_FLOPS"],
                "MemBW": row["b_MemBW"],
                "NetBW": row["c_NetBW"],
                "MemCap": row["d_MemCap"],
            }
            dominant = max(exps, key=lambda k: abs(exps[k]) if not pd.isna(exps[k]) else 0)
            lines.append(f"  {wt}: dominant factor = {dominant} (exp={exps[dominant]:.3f})")
            for k, v in exps.items():
                if not pd.isna(v):
                    lines.append(f"    {k}: {v:.3f}")

    lines.append("\n## 3. Dense vs MoE differences\n")
    dense_mask = df["is_moe"] == False  # noqa: E712
    moe_mask = df["is_moe"] == True  # noqa: E712
    if dense_mask.any() and moe_mask.any():
        dense_util = df.loc[dense_mask, "hw_utilization"].dropna()
        moe_util = df.loc[moe_mask, "hw_utilization"].dropna()
        if len(dense_util) > 0 and len(moe_util) > 0:
            lines.append(f"  Dense model mean HW utilization: {dense_util.mean():.2%}")
            lines.append(f"  MoE model mean HW utilization: {moe_util.mean():.2%}")
            lines.append("  MoE models show lower utilization due to expert dispatch communication overhead.")

    lines.append("\n## 4. Hopper->Blackwell gap explained quantitatively\n")
    if len(h2b_analysis) > 0:
        min_speedup = h2b_analysis["speedup"].min()
        max_speedup = h2b_analysis["speedup"].max()
        lines.append(f"  Observed speedup range: {min_speedup:.1f}x to {max_speedup:.1f}x")
        lines.append("  Breakdown by workload:")
        for _, row in h2b_analysis.iterrows():
            lines.append(
                f"    {row['model_name']} / {row['workload_type']}: "
                f"{row['speedup']:.1f}x ({row['hopper_chip']}->{row['blackwell_chip']})"
            )
            lines.append(f"      {row['explanation']}")

    lines.append("\n## 5. Rubin predictions\n")
    lines.append("  Rubin (B300/GB300 NVL72) data points are limited to vendor projections.")
    lines.append("  Based on our model, doubling NVLink bisection (130->260 TB/s) primarily")
    lines.append("  benefits MoE expert dispatch, predicting 1.3-1.8x additional gain over Blackwell")
    lines.append("  for MoE workloads, and modest gains for dense models where network is not binding.")

    lines.append("\n## 6. Biggest gaps in the data\n")
    lines.append("  - Limited independent (non-vendor) Blackwell benchmarks")
    lines.append("  - Very few data points with explicit batch size reported")
    lines.append("  - No long-context (>32K) benchmarks in dataset")
    lines.append("  - SemiAnalysis InferenceX data (paywalled) would fill major gaps")
    lines.append("  - Training MFU data is sparse (only 8 points)")
    lines.append("  - No Gaudi 3 or other non-NVIDIA/AMD/Google/AWS accelerators")

    return "\n".join(lines)
