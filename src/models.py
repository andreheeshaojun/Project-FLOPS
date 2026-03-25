"""Throughput prediction models: from naive roofline to neural networks."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error
from dataclasses import dataclass, field


@dataclass
class ModelResult:
    name: str
    r2: float
    rmse: float
    predictions: np.ndarray
    residuals: np.ndarray
    params: dict[str, float] = field(default_factory=dict)
    param_ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    n_params: int = 0
    n_data: int = 0

    @property
    def aic(self) -> float:
        if self.n_data == 0 or self.rmse == 0:
            return np.inf
        sse = np.sum(self.residuals ** 2)
        return self.n_data * np.log(sse / self.n_data) + 2 * self.n_params

    @property
    def bic(self) -> float:
        if self.n_data == 0 or self.rmse == 0:
            return np.inf
        sse = np.sum(self.residuals ** 2)
        return self.n_data * np.log(sse / self.n_data) + self.n_params * np.log(self.n_data)

    @property
    def adjusted_r2(self) -> float:
        if self.n_data <= self.n_params + 1:
            return np.nan
        return 1 - (1 - self.r2) * (self.n_data - 1) / (self.n_data - self.n_params - 1)


def _safe_log(x) -> np.ndarray:
    return np.log(np.maximum(np.asarray(x, dtype=float), 1e-12))


# ---------------------------------------------------------------------------
# Model 1: Naive Roofline
# ---------------------------------------------------------------------------

def model1_naive_roofline(df: pd.DataFrame) -> ModelResult:
    """throughput = min(FLOPS/(2*P_active), MemBW/(P_active*bpp))"""
    compute_ceil = (df["fp_tflops_used"].values * 1e12) / (2 * df["model_params_active_B"].values * 1e9)
    bw_ceil = (df["hbm_bw_tbps"].values * 1e12) / (
        df["model_params_active_B"].values * 1e9 * df["bytes_per_param"].values
    )
    predictions = np.minimum(compute_ceil, bw_ceil)
    observed = df["throughput_tok_per_sec_per_gpu"].values

    residuals = observed - predictions
    r2 = r2_score(observed, predictions)
    rmse = np.sqrt(mean_squared_error(observed, predictions))

    return ModelResult(
        name="Model 1: Naive Roofline",
        r2=r2, rmse=rmse,
        predictions=predictions, residuals=residuals,
        params={}, n_params=0, n_data=len(observed),
    )


# ---------------------------------------------------------------------------
# Model 2: Batched Roofline with Network Term
# ---------------------------------------------------------------------------

def model2_batched_roofline(df: pd.DataFrame) -> ModelResult:
    """
    throughput = min(compute_ceil, bw_ceil * batch, net_ceil) * utilization
    Free params: utilization, comm_bytes_per_token
    """
    observed = df["throughput_tok_per_sec_per_gpu"].values
    flops = df["fp_tflops_used"].values * 1e12
    membw = df["hbm_bw_tbps"].values * 1e12
    netbw = df["scaleup_bw_tbps"].values * 1e12
    p_active = df["model_params_active_B"].values * 1e9
    bpp = df["bytes_per_param"].values
    batch = df["batch_size"].fillna(16).values

    def predict(params):
        util, comm_scale = params
        compute_ceil = flops / (2 * p_active)
        bw_ceil = membw * batch / (p_active * bpp)
        net_ceil = netbw / (comm_scale * p_active * bpp / batch)
        pred = np.minimum(np.minimum(compute_ceil, bw_ceil), net_ceil) * util
        return pred

    def objective(params):
        pred = predict(params)
        return np.sum((observed - pred) ** 2)

    result = minimize(objective, x0=[0.5, 0.01], bounds=[(0.01, 1.0), (0.001, 1.0)], method="L-BFGS-B")
    predictions = predict(result.x)

    residuals = observed - predictions
    r2 = r2_score(observed, predictions)
    rmse = np.sqrt(mean_squared_error(observed, predictions))

    return ModelResult(
        name="Model 2: Batched Roofline + Network",
        r2=r2, rmse=rmse,
        predictions=predictions, residuals=residuals,
        params={"utilization": result.x[0], "comm_scale": result.x[1]},
        n_params=2, n_data=len(observed),
    )


# ---------------------------------------------------------------------------
# Model 3: Phase-Decomposed Harmonic Model
# ---------------------------------------------------------------------------

def model3_phase_decomposed(df: pd.DataFrame) -> ModelResult:
    """
    Batch-aware phase-decomposed model.
    For batch B, decode time is amortized: memory_term / B
    time_per_token = a*(P/FLOPS) + b*(P*bpp/MemBW)/B + g*(P*bpp/NetBW) + d/MemCap
    throughput = 1 / time_per_token
    """
    observed = df["throughput_tok_per_sec_per_gpu"].values
    flops = df["fp_tflops_used"].values * 1e12
    membw = df["hbm_bw_tbps"].values * 1e12
    netbw = df["scaleup_bw_tbps"].values * 1e12
    p_active = df["model_params_active_B"].values * 1e9
    bpp = df["bytes_per_param"].values
    memcap = df["hbm_cap_gb"].values
    batch = df["batch_size"].fillna(1).values.clip(min=1)

    compute_term = p_active / flops
    memory_term = p_active * bpp / membw / batch
    network_term = p_active * bpp / netbw
    capacity_term = 1.0 / memcap

    def predict(params):
        alpha, beta, gamma, delta = params
        time_per_tok = (
            alpha * compute_term
            + beta * memory_term
            + gamma * network_term
            + delta * capacity_term
        )
        return 1.0 / np.maximum(time_per_tok, 1e-15)

    def objective(params):
        pred = predict(params)
        return np.sum((_safe_log(observed) - _safe_log(pred)) ** 2)

    best_result = None
    best_loss = np.inf
    for x0 in [
        [2.0, 1.0, 0.1, 0.01],
        [1.0, 2.0, 0.5, 0.1],
        [5.0, 0.5, 0.01, 0.5],
    ]:
        res = minimize(objective, x0=x0,
                       bounds=[(0.001, 200), (0.001, 200), (0.0001, 200), (0.0, 5000)],
                       method="L-BFGS-B")
        if res.fun < best_loss:
            best_loss = res.fun
            best_result = res

    predictions = predict(best_result.x)
    residuals = observed - predictions
    r2 = r2_score(observed, predictions)
    rmse = np.sqrt(mean_squared_error(observed, predictions))

    params = {
        "alpha_compute": best_result.x[0],
        "beta_memory": best_result.x[1],
        "gamma_network": best_result.x[2],
        "delta_capacity": best_result.x[3],
    }
    return ModelResult(
        name="Model 3: Phase-Decomposed Harmonic",
        r2=r2, rmse=rmse,
        predictions=predictions, residuals=residuals,
        params=params, n_params=4, n_data=len(observed),
    )


# ---------------------------------------------------------------------------
# Model 4: Multiplicative Power-Law (Log-Linear Regression)
# ---------------------------------------------------------------------------

def model4_power_law(
    df: pd.DataFrame, workload_filter: str | None = None
) -> ModelResult:
    """
    log(throughput) = log(k) + a*log(FLOPS) + b*log(MemBW) + c*log(NetBW)
                      + d*log(MemCap) + e*log(P_active) + f*log(batch_size)
    """
    subset = df.copy()
    if workload_filter:
        subset = subset[subset["workload_type"] == workload_filter]
    if len(subset) < 5:
        return ModelResult(
            name=f"Model 4: Power-Law ({workload_filter or 'all'})",
            r2=np.nan, rmse=np.nan,
            predictions=np.array([]), residuals=np.array([]),
            params={}, n_params=7, n_data=len(subset),
        )

    log_flops = _safe_log(subset["fp_tflops_used"].values)
    log_membw = _safe_log(subset["hbm_bw_tbps"].values)
    log_netbw = _safe_log(subset["scaleup_bw_tbps"].values)
    log_memcap = _safe_log(subset["hbm_cap_gb"].values)
    log_pactive = _safe_log(subset["model_params_active_B"].values)
    log_batch = _safe_log(subset["batch_size"].fillna(1).clip(lower=1).values)
    log_nchips = _safe_log(subset["num_chips_used"].values)
    is_moe = subset["is_moe"].astype(float).values

    X = np.column_stack([log_flops, log_membw, log_netbw, log_memcap,
                         log_pactive, log_batch, log_nchips, is_moe])
    y = _safe_log(subset["throughput_tok_per_sec_per_gpu"].values)

    reg = Ridge(alpha=0.1)
    reg.fit(X, y)
    y_pred = reg.predict(X)

    predictions = np.exp(y_pred)
    observed = subset["throughput_tok_per_sec_per_gpu"].values
    residuals = observed - predictions

    r2_log = r2_score(y, y_pred)
    r2 = r2_score(observed, predictions)
    rmse = np.sqrt(mean_squared_error(observed, predictions))

    coefs = reg.coef_
    params = {
        "log_k (intercept)": reg.intercept_,
        "a (FLOPS exponent)": coefs[0],
        "b (MemBW exponent)": coefs[1],
        "c (NetBW exponent)": coefs[2],
        "d (MemCap exponent)": coefs[3],
        "e (P_active exponent)": coefs[4],
        "f (batch exponent)": coefs[5],
        "g (num_chips exponent)": coefs[6],
        "h (is_moe coeff)": coefs[7],
        "R2_log_space": r2_log,
    }
    return ModelResult(
        name=f"Model 4: Power-Law ({workload_filter or 'all'})",
        r2=r2, rmse=rmse,
        predictions=predictions, residuals=residuals,
        params=params, n_params=9, n_data=len(observed),
    )


# ---------------------------------------------------------------------------
# Model 5: Piecewise Roofline with Learned Breakpoints
# ---------------------------------------------------------------------------

def model5_piecewise_roofline(df: pd.DataFrame) -> ModelResult:
    """
    Piecewise roofline with batch size explicitly modeled.
    throughput = min(
        k1 * FLOPS^a1 * batch^b_batch,
        k2 * MemBW^b1 * batch^b_batch2 / P_active^e1,
        k3 * NetBW^c1 * domain^c2 / moe_factor^m1
    ) * utilization
    """
    observed = df["throughput_tok_per_sec_per_gpu"].values
    flops = df["fp_tflops_used"].values
    membw = df["hbm_bw_tbps"].values
    netbw = df["scaleup_bw_tbps"].values
    memcap = df["hbm_cap_gb"].values
    p_active = df["model_params_active_B"].values
    bpp = df["bytes_per_param"].values
    domain = df["scaleup_domain_size"].values
    batch = df["batch_size"].fillna(1).clip(lower=1).values
    is_moe = df["is_moe"].astype(float).values

    def predict(params):
        k1, a1, bb1, k2, b1, bb2, e1, k3, c1, c2, m1, util = params
        ceil_compute = k1 * np.power(flops, a1) * np.power(batch, bb1)
        ceil_bw = k2 * np.power(membw, b1) * np.power(batch, bb2) / np.power(np.maximum(p_active, 0.1), e1)
        moe_penalty = 1.0 + m1 * is_moe
        ceil_net = k3 * np.power(netbw, c1) * np.power(domain, c2) / moe_penalty
        return np.minimum(np.minimum(ceil_compute, ceil_bw), ceil_net) * util

    def objective(params):
        pred = predict(params)
        return np.sum((_safe_log(observed) - _safe_log(np.maximum(pred, 0.1))) ** 2)

    best_result = None
    best_loss = np.inf
    rng = np.random.RandomState(42)

    for _ in range(30):
        x0 = [
            rng.uniform(0.01, 5),     # k1
            rng.uniform(0.3, 1.5),    # a1
            rng.uniform(-0.5, 0.5),   # bb1
            rng.uniform(1, 500),      # k2
            rng.uniform(0.5, 1.5),    # b1
            rng.uniform(0.3, 1.0),    # bb2
            rng.uniform(0.5, 1.5),    # e1
            rng.uniform(10, 5000),    # k3
            rng.uniform(0.3, 1.2),    # c1
            rng.uniform(0.1, 0.8),    # c2
            rng.uniform(0, 5),        # m1
            rng.uniform(0.3, 0.9),    # util
        ]
        bounds = [
            (1e-4, 1e4), (0.1, 3.0), (-2.0, 2.0),
            (1e-3, 1e5), (0.1, 3.0), (-1.0, 2.0), (0.1, 3.0),
            (1e-2, 1e5), (0.1, 3.0), (0.01, 2.0),
            (0.0, 50.0), (0.05, 1.0),
        ]
        res = minimize(objective, x0=x0, bounds=bounds, method="L-BFGS-B",
                       options={"maxiter": 5000})
        if res.fun < best_loss:
            best_loss = res.fun
            best_result = res

    predictions = predict(best_result.x)
    residuals = observed - predictions
    r2 = r2_score(observed, predictions)
    rmse = np.sqrt(mean_squared_error(observed, predictions))

    p = best_result.x
    params = {
        "k1_compute": p[0], "a1_flops_exp": p[1], "bb1_batch_compute": p[2],
        "k2_bw": p[3], "b1_membw_exp": p[4], "bb2_batch_bw": p[5], "e1_pactive_exp": p[6],
        "k3_net": p[7], "c1_netbw_exp": p[8], "c2_domain_exp": p[9],
        "m1_moe_penalty": p[10], "utilization": p[11],
    }
    return ModelResult(
        name="Model 5: Piecewise Roofline (Learned)",
        r2=r2, rmse=rmse,
        predictions=predictions, residuals=residuals,
        params=params, n_params=12, n_data=len(observed),
    )


# ---------------------------------------------------------------------------
# Model 6: Neural Network
# ---------------------------------------------------------------------------

def model6_neural_network(df: pd.DataFrame) -> ModelResult:
    """Small MLP on log-transformed features."""
    feature_cols = ["fp_tflops_used", "hbm_bw_tbps", "scaleup_bw_tbps",
                    "hbm_cap_gb", "model_params_active_B"]
    X_raw = df[feature_cols].values
    X_log = _safe_log(X_raw)

    is_moe_col = df["is_moe"].astype(float).values.reshape(-1, 1)

    le = LabelEncoder()
    wt_encoded = le.fit_transform(df["workload_type"].fillna("unknown").values).reshape(-1, 1)

    batch_log = _safe_log(df["batch_size"].fillna(16).values).reshape(-1, 1)

    X = np.hstack([X_log, is_moe_col, wt_encoded, batch_log])
    y = _safe_log(df["throughput_tok_per_sec_per_gpu"].values)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 32),
        activation="relu",
        solver="adam",
        max_iter=2000,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
        learning_rate_init=0.001,
        alpha=0.01,
    )
    mlp.fit(X_scaled, y)

    y_pred = mlp.predict(X_scaled)
    predictions = np.exp(y_pred)
    observed = df["throughput_tok_per_sec_per_gpu"].values
    residuals = observed - predictions

    r2_log = r2_score(y, y_pred)
    r2 = r2_score(observed, predictions)
    rmse = np.sqrt(mean_squared_error(observed, predictions))

    return ModelResult(
        name="Model 6: Neural Network (MLP)",
        r2=r2, rmse=rmse,
        predictions=predictions, residuals=residuals,
        params={"R2_log_space": r2_log, "hidden_layers": "32-32", "n_features": X.shape[1]},
        n_params=X.shape[1] * 32 + 32 * 32 + 32,  # approximate param count
        n_data=len(observed),
    )


# ---------------------------------------------------------------------------
# Model 7: Workload-Aware Ensemble (routes to per-workload power-law models)
# ---------------------------------------------------------------------------

def model7_workload_ensemble(df: pd.DataFrame) -> ModelResult:
    """
    Train separate power-law models per workload type, then combine predictions.
    Falls back to the global model for workload types with < 5 data points.
    """
    workload_types = df["workload_type"].unique()
    predictions = np.zeros(len(df))
    total_params = 0

    global_model = _fit_power_law_ridge(df)

    for wt in workload_types:
        mask = df["workload_type"] == wt
        subset = df[mask]

        if len(subset) >= 5:
            reg = _fit_power_law_ridge(subset)
            X_sub = _build_power_law_features(subset)
            predictions[mask.values] = np.exp(reg.predict(X_sub))
            total_params += 7
        else:
            X_sub = _build_power_law_features(subset)
            predictions[mask.values] = np.exp(global_model.predict(X_sub))

    observed = df["throughput_tok_per_sec_per_gpu"].values
    residuals = observed - predictions
    r2 = r2_score(observed, predictions)
    rmse = np.sqrt(mean_squared_error(observed, predictions))

    return ModelResult(
        name="Model 7: Workload-Aware Ensemble",
        r2=r2, rmse=rmse,
        predictions=predictions, residuals=residuals,
        params={"n_workload_models": len(workload_types)},
        n_params=total_params, n_data=len(observed),
    )


def _build_power_law_features(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        _safe_log(df["fp_tflops_used"].values),
        _safe_log(df["hbm_bw_tbps"].values),
        _safe_log(df["scaleup_bw_tbps"].values),
        _safe_log(df["hbm_cap_gb"].values),
        _safe_log(df["model_params_active_B"].values),
        _safe_log(df["batch_size"].fillna(1).clip(lower=1).values),
        _safe_log(df["num_chips_used"].values),
        df["is_moe"].astype(float).values,
    ])


def _fit_power_law_ridge(df: pd.DataFrame) -> Ridge:
    X = _build_power_law_features(df)
    y = _safe_log(df["throughput_tok_per_sec_per_gpu"].values)
    reg = Ridge(alpha=0.1)
    reg.fit(X, y)
    return reg


# ---------------------------------------------------------------------------
# Run all models
# ---------------------------------------------------------------------------

def run_all_models(df: pd.DataFrame) -> dict[str, ModelResult]:
    """Run all models and return results dict."""
    results = {}

    print("\n" + "=" * 70)
    print("FITTING MODELS")
    print("=" * 70)

    print("\n--- Model 1: Naive Roofline ---")
    results["model1"] = model1_naive_roofline(df)
    print(f"  R2 = {results['model1'].r2:.4f}, RMSE = {results['model1'].rmse:.1f}")

    print("\n--- Model 2: Batched Roofline + Network ---")
    results["model2"] = model2_batched_roofline(df)
    print(f"  R2 = {results['model2'].r2:.4f}, RMSE = {results['model2'].rmse:.1f}")
    print(f"  Params: {results['model2'].params}")

    print("\n--- Model 3: Phase-Decomposed Harmonic ---")
    results["model3"] = model3_phase_decomposed(df)
    print(f"  R2 = {results['model3'].r2:.4f}, RMSE = {results['model3'].rmse:.1f}")
    print(f"  Params: {results['model3'].params}")

    print("\n--- Model 4: Power-Law (all workloads, with batch) ---")
    results["model4_all"] = model4_power_law(df)
    print(f"  R2 = {results['model4_all'].r2:.4f}, RMSE = {results['model4_all'].rmse:.1f}")
    print(f"  Exponents: { {k: f'{v:.3f}' for k, v in results['model4_all'].params.items()} }")

    for wt in ["decode_only", "prefill_only", "offline_throughput", "mixed"]:
        key = f"model4_{wt}"
        results[key] = model4_power_law(df, workload_filter=wt)
        if not np.isnan(results[key].r2):
            print(f"\n  Power-Law ({wt}): R2 = {results[key].r2:.4f}")
            print(f"    Exponents: { {k: f'{v:.3f}' for k, v in results[key].params.items()} }")

    print("\n--- Model 5: Piecewise Roofline (Learned Breakpoints) ---")
    results["model5"] = model5_piecewise_roofline(df)
    print(f"  R2 = {results['model5'].r2:.4f}, RMSE = {results['model5'].rmse:.1f}")
    print(f"  Params: { {k: f'{v:.4f}' for k, v in results['model5'].params.items()} }")

    if len(df) >= 30:
        print("\n--- Model 6: Neural Network ---")
        results["model6"] = model6_neural_network(df)
        print(f"  R2 = {results['model6'].r2:.4f}, RMSE = {results['model6'].rmse:.1f}")
    else:
        print("\n--- Model 6: Skipped (need >=30 data points) ---")

    print("\n--- Model 7: Workload-Aware Ensemble ---")
    results["model7"] = model7_workload_ensemble(df)
    print(f"  R2 = {results['model7'].r2:.4f}, RMSE = {results['model7'].rmse:.1f}")

    return results
