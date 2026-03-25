"""All visualization functions: roofline plots, scatter, heatmaps, bar charts."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from src.models import ModelResult

OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

CHIP_COLORS = {
    "H100_SXM": "#76b900",
    "H200_SXM": "#1a9641",
    "B200": "#2166ac",
    "B200_NVL72": "#053061",
    "B300": "#d6604d",
    "B300_NVL72": "#b2182b",
    "GB200_NVL72": "#762a83",
    "GB300_NVL72": "#40004b",
    "MI300X": "#e6550d",
    "MI325X": "#fd8d3c",
    "MI355X": "#fdae6b",
    "TPU_v5p": "#66c2a5",
    "TPU_v6e": "#3288bd",
    "TPU_v7": "#5e4fa2",
    "Trainium2": "#f46d43",
    "Trainium3": "#a50026",
}

WORKLOAD_MARKERS = {
    "decode_only": "o",
    "prefill_only": "s",
    "offline_throughput": "D",
    "mixed": "^",
    "server_latency": "v",
    "training": "P",
}


def _get_color(chip):
    return CHIP_COLORS.get(chip, "#888888")


def _get_marker(wt):
    return WORKLOAD_MARKERS.get(wt, "x")


def plot_roofline_per_chip(df: pd.DataFrame):
    """Roofline plot for each chip with benchmark points overlaid."""
    chips = df["chip_name"].unique()
    n_chips = len(chips)
    ncols = min(3, n_chips)
    nrows = int(np.ceil(n_chips / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 5 * nrows), squeeze=False)

    for idx, chip in enumerate(sorted(chips)):
        ax = axes[idx // ncols][idx % ncols]
        chip_df = df[df["chip_name"] == chip]

        if len(chip_df) == 0:
            continue

        row0 = chip_df.iloc[0]
        flops_peak = row0["fp_tflops_used"] * 1e12
        membw = row0["hbm_bw_tbps"] * 1e12
        if flops_peak <= 0 or membw <= 0:
            continue
        ridge = flops_peak / membw

        ai_range = np.logspace(-1, 4, 500)
        roofline = np.minimum(flops_peak, membw * ai_range)

        ax.loglog(ai_range, roofline, "k-", linewidth=2, alpha=0.7, label="Roofline")
        ax.axvline(ridge, color="gray", linestyle="--", alpha=0.5, label=f"Ridge={ridge:.0f}")

        for wt in chip_df["workload_type"].unique():
            wt_df = chip_df[chip_df["workload_type"] == wt]
            ai_est = wt_df["est_arithmetic_intensity"].values
            tput = wt_df["throughput_tok_per_sec_per_gpu"].values
            active_params = wt_df["model_params_active_B"].values * 1e9
            achieved_flops = tput * 2 * active_params

            ax.scatter(ai_est, achieved_flops, marker=_get_marker(wt), s=60,
                       label=wt, alpha=0.8, zorder=5)

        ax.set_title(chip, fontsize=12, fontweight="bold")
        ax.set_xlabel("Arithmetic Intensity (FLOP/byte)")
        ax.set_ylabel("Achieved FLOP/s")
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(True, alpha=0.3)

    for idx in range(len(chips), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.tight_layout()
    path = OUTPUT_DIR / "roofline_per_chip.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_predicted_vs_observed(df: pd.DataFrame, results: dict[str, ModelResult]):
    """Scatter plot of predicted vs observed throughput for each main model."""
    main_models = ["model1", "model3", "model4_all", "model5"]
    if "model6" in results:
        main_models.append("model6")
    if "model7" in results:
        main_models.append("model7")

    available = [k for k in main_models if k in results and not np.isnan(results[k].r2)]
    n = len(available)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)

    for i, key in enumerate(available):
        ax = axes[0][i]
        res = results[key]
        observed = df["throughput_tok_per_sec_per_gpu"].values[:len(res.predictions)]

        for wt in df["workload_type"].unique():
            mask = df["workload_type"].values[:len(res.predictions)] == wt
            if mask.sum() == 0:
                continue
            ax.scatter(observed[mask], res.predictions[mask],
                       marker=_get_marker(wt), alpha=0.7, s=40, label=wt)

        max_val = max(observed.max(), res.predictions.max()) * 1.1
        ax.plot([0, max_val], [0, max_val], "k--", alpha=0.5, linewidth=1)
        ax.set_xlabel("Observed tok/s/GPU")
        ax.set_ylabel("Predicted tok/s/GPU")
        ax.set_title(f"{res.name}\nR2={res.r2:.3f}", fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)

    plt.tight_layout()
    path = OUTPUT_DIR / "predicted_vs_observed.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_residuals(df: pd.DataFrame, result: ModelResult, model_name: str = "best"):
    """Residual plots vs each input variable."""
    input_vars = {
        "fp_tflops_used": "FLOPS (TFLOPS)",
        "hbm_bw_tbps": "HBM Bandwidth (TB/s)",
        "scaleup_bw_tbps": "Scale-up Bandwidth (TB/s)",
        "hbm_cap_gb": "HBM Capacity (GB)",
        "model_params_active_B": "Active Params (B)",
    }
    n_vars = len(input_vars)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i, (col, label) in enumerate(input_vars.items()):
        ax = axes[i]
        x_vals = df[col].values[:len(result.residuals)]
        ax.scatter(x_vals, result.residuals, alpha=0.6, s=30, c="steelblue")
        ax.axhline(0, color="red", linestyle="--", alpha=0.7)
        ax.set_xlabel(label)
        ax.set_ylabel("Residual (obs - pred)")
        ax.set_title(f"Residuals vs {label}")
        ax.grid(True, alpha=0.3)

    ax = axes[n_vars]
    ax.hist(result.residuals, bins=20, color="steelblue", alpha=0.7, edgecolor="black")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Count")
    ax.set_title("Residual Distribution")
    ax.axvline(0, color="red", linestyle="--")
    ax.grid(True, alpha=0.3)

    plt.suptitle(f"Residual Analysis: {result.name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = OUTPUT_DIR / f"residuals_{model_name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_exponent_bar_chart(exponents_df: pd.DataFrame):
    """Bar chart of power-law exponents by workload type."""
    if len(exponents_df) == 0:
        return

    exp_cols = ["a_FLOPS", "b_MemBW", "c_NetBW", "d_MemCap"]
    labels = ["FLOPS", "MemBW", "NetBW", "MemCap"]

    x = np.arange(len(exponents_df))
    width = 0.18
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (col, label) in enumerate(zip(exp_cols, labels)):
        vals = exponents_df[col].values
        ax.bar(x + i * width, vals, width, label=label, alpha=0.85)

    ax.set_xlabel("Workload Type")
    ax.set_ylabel("Exponent Value")
    ax.set_title("Power-Law Exponents by Workload Type\n(Higher = more influential on throughput)")
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(exponents_df["workload_type"].values, rotation=30, ha="right")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = OUTPUT_DIR / "exponent_bar_chart.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_binding_heatmap(df: pd.DataFrame):
    """Heatmap showing binding constraint for each (chip, workload) pair."""
    if "binding_constraint" not in df.columns:
        return

    constraint_map = {"compute": 0, "bandwidth": 1, "network": 2}
    df_mapped = df.copy()
    df_mapped["constraint_num"] = df_mapped["binding_constraint"].map(constraint_map)

    pivot = df_mapped.pivot_table(
        index="chip_name", columns="workload_type",
        values="constraint_num", aggfunc="median",
    )

    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 8))
    cmap = plt.cm.colors.ListedColormap(["#2166ac", "#b2182b", "#1b7837"])
    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = plt.cm.colors.BoundaryNorm(bounds, cmap.N)

    im = ax.imshow(pivot.values, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                label_map = {0: "Compute", 1: "BW", 2: "Net"}
                text = label_map.get(int(round(val)), "?")
                ax.text(j, i, text, ha="center", va="center",
                        color="white", fontweight="bold", fontsize=9)

    ax.set_title("Binding Constraint by Chip x Workload", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = OUTPUT_DIR / "binding_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_hopper_blackwell_speedup(h2b_df: pd.DataFrame):
    """Bar chart of Hopper->Blackwell speedups."""
    if len(h2b_df) == 0:
        return

    fig, ax = plt.subplots(figsize=(14, 7))

    h2b_sorted = h2b_df.sort_values("speedup")
    labels = [f"{r['model_name']}\n{r['workload_type']}\n{r['hopper_chip']}->{r['blackwell_chip']}"
              for _, r in h2b_sorted.iterrows()]
    speedups = h2b_sorted["speedup"].values

    colors = ["#2166ac" if s < 3 else "#d6604d" if s < 8 else "#b2182b" for s in speedups]
    bars = ax.barh(range(len(labels)), speedups, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Speedup (x)", fontsize=12)
    ax.set_title("Hopper -> Blackwell Throughput Speedup\n(Color: blue <3x, orange 3-8x, red >8x)",
                 fontsize=13, fontweight="bold")
    ax.axvline(1, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="x")

    for bar, val in zip(bars, speedups):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}x", va="center", fontsize=9)

    plt.tight_layout()
    path = OUTPUT_DIR / "hopper_blackwell_speedup.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_sensitivity_heatmap(sensitivity_df: pd.DataFrame):
    """Two-panel heatmap: marginal sensitivities and workload-weighted elasticities."""
    if len(sensitivity_df) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Panel 1: Marginal sensitivity (dT/dX) — varies by chip hardware and throughput
    margin_cols = ["dT_dFLOPS_per_TFLOPS", "dT_dMemBW_per_TBps",
                   "dT_dNetBW_per_TBps", "dT_dMemCap_per_GB"]
    margin_labels = ["per TFLOPS\n(tok/s)", "per TB/s MemBW\n(tok/s)",
                     "per TB/s NetBW\n(tok/s)", "per GB MemCap\n(tok/s)"]

    data1 = sensitivity_df.set_index("chip_name")[margin_cols].copy()
    data1.columns = margin_labels

    sns.heatmap(data1, annot=True, fmt=".1f", cmap="YlOrRd",
                ax=axes[0], linewidths=0.5,
                cbar_kws={"label": "tok/s gained per unit"})
    axes[0].set_title("Marginal Sensitivity (dT/dX)\nThroughput gain per unit of resource added",
                      fontsize=11, fontweight="bold")

    # Panel 2: Workload-weighted elasticity — varies by chip's workload mix
    elast_cols = ["weighted_elast_FLOPS", "weighted_elast_MemBW",
                  "weighted_elast_NetBW", "weighted_elast_MemCap"]
    elast_labels = ["FLOPS", "MemBW", "NetBW", "MemCap"]

    data2 = sensitivity_df.set_index("chip_name")[elast_cols].copy()
    data2.columns = elast_labels

    sns.heatmap(data2, annot=True, fmt=".3f", cmap="RdYlBu_r", center=0,
                ax=axes[1], linewidths=0.5,
                cbar_kws={"label": "Elasticity"})
    axes[1].set_title("Workload-Weighted Elasticity\n(exponent weighted by chip's workload mix)",
                      fontsize=11, fontweight="bold")

    plt.tight_layout()
    path = OUTPUT_DIR / "sensitivity_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_training_mfu(df: pd.DataFrame):
    """Training MFU by chip and scale."""
    training = df[df["workload_type"] == "training"].copy()
    if len(training) == 0:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    for chip in training["chip_name"].unique():
        chip_data = training[training["chip_name"] == chip].sort_values("num_chips_used")
        ax.plot(chip_data["num_chips_used"], chip_data["mfu_percent"],
                "o-", label=chip, color=_get_color(chip), markersize=8, linewidth=2)

    ax.set_xlabel("Number of Chips", fontsize=12)
    ax.set_ylabel("MFU (%)", fontsize=12)
    ax.set_title("Training MFU vs Scale", fontsize=14, fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 60)

    plt.tight_layout()
    path = OUTPUT_DIR / "training_mfu.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def generate_all_plots(
    df: pd.DataFrame,
    full_df: pd.DataFrame,
    results: dict[str, ModelResult],
    exponents_df: pd.DataFrame,
    h2b_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
):
    """Generate all visualization outputs.

    Args:
        df: Inference subset for model plots.
        full_df: Full dataset including training rows for MFU plot.
    """
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    print("\n1. Roofline plots per chip...")
    plot_roofline_per_chip(df)

    print("\n2. Predicted vs Observed scatter...")
    plot_predicted_vs_observed(df, results)

    print("\n3. Residual analysis (best model)...")
    best_key = max(
        [k for k in results if not k.startswith("model4_") or k == "model4_all"],
        key=lambda k: results[k].r2 if not np.isnan(results[k].r2) else -1,
    )
    plot_residuals(df, results[best_key], "best_model")

    print("\n4. Exponent bar chart...")
    plot_exponent_bar_chart(exponents_df)

    print("\n5. Binding constraint heatmap...")
    plot_binding_heatmap(df)

    print("\n6. Hopper->Blackwell speedup chart...")
    plot_hopper_blackwell_speedup(h2b_df)

    print("\n7. Sensitivity heatmap...")
    plot_sensitivity_heatmap(sensitivity_df)

    print("\n8. Training MFU chart...")
    plot_training_mfu(full_df)

    print(f"\nAll plots saved to {OUTPUT_DIR}/")
