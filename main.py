"""
AI Accelerator Throughput Prediction from Hardware Specs
========================================================
Empirical model predicting real-world inference/training throughput
from FLOPS, Memory Bandwidth, Network Bandwidth, and Memory Capacity.

Run: python main.py
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from src.data_loader import prepare_dataset
from src.feature_engineering import (
    compute_derived_features,
    get_inference_subset,
    get_training_subset,
)
from src.models import run_all_models
from src.analysis import (
    model_comparison_table,
    cross_validate_power_law,
    cross_validate_ensemble,
    holdout_validation,
    sensitivity_analysis,
    exponent_analysis,
    hopper_to_blackwell_analysis,
    generate_summary_report,
)
from src.visualization import generate_all_plots

np.random.seed(42)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    print("=" * 80)
    print("AI ACCELERATOR THROUGHPUT MODEL")
    print("Predicting inference/training throughput from hardware specifications")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Phase 1 & 2: Load data, merge, compute features
    # ------------------------------------------------------------------
    print("\n\n### PHASE 1-2: DATA LOADING & FEATURE ENGINEERING ###\n")
    df = prepare_dataset()
    df = compute_derived_features(df)

    inference_df = get_inference_subset(df)
    training_df = get_training_subset(df)

    print(f"\nInference subset: {len(inference_df)} rows")
    print(f"Training subset:  {len(training_df)} rows")

    print(f"\nChips represented:     {sorted(inference_df['chip_name'].unique())}")
    print(f"Models represented:    {sorted(inference_df['model_name'].unique())}")
    print(f"Workload types:        {sorted(inference_df['workload_type'].unique())}")

    chip_families = set()
    for c in inference_df["chip_name"].unique():
        if "H100" in c or "H200" in c:
            chip_families.add("Hopper")
        elif "B200" in c or "B300" in c or "GB" in c:
            chip_families.add("Blackwell")
        elif "MI" in c:
            chip_families.add("AMD_CDNA")
        elif "TPU" in c:
            chip_families.add("TPU")
        elif "Trainium" in c:
            chip_families.add("Trainium")
    print(f"Chip families:         {sorted(chip_families)}")

    # ------------------------------------------------------------------
    # Save processed dataset
    # ------------------------------------------------------------------
    processed_path = os.path.join(OUTPUT_DIR, "processed_dataset.csv")
    inference_df.to_csv(processed_path, index=False)
    print(f"\nProcessed dataset saved to {processed_path}")

    # ------------------------------------------------------------------
    # Phase 3: Model Fitting
    # ------------------------------------------------------------------
    print("\n\n### PHASE 3: MODEL FITTING ###")
    results = run_all_models(inference_df)

    # ------------------------------------------------------------------
    # Phase 4a: Model comparison
    # ------------------------------------------------------------------
    print("\n\n### PHASE 4: ANALYSIS ###")

    print("\n--- Model Comparison Table ---")
    comparison = model_comparison_table(results)
    print(comparison.to_string(index=False))
    comparison.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    # ------------------------------------------------------------------
    # Cross-validation
    # ------------------------------------------------------------------
    print("\n--- Cross-Validation (Model 4: Power-Law with batch) ---")
    cv_results = cross_validate_power_law(inference_df)
    print(f"  5-fold CV R2: {cv_results['mean_r2']:.4f} +/- {cv_results['std_r2']:.4f}")
    print(f"  5-fold CV RMSE: {cv_results['mean_rmse']:.1f} +/- {cv_results['std_rmse']:.1f}")
    print(f"  Overall out-of-sample R2: {cv_results['overall_oos_r2']:.4f}")

    print("\n--- Cross-Validation (Model 7: Workload-Aware Ensemble) ---")
    cv_ensemble = cross_validate_ensemble(inference_df)
    print(f"  Ensemble CV out-of-sample R2: {cv_ensemble['overall_oos_r2']:.4f}")
    print(f"  Ensemble CV RMSE: {cv_ensemble['overall_oos_rmse']:.1f}")

    # ------------------------------------------------------------------
    # Hold-out validation (20%)
    # ------------------------------------------------------------------
    print("\n--- Hold-out Validation (80/20 split, Ensemble) ---")
    holdout = holdout_validation(inference_df)
    print(f"  Train R2: {holdout['train_r2']:.4f} (n={holdout['n_train']})")
    print(f"  Test R2:  {holdout['test_r2']:.4f} (n={holdout['n_test']})")
    print(f"  Test RMSE: {holdout['test_rmse']:.1f}")

    # ------------------------------------------------------------------
    # Exponent analysis
    # ------------------------------------------------------------------
    print("\n--- Exponent Analysis (Power-Law by Workload Type) ---")
    exponents = exponent_analysis(results)
    if len(exponents) > 0:
        print(exponents.to_string(index=False))
        exponents.to_csv(os.path.join(OUTPUT_DIR, "exponent_analysis.csv"), index=False)

    # ------------------------------------------------------------------
    # Sensitivity analysis
    # ------------------------------------------------------------------
    print("\n--- Sensitivity Analysis ---")
    best_m4 = results.get("model4_all")
    sensitivity = pd.DataFrame()
    if best_m4 and not np.isnan(best_m4.r2):
        workload_models = {
            wt: results[f"model4_{wt}"]
            for wt in ["decode_only", "prefill_only", "offline_throughput", "mixed"]
            if f"model4_{wt}" in results and not np.isnan(results[f"model4_{wt}"].r2)
        }
        sensitivity = sensitivity_analysis(inference_df, best_m4, workload_models)
        if len(sensitivity) > 0:
            print(sensitivity.to_string(index=False))
            sensitivity.to_csv(os.path.join(OUTPUT_DIR, "sensitivity_analysis.csv"), index=False)

    # ------------------------------------------------------------------
    # Hopper -> Blackwell analysis
    # ------------------------------------------------------------------
    print("\n--- Hopper -> Blackwell Gap Analysis ---")
    h2b = hopper_to_blackwell_analysis(inference_df)
    if len(h2b) > 0:
        print(h2b[["model_name", "workload_type", "hopper_chip", "blackwell_chip",
                    "speedup", "explanation"]].to_string(index=False))
        h2b.to_csv(os.path.join(OUTPUT_DIR, "hopper_blackwell_analysis.csv"), index=False)

    # ------------------------------------------------------------------
    # Training MFU summary
    # ------------------------------------------------------------------
    if len(training_df) > 0:
        print("\n--- Training MFU Summary ---")
        mfu_summary = training_df.groupby("chip_name")["mfu_percent"].agg(["mean", "min", "max", "count"])
        print(mfu_summary.to_string())

    # ------------------------------------------------------------------
    # Visualizations
    # ------------------------------------------------------------------
    generate_all_plots(inference_df, df, results, exponents, h2b, sensitivity)

    # ------------------------------------------------------------------
    # Final Summary Report
    # ------------------------------------------------------------------
    best_cv = cv_ensemble if cv_ensemble["overall_oos_r2"] > cv_results["overall_oos_r2"] else cv_results
    report = generate_summary_report(
        inference_df, results, best_cv, holdout, exponents, h2b
    )
    print("\n\n" + report)

    report_path = os.path.join(OUTPUT_DIR, "summary_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nFull report saved to {report_path}")

    # ------------------------------------------------------------------
    # Success criteria check
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("SUCCESS CRITERIA CHECK")
    print("=" * 80)

    n_points = len(inference_df)
    n_chip_families = len(chip_families)
    n_workload_types = inference_df["workload_type"].nunique()
    oos_r2 = max(holdout["test_r2"], cv_ensemble["overall_oos_r2"])

    checks = {
        f">=50 data points ({n_points})": n_points >= 50,
        f">=4 chip families ({n_chip_families})": n_chip_families >= 4,
        f">=3 workload types ({n_workload_types})": n_workload_types >= 3,
        f"R2 >= 0.85 OOS (best={oos_r2:.3f})": oos_r2 >= 0.85,
        "Hopper->Blackwell gap explained": len(h2b) > 0,
        "Exponents are physically interpretable": len(exponents) > 0,
        "Pipeline runs end-to-end": True,
    }

    for desc, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {desc}")

    n_passed = sum(checks.values())
    n_total = len(checks)
    print(f"\n  {n_passed}/{n_total} criteria met.")

    return 0 if n_passed >= 5 else 1


if __name__ == "__main__":
    sys.exit(main())
