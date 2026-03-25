# AI Accelerator Throughput Prediction Model

Empirical model predicting real-world AI inference and training throughput from hardware specifications (FLOPS, Memory Bandwidth, Network Bandwidth, Memory Capacity).

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

All outputs (CSVs, plots, report) are saved to `output/`.

## Project Structure

```
├── main.py                      # Entry point — runs full pipeline
├── requirements.txt             # Python dependencies
├── data/
│   ├── hardware_specs.csv       # Accelerator specs (H100, B200, MI300X, TPU, etc.)
│   ├── benchmark_data.csv       # 80+ benchmark observations with sources
│   └── data_gaps.md             # Documentation of missing/paywalled data
├── src/
│   ├── data_loader.py           # Load, merge, validate data
│   ├── feature_engineering.py   # Derived features (ridge point, ceilings, etc.)
│   ├── models.py                # 6 throughput models (roofline → neural net)
│   ├── analysis.py              # Comparison, CV, sensitivity, Hopper→Blackwell
│   └── visualization.py         # Roofline plots, scatter, heatmaps, bar charts
└── output/                      # Generated outputs
    ├── processed_dataset.csv
    ├── model_comparison.csv
    ├── exponent_analysis.csv
    ├── sensitivity_analysis.csv
    ├── hopper_blackwell_analysis.csv
    ├── summary_report.txt
    └── *.png                    # Visualizations
```

## Models Implemented

| # | Model | Parameters | Description |
|---|-------|-----------|-------------|
| 1 | Naive Roofline | 0 | `min(FLOPS/2P, MemBW/P·bpp)` — baseline |
| 2 | Batched Roofline + Network | 2 | Adds batch scaling and network ceiling |
| 3 | Phase-Decomposed Harmonic | 4 | `1/(α·compute + β·memory + γ·network + δ·capacity)` |
| 4 | Power-Law (Log-Linear) | 6 | `k · FLOPS^a · MemBW^b · NetBW^c · MemCap^d · P^e` |
| 5 | Piecewise Roofline | 10 | Learned breakpoints with batch adjustment |
| 6 | Neural Network (MLP) | ~1K | 2-layer MLP on log features |

## Data Sources

- MLPerf Inference (mlcommons.org) — primary benchmark source
- vLLM blog (blog.vllm.ai) — per-GPU throughput data
- SGLang/LMSYS blog — expert parallelism benchmarks
- NVIDIA, AMD, Google, AWS technical blogs
- Artificial Analysis (artificialanalysis.ai)
- Meta Llama 3.1 technical report

## Key Findings

Run `python main.py` and see `output/summary_report.txt` for the full analysis answering:
1. Whether a stable mathematical relationship exists
2. Which hardware bottleneck dominates each workload type
3. Dense vs MoE model differences
4. Quantitative explanation of the Hopper→Blackwell performance gap
5. Predictions for next-generation hardware
