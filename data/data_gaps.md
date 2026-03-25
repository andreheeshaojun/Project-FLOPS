# Data Gaps and Limitations

## Paywalled Sources (Could Not Access)

### SemiAnalysis InferenceX / InferenceMAX
- **URL**: newsletter.semianalysis.com
- **What it contains**: Comprehensive benchmarks across ~40 cloud providers, all major chips
- **Specific reports**: InferenceX v2 has Blackwell Ultra, Blackwell, Hopper, AMD data for DeepSeek
- **Impact**: This is probably the single most comprehensive comparative benchmark. Missing it means we have fewer controlled apples-to-apples comparisons across chips.
- **Mitigation**: Used MLPerf and vendor blogs for cross-chip comparisons instead.

### SemiAnalysis Other Newsletters
- Training economics analysis, chip architecture deep dives
- Would provide additional context on utilization factors and real-world efficiency gaps

## Partially Accessible Sources

### MLPerf Results
- Official results tables at mlcommons.org are public, but detailed submission configs require digging through the results repository
- **v5.0/v5.1**: May include newer chip submissions (TPU v7, Trainium2/3) that weren't fully available at data collection time
- **Gap**: Exact batch sizes, parallelism configs, and software versions for each submission

### Artificial Analysis
- Per-provider pricing and speed data is public, but detailed methodology and raw latency distributions are behind their API
- **Gap**: We use their reported median tokens/sec but lack variance/percentile data

## Data Quality Concerns

### Vendor-Reported vs Independent
- Many B200/B300/GB200/GB300 numbers come from NVIDIA blogs and GTC presentations
- These tend to be best-case scenarios with optimized software stacks
- Independent verification (MLPerf, vLLM community) is available for H100/H200/MI300X but limited for newer chips
- **Flag**: B300, GB300_NVL72, and Trainium3 data points have lower confidence

### Software Stack Variations
- TensorRT-LLM typically shows 10-30% higher throughput than vLLM/SGLang on the same hardware
- This confounds hardware comparisons when different stacks are used
- **Mitigation**: Software stack is recorded as a column. Analysis should control for this.

### Batch Size Inconsistency
- Many benchmark sources don't report batch size explicitly
- Batch size dramatically affects whether a workload is compute-bound or bandwidth-bound
- **Gap**: ~30% of data points lack explicit batch size

### Precision Confounds
- Blackwell comparisons often use FP4 while Hopper uses FP8
- This is by design (FP4 is Blackwell's sweet spot) but makes hardware-only comparisons tricky
- **Mitigation**: Precision is recorded. Model should learn precision interaction with FLOPS.

## Missing Chip Families

### Intel Gaudi 3
- Limited public benchmark data available
- Would add another data point for the bandwidth-bound regime

### Cerebras WSE-3
- Unique architecture (wafer-scale) doesn't fit the standard chip model well
- Excluded from dataset

### Groq LPU
- SRAM-based architecture, no HBM. Fundamentally different memory hierarchy.
- Excluded: the HBM-centric model framework doesn't apply

## Missing Workload Types

### Long-Context (>32K tokens)
- Very few public benchmarks with ISL > 4096
- KV cache management becomes a dominant factor at long contexts
- **Gap**: Our model may not generalize well to long-context workloads

### Multi-Turn / Chat
- Real-world serving involves multi-turn with prefix caching
- Benchmark data is almost exclusively single-turn
- **Gap**: Prefix cache hit rates significantly affect real throughput

### Quantization Effects
- Limited data on INT4, INT8, GPTQ, AWQ quantized models
- Most data is FP8 or FP4 (native precision formats)

## Recommended Data Collection Priorities

1. **MLPerf v5.1+ results** - Will add TPU v7, potentially Trainium2 submissions
2. **vLLM/SGLang community benchmarks** - Continuous stream of new hardware data
3. **Independent cloud benchmarks** - ThunderCompute, Lambda, etc.
4. **SemiAnalysis InferenceX** - If access can be obtained, this fills the largest gap
5. **Training MFU data** - Very sparse. Need more multi-node training benchmarks with MFU reported.
