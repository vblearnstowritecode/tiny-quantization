# AGENT_REPLICATE.md — tiny-quantization

Exact instructions to install, run, and verify all 25 days of quantization experiments.

## 1. Prerequisites

- Python 3.9+
- **Days 1–9:** Standard library only (no external packages).
- **Days 10–25:** `torch>=2.8`, `transformers>=5.5`, `scikit-learn>=1.9`, `numpy>=2.3`, `matplotlib>=3.10`.
- First run of Days 10–25 downloads `distilbert-base-uncased-finetuned-sst-2-english` (~268 MB) from Hugging Face.

## 2. Setup

```bash
git clone https://github.com/vblearnstowritecode/tiny-quantization.git
cd tiny-quantization
pip install -r requirements.txt
```

No API keys or environment variables are required.

## 3. Run & Test Commands

Every `test_*.py` prints `PASS` or `FAIL` for each check.

### Plain Python (Days 1–9, instant)
- `python quantize.py` / `python test_quantize.py` — Symmetric linear quantization (Day 1)
- `python compare_bits.py` — 8-bit vs 4-bit vs 2-bit error (Day 2)
- `python zero_weights.py` — Zero-zone weight deletion (Day 3)
- `python kmeans_quantize.py` / `python test_kmeans_quantize.py` — K-means codebook quantization (Day 4)
- `python shift_quantize.py` / `python test_shift_quantize.py` — Asymmetric/shifted range (Day 5)
- `python zero_point.py` / `python test_zero_point.py` — Exact zero point + range stretching (Days 6–7)
- `python model_size.py` / `python test_model_size.py` — Memory footprint math (Day 8)
- `python neuron_check.py` / `python test_neuron_check.py` — Single-neuron dot-product drift (Day 9)

### Real Model & Advanced Methods (Days 10–25)
- `python look_inside.py` / `python test_look_inside.py` — Inspect DistilBERT `q_lin` weights & generate `weights_hill.png` (Day 10)
- `python race.py` / `python test_race.py` — Linear vs K-means MAE on 589,824 real weights (~1 min, Day 11)
- `python whole_model.py` / `python test_whole_model.py` — Quantize all 38 grids, evaluate on 20 reviews (~2 min, Day 12)
- `python per_channel.py` / `python test_per_channel.py` — Per-channel linear quantization (~5 min, Day 14)
- `python per_group.py` / `python test_per_group.py` — Group-size-16 quantization + effective bits/weight (Day 15)
- `python two_level.py` / `python test_two_level.py` — Two-level 8-bit group scales (~5 min, Day 16)
- `python real_formats.py` / `python test_real_formats.py` — NVFP4 & GGUF `Q4_K` bit-cost comparison (instant, Day 17)
- `python fp4.py` / `python test_fp4.py` — FP4 vs linear per-tensor & per-group (~2 min, Days 18–19)
- `python activations.py` / `python test_activations.py` — Activation outlier spikes between layers 3 & 4 (Day 20)
- `python clipping.py` / `python test_clipping.py` — Outlier clipping calibration on weights vs activations (Day 21)
- `python fake_quant.py` / `python test_fake_quant.py` — QAT + straight-through estimator (~10s, Day 22)
- `python binary.py` / `python test_binary.py` — 1-bit binary (`±avg`) vs 2-bit linear (Days 23–24)
- `python ternary.py` / `python test_ternary.py` — Ternary (`-s, 0, +s`) weights (Day 25)

## 4. Key File Map

- `quantize.py`, `kmeans_quantize.py`, `shift_quantize.py`, `zero_point.py` — Core quantization primitives reused by later scripts.
- `whole_model.py`, `per_channel.py`, `per_group.py`, `two_level.py` — Full DistilBERT SST-2 evaluation scripts.
- `fp4.py`, `activations.py`, `clipping.py`, `fake_quant.py`, `binary.py`, `ternary.py` — Low-bit, activation, QAT, and sub-2-bit experiments.
- `weights_hill.png` — Histogram of 589,824 DistilBERT `q_lin` weights.
- `requirements.txt` — Python dependencies.
