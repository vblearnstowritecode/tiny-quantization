# tiny-quantization

## For Humans

Neural network quantization, worked out by hand from 8-bit linear rounding to GGUF, NVFP4, QAT, binary, and ternary weights. Built while studying MIT EfficientML [Lecture 5](https://www.youtube.com/watch?v=Qg_3N8pdK9s) and [Lecture 6](https://www.youtube.com/watch?v=_sHTMuOQY5A).

A model is millions of decimal weights. Quantization stores each one in fewer bits (a 7B model drops from 28 GB at 32-bit to 3.5 GB at 4-bit). The big lesson: **with the same memory, where you put the buttons decides whether the model works.**

![590,000 weights from one real grid](weights_hill.png)

Real weights crowd tightly near `0` (97.5% within `±0.1`) with rare outliers at the edges. Spread 4-bit buttons evenly across the whole grid and DistilBERT breaks (`10/20` sentiment reviews flip).

| Method (DistilBERT SST-2, 4-bit) | Flips / 20 reviews | Extra scale cost | Core trick |
| --- | --- | --- | --- |
| Per-tensor linear (Day 12) | 10 (broken) | ~0 bits | One scale for the whole grid |
| K-means codebook (Day 12) | 0 | lookup table | Move buttons to where weights live |
| Per-channel linear (Day 14) | 1 | 0.04 bits | One scale per row |
| Per-group linear, g=16 (Day 15) | 0 | 2.00 bits | One scale per 16 weights |
| Two-level scales (Days 16–17) | 0 | **0.50 bits** | Quantize the scales too (GGUF / NVFP4) |

**Also explored (Days 18–25):**
- **FP4 vs. linear:** FP4's uneven stops beat per-tensor linear (`0.0147` vs `0.0198` MAE), lose with groups of 16, and waste half their range on one-sided activation spikes.
- **Clipping & QAT:** Clipping outliers cuts weight MAE `5×`; fake quantization with straight-through estimators lets weights adapt during training.
- **1-bit & ternary:** Binary (`±avg`) beats 2-bit linear on outlier-heavy grids (`0.021` vs `0.034` MAE); ternary (`-s, 0, +s`) reaches `0.0153` MAE while zeroing `43.6%` of weights.

## For Agents

Want to install dependencies, run all 25 days of scripts, and execute every test?

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)**
