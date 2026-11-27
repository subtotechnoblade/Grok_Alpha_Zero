# Arch A/B: speed-matched network search for Quoridor 9x9

Status as of 2026-11-05 00:05. Paused for the night after 9 of 24 training runs.

## State of things

- **Quoridor run 2** (aux + soft + opponent heads) is paused at the start of generation 4. Generation 3's net is trained,
  exported and TensorRT-cached. Resume with the usual WMI launch of `python pipeline.py --game Quoridor`
  (log: `tmp/quoridor_9x9_run2_aux.log`).
- **This A/B** lives entirely in `Arch_AB/`. Nothing in the main pipeline was changed.
- **Resume the training batch:** `bash Arch_AB/run_train.sh` (it skips every (name, seed) already in
  `results/train.jsonl`). 15 runs left, ~4 min each, ~1 h. Then `python -m Arch_AB.report`.

## Setup

- Data: run 1 generations 8-12 (archive `tmp/quoridor_9x9_archive_gen0-12_noaux`), pipeline split by game,
  dedup averaging, max sample weight 32. 325,966 train / 34,129 test positions (`data/run1_gen8-12.npz`, gitignored).
- Training: 8 epochs, batch 1024, nadam lr 2e-3 warmup-cosine (5% warmup, 10% floor), weight decay 4e-3,
  value weight 0.25, mixed float16. Reported numbers are the best validation epoch.
- Speed: TensorRT fp16 through onnxruntime with the self-play provider options (opt level 5, profile 1-192),
  interleaved medians over 7 rounds, relative to production (5x128, float32 input) = 1.00.

## Finding 1: uint8 network input (free, exact, ready to ship)

The GPU is an eGPU on **PCIe 3.0 x4**; host-to-GPU copies measured ~0.9 GB/s. Per batch-192 call:

| input dtype | total | compute | input copy |
|---|---|---|---|
| float32 (production) | 5.05 ms | 3.73 ms | 0.97 ms |
| float16 | 4.65 ms | 3.73 ms | 0.48 ms |
| uint8 | 4.38 ms | 3.68 ms | 0.33 ms |

Same 5x128 network with uint8 input: **+39% throughput at batch 192, +44% at 64, +11% at 8**. The graph casts to
float16 and restores -1 (unreachable distance) from 255. Below 8 bits is worth at most ~4%: compute is now 84% of a call.
Not yet measured end to end in self play (search is partly CPU-bound).

INT8 weights (QDQ, per-channel, percentile calibration): only +4% at 192, slower at small batch, and policy +0.005 /
value +0.011 worse. Not worth it.

## Finding 2: wall-impact planes (wild idea #1) look like a real policy gain

`features.py`: 6 extra planes per wall groove (H/V legal, my path increase, their path increase). Verified against brute
force BFS and the game's legal walls. 19 us/position on CPU (input encoding is 2.7 us; a worker spends ~900 us per sim).

## Training results so far (best validation epoch)

| candidate | seeds | policy loss | d vs prod | value loss | d vs prod | top-1 | speed 192 / 64 / 8 (uint8 in) |
|---|---|---|---|---|---|---|---|
| **wall_5x128** | 1 | 1.8261 | **-0.020** | 0.4673 | +0.025 | 64.8% | 1.17 / 1.12 / 0.98 |
| mish_5x128 | 1 | 1.8375 | -0.0085 | 0.4501 | +0.008 | 64.6% | 1.15 / 1.21 / 0.88 |
| se_5x128 | 1 | 1.8394 | -0.0066 | 0.4157 | -0.027 | 64.4% | not measured |
| res_7x128 | 1 | 1.8403 | -0.0058 | 0.4244 | -0.018 | 64.3% | 0.94 / 0.95 / 0.75 |
| res_6x128 | 1 | 1.8434 | -0.0027 | 0.4579 | +0.016 | 64.4% | 1.07 / 1.15 / 0.92 |
| rep_5x128 | 1 | 1.8447 | -0.0014 | 0.4175 | -0.025 | 64.1% | = production compute |
| base_5x128 (prod) | 2 | 1.8461 | 0 | 0.4421 | 0 | 64.3% | 1.39 / 1.44 / 1.11 |
| nbt_5x128 | 1 | 1.8571 | +0.011 | 0.4286 | -0.014 | 64.0% | 1.02 / 0.89 / 0.62 |

Noise: production's two seeds gave policy 1.8458 / 1.8463 (std ~0.0004) and value 0.4456 / 0.4387 (std ~0.005).
So policy gaps of 0.005+ are probably real; value gaps under ~0.015 are not, and value overfits after epoch 3-5.

Other speed notes: mish costs 17% vs ReLU in TensorRT, SE ~5%, nbt is good at batch 192 but poor at small batches,
rep folds to the identical 16-conv graph (verified in the ONNX).

## EMA of weights (2026-11-05, base_5x128, 2 seeds)

Shadow weights updated every step, evaluated each epoch on the same validation set as the raw weights.

| | seed 0 policy / value | seed 1 policy / value |
|---|---|---|
| raw, best epoch | 1.8438 / 0.4630 | 1.8412 / 0.4440 |
| EMA 0.99, best epoch | 1.8369 / 0.4131 | 1.8343 / 0.4104 |
| delta | -0.0069 / -0.050 | -0.0069 / -0.034 |
| delta at final epoch 8 | -0.0064 / +0.001 | -0.0039 / -0.002 |

EMA 0.99 wins on policy at every epoch from 2 on, in both seeds. The value gain is largest mid-training and fades once cosine
annealing finishes, as expected. EMA 0.999 is far worse because BatchNorm running statistics belong to the raw weights; a
longer horizon would need BN statistics recomputed for the averaged weights before export.

### EMA with BatchNorm statistics recomputed (50 training-mode batches on the averaged weights)

| best epoch, 2 seeds | policy | value |
|---|---|---|
| raw | 1.8442 / 1.8421 | 0.4571 / 0.4399 |
| EMA 0.99 | 1.8355 / 1.8340 | 0.4140 / 0.4193 |
| **EMA 0.99 + BN recompute** | **1.8328 / 1.8304 (-0.012)** | **0.4059 / 0.4055** |
| EMA 0.999 + BN recompute | 1.8563 / 1.8533 | 0.4619 / 0.4687 |

Recomputing BN adds another ~0.003 policy on top of EMA 0.99. EMA 0.999 stays worse than raw even with BN fixed:
its ~1000-step horizon is too long for these runs (and longer than a production generation's ~300 steps).

## WDL value head (Arch_AB proxy, 2 seeds)

Targets built from the stored blended value t as [(1+t)/2, 0, (1-t)/2] (no draw information in run-1 data), crossentropy,
same 0.25 weight. Compared on implied value MSE of (W - L):

| | best policy | best value MSE | final value MSE |
|---|---|---|---|
| scalar tanh head | 1.8461 | 0.4421 | 0.488 |
| WDL head | 1.8396 | 0.4155 | 0.440 |

## Self-play leaves_per_batch (k)

Run-2 generation-3 net, 24 workers, 800 sims: k=8 28.6, k=16 36.4 (+27%), k=32 39.1 (+37%) positions/s. A 40-game duel
(fresh tree per move) gave k=16 0.512 +- 0.075 against k=8. Quoridor config switched to k=16.

## Next steps

1. Finish seeds 1-2 (`bash Arch_AB/run_train.sh`), rerun the report.
2. Measure `se_5x128_u8in` and `rep_5x128_u8in` speed (`python -m Arch_AB.speed export ...` then `interleave`).
3. If wall planes hold up: train the combined candidate wall planes + 7x128 + (SE or rep), uint8 input,
   and check its speed against production.
4. Ship uint8 input to the pipeline (ONNX input dtype + inference server wire dtype), then measure real self-play
   games/hour against run 1's numbers.
