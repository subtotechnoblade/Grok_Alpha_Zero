# Gen 11 Loss Spike and Held-Out Evaluation Report

**Scope:** read-only analysis of the current `gomoku_movesleft` run and the archived v0 run. No repository files were modified and no packages were installed.

**Runs compared**

- Current gen 11: `/home/dev/grok_runs/gomoku_movesleft/Grok_Zero_Train/11`
- Scrapped gen 10 -> 11 fine-tune attempts: `/home/dev/grok_runs/gomoku_movesleft_scrapped/gen11_*`
- v0 gen 16: `tmp/gomoku_run2_archive_gen0-16_balanced/Grok_Zero_Train/16`

## Executive summary

1. The gen 11 spike is real but isolated to `opponent_policy_loss`. In the worst attempt it went `4.4314 -> 12.8440 -> 4.2249 -> 4.0701` over the four epochs; the weighted opponent term explains about 90% of the epoch-1 -> 2 composite-loss increase.
2. The trigger is the epoch-2 closure of the `wdl` / `moves_left` / `aux` gradient gates to x0.2. The opponent head readout has a very large gain (`||W|| ~= 215-230` vs `~= 6.7` for policy), so the transient change in shared features is amplified there.
3. Policy and value were not damaged in that attempt: train policy stayed `1.86-2.01`, WDL `0.66-0.68`, val policy `2.02-2.04`; the opponent loss recovered by epoch 3.
4. `val_norm` ignores opponent loss, so the spike could not affect checkpoint selection. Epoch 2 was not selected.
5. The final gen 11 model is a from-scratch retrain (`head_epochs=None`, dedicated opponent head); it had no gate event and no spike.
6. On the same v0 held-out split, v0 gen 16 is clearly better: policy CE `2.1711` vs `2.3929`, value MSE `0.2214` vs `0.2717`. This comparison is partly confounded because the v0 split is out-of-distribution for the current model.
7. Current gen 11's own held-out evaluation was stopped at `83,968 / 165,864` groups. Its logged epoch-8 validation is policy `2.0994`, WDL `0.7005`, `val_norm 0.1151`. Full scalar metrics for that split were not completed.

## 1. What was done

- Located and inspected the final gen 11 checkpoint, the scrapped gen 11 attempts, the v0 gen 16 archive, and their logs.
- Parsed the spike and all three gen 10 -> 11 fine-tune attempts, plus the v0 gens 12-15 and current gen 11 retrain/gen 12 curves.
- Verified the data schemas:
  - v0 gens 10-15: int8 0/1 boards `(N,15,15,4)`, scalar values `(N,1)`, no `sample_weights`.
  - current gens 0-13: 3-column WDL values, opponent policies, aux targets, moves-left, sample weights.
- Reconstructed the exact train/validation splits from `Dataloader.py` and matched the logged row counts and dedup/drop-seen counts.
- Inspected ONNX inputs/outputs and initializers:
  - v0: float32 `(N,15,15,4)`, policy/value.
  - current: uint8 input, float16 policy/value/draw/moves-left.
- Evaluated policy and value with ONNX `CPUExecutionProvider` on the reconstructed held-out sets.
- Stopped the long-running evaluation on request; preserved its cache for a later resume.

## 2. The gen 11 loss spike

### 2.1 What spiked

All three warm-start fine-tune attempts shared the same event at the start of epoch 2. Opponent-policy loss, train / validation:

| Attempt | Setup | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 |
|---|---|---:|---:|---:|---:|
| 1 `gen11_spiked_partial` | abrupt gate change | `4.4314 / 3.6517` | **`12.8440 / 4.3619`** | `4.2249 / 4.4221` | `4.0701 / 4.2234` |
| 2 `gen11_clipped_suddengate` | clipped | `4.3922 / 4.0646` | `5.3696 / 4.1317` | `4.1119 / 4.1728` | `5.1152 / 4.3378` |
| 3 `gen11_ramped_sharedopphead` | gate ramp, 350 steps | `4.3088 / 3.9777` | `4.3957 / 4.1816` | `4.7169 / 4.0869` | `4.8321 / 4.6043` |

### 2.2 Spike decomposition

For attempt 1, the epoch-1 -> 2 composite loss increase was `+1.3936`. Weighted contributions:

| Component | Raw change | Loss weight | Weighted contribution |
|---|---:|---:|---:|
| `opponent_policy_loss` | `+8.4126` | `0.15` | `+1.2619` (~90.5%) |
| `policy_loss` | `+0.0961` | `1.0` | `+0.0961` |
| `soft_policy_loss` | `+0.0301` | `1.0` | `+0.0301` |
| `wdl_gated_loss` | `+0.0122` | `0.25` | `+0.0031` |

The small remainder is aux/moves-left/rounding. The spike is therefore an opponent-head event, not a general training collapse.

### 2.3 Trigger and mechanism

- `GradientGate` is identity in the forward pass and multiplies the gradient by a gate value. `HeadEpochs` opens the `wdl`, `moves_left`, and `aux` gates for one epoch, then lowers them to `head_after_scale = 0.2`.
- At the start of epoch 2 all three attempts closed those gates. Attempt 1 was abrupt, attempt 2 used clipping, attempt 3 ramped the gate over 350 steps.
- Closing the gates changes the gradient mix reaching the shared trunk: the three heads contribute only 20% of their previous gradient, while policy, soft policy, and the opponent head keep full strength. This produces a transient change in the shared features.
- The opponent head is a high-gain readout, so it amplifies that transient:
  - gen 10 shared opponent final conv: `||W|| = 215.0`, mean `-36.16`.
  - scrapped attempts: `||W|| ~= 228.9-230.2`, mean `~= -38.6`.
  - final dedicated opponent head: `||W|| = 162.7`, mean `-20.40`.
  - policy head: `||W|| ~= 6.7` (shared layout) or `4.34` (current layout).
- ONNX initializer matching confirms `conv2d_6` (gen 10) / `conv2d_7` (current) is `policy_2`; the very large `conv2d_8` / `conv2d_9` is the opponent final conv.

The most consistent explanation is: the epoch-2 gate event perturbed the shared features, and the high-gain opponent readout turned that perturbation into a large opponent-loss transient. Clipping reduced it; ramping the gate reduced it further; the final retrain, which has no gate event, avoided it entirely.

### 2.4 Policy/value stayed stable

Attempt 1, across the four epochs:

| Metric | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 |
|---|---:|---:|---:|---:|
| train policy | `1.9112` | `2.0073` | `1.8815` | `1.8622` |
| train WDL | `0.6722` | `0.6844` | `0.6589` | `0.6564` |
| val policy | `2.0286` | `2.0404` | `2.0281` | `2.0244` |
| val WDL | `0.6825` | `0.6849` | `0.6828` | `0.6826` |
| val opponent | `3.6517` | `4.3619` | `4.4221` | `4.2234` |
| `val_norm` | `1.0910` | `1.0972` | `1.0908` | `1.0890` |

The policy/value movement is small and does not track the opponent spike. `val_norm` monitors only `val_policy_loss` and the WDL/value loss (with value weight `0.1`); opponent loss is excluded. The best epoch was epoch 4 at `1.0890`, so the epoch-2 spike was never selected.

### 2.5 Final gen 11 retrain

The final gen 11 model is not one of those warm-start attempts. It is a fresh 6-block retrain:

- gens 1-10, `train_percent 1.000` falling by `0.0667` per generation;
- 10 epochs, lr `0.005`;
- `head_epochs=None`, so no gradient-gate event;
- dedicated opponent head (`opponent_own_head=True`).

Validation trajectory:

| Epoch | val policy | val WDL | val opponent | val_norm |
|---:|---:|---:|---:|---:|
| 1 | `2.2436` | `0.7241` | `3.1198` | `0.1228` |
| 2 | `2.2007` | `0.7104` | `3.1026` | `0.1204` |
| 3 | `2.1623` | `0.7029` | `3.0602` | `0.1184` |
| 4 | `2.1366` | `0.6975` | `3.2617` | `0.1170` |
| 5 | `2.1229` | `0.6981` | `3.3474` | `0.1163` |
| 6 | `2.1145` | `0.6989` | `3.5595` | `0.1159` |
| 7 | `2.1108` | `0.7012` | `4.0520` | `0.1157` |
| 8 | **`2.0994`** | **`0.7005`** | `3.7142` | **`0.1151`** |
| 9 | `2.1008` | `0.7032` | `3.7673` | `0.1152` |

Epoch 8 was exported because it had the best `val_norm`. Its opponent loss (`3.7142`) is worse than the epoch-3 minimum (`3.0602`), because `val_norm` does not see the opponent head. This is a secondary finding: the selected model is the best policy/WDL checkpoint, not the best opponent-head checkpoint. The opponent head is training-only and is not exported to ONNX, so this does not directly affect play.

## 3. Held-out evaluation

### 3.1 Split reconstruction

| Split | Generations | Raw train | Raw test | Dedup test | Dropped seen | Kept groups |
|---|---|---:|---:|---:|---:|---:|
| v0 gen 16 (gen 15 window) | 10-15 (test games from 12-15) | `338,192` | `73,128` | `60,366` | `10,254` | `50,112` |
| Current gen 11 (retrain) | 1-10 | `2,099,272` | `229,480` | `195,930` | `30,066` | `165,864` |

The reconstruction matches the logged counts exactly. For the v0 split, evaluating v0 gen 16 reproduces its logged validation values exactly (`2.1711` policy CE, `0.2214` value MSE), which validates the split and evaluation code.

### 3.2 Shared v0 gens 12-15 split

Both models were evaluated on the same `50,112` deduped held-out groups. Metrics are occurrence-weighted.

| Metric | v0 gen 16 | current gen 11 | Difference |
|---|---:|---:|---:|
| Policy CE | `2.1711` | `2.3929` | `+0.2218` |
| Policy KL | `0.5647` | `0.7864` | `+0.2218` |
| Policy top-1 | `54.23%` | `48.39%` | `-5.85 pp` |
| Policy target entropy | `1.6065` | `1.6065` | same targets |
| Value MSE | `0.2214` | `0.2717` | `+0.0503` |
| Value MAE | `0.2704` | `0.3632` | `+0.0928` |
| Sign accuracy | `79.82%` | `76.74%` | `-3.08 pp` |
| Sign accuracy, `|target| > 0.05` | `85.11%` | `81.17%` | `-3.94 pp` |
| Predicted value mean | `0.0245` | `0.0382` | target `0.0220` |
| Target value mean | `0.0220` | `0.0220` | same targets |

The current model is worse on every policy and value metric on this split. It is also more optimistic than v0 (`0.0382` vs `0.0245` predicted mean against a `0.0220` target). There were no target actions with zero predicted probability in either run, so the float16 ONNX policy outputs did not corrupt the CE.

### 3.3 Current gen 11's own retrain split

The model's own held-out set is the exact gens 1-10 retrain window: `165,864` kept groups. The logged epoch-8 validation is:

- `val_policy_loss = 2.0994`
- `val_wdl_loss = 0.7005`
- `val_opponent_policy_loss = 3.7142`
- `val_norm = 0.1151`

The full ONNX evaluation of this split was stopped at `83,968 / 165,864` groups (`~50.6%`) on request, so scalar MSE, MAE, and sign accuracy for this split were not produced. The completed split cache is available at `/tmp/grok_eval_cache/current_gen11_retrain_val_gens1_10.npz`; resuming would only require re-running the evaluation loop, not rebuilding the split.

### 3.4 Caveats

- **Distribution shift:** the v0 split is in-distribution for v0 gen 16 (held-out games from gens 14-15, plus unseen gens 12-13) but out-of-distribution for current gen 11, which never trained on v0 data. Current data differ materially:
  - v0 gen 15: `38.65` average moves, `1.58%` draws, P-1/P1 win rates `65.9% / 32.5%`.
  - current gen 10: `57.90` average moves, `5.28%` draws, P-1/P1 `66.81% / 27.92%`, `30.7%` cheap-search share, `791` sims/move.
- **Recipe differences:** v0 used `MCTS_iteration_limit=2000`, `q_weight=0.25`, `train_decay=0.5`, `test_decay=0.025`, full-search targets, 3 epochs, lr `0.000375` at gen 15. The current run uses `q_weight=0.5`, 4 fine-tune epochs (`10` for the retrain), 40k positions, `full_search_prob=0.35`, `cheap_sims=320`, an opening book, and WDL/aux/moves-left/opponent heads.
- **`val_norm` is not directly comparable:** the current retrain's `0.1151` is normalized against a fresh-init baseline (`policy 19.4482`, `WDL 9.7998`); v0's `1.1023` is normalized against an already-trained baseline (`policy ~2.17`, `value ~0.22`).
- **Value objectives differ:** v0 trained scalar value MSE directly. Current gen 11 trained a 3-way WDL softmax; its scalar value is reconstructed as `p_win - p_loss`. The scalar MSE comparison is meaningful but is not the current model's training objective.

## 4. Conclusions

1. The gen 11 spike is an opponent-head optimization transient, triggered by the epoch-2 gradient-gate closure and amplified by the high-gain shared opponent readout. It is not a policy/value collapse.
2. The spike did not influence checkpoint selection because `val_norm` excludes opponent loss. In attempt 1 the selected epoch was epoch 4, not epoch 2.
3. The final gen 11 model avoided the problem by retraining from scratch with `head_epochs=None` and a dedicated opponent head.
4. On the shared v0 split, v0 gen 16 is materially better on both policy and value. Because that split is cross-distribution for current gen 11, this should be read as a distribution-shift-aware comparison, not a controlled head-to-head.
5. Current gen 11's logged own-split validation is policy `2.0994`, WDL `0.7005`, `val_norm 0.1151` at epoch 8. Full scalar metrics on that split were not completed before the evaluation was stopped.

## 5. Artifacts and status

- `tmp/eval_heldout.py` - exact split reconstruction and ONNX evaluation.
- `tmp/eval_heldout.log` - evaluation log.
- `/tmp/grok_eval_results.json` - completed shared v0 split results for both models.
- `/tmp/grok_eval_cache/v0_gen16_val_gens12_15.npz` - cached v0 split.
- `/tmp/grok_eval_cache/current_gen11_retrain_val_gens1_10.npz` - cached current-gen-11 split.
- `tmp/eval_archived.py` - optional gen 10 / scrapped gen 11 comparison, created but not run.
- No repository code was changed; `git status` only shows the pre-existing working-tree modifications.
- The evaluation process was stopped at `83,968 / 165,864` groups. No evaluation or training processes are currently running.
