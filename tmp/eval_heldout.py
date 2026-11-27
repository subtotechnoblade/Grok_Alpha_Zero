"""Held-out evaluation for the Gomoku gen-11 retrain and the v0 gen-16 archive.

Read-only with respect to the training code and run folders: this script only reads
Self_Play_Data.h5 files and model.onnx files, and writes caches/results under /tmp.

The split logic mirrors Dataloader.Create_Train_Test_Split at the revision the run used,
including its use of the *initial* test_percent when deciding the train side:

    train_draws = (draws - initial_test_percent) / (1 - initial_test_percent)
    is_test  = draws < current_test_percent
    is_train = (draws >= initial_test_percent) & (train_draws < current_train_percent)

That quirk is why games with draws in [current_test_percent, initial_test_percent) are
neither trained on nor validated on for the older generations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import onnxruntime as ort


INITIAL_TEST_PERCENT = 0.1
STATE_SHAPE = (15, 15, 4)
STATE_BITS = int(np.prod(STATE_SHAPE))
STATE_BYTES = (STATE_BITS + 7) // 8


@dataclass(frozen=True)
class SplitSpec:
    name: str
    base: str
    generations: tuple[int, ...]          # newest first, exactly as the loader sees them
    train_percent: float
    train_decay: float
    test_percent: float
    test_decay: float
    value_width: int
    opponent_policy: bool
    expected_train_rows: int | None = None
    expected_test_rows: int | None = None
    expected_test_unique: int | None = None
    expected_test_dropped: int | None = None
    expected_test_kept: int | None = None


V0 = SplitSpec(
    name="v0_gen16_val_gens12_15",
    base="/mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/gomoku_run2_archive_gen0-16_balanced/Grok_Zero_Train",
    generations=tuple(range(15, 9, -1)),
    train_percent=1.0,
    train_decay=0.5,
    test_percent=0.1,
    test_decay=0.025,
    value_width=1,
    opponent_policy=False,
    expected_train_rows=338192,
    expected_test_rows=73128,
    expected_test_unique=60366,
    expected_test_dropped=10254,
    expected_test_kept=50112,
)

CURRENT = SplitSpec(
    name="current_gen11_retrain_val_gens1_10",
    base="/home/dev/grok_runs/gomoku_movesleft/Grok_Zero_Train",
    generations=tuple(range(10, 0, -1)),
    train_percent=1.0,
    train_decay=(1.0 - 0.4) / 9.0,
    test_percent=0.1,
    test_decay=0.1 * ((1.0 - 0.4) / 9.0),
    value_width=3,
    opponent_policy=True,
    expected_train_rows=2099272,
    expected_test_rows=229480,
    expected_test_unique=195930,
    expected_test_dropped=30066,
    expected_test_kept=165864,
)


def pack_boards(boards: np.ndarray) -> np.ndarray:
    n = len(boards)
    return np.packbits(boards.reshape(n, -1).astype(np.uint8, copy=False), axis=1)


def row_hash(row: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(row).tobytes(), digest_size=16).digest()


def plan_generation(file: h5py.File, generation: int, train_percent: float,
                    test_percent: float) -> tuple[list[int], list[int]]:
    num_datasets = sum(key.startswith("boards_") for key in file.keys())
    num_games = int(file["game_stats"][2])
    if num_games <= 0 or num_datasets % num_games != 0:
        augmentations = 1
    else:
        augmentations = num_datasets // num_games

    draws = np.random.default_rng([generation, 0]).random(num_games)
    train_draws = (draws - INITIAL_TEST_PERCENT) / max(1.0 - INITIAL_TEST_PERCENT, 1e-12)
    is_test = draws < test_percent
    is_train = (draws >= INITIAL_TEST_PERCENT) & (train_draws < train_percent)

    test_ids, train_ids = [], []
    for game_id in np.flatnonzero(is_test | is_train):
        ids = range(game_id * augmentations, (game_id + 1) * augmentations)
        (test_ids if is_test[game_id] else train_ids).extend(ids)
    return train_ids, test_ids


def weighted_group_means(rows: np.ndarray, inverse: np.ndarray, weights: np.ndarray,
                         counts: np.ndarray, num_groups: int) -> np.ndarray:
    out = np.empty((num_groups, rows.shape[1]), dtype=np.float32)
    for column in range(rows.shape[1]):
        out[:, column] = np.bincount(inverse, weights=rows[:, column] * weights,
                                     minlength=num_groups)
    out /= np.maximum(counts[:, None], 1e-12).astype(np.float32)
    return out


def build_split(spec: SplitSpec, verbose: bool = True) -> dict[str, np.ndarray]:
    t0 = time.time()
    train_seen: set[bytes] = set()
    packed_chunks, policy_chunks, value_chunks, opp_chunks, weight_chunks = [], [], [], [], []
    raw_train_rows = 0
    raw_test_rows = 0
    train_percent, test_percent = spec.train_percent, spec.test_percent

    for generation in spec.generations:
        path = Path(spec.base) / str(generation) / "Self_Play_Data.h5"
        with h5py.File(path, "r") as file:
            train_ids, test_ids = plan_generation(file, generation, train_percent, test_percent)

            for dataset_id in train_ids:
                boards = file[f"boards_{dataset_id}"][:]
                packed = pack_boards(boards)
                train_seen.update(row_hash(row) for row in packed)
                raw_train_rows += len(boards)

            for dataset_id in test_ids:
                boards = file[f"boards_{dataset_id}"][:]
                n = len(boards)
                packed_chunks.append(pack_boards(boards))
                policy_chunks.append(file[f"policies_{dataset_id}"][:].astype(np.float32, copy=False))
                value_chunks.append(file[f"values_{dataset_id}"][:].reshape(n, -1).astype(np.float32, copy=False))
                if spec.opponent_policy:
                    opp_chunks.append(file[f"opponent_policies_{dataset_id}"][:].astype(np.float32, copy=False))
                key = f"sample_weights_{dataset_id}"
                weight_chunks.append(file[key][:].astype(np.float32, copy=False)
                                     if key in file else np.ones(n, np.float32))
                raw_test_rows += n

        if verbose:
            print(f"  gen {generation:2d}: train datasets {len(train_ids):5d}, "
                  f"test datasets {len(test_ids):5d}, cumulative train {raw_train_rows:8d}, "
                  f"test {raw_test_rows:7d}", flush=True)
        train_percent = max(train_percent - spec.train_decay, 0.0)
        test_percent = max(test_percent - spec.test_decay, 0.0)

    packed = np.concatenate(packed_chunks, axis=0)
    policies = np.concatenate(policy_chunks, axis=0)
    values = np.concatenate(value_chunks, axis=0)
    opponents = np.concatenate(opp_chunks, axis=0) if spec.opponent_policy else None
    base_weights = np.concatenate(weight_chunks, axis=0)
    del packed_chunks, policy_chunks, value_chunks, opp_chunks, weight_chunks

    if verbose:
        print(f"  raw train {raw_train_rows}, raw test {raw_test_rows}; "
              f"hashing {len(train_seen)} unique train states", flush=True)
    if spec.expected_train_rows is not None and raw_train_rows != spec.expected_train_rows:
        raise AssertionError(f"{spec.name}: train rows {raw_train_rows} != {spec.expected_train_rows}")
    if spec.expected_test_rows is not None and raw_test_rows != spec.expected_test_rows:
        raise AssertionError(f"{spec.name}: test rows {raw_test_rows} != {spec.expected_test_rows}")

    unique_packed, first, inverse = np.unique(packed, axis=0, return_index=True, return_inverse=True)
    del packed
    inverse = inverse.reshape(-1)
    num_groups = len(unique_packed)
    counts = np.bincount(inverse, weights=base_weights.astype(np.float64),
                         minlength=num_groups).astype(np.float32)
    if verbose:
        print(f"  dedup test {raw_test_rows} -> {num_groups}", flush=True)
    if spec.expected_test_unique is not None and num_groups != spec.expected_test_unique:
        raise AssertionError(f"{spec.name}: dedup test {num_groups} != {spec.expected_test_unique}")

    keep = np.fromiter((row_hash(row) not in train_seen for row in unique_packed),
                       dtype=bool, count=num_groups)
    dropped = int((~keep).sum())
    kept = int(keep.sum())
    if verbose:
        print(f"  drop seen {dropped}, kept groups {kept}", flush=True)
    if spec.expected_test_dropped is not None and dropped != spec.expected_test_dropped:
        raise AssertionError(f"{spec.name}: dropped {dropped} != {spec.expected_test_dropped}")
    if spec.expected_test_kept is not None and kept != spec.expected_test_kept:
        raise AssertionError(f"{spec.name}: kept {kept} != {spec.expected_test_kept}")

    group_weights = counts[keep].astype(np.float64)
    group_weights *= len(group_weights) / group_weights.sum()
    group_weights = group_weights.astype(np.float32)

    policy_means = weighted_group_means(policies, inverse, base_weights, counts, num_groups)[keep]
    value_means = weighted_group_means(values, inverse, base_weights, counts, num_groups)[keep]
    opponent_means = (weighted_group_means(opponents, inverse, base_weights, counts, num_groups)[keep]
                      if opponents is not None else None)

    result = {
        "packed": unique_packed[keep].copy(),
        "weights": group_weights,
        "policies": policy_means,
        "values": value_means,
        "raw_train_rows": np.array(raw_train_rows),
        "raw_test_rows": np.array(raw_test_rows),
        "test_unique": np.array(num_groups),
        "test_dropped": np.array(dropped),
        "test_kept": np.array(kept),
    }
    if opponent_means is not None:
        result["opponents"] = opponent_means
    if verbose:
        print(f"  split ready in {time.time() - t0:.1f}s", flush=True)
    return result


def decode_target(values: np.ndarray, value_width: int) -> np.ndarray:
    if value_width == 1:
        return values[:, 0]
    return values[:, 0] - values[:, 2]


def evaluate_model(model_path: str, split: dict[str, np.ndarray], value_width: int,
                   batch_size: int, num_threads: int, limit: int | None = None,
                   label: str = "") -> dict[str, float]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    session = ort.InferenceSession(model_path, sess_options=so,
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_names = [output.name for output in session.get_outputs()]
    current_style = "draw" in output_names
    opponent_available = "opponent_policy" in output_names
    input_is_uint8 = session.get_inputs()[0].type == "tensor(uint8)"

    packed = split["packed"]
    weights = split["weights"].astype(np.float64)
    policies = split["policies"]
    values = split["values"]
    opponents = split.get("opponents")
    if limit is not None:
        packed = packed[:limit]
        weights = weights[:limit]
        policies = policies[:limit]
        values = values[:limit]
        if opponents is not None:
            opponents = opponents[:limit]

    total = len(packed)
    policy_loss_sum = 0.0
    wdl_loss_sum = 0.0
    opponent_loss_sum = 0.0
    value_sq_sum = 0.0
    value_abs_sum = 0.0
    sign_correct = 0.0
    sign_total = 0.0
    target_sign_correct = 0.0
    target_sign_total = 0.0
    policy_top1 = 0
    target_entropy_sum = 0.0
    clipped_target_actions = 0
    zero_prob_target_actions = 0
    predicted_value_sum = 0.0
    target_value_sum = 0.0
    t0 = time.time()

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        bits = np.unpackbits(packed[start:end], axis=1, count=STATE_BITS)
        states = bits.reshape(end - start, *STATE_SHAPE)
        if input_is_uint8:
            x = states.astype(np.uint8, copy=False)
        else:
            x = states.astype(np.float32, copy=False)
        outputs = session.run(None, {input_name: x})
        output = dict(zip(output_names, outputs))

        policy_pred = output["policy"].astype(np.float32)
        policy_target = policies[start:end]
        # The ONNX policy head is exported as float16. A target action whose true
        # probability underflows to zero would otherwise make the CE infinite.
        zeros = (policy_pred <= 0.0) & (policy_target > 0.0)
        zero_prob_target_actions += int(zeros.sum())
        policy_pred = np.maximum(policy_pred, 1e-7)
        policy_pred /= policy_pred.sum(axis=1, keepdims=True)
        logp = np.log(policy_pred)
        policy_loss = -np.sum(np.where(policy_target > 0.0, policy_target * logp, 0.0), axis=1)
        batch_weights = weights[start:end]
        policy_loss_sum += float(np.dot(policy_loss, batch_weights))
        policy_top1 += float(np.sum((policy_pred.argmax(axis=1) == policy_target.argmax(axis=1)) * batch_weights))
        with np.errstate(divide="ignore", invalid="ignore"):
            entropy_terms = np.where(policy_target > 0.0, policy_target * np.log(policy_target), 0.0)
        target_entropy_sum += float(np.dot(-np.sum(entropy_terms, axis=1), batch_weights))

        if current_style:
            expected_value = output["value"][:, 0].astype(np.float32)
            draw = output["draw"][:, 0].astype(np.float32)
            p_win = (1.0 + expected_value - draw) / 2.0
            p_loss = (1.0 - draw - expected_value) / 2.0
            wdl_pred = np.stack([p_win, draw, p_loss], axis=1).astype(np.float32)
            wdl_pred = np.clip(wdl_pred, 1e-7, None)
            wdl_pred /= wdl_pred.sum(axis=1, keepdims=True)
            if values.shape[1] >= 3:
                wdl_target = values[start:end, :3]
                wdl_loss = -np.sum(wdl_target * np.log(wdl_pred), axis=1)
                wdl_loss_sum += float(np.dot(wdl_loss, batch_weights))
            if opponents is not None and opponent_available:
                opp_pred = np.maximum(output["opponent_policy"].astype(np.float32), 1e-7)
                opp_pred /= opp_pred.sum(axis=1, keepdims=True)
                opp_target = opponents[start:end]
                opp_loss = -np.sum(opp_target * np.log(opp_pred), axis=1)
                opponent_loss_sum += float(np.dot(opp_loss, batch_weights))
        else:
            expected_value = output["value"][:, 0].astype(np.float32)

        target_value = decode_target(values[start:end], value_width)
        value_error = expected_value - target_value
        value_sq_sum += float(np.dot(value_error * value_error, batch_weights))
        value_abs_sum += float(np.dot(np.abs(value_error), batch_weights))
        pred_sign = np.sign(expected_value)
        target_sign = np.sign(target_value)
        sign_correct += float(np.sum((pred_sign == target_sign) * batch_weights))
        sign_total += float(np.sum(batch_weights))
        close = np.abs(target_value) > 0.05
        target_sign_correct += float(np.sum((pred_sign[close] == target_sign[close]) * batch_weights[close]))
        target_sign_total += float(np.sum(batch_weights[close]))
        predicted_value_sum += float(np.dot(expected_value, batch_weights))
        target_value_sum += float(np.dot(target_value, batch_weights))

        if (start // batch_size) % 10 == 0:
            elapsed = time.time() - t0
            rate = end / max(elapsed, 1e-9)
            print(f"    {label} {end}/{total} ({rate:.0f}/s, eta {(total - end) / max(rate, 1e-9):.0f}s)",
                  flush=True)

    weight_sum = float(weights.sum())
    result = {
        "n_groups": total,
        "n_weighted_positions": weight_sum,
        "policy_ce": policy_loss_sum / weight_sum,
        "policy_top1": policy_top1 / weight_sum,
        "policy_target_entropy": target_entropy_sum / weight_sum,
        "value_mse": value_sq_sum / weight_sum,
        "value_mae": value_abs_sum / weight_sum,
        "sign_accuracy": sign_correct / weight_sum,
        "sign_accuracy_abs_target_gt_0.05": target_sign_correct / max(target_sign_total, 1e-9),
        "predicted_value_mean": predicted_value_sum / weight_sum,
        "target_value_mean": target_value_sum / weight_sum,
        "zero_prob_target_actions": zero_prob_target_actions,
    }
    if current_style and values.shape[1] >= 3:
        result["wdl_ce"] = wdl_loss_sum / weight_sum
    if opponents is not None and opponent_available:
        result["opponent_ce"] = opponent_loss_sum / weight_sum
    return result


def cache_arrays(split: dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **split)


def load_cached(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["v0", "current", "both"], default="both")
    parser.add_argument("--cache-dir", default="/tmp/grok_eval_cache")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None,
                        help="only evaluate the first N deduped groups (sanity check)")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--output", default="/tmp/grok_eval_results.json")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    results = {}
    current_onnx = "/home/dev/grok_runs/gomoku_movesleft/Grok_Zero_Train/11/model.onnx"
    v0_onnx = ("/mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/"
               "gomoku_run2_archive_gen0-16_balanced/Grok_Zero_Train/16/model.onnx")

    specs = []
    if args.split in ("v0", "both"):
        specs.append(V0)
    if args.split in ("current", "both"):
        specs.append(CURRENT)

    for spec in specs:
        print(f"=== {spec.name} ===", flush=True)
        cache_path = cache_dir / f"{spec.name}.npz"
        if not args.no_cache and cache_path.exists():
            print(f"loading cache {cache_path}", flush=True)
            split = load_cached(cache_path)
        else:
            split = build_split(spec)
            if not args.no_cache:
                print(f"saving cache {cache_path}", flush=True)
                cache_arrays(split, cache_path)

        if spec.name.startswith("v0"):
            print("  evaluating v0 gen16 model", flush=True)
            results["v0_gen16_on_v0_val"] = evaluate_model(
                v0_onnx, split, spec.value_width, args.batch_size, args.threads,
                args.limit, "v0gen16")
            print(json.dumps(results["v0_gen16_on_v0_val"], indent=2), flush=True)
            print("  evaluating current gen11 model", flush=True)
            results["current_gen11_on_v0_val"] = evaluate_model(
                current_onnx, split, spec.value_width, args.batch_size, args.threads,
                args.limit, "current11")
            print(json.dumps(results["current_gen11_on_v0_val"], indent=2), flush=True)
        else:
            print("  evaluating current gen11 model", flush=True)
            results["current_gen11_on_current_val"] = evaluate_model(
                current_onnx, split, spec.value_width, args.batch_size, args.threads,
                args.limit, "current11")
            print(json.dumps(results["current_gen11_on_current_val"], indent=2), flush=True)

        with open(args.output, "w") as file:
            json.dump(results, file, indent=2)

    print("=== results ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
