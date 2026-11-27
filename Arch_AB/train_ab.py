"""Train one candidate on the fixed dataset and log validation losses per epoch.

    python -m Arch_AB.train_ab name [--seed 0] [--epochs 8] [--lr 2e-3]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "run1_gen8-12.npz"
RESULTS = ROOT / "results" / "train.jsonl"
VALUE_WEIGHT = 0.25
WEIGHT_DECAY = 4e-3
BN_BATCHES = 50


def load(spec):
    data = np.load(DATA)
    out = {}
    for split in ("train", "test"):
        states = data[f"{split}_states"]
        if spec.get("wall_planes"):
            states = np.concatenate([states, data[f"{split}_walls"]], axis=-1)
        out[split] = (states, data[f"{split}_policies"], data[f"{split}_values"], data[f"{split}_weights"])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--ema", default="")
    args = parser.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    from Arch_AB.models import build
    from Arch_AB.specs import get_spec
    from Net.Optimizers.nadam import Nadam
    from Net.Schedules import WarmupCosine

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    tf.keras.utils.set_random_seed(args.seed)

    spec = get_spec(args.name)
    data = load(spec)
    train_s, train_p, train_v, train_w = data["train"]
    test_s, test_p, test_v, test_w = data["test"]
    if spec.get("wdl"):
        to_wdl = lambda t: np.concatenate([(1 + t) / 2, np.zeros_like(t), (1 - t) / 2], axis=1).astype(np.float32)
        train_v, test_v = to_wdl(train_v), to_wdl(test_v)

    def implied_mse(y_true, y_pred):
        if spec.get("wdl"):
            y_true, y_pred = y_true[:, :1] - y_true[:, 2:], y_pred[:, :1] - y_pred[:, 2:]
        return tf.reduce_mean(tf.square(tf.cast(y_pred, tf.float32) - y_true), axis=-1)

    class Batches(tf.keras.utils.PyDataset):
        def __init__(self, s, p, v, w, shuffle):
            super().__init__()
            self.s, self.p, self.v, self.w, self.shuffle = s, p, v, w, shuffle
            self.order = np.arange(len(s))
            self.on_epoch_end()

        def __len__(self):
            return int(np.ceil(len(self.s) / args.batch))

        def on_epoch_end(self):
            if self.shuffle:
                self.order = np.random.permutation(len(self.s))

        def __getitem__(self, i):
            idx = np.sort(self.order[i * args.batch:(i + 1) * args.batch])
            return self.s[idx].astype(np.float32), (self.p[idx], self.v[idx]), (self.w[idx], self.w[idx])

    train = Batches(train_s, train_p, train_v, train_w, True)
    test = Batches(test_s, test_p, test_v, test_w, False)

    model = build(train_s.shape[1:], train_p.shape[1], spec)
    steps = len(train) * args.epochs
    optimizer = Nadam(learning_rate=WarmupCosine(args.lr, steps, warmup_frac=0.05, floor_frac=0.1),
                      weight_decay=WEIGHT_DECAY)
    model.compile(optimizer=optimizer,
                  loss={"policy": tf.keras.losses.CategoricalCrossentropy(),
                        "value": tf.keras.losses.CategoricalCrossentropy() if spec.get("wdl")
                        else tf.keras.losses.MeanSquaredError()},
                  loss_weights={"policy": 1.0, "value": VALUE_WEIGHT},
                  weighted_metrics={"policy": tf.keras.metrics.CategoricalAccuracy(name="top1"),
                                    "value": tf.keras.metrics.MeanMetricWrapper(implied_mse, name="vmse")})

    decays = [float(d) for d in args.ema.split(",")] if args.ema else []
    shadows = {d: [tf.Variable(v, trainable=False) for v in model.trainable_variables] for d in decays}

    class EMA(tf.keras.callbacks.Callback):
        def on_train_batch_end(self, batch, logs=None):
            for d, shadow in shadows.items():
                for s_var, var in zip(shadow, model.trainable_variables):
                    s_var.assign(d * s_var + (1.0 - d) * var)

    def evaluate():
        val = model.evaluate(test, verbose=0, return_dict=True)
        return round(val["policy_loss"], 5), round(val["value_loss"], 5)

    history = []
    for epoch in range(args.epochs):
        s = time.perf_counter()
        model.fit(train, epochs=epoch + 1, initial_epoch=epoch, verbose=0, callbacks=[EMA()] if decays else [])
        seconds = time.perf_counter() - s
        val = model.evaluate(test, verbose=0, return_dict=True)
        row = dict(epoch=epoch + 1, val_policy=round(val["policy_loss"], 5), val_value=round(val["value_loss"], 5),
                   val_vmse=round(val["value_vmse"], 5), val_top1=round(val["policy_top1"], 5),
                   train_s=round(seconds, 1))
        for d, shadow in shadows.items():
            raw = [v.numpy() for v in model.trainable_variables]
            raw_stats = [v.numpy() for v in model.non_trainable_variables]
            for var, s_var in zip(model.trainable_variables, shadow):
                var.assign(s_var)
            row[f"ema{d}_policy"], row[f"ema{d}_value"] = evaluate()
            for i in np.random.permutation(len(train))[:BN_BATCHES]:
                model(train[int(i)][0], training=True)
            row[f"ema{d}bn_policy"], row[f"ema{d}bn_value"] = evaluate()
            for var, value in zip(model.trainable_variables, raw):
                var.assign(value)
            for var, value in zip(model.non_trainable_variables, raw_stats):
                var.assign(value)
        history.append(row)
        print(args.name, json.dumps(row), flush=True)

    result = dict(name=args.name, seed=args.seed, epochs=args.epochs, lr=args.lr, params=model.count_params(),
                  train_size=len(train_s), test_size=len(test_s),
                  best_policy=min(r["val_policy"] for r in history),
                  best_value=min(r["val_value"] for r in history),
                  best_vmse=min(r["val_vmse"] for r in history),
                  best_top1=max(r["val_top1"] for r in history),
                  final=history[-1], s_per_epoch=round(np.mean([r["train_s"] for r in history[1:]] or [0]), 1),
                  history=history)
    RESULTS.parent.mkdir(exist_ok=True)
    with open(RESULTS.parent / "ema.jsonl" if decays else RESULTS, "a") as f:
        f.write(json.dumps(result) + "\n")
    if args.save:
        (ROOT / "weights").mkdir(exist_ok=True)
        model.save_weights(ROOT / "weights" / f"{args.name}_s{args.seed}.weights.h5")


if __name__ == "__main__":
    main()
