"""Peak learning-rate sweep on one generation's training step, exactly as pipeline.Train_NN runs it.

    python -m Arch_AB.lr_sweep [--generation 2] [--lrs 1.25e-3 2.5e-3 2.5e-3 5e-3 7.5e-3 1e-2 2e-2]

Every lr warm-starts from <run>/<generation>/model.weights.h5 and trains on the same window. Scores are the raw
validation losses of the checkpoint train() keeps, on the same per-game held-out split for every lr.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "Quoridor" / "Grok_Zero_Train"
OUT = ROOT / "results" / "lr_sweep.jsonl"


def one(generation, lr):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    from Dataloader import Create_Dataset
    from Quoridor import config as qc
    from Quoridor.Build_Model import build_model
    from Quoridor.game import Quoridor
    from Train import train

    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    build_config, train_config, optimizer_config = qc.build_config, qc.train_config, qc.optimizer_config
    configs = (build_config, train_config, optimizer_config)
    if build_config.get("mixed_precision"):
        tf.keras.mixed_precision.set_global_policy(tf.keras.mixed_precision.Policy(build_config["mixed_precision"]))
    game = Quoridor()
    model = build_model(game.get_input_state().shape, game.policy_shape, configs)
    model.load_weights(str(RUN / str(generation) / "model.weights.h5"))
    train_dl, test_dl = Create_Dataset(str(RUN), num_previous_generations=train_config["num_previous_generations"],
                                       train_batch_size=train_config["train_batch_size"],
                                       test_batch_size=train_config["test_batch_size"],
                                       train_percent=train_config["train_percent"],
                                       train_decay=train_config["train_decay"],
                                       test_percent=train_config["test_percent"], test_decay=train_config["test_decay"],
                                       dedup_average=train_config.get("dedup_average", False),
                                       max_sample_weight=train_config.get("max_sample_weight"),
                                       aux_heads=train_config.get("aux_heads", False),
                                       soft_policy_temperature=train_config.get("soft_policy_temperature")
                                       if train_config.get("soft_policy", False) else None,
                                       opponent_policy=train_config.get("opponent_policy", False),
                                       value_width=3 if train_config.get("wdl_head", False) else 1,
                                       input_dtype=train_config.get("nn_input_dtype"))
    history = []

    class Recorder(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            history.append({k: round(float(v), 5) for k, v in (logs or {}).items() if k.startswith("val_")})

    fit = model.fit

    def fit_with_recorder(*args, **kwargs):
        kwargs["callbacks"] = list(kwargs.get("callbacks") or []) + [Recorder()]
        return fit(*args, **kwargs)

    model.fit = fit_with_recorder
    with tempfile.TemporaryDirectory() as scratch:
        model = train(train_dl, test_dl, model, lr, configs, run_dir=scratch)
    final = {k: round(float(v), 5) for k, v in model.evaluate(test_dl, return_dict=True, verbose=0).items()}
    row = dict(generation=generation, lr=lr, epochs=optimizer_config["train_epochs"], kept=final, history=history)
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("ROW", json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", type=int, default=2)
    parser.add_argument("--lrs", type=float, nargs="+", default=[1.25e-3, 2.5e-3, 2.5e-3, 5e-3, 7.5e-3, 1e-2, 2e-2])
    parser.add_argument("--one", type=float)
    args = parser.parse_args()
    if args.one is not None:
        return one(args.generation, args.one)
    for lr in args.lrs:
        subprocess.run([sys.executable, "-m", "Arch_AB.lr_sweep", "--generation", str(args.generation),
                        "--one", repr(lr)], check=True)


if __name__ == "__main__":
    main()
