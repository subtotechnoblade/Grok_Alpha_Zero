"""Does the checkpoint train() keeps score what its epoch logged? Evaluates right before and after the reload.

    python -m Arch_AB.checkpoint_probe [--generation 2] [--lr 5e-3]
"""
import argparse
import json

import Arch_AB.lr_sweep as sweep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-3)
    args = parser.parse_args()
    import tensorflow as tf
    import Train

    keras_model_cls = tf.keras.Model
    original_load = keras_model_cls.load_weights
    seen = {}

    def probing_load(self, filepath, *a, **kw):
        test_dl = seen["test_dl"]
        before = self.evaluate(test_dl, return_dict=True, verbose=0)
        out = original_load(self, filepath, *a, **kw)
        after = self.evaluate(test_dl, return_dict=True, verbose=0)
        again = self.evaluate(test_dl, return_dict=True, verbose=0)
        pick = lambda d: {k: round(float(d[k]), 5) for k in ("policy_loss", "wdl_loss", "loss")}
        print("PROBE", json.dumps(dict(last_epoch_in_memory=pick(before), reloaded_checkpoint=pick(after),
                                       reloaded_again=pick(again), file=str(filepath))), flush=True)
        return out

    original_train = Train.train

    def train_capturing(train_dl, test_dl, model, *a, **kw):
        seen["test_dl"] = test_dl
        keras_model_cls.load_weights = probing_load
        return original_train(train_dl, test_dl, model, *a, **kw)

    sweep.train = None
    import Train as train_module
    train_module.train = train_capturing
    sweep.OUT = sweep.ROOT / "results" / "checkpoint_probe.jsonl"
    sweep.one(args.generation, args.lr)


if __name__ == "__main__":
    main()
