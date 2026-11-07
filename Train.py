import os

import tensorflow as tf

from Net.Stablemax import Stablemax
from Net.Alpha_Loss import Policy_Loss, Value_Loss, KLD, Moves_Left_Loss
from Net.Gumbel_Loss import Policy_Loss_Gumbel, Value_Loss_Gumbel, KLD_Gumbel

from Net.Optimizers.adam import Adam
from Net.Optimizers.nadam import Nadam
from Net.Optimizers.muon import Muon
from Net.Optimizers.ortho_grad import Orthograd
from Net.Optimizers.grok_fast import Grokfast_EMA
from Net.Schedules import WarmupCosine
from Net.Callbacks import NormalizedValLoss, EMAWeights


def train(train_dataloader, test_dataloader, model, learning_rate, configs: list[dict],
          run_dir="Grok_Zero_Train"):
    build_config, train_config, optimizer_config = configs
    # assume that save_folder path is Grok_Zero_Train/current_generation + 1
    # run_dir is where tmp_best lives. pipeline.py passes the absolute
    # <repo>/<game>/Grok_Zero_Train so the scratch weights land next to the run
    # instead of wherever the process happened to be launched from
    tmp_best = f"{run_dir}/tmp_best.weights.h5"
    accum_steps = optimizer_config.get("gradient_accumulation_steps")
    if accum_steps is not None and accum_steps >= 2:
        learning_rate /= accum_steps  # this is to counter the gradients being scaled by accum_steps thus we divide

    optimizer = {"adam": Adam, "nadam": Nadam, "muon": Muon,
                 "sgd": tf.keras.optimizers.SGD}[optimizer_config["optimizer"].lower()]
    kwargs = dict(optimizer_config["kwargs"])  # a copy: pipeline.py re-reads kwargs each generation
    if optimizer_config.get("use_orthograd", False):
        print("use_orthograd is on: step schedule disabled, using a flat lr for this generation.")
        kwargs["learning_rate"] = learning_rate
    else:
        total_steps = len(train_dataloader) * optimizer_config["train_epochs"]
        kwargs["learning_rate"] = WarmupCosine(
            learning_rate, total_steps,
            warmup_frac=optimizer_config.get("lr_warmup_frac", 0.05),
            floor_frac=optimizer_config.get("lr_floor_frac", 0.05))
    optimizer = optimizer(**kwargs)

    # order matters, grads -> orthograd -> grokfast EMA filter -> optimizer
    # orthograd(grokfast_EMA(base_optimizer))
    if optimizer_config.get("use_grokfast", False):
        optimizer = Grokfast_EMA(optimizer, lamb=optimizer_config["grokfast_lambda"])

    if optimizer_config.get("use_orthograd", False):
        optimizer = Orthograd(optimizer,
                              exclude_layers=optimizer_config.get("orthograd_exclude", ()))

    if not train_config.get("use_gumbel", False):
        policy_loss, value_loss, kld = Policy_Loss(dtype="float32"), Value_Loss(dtype="float32"), KLD(dtype="float32", reduction=None)
    else:
        if build_config.get("use_stablemax", False):
            activation_fn = Stablemax(dtype="float32")
        else:
            activation_fn = tf.keras.layers.Activation("softmax", dtype="float64")
            # activation_fn = Taylor_Softmax(name="softmax", dtype="float64")
        policy_loss, value_loss, kld = (Policy_Loss_Gumbel(activation_fn=activation_fn, dtype="float64"),
                                        Value_Loss_Gumbel(dtype="float64"),
                                        KLD_Gumbel(activation_fn=activation_fn, dtype="float64"))

    value_loss_weight = optimizer_config.get("value_loss_weight", 1.0)
    value_name = "wdl" if train_config.get("wdl_head", False) else "value"
    if value_name == "wdl":
        value_loss = Policy_Loss(dtype="float32")
    losses = {"policy": policy_loss, value_name: value_loss}
    loss_weights = {"policy": 1.0, value_name: value_loss_weight}
    if train_config.get("soft_policy", False):
        losses["soft_policy"] = Policy_Loss(dtype="float32")
        loss_weights["soft_policy"] = optimizer_config.get("soft_policy_loss_weight", 1.0)
    if train_config.get("opponent_policy", False):
        losses["opponent_policy"] = Policy_Loss(dtype="float32")
        loss_weights["opponent_policy"] = optimizer_config.get("opponent_policy_loss_weight", 0.15)
    if train_config.get("aux_heads", False):
        losses["aux"] = Value_Loss(dtype="float32")
        loss_weights["aux"] = optimizer_config.get("aux_loss_weight", 0.25)
    if train_config.get("moves_left_head", False):
        losses["moves_left"] = Moves_Left_Loss(dtype="float32")
        loss_weights["moves_left"] = optimizer_config.get("moves_left_loss_weight", 1.0)
    model.compile(optimizer=optimizer,
                  loss=losses,
                  loss_weights=loss_weights,
                  weighted_metrics={"policy": tf.keras.metrics.KLDivergence(name="policy_kld")}
                  )

    baseline = model.evaluate(test_dataloader, verbose=0, return_dict=True)
    value_key = f"val_{value_name}_loss"
    baseline = {f"val_{k}": float(v) for k, v in baseline.items() if k in ("policy_loss", f"{value_name}_loss")}
    print(f"Pre-training val: policy {baseline['val_policy_loss']:.4f} {value_name} {baseline[value_key]:.4f}")

    # must precede the checkpoint, it writes val_norm
    checkpoint_value_weight = optimizer_config.get("checkpoint_value_weight", value_loss_weight)
    norm_val_loss = NormalizedValLoss(keys=(value_key, "val_policy_loss"),
                                      weights={value_key: checkpoint_value_weight}, baseline=baseline)

    save_best_model = tf.keras.callbacks.ModelCheckpoint(
        filepath=tmp_best,
        monitor='val_norm',
        save_best_only=True,
        save_weights_only=True,
        mode='min',
        verbose=1
    )

    callbacks = [norm_val_loss, save_best_model]
    validation_data = test_dataloader
    if optimizer_config.get("ema_decay"):
        callbacks.insert(0, EMAWeights(optimizer_config["ema_decay"], test_dataloader, train_dataloader,
                                       bn_batches=optimizer_config.get("ema_bn_batches", 50)))
        validation_data = None

    model.fit(train_dataloader,
              validation_data=validation_data,
              epochs=optimizer_config["train_epochs"],
              callbacks=callbacks)

    model.load_weights(tmp_best)
    os.remove(tmp_best)
    return model


if __name__ == "__main__":
    from pathlib import Path

    folder_path = "TicTacToe/Grok_Zero_Train/1"

    from TicTacToe.Build_Model import build_model
    from TicTacToe.game import TicTacToe
    from TicTacToe.config import build_config, train_config

    # game = Gomoku()
    game = TicTacToe()
    model = build_model(game.get_input_state().shape, game.policy_shape, build_config)
    # train(model, 5e-4, train_config,  str(Path(folder_path).parent), False)
