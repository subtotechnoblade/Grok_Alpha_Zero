"""Training hyperparameters for Gomoku."""
from Config import AlphaZeroConfig


build_config = {"num_resnet_layers": 4,
                "num_filters": 128,

                "use_stablemax": False,
                "mixed_precision": "mixed_float16",  # None, or mixed_float16
                "bn_momentum": 0.9,
                "global_pool_blocks": (1, 3),
                "pool_filters": 32,
                "opponent_own_head": True,
          }


class GomokuTrain(AlphaZeroConfig):
    # ---- the training loop ----
    total_generations = 25
    initial_games_per_generation = 2000
    games_per_generation = 1000
    initial_positions_per_generation = 70000
    positions_per_generation = 40000
    max_actions = 225

    # ---- self play workers / inference ----
    num_workers = 24
    worker_nice = 10
    use_gpu = True
    use_tensorrt = True
    trt_fp16 = True
    use_inference_server = True
    nn_input_dtype = "uint8"
    nn_output_dtype = "float16"
    max_cache_depth = 3
    symmetric_cache_evals = True
    random_symmetry_evals = True
    dml_device_id = None  # 0 = 760M igpu, 1 = 2060

    # ---- search ----
    MCTS_iteration_limit = 2000
    MCTS_time_limit = None
    leaves_per_batch = 16
    virtual_loss = 1.0
    use_njit = None
    create_new_root = False

    # ---- exploration ----
    num_explore_actions_first = 4
    num_explore_actions_second = 3
    explore_q_margin = 0.15
    c_puct_init = 2.0
    fpu_reduction = 0.2
    dirichlet_alpha = 0.05  # ~10 / 225 legal moves
    dirichlet_epsilon = 0.25

    # ---- training targets ----
    q_weight = 0.5
    aux_heads = True
    soft_policy = True
    opponent_policy = True
    soft_policy_temperature = 4.0
    wdl_head = True
    value_discount = 1.0
    moves_left_head = True
    moves_left_utility = False
    full_search_prob = 0.35
    full_search_prob_second = 0.6
    cheap_sims = 320
    escalate_policy = True
    escalate_value = True
    escalate_disagreement = 0.693
    escalate_value_gap = 0.3
    cheap_policy_targets = True
    cheap_target_weight = 0.25
    surprise_weighting = True
    forced_playouts = 2.0
    opening_positions = [[stones, 0.03] for stones in (
        [[5, 10], [6, 7], [5, 5], [8, 6]], [[9, 5], [7, 6], [4, 8], [7, 5]], [[10, 4], [10, 6], [7, 9], [9, 4]],
        [[6, 8], [5, 7], [10, 10], [7, 5]], [[4, 4], [10, 5], [9, 10], [9, 7]], [[9, 4], [6, 4], [7, 9], [6, 6]],
        [[10, 7], [6, 7], [4, 5], [7, 4]], [[4, 5], [5, 10], [6, 10], [4, 9]], [[7, 4], [9, 8], [10, 9], [10, 8]],
        [[4, 9], [7, 9], [10, 5], [6, 7]], [[10, 4], [8, 8], [4, 4], [10, 6]], [[5, 9], [5, 8], [9, 4], [5, 6]],
        [[6, 5], [6, 7], [10, 10], [4, 7]], [[9, 5], [8, 7], [6, 10], [7, 5]], [[9, 5], [8, 7], [4, 5], [9, 6]],
        [[8, 4], [8, 8], [8, 10], [7, 8]], [[9, 4], [5, 6], [4, 7], [5, 5]], [[9, 7], [9, 5], [4, 8], [9, 6]],
        [[4, 10], [4, 9], [10, 7], [4, 8]], [[9, 4], [7, 7], [4, 7], [9, 7]], [[9, 6], [8, 4], [7, 10], [10, 4]],
        [[6, 10], [7, 7], [10, 6], [9, 9]], [[10, 6], [7, 5], [4, 7], [9, 6]], [[4, 9], [4, 6], [9, 4], [6, 6]],
        [[7, 4], [7, 6], [10, 10], [10, 6]])]
    # opening_actions = [[[7, 7], 0.25],
    #                    [[6, 6], 0.03], [[7, 6], 0.03], [[8, 6], 0.03], [[6, 7], 0.03],
    #                    [[8, 7], 0.03], [[6, 8], 0.03], [[7, 8], 0.03], [[8, 8], 0.03]]

    # ---- dataset window ----
    num_previous_generations = 5
    train_percent = 1.0
    train_decay = 0.2
    test_percent = 0.1
    test_decay = 0.025
    dedup_average = True
    max_sample_weight = 32
    train_batch_size = 1024
    test_batch_size = None

    # ---- fresh retrains ----
    regrow_network = True
    network_schedule = ((4, 5), (6, 10), (6, 11), (6, 15), (10, 20))
    retrain_budget = 7.0
    retrain_floor = 0.1
    retrain_epochs = 10
    retrain_lr = 5e-3
    retrain_warmup_frac = 0.05
    retrain_floor_frac = 0.1


train_config = GomokuTrain()


optimizer_config = {
    "optimizer": "nadam",  # ["adam", "nadam", "muon", "sgd"]
    "gradient_accumulation_steps": None,
    "global_clipnorm": 100.0,
    "train_epochs": 2,
    "carry_optimizer_state": True,
    "head_epochs": {"wdl": 1, "moves_left": 1, "aux": 1},
    "head_after_scale": 0.2,
    "head_ramp_steps": 350,
    "value_loss_weight": 0.25,
    "soft_policy_loss_weight": 1.0,
    "opponent_policy_loss_weight": 0.15,
    "aux_loss_weight": 0.25,
    "moves_left_loss_weight": 1.0,
    "ema_decay": 0.99,
    "ema_bn_batches": 50,
    "checkpoint_value_weight": 0.1,  # value's weight in val_norm only; omit to use value_loss_weight
    "kwargs": {
        "learning_rate": 5e-4,
        "weight_decay": 4e-3,
    },
    "use_orthograd": False,
    "orthograd_exclude": ["eyes", "policy_2", "value_3"],

    "lr_warmup_frac": 0.0,
    "lr_floor_frac": 1.0,
}
