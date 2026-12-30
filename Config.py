"""Typed, self-documenting training configs.

A per-game config file subclasses one of the two algorithm templates and just
assigns values:

    from Config import AlphaZeroConfig

    class Connect4Train(AlphaZeroConfig):
        games_per_generation = 500
        max_actions = 42
        num_workers = 10

    train_config = Connect4Train()

What the template buys over the old plain dict:
  - a typo'd name is an AttributeError AT THE CLASS STATEMENT, not a silent
    .get() default twenty minutes into self play (this exact failure shipped:
    "create_new_root" missing meant tree reuse stayed on unnoticed)
  - a bad value is a ValueError at import, naming the field
  - gumbel parameters cannot exist on a normal AlphaZero config at all - the
    TYPE picks the algorithm, there is no use_gumbel flag to keep in sync
  - .explain() / .help("name") / .to_markdown() are generated from the same
    field definitions, so documentation cannot drift from code

Backward compatibility: instances answer cfg["key"], cfg.get(key, default),
"key" in cfg, and dict(cfg), so every existing call site keeps working.

build_config and optimizer_config deliberately stay plain dicts: they are the
contract between a developer and their own build_model / optimizer, and
standardizing them would only get in the way.

Validation split: VALUE validity (ranges, cross-field rules) lives here and
fires at import. ENVIRONMENT validity (is TensorRT actually installed?) stays
in pipeline.Validate_Configs - config files must stay importable on machines
with no GPU, or self play workers could not load them.
"""
from dataclasses import MISSING  # reused as a clean "no default" sentinel


class Param:
    """One documented hyperparameter: default, help text, optional constraint.

    check is a callable(value) -> None if fine, else an error string.
    default=MISSING marks the parameter required: a game config must set it.
    """

    __slots__ = ("default", "help", "check")

    def __init__(self, default=MISSING, help="", check=None):
        self.default = default
        self.help = help
        self.check = check


def _positive(v):
    return None if v > 0 else "must be > 0"


def _non_negative(v):
    return None if v >= 0 else "must be >= 0"


def _fraction(v):
    return None if 0.0 <= v <= 1.0 else "must be in [0, 1]"


class ConfigBase:
    _params: dict = {}
    _derived: tuple = ()  # property names included in the dict()/keys() view

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        registry = {}
        for base in reversed(cls.__mro__[1:]):  # oldest ancestor first
            registry.update(getattr(base, "_params", {}))

        for name, value in list(vars(cls).items()):
            if (name.startswith("_") or callable(value)
                    or isinstance(value, (classmethod, staticmethod, property))):
                continue
            if isinstance(value, Param):
                # a template DECLARING a parameter
                registry[name] = value
                if value.default is not MISSING:
                    # replace the Param with its default so plain reads work;
                    # required params keep the Param object as a sentinel
                    setattr(cls, name, value.default)
                continue
            # a game config ASSIGNING a value: must name a declared parameter
            if name not in registry:
                raise AttributeError(
                    f"{cls.__name__} sets unknown parameter {name!r}. "
                    f"Valid parameters: {', '.join(sorted(registry))}")
            error = registry[name].check(value) if registry[name].check else None
            if error:
                raise ValueError(f"{cls.__name__}.{name} = {value!r}: {error}")
        cls._params = registry

    def __init__(self):
        missing = [name for name in self._params
                   if isinstance(getattr(type(self), name, None), Param)]
        if missing:
            raise TypeError(f"{type(self).__name__} must set required "
                            f"parameter(s): {', '.join(missing)}")
        self.validate()

    def validate(self):
        """Cross-field rules. Templates extend this and call super()."""

    # ------------------------------------------------------------- primitives
    def explain(self):
        """Every parameter: value, default, meaning. * marks overrides."""
        print(f"{type(self).__name__}  (* = changed from default)")
        for name, p in self._params.items():
            current = getattr(self, name)
            default = "(required)" if p.default is MISSING else p.default
            star = "*" if current != p.default else " "
            print(f" {star}{name:<28} {str(current):>12} {str(default):>12}  {p.help}")

    @classmethod
    def help(cls, name):
        """Print one parameter's documentation."""
        p = cls._params[name]
        default = "(required)" if p.default is MISSING else repr(p.default)
        current = getattr(cls, name, "(unset)")
        print(f"{name}: current={current!r}, default={default}\n  {p.help}")

    @classmethod
    def to_markdown(cls):
        """README reference table, generated so it cannot drift from the code."""
        lines = [f"### `{cls.__name__}`", "",
                 "| parameter | default | meaning |", "|---|---|---|"]
        for name, p in cls._params.items():
            default = "**required**" if p.default is MISSING else f"`{p.default}`"
            lines.append(f"| `{name}` | {default} | {p.help} |")
        return "\n".join(lines)

    def replace(self, **overrides):
        """Copy with validated overrides - for benchmarks and one-off runs."""
        import copy
        clone = copy.copy(self)
        for key, value in overrides.items():
            if key not in self._params:
                raise AttributeError(f"unknown parameter {key!r}")
            error = self._params[key].check(value) if self._params[key].check else None
            if error:
                raise ValueError(f"{key} = {value!r}: {error}")
            object.__setattr__(clone, key, value)
        clone.validate()
        return clone

    # ------------------------------------------ dict bridge (backward compat)
    def __getitem__(self, key):
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(f"{key!r} is not a parameter of {type(self).__name__}")

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __contains__(self, key):
        return hasattr(self, key)

    def keys(self):
        # _derived makes dict(cfg) carry computed values like use_gumbel, so a
        # plain-dict copy handed to Self_Play still answers cfg["use_gumbel"]
        return list(self._params) + list(self._derived)


class TrainConfig(ConfigBase):
    """Everything shared between normal and gumbel AlphaZero. Not usable
    directly - subclass AlphaZeroConfig or GumbelAZConfig."""

    _derived = ("use_gumbel",)

    # ---- the training loop ----
    total_generations = Param(100, help=(
        "Generations to train. One generation = self play -> train -> export. "
        "Training can be stopped and resumed at any point."), check=_positive)
    games_per_generation = Param(help=(
        "Self play games per generation. More = better data, slower loop."),
        check=lambda v: None if v >= 2 else "must be >= 2")
    initial_games_per_generation = Param(None, help=(
        "Games for generation 0 only, which has no network and is the base every "
        "later generation bootstraps from. None = use games_per_generation."),
        check=lambda v: None if v is None or v >= 2 else "must be >= 2 or None")
    positions_per_generation = Param(None, help=(
        "Stop self play once this many positions (moves, before augmentation) are "
        "recorded instead of after a game count, so shorter games do not shrink the "
        "training set. Overshoots by at most one game per worker. None = use "
        "games_per_generation."),
        check=lambda v: None if v is None or v >= 1 else "must be >= 1 or None")
    initial_positions_per_generation = Param(None, help=(
        "positions_per_generation for generation 0 only. None = use "
        "positions_per_generation, or the game counts if that is None too."),
        check=lambda v: None if v is None or v >= 1 else "must be >= 1 or None")
    max_actions = Param(help=(
        "Hard cap on game length. Reaching it WITHOUT a win is scored a draw."),
        check=_positive)

    # ---- self play workers / inference ----
    num_workers = Param(help=(
        "Parallel self play processes. They share one inference server."),
        check=_positive)
    worker_nice = Param(0, help=(
        "Lower each self play worker's CPU priority by this (os.nice; ignored on Windows) so the inference "
        "server is not starved when workers outnumber cores. 0 = same priority as the server."),
        check=_non_negative)
    use_gpu = Param(True, help="Run self play inference on the GPU.")
    use_tensorrt = Param(False, help=(
        "TensorRT execution provider (needs use_gpu, an NVIDIA card, and the "
        "tensorrt requirements file). ~45-120s engine build per generation."))
    trt_fp16 = Param(True, help=(
        "Let TensorRT pick fp16 kernels. Inference only - independent of the "
        "TRAINING precision in build_config[\"mixed_precision\"]."))
    use_inference_server = Param(True, help=(
        "Batch all workers' requests through one server process. Keep True "
        "unless debugging - per-worker sessions duplicate GPU memory."))
    max_cache_depth = Param(15, help=(
        "Memoise network outputs for positions shallower than this ply. Only "
        "the opening region repeats across games, deep entries never hit."),
        check=_non_negative)
    symmetric_cache_evals = Param(False, help=(
        "Average every memoised position over the game's board symmetries "
        "(needs apply_symmetry / undo_symmetry / num_symmetries on the game). Removes "
        "orientation noise in the opening, where one net's bias repeats every game."))
    random_symmetry_evals = Param(False, help=(
        "Evaluate every other position under one random board symmetry, so the "
        "net's orientation bias deeper in the tree averages out instead of "
        "steering every game the same way. Free: same number of evals."))
    nn_input_dtype = Param(None, help=(
        "Network input dtype: None = float32, 'uint8' = states go to the GPU as bytes (4x less to copy) and the "
        "model casts them itself. uint8 needs every state value in 0..255. int8 is not offered: TensorRT rejects "
        "int8 inputs without quantization scales."),
        check=lambda v: None if v in (None, "uint8") else "must be None or 'uint8'")
    nn_output_dtype = Param(None, help=(
        "Network output dtype: None = float32, 'float16' = the exported ONNX casts every output to float16, "
        "halving the GPU-to-host copy. The inference server still hands workers float32."),
        check=lambda v: None if v in (None, "float16") else "must be None or 'float16'")
    dml_device_id = Param(None, help=(
        "Pin the DirectML adapter on multi-GPU machines (None = default). "
        "On this machine: 0 = 760M igpu, 1 = RTX 2060."))
    dml_bucket_step = Param(4, help=(
        "DirectML pins one session per batch size: every size up to 16, then one per this many rows "
        "(4 keeps that; above 4, only powers of two below the step). Each session holds its own copy of the "
        "model, so a larger step saves GPU memory at the cost of more padding per call."), check=_positive)
    cpu_inference_threads = Param(0, help=(
        "Threads the CPU inference server may use (0 = onnxruntime's default, every core). Capping it leaves "
        "the rest of the CPU to the self play workers."), check=_non_negative)
    use_openvino = Param(False, help=(
        "CPU inference through onnxruntime-openvino when it is installed. On the lab i7-12700s int8 ran ~1.9x the "
        "default CPU path at 8 threads."))

    # ---- search ----
    MCTS_iteration_limit = Param(250, help=(
        "Simulations per move. Depth grows only with the LOG of this, at the "
        "effective branching factor the policy leaves open."), check=_positive)
    MCTS_time_limit = Param(None, help=(
        "Seconds per move instead of a sim count. Leave None for training - "
        "variable sim counts make inconsistent policy targets."))
    use_njit = Param(None, help=(
        "Force numba on/off for the search kernels. None = on."))
    create_new_root = Param(True, help=(
        "Discard the tree between SELF PLAY moves so the recorded policy "
        "target is exactly this position's fresh sims under this dirichlet "
        "draw. With reuse, ~50-70% of the target was inherited visits "
        "sharpened toward the incumbent move. Play-time keeps reuse: there "
        "visits are compute, not a training label."))

    # ---- training targets ----
    q_weight = Param(0.2, help=(
        "Value target = (1-q)*z + q*rootQ. 0 = pure game outcome (unbiased, "
        "noisy), 1 = pure search value (suffers the horizon effect)."),
        check=_fraction)
    aux_heads = Param(False, help=(
        "Train an extra head on the game's compute_aux_targets, (positions, num_aux_heads, 1) "
        "per game. Loss weight: optimizer_config aux_loss_weight. Not exported to ONNX."))
    soft_policy = Param(False, help=(
        "Train a second policy head on the search policy flattened to pi^(1/T). "
        "Loss weight: optimizer_config soft_policy_loss_weight. Not exported to ONNX."))
    opponent_policy = Param(False, help=(
        "Train an extra policy head on the opponent's reply: the next position's search policy, "
        "mapped into the mover's frame by the game's opponent_policy_perm (None = same frame). "
        "Loss weight: optimizer_config opponent_policy_loss_weight. Not exported to ONNX."))
    wdl_head = Param(False, help=(
        "Value head predicts win/draw/loss (softmax, crossentropy) instead of one tanh value. The ONNX export "
        "keeps value = W - L and adds a draw output; the search backs up draws and the target blends the game "
        "result with the searched W/D/L by q_weight."))
    moves_left_head = Param(False, help=(
        "Train a head on plies remaining until the game ends, for any game (games cut by max_actions are masked). "
        "Loss: Huber, weight optimizer_config moves_left_loss_weight. Exported to ONNX as moves_left, in plies."))
    moves_left_scale = Param(50.0, help=(
        "The head is trained on plies remaining / this, the export multiplies it back."), check=_positive)
    moves_left_utility = Param(False, help=(
        "Search adds a moves-left bonus to Q once |parent Q| > moves_left_threshold: the side ahead prefers "
        "shorter lines, the side behind longer ones. Needs moves_left_head."))
    moves_left_threshold = Param(0.6, help=(
        "|parent Q| where the bonus starts, ramping linearly to full strength at |Q| = 1."),
        check=lambda v: None if 0.0 <= v < 1.0 else "must be in [0, 1)")
    moves_left_slope = Param(0.004, help="Bonus per ply a child differs from the parent's expected length.",
                             check=_positive)
    moves_left_max = Param(0.05, help="Cap on the bonus, so it only breaks near-ties in Q.", check=_positive)
    soft_policy_temperature = Param(4.0, help=(
        "T for the soft policy target. 1 = same target as the main policy head."),
        check=_positive)
    value_discount = Param(1.0, help=(
        "Decisive results decay by this per ply to the end: a win n plies away targets +discount^n, a loss "
        "-discount^n, so faster wins and slower losses score better. 1.0 = off."),
        check=lambda v: None if 0.0 < v <= 1.0 else "must be in (0, 1]")
    full_search_prob = Param(1.0, help=(
        "Playout cap randomization: chance a move gets the full MCTS_iteration_limit search (with root noise) "
        "and is recorded. Other moves run cheap_sims without noise and only pick the move. 1.0 = off. "
        "Exploration-ply moves are always full."), check=lambda v: None if 0.0 < v <= 1.0 else "must be in (0, 1]")
    full_search_prob_second = Param(None, help=(
        "full_search_prob for the second player's moves only. None = same as full_search_prob."),
        check=lambda v: None if v is None or 0.0 < v <= 1.0 else "must be in (0, 1]")
    cheap_sims = Param(128, help="Sims for a cheap (unrecorded) search.", check=_positive)
    escalate_policy = Param(False, help=(
        "Continue a cheap search to the full budget and record it when the most visited move's prior is below "
        "the network's favourite by more than escalate_disagreement (log of the ratio)."))
    escalate_disagreement = Param(0.693, help=(
        "log(prior of favourite / prior of the search's move) that escalates. 0.693 = the search chose a move "
        "rated below half the favourite."), check=_non_negative)
    escalate_value = Param(False, help=(
        "Same, when |root Q - network value| is above escalate_value_gap. Costs one extra network call per "
        "cheap search."))
    escalate_value_gap = Param(0.3, help=(
        "Value gap that escalates. Absolute, so escalation fades as the value head improves."),
        check=_non_negative)
    cheap_policy_targets = Param(False, help=(
        "Also record cheap positions, with a completed-Q policy target (softmax(log prior + m * completed Q)) "
        "instead of visit counts, at sample weight cheap_target_weight."))
    cheap_target_weight = Param(0.25, help="Sample weight of a cheap position's targets.", check=_non_negative)
    cheap_policy_scale = Param(1.0, help=(
        "Extra factor on a cheap position's policy loss only, applied in training (cheap rows are the ones stored at "
        "cheap_target_weight). 0 = the policy learns from full searches only, the value still uses every position."),
        check=_non_negative)
    completed_q_base = Param(1.25, help=(
        "The completed-Q target is softmax(log prior + m * Q) with Q in [0, 1] and "
        "m = completed_q_base * root visits ** completed_q_power."), check=_positive)
    completed_q_power = Param(0.4, help="See completed_q_base. 0 = the same sharpness at every search size.",
                              check=_non_negative)
    full_completed_q = Param(False, help=(
        "Full searches also record the completed-Q policy target instead of pruned visit counts. Root noise and "
        "forced playouts still steer the search."))
    surprise_weighting = Param(False, help=(
        "KataGo policy surprise weighting: a recorded full search gets weight 0.5 + 0.5 * KL(target || prior) / "
        "mean KL over that game's full searches, so weights still average 1."))
    forced_playouts = Param(0.0, help=(
        "KataGo forced playouts k on searches with root noise: each root child gets at least "
        "sqrt(k * prior * root visits) visits, and the policy target (and the sampled move) takes those forced "
        "visits back wherever that keeps the child's PUCT below the best child's. KataGo uses 2. 0 = off."),
        check=_non_negative)
    opening_actions = Param([], help=(
        "Forced-opening book: [[action, prob], ...] applied to move 0. "
        "Probabilities may sum below 1, the remainder plays the search move. "
        "Partial books re-falsify beliefs the search refuses to test; a 100% "
        "book previously produced the always-draw network - keep it partial."))
    opening_positions = Param([], help=(
        "Starting-position book: [[[action, ...], prob], ...]. A game starts from "
        "a sampled move sequence, the remainder starts from the empty board. "
        "The book's own moves are not recorded as training positions."))
    num_explore_actions_first = Param(3, help=(
        "Plies sampled at tau=1 for the FIRST player (its first N moves). "
        "Nearly the only entropy source in self play - root noise cannot "
        "overturn a value gap at practical sim counts."), check=_non_negative)
    num_explore_actions_second = Param(3, help=(
        "Same for the second player."), check=_non_negative)
    explore_q_margin = Param(None, help=(
        "Explore plies only sample moves with at least 10% of the top visits whose Q is within this of the best of "
        "them, so a sampled move can't drop a forced block. None = sample every visited move."))

    # ---- dataset window ----
    num_previous_generations = Param(4, help=(
        "How many past generations join the training pool (replay buffer)."),
        check=_non_negative)
    train_percent = Param(1.0, help=(
        "Fraction of the newest generation's games used for training."),
        check=_fraction)
    train_decay = Param(0.1, help=(
        "SUBTRACTED from train_percent per generation back (0.1 -> 100%, 90%, "
        "80%...). Deliberately gentle: the near-flat window is a replay buffer "
        "that stops one bad generation from steering training."), check=_fraction)
    test_percent = Param(0.1, help=(
        "Fraction of games held out for validation, split BY GAME so a "
        "position and its mirror can't straddle the split."), check=_fraction)
    test_decay = Param(0.01, help=(
        "Subtracted from test_percent per generation back."), check=_fraction)
    dedup_average = Param(True, help=(
        "Merge byte-identical states; targets become the occurrence-weighted "
        "mean and the occurrence count becomes the sample weight. Removes "
        "duplicate-label noise without deweighting the opening."))
    max_sample_weight = Param(None, help=(
        "Split any deduped train sample heavier than this into equal copies spread "
        "across batches. Same objective, without one position dominating a batch. "
        "None = off."), check=lambda v: None if v is None or v >= 1 else "must be >= 1 or None")
    train_batch_size = Param(1024, help="Samples per training batch.",
                             check=_positive)
    test_batch_size = Param(None, help="None = use train_batch_size.")
    train_reuse = Param(None, help=(
        "Gradient sample visits per newly searched position (stored symmetries count as one position). "
        "Each generation trains reuse * new positions / train_batch_size steps on batches drawn uniformly "
        "from the window, instead of train_epochs passes. AlphaZero ran at about 1-2. None = epochs."),
        check=lambda v: None if v is None or v > 0 else "must be > 0 or None")

    # ---- fresh retrains ----
    regrow_network = Param(False, help=(
        "At each generation in network_schedule, build a fresh network with that many blocks and train it from "
        "scratch on the whole history instead of fine-tuning the previous one."))
    network_schedule = Param((), help=(
        "[(blocks, generation), ...]. The entry with the latest generation <= g sets generation g's block count "
        "(build_config num_resnet_layers before the first). Reaching an entry's generation retrains from scratch."))
    retrain_budget = Param(3.5, help=(
        "Generations' worth of games a fresh retrain loads. The newest generation gets the most, falling linearly "
        "to retrain_floor at generation 1, scaled so the fractions sum to this."), check=_positive)
    retrain_floor = Param(0.1, help="Fraction of generation 1's games a fresh retrain uses.", check=_fraction)
    retrain_epochs = Param(20, help="Epochs for a fresh retrain. Soft head freezing is off for it.", check=_positive)
    retrain_lr = Param(None, help="Peak lr for a fresh retrain. None = the lr schedule at generation 0.")
    retrain_warmup_frac = Param(0.05, help="lr warmup fraction for a fresh retrain.", check=_fraction)
    retrain_floor_frac = Param(0.1, help="A fresh retrain's cosine ends at retrain lr times this.", check=_fraction)

    @property
    def use_gumbel(self):
        """Derived from the class, not stored - there is no flag to forget."""
        return isinstance(self, GumbelAZConfig)

    def validate(self):
        if self.use_tensorrt and not self.use_gpu:
            raise ValueError("use_tensorrt=True requires use_gpu=True")
        if self.opening_actions:
            total = sum(prob for _, prob in self.opening_actions)
            if total > 1.0 + 1e-9:
                raise ValueError(
                    f"opening_actions probabilities sum to {total:.3f} > 1")
        if self.opening_positions:
            total = sum(prob for _, prob in self.opening_positions)
            if total > 1.0 + 1e-9:
                raise ValueError(
                    f"opening_positions probabilities sum to {total:.3f} > 1")
        if self.full_search_prob < 1.0 and self.cheap_sims >= self.MCTS_iteration_limit:
            raise ValueError("cheap_sims must be below MCTS_iteration_limit when full_search_prob < 1")
        if self.moves_left_utility and not self.moves_left_head:
            raise ValueError("moves_left_utility needs moves_left_head")
        if self.regrow_network:
            if not self.network_schedule:
                raise ValueError("regrow_network needs a network_schedule")
            gens = [g for _, g in self.network_schedule]
            if any(not (isinstance(b, int) and b > 0 and isinstance(g, int) and g >= 1)
                   for b, g in self.network_schedule):
                raise ValueError("network_schedule entries must be (blocks > 0, generation >= 1) integers")
            if gens != sorted(set(gens)):
                raise ValueError("network_schedule generations must be strictly increasing")


class AlphaZeroConfig(TrainConfig):
    """Classic AlphaZero self play: PUCT + root dirichlet noise + tau sampling."""

    c_puct_init = Param(1.5, help=(
        "Exploration width. Higher spreads visits across siblings, which "
        "costs search depth. Root dirichlet noise, not this, is the "
        "mechanism for reconsidering a move the prior dismissed."),
        check=_positive)
    fpu_reduction = Param(0.0, help=(
        "First play urgency. Unvisited children score Q = (parent's mean child Q) "
        "- fpu_reduction instead of 0, so a side that is losing deepens its best "
        "replies rather than trying every legal move first. 0 = unvisited Q is 0."),
        check=_non_negative)
    leaves_per_batch = Param(1, help=(
        "Leaves each worker selects under virtual loss before one network call. "
        "1 = classic sequential search, bit-identical to the unbatched MCTS. The "
        "inference server and the TensorRT profile are sized num_workers x this."),
        check=lambda v: None if isinstance(v, int) and v >= 1 else "must be an int >= 1")
    virtual_loss = Param(1.0, help=(
        "How much each in-flight visit counts as a loss while its leaf waits for "
        "the network. 0 = in-flight visits only add visits."),
        check=_non_negative)
    max_collisions = Param(None, help=(
        "Selections landing on a leaf already in the batch before the batch is "
        "sent early. None = leaves_per_batch."),
        check=lambda v: None if v is None or (isinstance(v, int) and v >= 1) else "must be an int >= 1 or None")
    dirichlet_alpha = Param(1.33, help=(
        "Root noise concentration, rule of thumb 10 / branching factor."),
        check=_positive)
    dirichlet_epsilon = Param(0.25, help=(
        "Noise mixing weight at the root: (1-eps)*prior + eps*Dir(alpha)."),
        check=_fraction)


class GumbelAZConfig(TrainConfig):
    """Gumbel AlphaZero (Danihelka et al. 2022): sequential halving with "
    "gumbel noise instead of PUCT + dirichlet. Far fewer sims needed."""

    m = Param(7, help=(
        "Actions sampled in the first stage of sequential halving."),
        check=_positive)
    c_visit = Param(50.0, help="Value-scale constant in the gumbel move mix.")
    c_scale = Param(1.0, help="Multiplier on the value scale.")

    def validate(self):
        super().validate()
        if self.wdl_head:
            raise ValueError("wdl_head is not supported with gumbel AlphaZero")
        if self.full_search_prob < 1.0 or self.cheap_policy_targets or self.surprise_weighting:
            raise ValueError("playout caps, cheap policy targets and surprise weighting need PUCT, not gumbel")
        if self.MCTS_time_limit is not None:
            raise ValueError(
                "gumbel uses iteration_limit for sequential halving, "
                "MCTS_time_limit must be None")
        ones = bin(self.m).count("1")
        min_iterations = 2 * self.m - ones - (ones == 1)
        if self.MCTS_iteration_limit < min_iterations:
            raise ValueError(
                f"sequential halving with m={self.m} needs at least "
                f"{min_iterations + 1} iterations, got {self.MCTS_iteration_limit}")


if __name__ == "__main__":
    # regenerate the README reference:  python Config.py > docs/CONFIG.md
    print(AlphaZeroConfig.to_markdown())
    print()
    print(GumbelAZConfig.to_markdown())
