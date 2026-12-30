from pathlib import Path
from warnings import warn
import h5py as h5
import numpy as np

from glob import glob
from tqdm import tqdm

import tensorflow as tf


def _row_keys(states):
    states = np.ascontiguousarray(states)
    flat = states.reshape(len(states), int(np.prod(states.shape[1:])))
    return flat.view(np.dtype((np.void, flat.shape[1] * flat.dtype.itemsize))).ravel()


def _group_means(rows, order, starts, weights, weight_sums, out, max_rows=1 << 18):
    """Weighted mean of `rows` per group into `out` (float32), summing in float64 a block of
    groups at a time so no float64 copy of the whole array is ever made."""
    num_rows, num_groups = len(order), len(starts)
    bounds = np.unique(np.searchsorted(starts, np.arange(0, num_rows, max_rows), side="right") - 1)
    bounds = np.append(bounds, num_groups)
    for g0, g1 in zip(bounds[:-1], bounds[1:]):
        r0, r1 = starts[g0], (starts[g1] if g1 < num_groups else num_rows)
        index = order[r0:r1]
        with np.errstate(under="ignore", invalid="ignore"):
            block = rows[index] * weights[index, None]
            sums = np.add.reduceat(block, starts[g0:g1] - r0, axis=0, dtype=np.float64)
            out[g0:g1] = sums / np.maximum(weight_sums[g0:g1], 1e-12)[:, None]


def dedup_average(states, policies, values, sample_weights=None):
    """Merge byte-identical states into ONE sample whose targets are the
    occurrence-weighted mean of the originals.

    Why (measured on connect4, see tmp/dup_audit.py): ~66% of a generation's
    samples are exact copies of another sample, and the value labels of those
    copies disagree wildly for positions the search cannot read to the end
    (std ~0.4 on a target in [-1, 1] for the first ~15 plies). MSE-SGD would
    converge to the group mean anyway - handing it the mean directly removes
    the label noise, and collapsing the copies removes the 400:1 loss-weight
    imbalance between opening and midgame states.

    Call this per split side AFTER the game-id split (never across it), on the
    POOLED window of generations: a state that repeats across generations gets
    one vote per surviving occurrence, so the train_percent recency ramp is
    preserved inside each averaged target. Deduping per generation instead
    would re-weight old generations' opinions up to equal votes - don't.

    Also returns the occurrence COUNT per unique state, to be used as the
    training sample weight. In plain SGD frequency IS the loss weight, and for
    losses linear in the target (crossentropy, MSE) the gradient of one sample
    at the mean target with weight n is IDENTICAL to the summed gradient of the
    n originals - so dedup + mean + count-weight keeps the noise reduction with
    zero distribution distortion. Dropping the count (as this first did) turned
    the empty board from 2.8% of the training mass into one sample of 0.0027%,
    a ~1000x deweight: measured across gens, the net's root argmax NEVER matched
    its own root target (agreement 0.000) - the opening prior handed to the
    search each generation was simply unfitted.
    """
    states = np.asarray(states)
    policies = np.asarray(policies, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32).reshape(len(states), -1)
    if len(states) == 0:
        return states, policies, values, np.ones(0, dtype=np.float32)

    _, first, inverse = np.unique(_row_keys(states), return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    weights = (np.ones(len(states), np.float32) if sample_weights is None
               else np.asarray(sample_weights, dtype=np.float32).reshape(-1))
    counts = np.bincount(inverse, weights=weights.astype(np.float64), minlength=len(first))
    order = np.argsort(inverse, kind="stable")
    starts = np.concatenate([[0], np.cumsum(np.bincount(inverse, minlength=len(first)))[:-1]])

    policy_means = np.empty((len(first), policies.shape[1]), np.float32)
    value_means = np.empty((len(first), values.shape[1]), np.float32)
    _group_means(policies, order, starts, weights, counts, policy_means)
    _group_means(values, order, starts, weights, counts, value_means)
    return states[first], policy_means, value_means, counts.astype(np.float32)


def drop_seen_test_states(train_states, test_states, test_policies, test_values, test_weights):
    """Remove every test state that is byte-identical to some train state. The game-id split
    keeps a game and its augmentations together, but other games still reach the same boards
    (openings, symmetric copies of whole games). Test weights are renormalized to mean 1."""
    seen = set(_row_keys(train_states).tolist())
    keep = np.fromiter((key not in seen for key in _row_keys(test_states).tolist()), dtype=bool,
                       count=len(test_states))
    test_weights = np.asarray(test_weights, dtype=np.float32)[keep]
    if len(test_weights):
        test_weights *= len(test_weights) / test_weights.sum()
    return (np.asarray(test_states)[keep], np.asarray(test_policies)[keep], np.asarray(test_values)[keep],
            test_weights, int((~keep).sum()))


def split_heavy_samples(states, policies, values, weights, max_weight):
    """Replace each sample heavier than max_weight with ceil(w / max_weight) copies that
    share its weight. The objective is unchanged; the copies land in different batches.
    Weights are renormalized to mean 1."""
    weights = np.asarray(weights, dtype=np.float32)
    repeats = np.maximum(np.ceil(weights / max_weight), 1).astype(np.int64)
    if (repeats == 1).all():
        return states, policies, values, weights
    index = np.repeat(np.arange(len(weights)), repeats)
    split_weights = np.repeat(weights / repeats, repeats)
    split_weights *= len(split_weights) / split_weights.sum()
    return states[index], policies[index], values[index], split_weights.astype(np.float32)


class Create_Train_Test_Split:
    def __init__(self,
                 parent_path,
                 num_previous_generations,
                 train_percent=1.0,
                 train_decay=0.95,
                 test_percent=0.1,
                 test_decay=0.95,
                 dedup_average=False,
                 max_sample_weight=None,
                 aux_heads=False,
                 opponent_policy=False,
                 value_width=1,
                 moves_left_scale=None,
                 cheap_policy_scale=1.0,
                 cheap_target_weight=0.25):
        self.parent_path = parent_path
        self.aux_heads = aux_heads
        self.moves_left_scale = moves_left_scale
        self.cheap_policy_scale = cheap_policy_scale
        self.cheap_target_weight = cheap_target_weight
        self.value_width = value_width
        self.opponent_policy = opponent_policy
        self.packed_shape = None
        self.new_positions = None
        np.random.seed()

        gen_dirs = [path for path in glob(self.parent_path + "/*") if Path(path).name.isdigit()]
        self.generation = max([int(Path(path).name) for path in gen_dirs])

        self.files = sorted([path + "/Self_Play_Data.h5" for path in gen_dirs], key=lambda path: int(Path(path).parent.name))

        if self.generation >= 1:  # gen 0 has no network, drop it from every later window
            self.files = [f for f in self.files if int(Path(f).parent.name) != 0]
        self.files = self.files[-num_previous_generations - 1:]
        self.files = self.files[::-1] # reverse it for iteration

        self.train_percent = train_percent
        self.train_decay = train_decay
        self.test_percent = test_percent
        self.test_decay = test_decay
        self.dedup_average = dedup_average
        self.max_sample_weight = max_sample_weight

    def _plan(self):
        """Pick every (file, dataset ids) per split side and count rows, reading only metadata."""
        plan, rows = [], {"train": 0, "test": 0}
        train_percent, test_percent = self.train_percent, self.test_percent
        for file_path in self.files:
            with h5.File(file_path, mode="r") as file:
                generation = Path(file_path).parent.name

                # Self_Play writes one game as `augmentations` CONSECUTIVE dataset triples,
                # so dataset_id = game_id * augmentations + k (2 per game for connect4,
                # 8 for gomoku). game_stats[2] counts unaugmented games, so we can recover it.
                num_datasets = sum(key.startswith("boards_") for key in file.keys())
                if num_datasets and file["values_0"].shape[1] != self.value_width:
                    raise ValueError(f"gen {generation} stores {file['values_0'].shape[1]} value columns, "
                                     f"expected {self.value_width} (wdl_head changed mid-run?)")
                if self.aux_heads and num_datasets and "aux_heads_0" not in file:
                    raise ValueError(f"aux_heads is on but gen {generation} has no aux_heads_ datasets")
                if self.opponent_policy and num_datasets and "opponent_policies_0" not in file:
                    raise ValueError(f"opponent_policy is on but gen {generation} has no opponent_policies_ datasets")
                if self.moves_left_scale and num_datasets and "moves_left_0" not in file:
                    raise ValueError(f"moves_left_head is on but gen {generation} has no moves_left_ datasets")
                num_games = int(file["game_stats"][2])

                if num_games <= 0 or num_datasets % num_games != 0:
                    warn(f"gen {generation}: {num_datasets} dataset triples for {num_games} games. "
                         f"Treating every dataset as its own game, the test split may leak.")
                    num_games, augmentations = num_datasets, 1
                else:
                    augmentations = num_datasets // num_games

                # The split has to happen over GAMES, not over pooled positions. Splitting
                # positions puts a board in train and its own mirror/rotation in test, so
                # val_loss just tracks train loss and ModelCheckpoint(save_best_only) can
                # never detect overfitting.
                # one fixed draw per game, seeded by its generation, so a game below the base
                # test_percent is held out in every window and is never trained on
                game_draws = np.random.default_rng([int(generation), 0]).random(num_games)
                train_draws = (game_draws - self.test_percent) / max(1.0 - self.test_percent, 1e-12)
                is_test = game_draws < test_percent
                is_train = (game_draws >= self.test_percent) & (train_draws < train_percent)

                datasets = []
                for game_id in np.flatnonzero(is_test | is_train):
                    side = "test" if is_test[game_id] else "train"
                    for dataset_id in range(game_id * augmentations, (game_id + 1) * augmentations):
                        n = file[f"boards_{dataset_id}"].shape[0]
                        datasets.append((dataset_id, side, n))
                        rows[side] += n
                plan.append((file_path, generation, datasets))
                if self.new_positions is None:
                    self.new_positions = sum(n for _, side, n in datasets if side == "train") / augmentations

            train_percent = max(train_percent - self.train_decay, 0.0)
            test_percent = max(test_percent - self.test_decay, 0.0)
        return plan, rows

    def _allocate(self, rows):
        with h5.File(self.files[0], mode="r") as file:
            boards = file["boards_0"][:]
            policy_width = file["policies_0"].shape[1] * (2 if self.opponent_policy else 1)
            aux_width = int(np.prod(file["aux_heads_0"].shape[1:])) if self.aux_heads else 0
        state_shape = boards.shape[1:]
        if np.issubdtype(boards.dtype, np.integer) and boards.min() >= 0 and boards.max() <= 1:
            self.packed_shape = state_shape
            state_row = ((int(np.prod(state_shape)) + 7) // 8,)
            state_dtype = np.uint8
        else:
            state_row, state_dtype = state_shape, boards.dtype
        self.state_dtype = boards.dtype
        value_width = self.value_width + aux_width + (1 if self.moves_left_scale else 0)
        return {side: {"states": np.empty((n, *state_row), state_dtype),
                       "policies": np.empty((n, policy_width), np.float32),
                       "values": np.empty((n, value_width), np.float32),
                       "base": np.empty(n, np.float32)} for side, n in rows.items()}

    def _fill(self, plan, arrays):
        pos = {"train": 0, "test": 0}
        for file_path, generation, datasets in plan:
            with h5.File(file_path, mode="r") as file:
                for dataset_id, side, n in tqdm(datasets, desc=f"Collecting data from gen: {generation}",
                                                mininterval=2.0):
                    a, sl = arrays[side], slice(pos[side], pos[side] + n)
                    boards = file[f"boards_{dataset_id}"][:]
                    if self.packed_shape is not None:
                        if boards.min() < 0 or boards.max() > 1:
                            raise ValueError(f"gen {generation} boards_{dataset_id} is not 0/1, cannot bit-pack")
                        a["states"][sl] = np.packbits(boards.reshape(n, -1).astype(np.uint8), axis=1)
                    else:
                        a["states"][sl] = boards
                    game_policies = file[f"policies_{dataset_id}"][:]
                    if f"sample_weights_{dataset_id}" in file:
                        game_weights = file[f"sample_weights_{dataset_id}"][:]
                        if self.cheap_policy_scale != 1.0:
                            cheap = np.isclose(game_weights, self.cheap_target_weight)
                            game_policies[cheap] *= self.cheap_policy_scale
                    else:
                        game_weights = np.ones(n, np.float32)
                    a["base"][sl] = game_weights
                    width = game_policies.shape[1]
                    a["policies"][sl, :width] = game_policies
                    if self.opponent_policy:
                        a["policies"][sl, width:] = file[f"opponent_policies_{dataset_id}"][:]
                    col = self.value_width
                    a["values"][sl, :col] = file[f"values_{dataset_id}"][:]
                    if self.aux_heads:
                        aux = file[f"aux_heads_{dataset_id}"][:].reshape(n, -1)
                        a["values"][sl, col:col + aux.shape[1]] = aux
                        col += aux.shape[1]
                    if self.moves_left_scale:
                        a["values"][sl, col] = file[f"moves_left_{dataset_id}"][:].astype(np.float32) / self.moves_left_scale
                    pos[side] += n

    def split(self):
        print(f"Collecting data from {len(self.files)} generations!")
        plan, rows = self._plan()
        arrays = self._allocate(rows)
        self._fill(plan, arrays)
        train, test = arrays["train"], arrays["test"]
        self.train_states, self.train_policies, self.train_values = train["states"], train["policies"], train["values"]
        self.test_states, self.test_policies, self.test_values = test["states"], test["policies"], test["values"]
        train_base, test_base = train["base"], test["base"]
        del arrays, train, test

        if self.dedup_average:
            num_train, num_test = len(self.train_states), len(self.test_states)
            self.train_states, self.train_policies, self.train_values, train_counts = dedup_average(
                self.train_states, self.train_policies, self.train_values, train_base)
            self.test_states, self.test_policies, self.test_values, test_counts = dedup_average(
                self.test_states, self.test_policies, self.test_values, test_base)

            # sample weight = occurrence count, normalized to MEAN 1.0 per split side so
            # the effective learning rate stays where it was tuned. Normalizing per side
            # keeps train and val on the same objective, so ModelCheckpoint(val_loss)
            # still compares like with like
            self.train_weights = train_counts * (len(train_counts) / max(1.0, train_counts.sum()))
            self.test_weights = test_counts * (len(test_counts) / max(1.0, test_counts.sum()))

            removed = 1.0 - len(self.train_states) / max(1, num_train)
            print(f"Dedup: train {num_train} -> {len(self.train_states)} ({removed * 100:.1f}% removed), "
                  f"test {num_test} -> {len(self.test_states)}")
            if len(self.train_weights):
                print(f"Sample weights: mean 1.0, max {self.train_weights.max():.1f} "
                      f"(the most repeated position pulls {self.train_weights.max():.0f}x a unique one)")
        else:
            # no dedup -> every stored sample already carries its own frequency
            self.train_weights = train_base * (len(train_base) / max(1e-12, train_base.sum()))
            self.test_weights = test_base * (len(test_base) / max(1e-12, test_base.sum()))

        num_test = len(self.test_states)
        (self.test_states, self.test_policies, self.test_values, self.test_weights,
         num_seen) = drop_seen_test_states(self.train_states, self.test_states, self.test_policies,
                                           self.test_values, self.test_weights)
        print(f"Dropped test states also in train: {num_seen} of {num_test}")

        if self.max_sample_weight is not None and len(self.train_weights):
            num_before = len(self.train_states)
            self.train_states, self.train_policies, self.train_values, self.train_weights = split_heavy_samples(
                self.train_states, self.train_policies, self.train_values, self.train_weights,
                self.max_sample_weight)
            print(f"Split samples heavier than {self.max_sample_weight}: train {num_before} -> "
                  f"{len(self.train_states)}, max weight now {self.train_weights.max():.1f}")

        print("-" * 40)
        print(f"Train stats: Total states {len(self.train_values)}")
        print(f"Test stats: Total states {len(self.test_values)}")
        print("-" * 40)
        return ((self.train_states, self.train_policies, self.train_values, self.train_weights),
                (self.test_states, self.test_policies, self.test_values, self.test_weights))


class Dataloader(tf.keras.utils.PyDataset):
    def __init__(self, states, policies, values, batch_size, weights=None, aux_heads=False,
                 soft_policy_temperature=None, opponent_policy=False, value_width=1, input_dtype=None,
                 moves_left=False, packed_shape=None, state_dtype=None, steps=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        np.random.seed()
        self.steps = steps
        self.aux_heads = aux_heads
        self.moves_left = moves_left
        self.opponent_policy = opponent_policy
        self.value_width = value_width
        self.soft_policy_temperature = soft_policy_temperature
        self.states = np.asarray(states)
        self.policies = np.asarray(policies)
        self.values = np.asarray(values)
        self.packed_shape = packed_shape
        self.input_dtype = input_dtype or state_dtype or self.states.dtype
        # per-sample loss weights (occurrence counts after dedup). None -> uniform
        self.weights = (np.asarray(weights, dtype=np.float32) if weights is not None
                        else np.ones(len(states), dtype=np.float32))

        self.batch_size = batch_size
        self.num_samples = len(states)

        self.indexes = np.random.permutation(self.num_samples)

        self.on_epoch_end()

    def on_epoch_end(self):
        np.random.seed()
        if self.steps:
            self.batch_indexes = [*np.random.randint(0, self.num_samples, (self.steps, self.batch_size))]
            return
        self.indexes = np.random.permutation(self.num_samples)

        num_samples = len(self.indexes)
        if num_samples % self.batch_size == 0:
            self.batch_indexes = [*self.indexes.reshape((-1, self.batch_size,))]
        elif num_samples < self.batch_size:
            self.batch_indexes = [*self.indexes.reshape((-1, num_samples,))]
        else:
            remainder = num_samples % self.batch_size
            self.batch_indexes = [*self.indexes[:-remainder].reshape((-1, self.batch_size,)), self.indexes[-remainder:]]

    def __len__(self):
        return len(self.batch_indexes)

    def __getitem__(self, idx):
        batched_indexes = self.batch_indexes[idx]
        if self.packed_shape is not None:
            bits = np.unpackbits(self.states[batched_indexes], axis=1, count=int(np.prod(self.packed_shape)))
            states = bits.reshape(len(batched_indexes), *self.packed_shape).astype(self.input_dtype, copy=False)
        else:
            states = self.states[batched_indexes].astype(self.input_dtype, copy=False)
        policies = self.policies[batched_indexes]
        values = self.values[batched_indexes]
        weights = self.weights[batched_indexes]
        # (inputs, targets, sample_weights) - keras applies the weights inside the
        # compiled loss wrapper, the custom Loss classes need no change. The weight
        # structure mirrors the target structure: same weights for every head, in model output order
        opponent_policies = None
        if self.opponent_policy:
            policies, opponent_policies = np.split(policies, 2, axis=1)
        targets = [policies, values[:, :self.value_width]]
        if self.soft_policy_temperature is not None:
            soft = np.power(policies, 1.0 / self.soft_policy_temperature)
            targets.append(soft / np.maximum(soft.sum(axis=1, keepdims=True), 1e-12))
        if opponent_policies is not None:
            targets.append(opponent_policies)
        aux_end = values.shape[1] - 1 if self.moves_left else values.shape[1]
        if self.aux_heads:
            targets.append(values[:, self.value_width:aux_end])
        target_weights = [weights for _ in targets]
        if self.moves_left:
            moves_left = values[:, -1:]
            known = np.isfinite(moves_left[:, 0])
            targets.append(np.where(np.isfinite(moves_left), moves_left, 0.0).astype(np.float32))
            target_weights.append((weights * known).astype(np.float32))
        return states, tuple(targets), tuple(target_weights)


def Create_Dataset(folder_path,
                   num_previous_generations,
                   train_batch_size,
                   test_batch_size=None,
                   train_percent=1.0,
                   train_decay=0.75,
                   test_percent=0.1,
                   test_decay=0.75,
                   dedup_average=False,
                   max_sample_weight=None,
                   aux_heads=False,
                   soft_policy_temperature=None,
                   opponent_policy=False,
                   value_width=1,
                   input_dtype=None,
                   moves_left_scale=None,
                   cheap_policy_scale=1.0,
                   cheap_target_weight=0.25,
                   train_reuse=None):
    splitter = Create_Train_Test_Split(
        folder_path,
        num_previous_generations,
        train_percent,
        train_decay,
        test_percent,
        test_decay,
        dedup_average=dedup_average,
        max_sample_weight=max_sample_weight,
        aux_heads=aux_heads,
        opponent_policy=opponent_policy,
        value_width=value_width,
        moves_left_scale=moves_left_scale,
        cheap_policy_scale=cheap_policy_scale,
        cheap_target_weight=cheap_target_weight)
    ((train_states, train_policies, train_values, train_weights),
     (test_states, test_policies, test_values, test_weights)) = splitter.split()

    common = dict(aux_heads=aux_heads, soft_policy_temperature=soft_policy_temperature,
                  opponent_policy=opponent_policy, value_width=value_width, input_dtype=input_dtype,
                  moves_left=bool(moves_left_scale), packed_shape=splitter.packed_shape,
                  state_dtype=splitter.state_dtype)
    steps = None
    if train_reuse:
        steps = max(1, round(train_reuse * splitter.new_positions / train_batch_size))
        print(f"train_reuse {train_reuse}: {steps} steps of {train_batch_size} for "
              f"{splitter.new_positions:.0f} new positions, window of {len(train_states)} rows")
    train_dataloader = Dataloader(train_states, train_policies, train_values, train_batch_size,
                                  weights=train_weights, steps=steps, **common)
    test_dataloader = Dataloader(test_states, test_policies, test_values,
                                 train_batch_size if test_batch_size is None else test_batch_size,
                                 weights=test_weights, **common)
    return train_dataloader, test_dataloader
