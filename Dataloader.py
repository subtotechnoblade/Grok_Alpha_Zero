import hashlib
from pathlib import Path
from warnings import warn
import h5py as h5
import numpy as np
from numba import njit

from glob import glob
from tqdm import tqdm

import tensorflow as tf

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
    if len(states) == 0:
        return list(states), list(policies), list(values), np.ones(0, dtype=np.float32)

    states = np.asarray(states)
    policies = np.asarray(policies, dtype=np.float64)  # float64: groups reach 100s of members
    values = np.asarray(values, dtype=np.float64).reshape(len(states), -1)

    flat = states.reshape(len(states), -1)
    uniq, inverse = np.unique(flat, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    weights = (np.ones(len(states)) if sample_weights is None
               else np.asarray(sample_weights, dtype=np.float64).reshape(-1))
    counts = np.bincount(inverse, weights=weights, minlength=len(uniq))

    policy_means = np.zeros((len(uniq), policies.shape[1]))
    value_means = np.zeros((len(uniq), values.shape[1]))
    with np.errstate(under="ignore"):
        np.add.at(policy_means, inverse, policies * weights[:, None])
        np.add.at(value_means, inverse, values * weights[:, None])
        policy_means /= np.maximum(counts, 1e-12)[:, None]
        value_means /= np.maximum(counts, 1e-12)[:, None]
    # a mean of normalized distributions is still normalized, no renorm needed

    # return lists of per-sample arrays, exactly the shape split() accumulates
    with np.errstate(under="ignore"):
        return (list(uniq.reshape(-1, *states.shape[1:])),
                list(policy_means.astype(np.float32)),
                list(value_means.astype(np.float32)),
                counts.astype(np.float32))



def drop_seen_test_states(train_states, test_states, test_policies, test_values, test_weights):
    """Remove every test state that is byte-identical to some train state. The game-id split
    keeps a game and its augmentations together, but other games still reach the same boards
    (openings, symmetric copies of whole games). Test weights are renormalized to mean 1."""
    seen = {hashlib.blake2b(np.ascontiguousarray(s).tobytes(), digest_size=16).digest() for s in train_states}
    keep = np.array([hashlib.blake2b(np.ascontiguousarray(s).tobytes(), digest_size=16).digest() not in seen
                     for s in test_states], dtype=bool)
    test_weights = np.asarray(test_weights, dtype=np.float32)[keep]
    if len(test_weights):
        test_weights *= len(test_weights) / test_weights.sum()
    index = np.flatnonzero(keep)
    return ([test_states[i] for i in index], [test_policies[i] for i in index],
            [test_values[i] for i in index], test_weights, int((~keep).sum()))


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
    return ([states[i] for i in index], [policies[i] for i in index], [values[i] for i in index],
            split_weights.astype(np.float32))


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


    def split(self):
        print(f"Collecting data from {len(self.files)} generations!")
        self.train_states, self.train_policies, self.train_values = [], [], []
        self.test_states, self.test_policies, self.test_values = [], [], []
        train_base, test_base = [], []

        train_percent = self.train_percent
        test_percent = self.test_percent

        total_games = 0

        for file_path in self.files:
            with h5.File(file_path, mode="r") as file:
                generation = Path(file_path).parent.name  # separator agnostic, os.path.join
                # gives backslashes on windows and split("/") silently returned the whole path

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

                test_game_ids = set(np.flatnonzero(game_draws < test_percent).tolist())
                train_game_ids = set(np.flatnonzero((game_draws >= self.test_percent)
                                                    & (train_draws < train_percent)).tolist())

                for game_id in tqdm(range(num_games), desc=f"Collecting data from gen: {generation}"):
                    is_test = game_id in test_game_ids
                    if not is_test and game_id not in train_game_ids:
                        continue  # dropped by train_percent / test_percent for this generation

                    first_dataset_id = game_id * augmentations

                    if is_test:
                        states, policies, values = self.test_states, self.test_policies, self.test_values
                        base = test_base
                    else:
                        states, policies, values = self.train_states, self.train_policies, self.train_values
                        base = train_base

                    # every augmentation of a game follows that game into the same split
                    for dataset_id in range(first_dataset_id, first_dataset_id + augmentations):
                        game_boards = file[f"boards_{dataset_id}"]
                        states += list(game_boards)
                        game_policies = file[f"policies_{dataset_id}"][:]
                        if f"sample_weights_{dataset_id}" in file:
                            game_weights = file[f"sample_weights_{dataset_id}"][:]
                            base += list(game_weights)
                            if self.cheap_policy_scale != 1.0:
                                cheap = np.isclose(game_weights, self.cheap_target_weight)
                                game_policies[cheap] *= self.cheap_policy_scale
                        else:
                            base += [1.0] * len(game_boards)
                        if self.opponent_policy:
                            policies += list(np.concatenate([game_policies,
                                                             file[f"opponent_policies_{dataset_id}"][:]], axis=1))
                        else:
                            policies += list(game_policies)
                        game_values = [file[f"values_{dataset_id}"][:]]
                        if self.aux_heads:
                            game_values.append(file[f"aux_heads_{dataset_id}"][:].reshape(len(game_values[0]), -1))
                        if self.moves_left_scale:
                            game_values.append(file[f"moves_left_{dataset_id}"][:].reshape(-1, 1).astype(np.float32)
                                               / self.moves_left_scale)
                        values += list(np.concatenate(game_values, axis=1))

                    total_games += 1

            # no shuffle here on purpose, Dataloader.on_epoch_end reshuffles every epoch
            train_percent -= self.train_decay
            test_percent -= self.test_decay

            train_percent = max(train_percent, 0.0)
            test_percent = max(test_percent, 0.0)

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
            train_base, test_base = np.asarray(train_base, np.float32), np.asarray(test_base, np.float32)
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
        # print(f"Total Games: {total_games}")
        print(f"Train stats: Total states {len(self.train_values)}")
        print(f"Test stats: Total states {len(self.test_values)}")
        print("-" * 40)
        return ((self.train_states, self.train_policies, self.train_values, self.train_weights),
                (self.test_states, self.test_policies, self.test_values, self.test_weights))


class Dataloader(tf.keras.utils.PyDataset):
    def __init__(self, states, policies, values, batch_size, weights=None, aux_heads=False,
                 soft_policy_temperature=None, opponent_policy=False, value_width=1, input_dtype=None,
                 moves_left=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        np.random.seed()
        self.aux_heads = aux_heads
        self.moves_left = moves_left
        self.opponent_policy = opponent_policy
        self.value_width = value_width
        self.input_dtype = input_dtype
        self.soft_policy_temperature = soft_policy_temperature
        self.states = states
        self.policies = policies
        self.values = values
        # per-sample loss weights (occurrence counts after dedup). None -> uniform
        self.weights = (np.asarray(weights, dtype=np.float32) if weights is not None
                        else np.ones(len(states), dtype=np.float32))

        self.batch_size = batch_size
        self.num_samples = len(states)

        self.indexes = np.random.permutation(self.num_samples)

        self.on_epoch_end()

    def on_epoch_end(self):
        np.random.seed()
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
        len_batched_indexes = len(batched_indexes)
        states = np.zeros((len_batched_indexes, *self.states[0].shape), dtype=self.input_dtype or self.states[0].dtype)
        policies = np.zeros((len_batched_indexes, *self.policies[0].shape), dtype=self.policies[0].dtype)
        values = np.zeros((len_batched_indexes, *self.values[0].shape), dtype=self.values[0].dtype)

        for i, batched_index in enumerate(batched_indexes):
            states[i] = self.states[batched_index]
            policies[i] = self.policies[batched_index]
            values[i] = self.values[batched_index]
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
                   cheap_target_weight=0.25):
    ((train_states, train_policies, train_values, train_weights),
     (test_states, test_policies, test_values, test_weights)) = Create_Train_Test_Split(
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
        cheap_target_weight=cheap_target_weight).split()

    train_dataloader = Dataloader(train_states, train_policies, train_values, train_batch_size,
                                  weights=train_weights, aux_heads=aux_heads,
                                  soft_policy_temperature=soft_policy_temperature,
                                  opponent_policy=opponent_policy,
                                  value_width=value_width,
                                  input_dtype=input_dtype,
                                  moves_left=bool(moves_left_scale))
    test_dataloader = Dataloader(test_states, test_policies, test_values,
                                 train_batch_size if test_batch_size is None else test_batch_size,
                                 weights=test_weights, aux_heads=aux_heads,
                                 soft_policy_temperature=soft_policy_temperature,
                                 opponent_policy=opponent_policy,
                                  value_width=value_width,
                                  input_dtype=input_dtype,
                                  moves_left=bool(moves_left_scale))
    return train_dataloader, test_dataloader

if __name__ == "__main__":
    import time
    parent_path = "Gomoku/Grok_Zero_Train"
    split = Create_Train_Test_Split(parent_path, 3)
    ((train_state, train_policies, train_values, train_weights),
     (test_states, test_policies, test_values, test_weights)) = split.split()

    # board1 = np.zeros((6, 7), dtype=np.uint64)
    # board2 = np.zeros((6, 7), dtype=np.uint64)
    # board2[0][0] = 1
    # print(board1)
    # print(board2)
    #
    # boards = np.stack([board1 for _ in range(10)], 0)
    # s = time.time()
    # for _ in range(1000):
    #     board_hash(boards)
    # print(time.time() - s)

    # print(h1, h2)
    # print(h1 == h2)

    # train_state = np.array(train_state)

    # data_loader = Dataloader(train_state, train_policies, train_values, 1)
    # for batched_states, (batched_policies, batched_values) in data_loader:
    #     print(batched_states[:, :, :, 1])
    #     print(batched_policies[0].reshape((3, 3)))
    #     raise ValueError
    #     if np.sum(batched_states[:, :, :, 1] * batched_policies[0].reshape((3, 3))) != 0:
    #         print(batched_states[:, :, :, 1])
    #         print(batched_policies[0].reshape((3, 3)))
    #         print(batched_values)
    #         raise ValueError("Sth went wrong")