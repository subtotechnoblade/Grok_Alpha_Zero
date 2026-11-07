"""Moves-left head targets, backup and search bonus. python -m unittest tests.test_moves_left"""
import multiprocessing as mp
import tempfile
import unittest

import h5py as h5
import numpy as np

from Gomoku import config as gc
from Gomoku.game import Gomoku
from MCTS import MCTS, _moves_left_bonus, moves_left_utility
from Quoridor import config as qc
from Quoridor.game import Quoridor
from Self_Play import Self_Play
from pipeline import Make_Dataset_File
from tests.fake_net import FakeSession

UTILITY = (np.float32(0.6), np.float32(0.004), np.float32(0.05))


def bonus(values, visits, moves, parent=-1.0):
    return _moves_left_bonus(np.asarray(values, np.float64), np.asarray(visits, np.int64),
                             np.asarray(moves, np.float64), np.float32(parent), *UTILITY)


class BonusTest(unittest.TestCase):
    def test_balanced_parent_gets_no_bonus(self):
        np.testing.assert_array_equal(bonus([5.0, -5.0], [10, 10], [100.0, 300.0]), 0.0)

    def test_losing_side_prefers_longer(self):
        b = bonus([-9.0, -9.0], [10, 10], [50.0, 250.0])
        self.assertGreater(b[1], 0.0)
        self.assertLess(b[0], 0.0)

    def test_winning_side_prefers_shorter(self):
        b = bonus([9.0, 9.0], [10, 10], [50.0, 250.0])
        self.assertGreater(b[0], 0.0)
        self.assertLess(b[1], 0.0)

    def test_ramp_and_cap(self):
        full = bonus([-10.0, -10.0], [10, 10], [0.0, 10000.0])
        np.testing.assert_allclose(full, [-0.05, 0.05], atol=1e-6)
        half = bonus([-8.0, -8.0], [10, 10], [0.0, 10000.0])
        np.testing.assert_allclose(half, [-0.025, 0.025], atol=1e-6)

    def test_compares_with_the_parent_prediction(self):
        b = bonus([-9.0], [10], [300.0], parent=6.0)
        self.assertGreater(b[0], 0.0)
        np.testing.assert_array_equal(bonus([-9.0], [10], [300.0]), 0.0)
        np.testing.assert_array_equal(bonus([-9.0], [10], [50.0], parent=6.0), 0.0)

    def test_unvisited_children_get_nothing(self):
        b = bonus([-9.0, 0.0], [10, 0], [50.0, 0.0])
        self.assertEqual(b[1], 0.0)

    def test_config_switch(self):
        self.assertIsNone(moves_left_utility({"moves_left_head": True}))
        self.assertIsNone(moves_left_utility({"moves_left_utility": True}))
        self.assertEqual(moves_left_utility({"moves_left_head": True, "moves_left_utility": True}), (0.6, 0.004, 0.05))


class CornerSession:
    """Black is always losing (value -0.9 when black moves, +0.9 when white does); a game with a black stone on
    A15 is predicted 40 plies from the end, any other 5."""

    def __init__(self, black_value=-0.9, corner_prior=None):
        self.black_value = black_value
        self.policy = np.full(225, 1.0 / 225, np.float32)
        if corner_prior is not None:
            self.policy[:] = (1.0 - 2 * corner_prior) / 223
            self.policy[:2] = corner_prior

    def run(self, output_names, input_feed, run_options=None):
        x = np.asarray(input_feed["inputs"], dtype=np.float32)
        n = x.shape[0]
        black_to_move = x[:, 0, 0, 3] > 0.5
        corner = np.where(black_to_move, x[:, 0, 0, 0], x[:, 0, 0, 1]) > 0.5
        outputs = {"policy": np.tile(self.policy, (n, 1)),
                   "value": np.where(black_to_move, self.black_value, -self.black_value).astype(np.float32)[:, None],
                   "moves_left": np.where(corner, 40.0, 5.0).astype(np.float32)[:, None]}
        return [outputs[name] for name in output_names]


def corner_visits(utility, black_value=-0.9, sims=900, corner_prior=None, fpu=0.0):
    np.random.seed(0)
    mcts = MCTS(Gomoku(), CornerSession(black_value, corner_prior), True, c_puct_init=2.0, fpu_reduction=fpu, tau=0.0,
                use_dirichlet=False, leaves_per_batch=1, track_moves_left=True,
                moves_left_utility=UTILITY if utility else None)
    _, probs = mcts.run(iteration_limit=sims, use_bar=False)
    by_action = {(int(p[0][0]), int(p[0][1])): p for p in probs}
    corner = by_action[(0, 0)][4] if (0, 0) in by_action else 0
    return corner, np.mean([p[4] for p in probs]), probs


class SearchTest(unittest.TestCase):
    def test_input_planes_match_the_session(self):
        state = Gomoku().get_input_state()
        self.assertEqual(state.shape, (15, 15, 4))
        self.assertEqual(state[0, 0, 3], 1)

    def test_backup_adds_a_ply_per_level(self):
        _, _, probs = corner_visits(False, sims=400)
        for p in probs:
            if p[4] > 0:
                expected = p[-1]
                corner = (int(p[0][0]), int(p[0][1])) == (0, 0)
                self.assertGreaterEqual(expected, 40.0 if corner else 5.0 - 1e-9)
                self.assertLess(expected, 40.0 + 10.0)

    def test_losing_side_spends_visits_on_the_longer_line(self):
        off, _, _ = corner_visits(False)
        on, mean_on, _ = corner_visits(True)
        self.assertGreaterEqual(on, 2 * off)
        self.assertGreaterEqual(on, 2 * mean_on)

    def pick(self, utility, value, moves):
        mcts = MCTS(Gomoku(), CornerSession(corner_prior=0.4999), True, c_puct_init=2.0, fpu_reduction=0.2,
                    use_dirichlet=False, leaves_per_batch=1, track_moves_left=True,
                    moves_left_utility=UTILITY if utility else None)
        mcts.run(iteration_limit=2, use_bar=False, exact=True)
        root = mcts.root
        self.assertEqual(len(root.children), 2)
        size = len(root.child_visits)
        root.child_prob_priors = np.zeros(size, np.float32)
        root.child_prob_priors[:2] = 0.5
        root.child_visits = np.zeros(size, np.int64)
        root.child_visits[:2] = 100
        root.child_values = np.zeros(size, np.float64)
        root.child_values[:2] = 100 * value
        root.child_moves_left = np.zeros(size, np.float64)
        root.child_moves_left[:2] = [100 * moves[0], 100 * moves[1]]
        root.moves_left = 6.0
        root.visits = 200
        node = mcts._PUCT_select()
        return root.children.index(node)

    def test_selection_winning_side_takes_the_shorter_line(self):
        self.assertEqual(self.pick(False, 0.9, (40.0, 5.0)), 0)
        self.assertEqual(self.pick(True, 0.9, (40.0, 5.0)), 1)

    def test_selection_losing_side_takes_the_longer_line(self):
        self.assertEqual(self.pick(False, -0.9, (5.0, 40.0)), 0)
        self.assertEqual(self.pick(True, -0.9, (5.0, 40.0)), 1)

    def test_selection_balanced_ignores_length(self):
        self.assertEqual(self.pick(True, 0.2, (40.0, 5.0)), 0)
        self.assertEqual(self.pick(True, -0.2, (5.0, 40.0)), 0)

    def test_off_means_no_moves_left_column(self):
        mcts = MCTS(Gomoku(), CornerSession(), True, use_dirichlet=False, leaves_per_batch=1)
        _, probs = mcts.run(iteration_limit=50, use_bar=False)
        self.assertEqual(len(probs[0]), 8)

    def test_utility_needs_tracking(self):
        with self.assertRaises(ValueError):
            MCTS(Gomoku(), CornerSession(), True, moves_left_utility=UTILITY)


SETTINGS = dict(MCTS_iteration_limit=96, cheap_sims=24, leaves_per_batch=4, max_actions=60, full_search_prob=0.25,
                escalate_policy=True, escalate_value=False, cheap_policy_targets=True, cheap_target_weight=0.25,
                wdl_head=True, aux_heads=True, opponent_policy=True, num_explore_actions_first=2,
                num_explore_actions_second=2, moves_left_head=True)


def play(n, game_class=Quoridor, config=qc, **overrides):
    folder = tempfile.mkdtemp()
    Make_Dataset_File(folder)
    tc = config.train_config.replace(**{**SETTINGS, **overrides})
    session = FakeSession(game_class().get_input_state().shape, game_class().policy_shape[0], seed=0, scale=0.002)
    np.random.seed(0)
    for _ in range(n):
        Self_Play(game_class(), session, config.build_config, tc, mp.Lock(), folder, 1).play()
    with h5.File(f"{folder}/Self_Play_Data.h5") as f:
        return {k: f[k][:] for k in f if k.startswith(("moves_left_", "boards_"))}, int(f.attrs["next_dataset"])


class SelfPlayTargetTest(unittest.TestCase):
    def test_targets_count_down_to_the_end(self):
        data, n = play(2, Gomoku, gc, moves_left_utility=True, max_actions=225, opening_positions=[])
        finished = 0
        for i in range(n):
            moves = data[f"moves_left_{i}"]
            self.assertEqual(len(moves), len(data[f"boards_{i}"]))
            if np.isnan(moves).all():
                continue
            finished += 1
            self.assertTrue(np.isfinite(moves).all())
            self.assertTrue((np.diff(moves) < 0).all())
            self.assertGreaterEqual(moves.min(), 1.0)
            np.testing.assert_array_equal(moves, np.round(moves))
        self.assertGreater(finished, 0)
        np.testing.assert_array_equal(data["moves_left_0"], data["moves_left_1"])

    def test_capped_games_are_masked(self):
        data, n = play(1, max_actions=6)
        for i in range(n):
            self.assertTrue(np.isnan(data[f"moves_left_{i}"]).all())


class CheapPolicyScaleTest(unittest.TestCase):
    def test_only_cheap_policy_targets_are_scaled(self):
        import os
        from Dataloader import Create_Train_Test_Split
        folder = tempfile.mkdtemp()
        gen = os.path.join(folder, "1")
        os.makedirs(gen)
        Make_Dataset_File(gen)
        tc = qc.train_config.replace(**{**SETTINGS, "cheap_policy_targets": True})
        session = FakeSession(Quoridor().get_input_state().shape, Quoridor().policy_shape[0], seed=0, scale=0.002)
        np.random.seed(0)
        for _ in range(3):
            Self_Play(Quoridor(), session, qc.build_config, tc, mp.Lock(), gen, 1).play()
        splits = {}
        for scale in (1.0, 0.0):
            (train, _) = Create_Train_Test_Split(folder, 4, test_percent=0.0, value_width=3, aux_heads=True,
                                                 opponent_policy=True, cheap_policy_scale=scale).split()
            splits[scale] = train
        policies_on, values_on, weights_on = np.array(splits[1.0][1]), np.array(splits[1.0][2]), splits[1.0][3]
        policies_off, values_off, weights_off = np.array(splits[0.0][1]), np.array(splits[0.0][2]), splits[0.0][3]
        half = policies_on.shape[1] // 2
        main_on, main_off = policies_on[:, :half].sum(1), policies_off[:, :half].sum(1)
        self.assertTrue(np.any(main_off == 0.0))
        self.assertTrue(np.any(main_off > 0.99))
        np.testing.assert_allclose(main_on, 1.0, atol=1e-4)
        np.testing.assert_array_equal(policies_on[:, half:], policies_off[:, half:])
        np.testing.assert_array_equal(values_on, values_off)
        np.testing.assert_array_equal(weights_on, weights_off)


class DataloaderMaskTest(unittest.TestCase):
    def test_unknown_lengths_get_zero_weight(self):
        from Dataloader import Dataloader
        states = [np.zeros((15, 15, 4), np.uint8)] * 4
        policies = [np.full(225, 1 / 225, np.float32)] * 4
        values = [np.array([1, 0, 0, 0.5, 0.5, v], np.float32) for v in (0.4, np.nan, 0.2, np.nan)]
        loader = Dataloader(states, policies, values, 4, aux_heads=True, value_width=3, moves_left=True)
        _, targets, weights = loader[0]
        order = loader.batch_indexes[0]
        self.assertEqual(targets[1].shape, (4, 3))
        self.assertEqual(targets[2].shape, (4, 2))
        self.assertTrue(np.isfinite(targets[-1]).all())
        expected = np.array([1.0, 0.0, 1.0, 0.0])[order]
        np.testing.assert_array_equal(weights[-1], expected)
        np.testing.assert_array_equal(weights[0], 1.0)


if __name__ == "__main__":
    unittest.main()
