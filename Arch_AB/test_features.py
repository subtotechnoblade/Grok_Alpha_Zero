"""python -m unittest Arch_AB.test_features"""
import time
import unittest

import numpy as np

from Arch_AB.features import wall_planes, _wall_planes
from Quoridor.game import Quoridor, _dist_map, _input_state


def random_positions(seed, games=30, max_plies=80):
    rng = np.random.default_rng(seed)
    for _ in range(games):
        game = Quoridor()
        for _ in range(max_plies):
            legal = game.get_legal_actions()
            walls = legal[legal[:, 0] > 0]
            pool = walls if len(walls) and rng.random() < 0.4 else legal[legal[:, 0] == 0]
            game.do_action(pool[rng.integers(len(pool))])
            if game.check_win() != -2:
                break
            yield game


def brute_force(state):
    n = state.shape[0]
    H, V = state[:, :, 2].copy(), state[:, :, 3].copy()
    me = tuple(np.argwhere(state[:, :, 0])[0])
    them = tuple(np.argwhere(state[:, :, 1])[0])
    base_me, base_them = _dist_map(H, V, 0, n)[me], _dist_map(H, V, n - 1, n)[them]
    out = np.zeros((n, n, 6), dtype=np.int8)
    probe = Quoridor()
    for t, plane in ((1, H), (2, V)):
        for gr in range(n - 1):
            for gc in range(n - 1):
                if H[gr, gc] or V[gr, gc]:
                    continue
                if t == 1 and ((gc > 0 and H[gr, gc - 1]) or (gc < n - 2 and H[gr, gc + 1])):
                    continue
                if t == 2 and ((gr > 0 and V[gr - 1, gc]) or (gr < n - 2 and V[gr + 1, gc])):
                    continue
                plane[gr, gc] = 1
                d_me, d_them = _dist_map(H, V, 0, n)[me], _dist_map(H, V, n - 1, n)[them]
                plane[gr, gc] = 0
                if d_me < 0 or d_them < 0:
                    continue
                out[gr, gc, t - 1] = 1
                out[gr, gc, 1 + t] = d_me - base_me
                out[gr, gc, 3 + t] = d_them - base_them
    del probe
    return out


class TestWallPlanes(unittest.TestCase):
    def test_matches_brute_force(self):
        checked = 0
        for game in random_positions(0):
            state = game.get_input_state()
            np.testing.assert_array_equal(_wall_planes(state), brute_force(state))
            checked += 1
        self.assertGreater(checked, 300)

    def test_legal_planes_match_game(self):
        for game in random_positions(1):
            if game.walls_left(game.next_player) == 0:
                continue
            state = game.get_input_state()
            planes = _wall_planes(state)
            flip = game.next_player == 1
            n = state.shape[0]
            expected = set()
            for t, r, c in game.get_legal_actions():
                if t > 0:
                    expected.add((int(t), n - 2 - int(r) if flip else int(r), int(c)))
            got = {(t, gr, gc) for t in (1, 2) for gr, gc in zip(*np.nonzero(planes[:, :, t - 1]))}
            self.assertEqual(got, expected)

    def test_batch_and_speed(self):
        states = np.array([g.get_input_state() for g in random_positions(2)])
        batch = wall_planes(states)
        np.testing.assert_array_equal(batch[5], _wall_planes(states[5]))
        _input_state(Quoridor().board, -1)
        s = time.perf_counter()
        for st in states:
            _wall_planes(st)
        per_wall = (time.perf_counter() - s) / len(states)
        board = Quoridor().board
        s = time.perf_counter()
        for _ in range(len(states)):
            _input_state(board, -1)
        per_input = (time.perf_counter() - s) / len(states)
        print(f"\nwall planes {per_wall * 1e6:.1f} us/position, input state {per_input * 1e6:.1f} us/position")


if __name__ == "__main__":
    unittest.main()
