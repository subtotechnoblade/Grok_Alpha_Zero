"""Wall-impact planes for Quoridor, computed from the canonical (9, 9, 14) input state.

Extra planes, indexed by wall groove (gr, gc):
    0 H wall legal, 1 V wall legal,
    2 H wall: my shortest-path increase, 3 V wall: my increase,
    4 H wall: their increase, 5 V wall: their increase.
"""
import numpy as np
from numba import njit, prange

from Quoridor.game import _dist_map, _mark_path, _wall_fits

NUM_WALL_PLANES = 6


@njit(cache=True)
def _wall_planes(state):
    n = state.shape[0]
    out = np.zeros((n, n, NUM_WALL_PLANES), dtype=np.int8)
    H = np.zeros((n, n), dtype=np.int8)
    V = np.zeros((n, n), dtype=np.int8)
    mr = mc = tr = tc = 0
    for r in range(n):
        for c in range(n):
            H[r, c] = state[r, c, 2]
            V[r, c] = state[r, c, 3]
            if state[r, c, 0]:
                mr, mc = r, c
            if state[r, c, 1]:
                tr, tc = r, c

    my_map = _dist_map(H, V, 0, n)
    their_map = _dist_map(H, V, n - 1, n)
    my_base, their_base = my_map[mr, mc], their_map[tr, tc]
    my_vert = np.zeros((n, n), dtype=np.bool_)
    my_horiz = np.zeros((n, n), dtype=np.bool_)
    their_vert = np.zeros((n, n), dtype=np.bool_)
    their_horiz = np.zeros((n, n), dtype=np.bool_)
    _mark_path(H, V, my_map, mr, mc, n, my_vert, my_horiz)
    _mark_path(H, V, their_map, tr, tc, n, their_vert, their_horiz)

    for t in (1, 2):
        plane = H if t == 1 else V
        for gr in range(n - 1):
            for gc in range(n - 1):
                if not _wall_fits(H, V, t, gr, gc, n):
                    continue
                if t == 1:
                    cuts_me = my_vert[gr, gc] or my_vert[gr, gc + 1]
                    cuts_them = their_vert[gr, gc] or their_vert[gr, gc + 1]
                else:
                    cuts_me = my_horiz[gr, gc] or my_horiz[gr + 1, gc]
                    cuts_them = their_horiz[gr, gc] or their_horiz[gr + 1, gc]
                my_delta = 0
                their_delta = 0
                if cuts_me or cuts_them:
                    plane[gr, gc] = 1
                    if cuts_me:
                        d = _dist_map(H, V, 0, n)[mr, mc]
                        my_delta = -1 if d < 0 else d - my_base
                    if cuts_them and my_delta >= 0:
                        d = _dist_map(H, V, n - 1, n)[tr, tc]
                        their_delta = -1 if d < 0 else d - their_base
                    plane[gr, gc] = 0
                    if my_delta < 0 or their_delta < 0:
                        continue
                out[gr, gc, t - 1] = 1
                out[gr, gc, 1 + t] = min(my_delta, 127)
                out[gr, gc, 3 + t] = min(their_delta, 127)
    return out


@njit(cache=True, parallel=True)
def wall_planes(states):
    out = np.zeros((states.shape[0], states.shape[1], states.shape[2], NUM_WALL_PLANES), dtype=np.int8)
    for i in prange(states.shape[0]):
        out[i] = _wall_planes(states[i])
    return out


def with_wall_planes(states):
    return np.concatenate([states, wall_planes(states)], axis=-1)
