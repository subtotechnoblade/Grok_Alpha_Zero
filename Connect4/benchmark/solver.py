"""Exact Connect 4 solver, win / draw / loss only.

Bitboard negamax with alpha-beta, a transposition table, forced-move detection and threat-count move ordering.
Bit index = col * 7 + row, row 0 at the bottom, bit 6 of each column is a spare sentinel.

    Solver().classify(board, player) -> per-column sign for the player to move: +1 win, 0 draw, -1 loss, 999 illegal
"""
import numpy as np
from numba import njit

W, H = 7, 6
CELLS = W * H
ILLEGAL = 999
U = np.uint64
ZERO, ONE = U(0), U(1)
BOTTOM_MASK = U(sum(1 << (c * (H + 1)) for c in range(W)))
BOARD_MASK = U(int(BOTTOM_MASK) * ((1 << H) - 1))
COLUMN = np.array([((1 << H) - 1) << (c * (H + 1)) for c in range(W)], dtype=np.uint64)
ORDER = np.array([3, 2, 4, 1, 5, 0, 6], dtype=np.int64)
MIN_SCORE = -(CELLS // 2) + 3
MAX_SCORE = (CELLS + 1) // 2 - 3
TT_SIZE = 1 << 23


@njit
def _line(position, s):
    p = (position << s) & (position << (s + s))
    r = p & (position << (s + s + s))
    r |= p & (position >> s)
    p = (position >> s) & (position >> (s + s))
    r |= p & (position << s)
    r |= p & (position >> (s + s + s))
    return r


@njit
def _winning(position, mask):
    r = (position << U(1)) & (position << U(2)) & (position << U(3))
    r |= _line(position, U(H + 1))
    r |= _line(position, U(H))
    r |= _line(position, U(H + 2))
    return r & (BOARD_MASK ^ mask)


@njit
def _popcount(m):
    c = 0
    while m != ZERO:
        m &= m - ONE
        c += 1
    return c


@njit
def _negamax(position, mask, moves, alpha, beta, tt, cand, cand_score, counter):
    counter[0] += 1
    possible = (mask + BOTTOM_MASK) & BOARD_MASK
    opponent_wins = _winning(position ^ mask, mask)
    forced = possible & opponent_wins
    if forced != ZERO:
        if (forced & (forced - ONE)) != ZERO:
            return -((CELLS - moves) // 2)
        possible = forced
    possible &= ~(opponent_wins >> ONE)
    if possible == ZERO:
        return -((CELLS - moves) // 2)
    if moves >= CELLS - 2:
        return 0

    low = -((CELLS - 2 - moves) // 2)
    if alpha < low:
        alpha = low
        if alpha >= beta:
            return alpha
    high = (CELLS - 1 - moves) // 2
    if beta > high:
        beta = high
        if alpha >= beta:
            return beta

    key = position + mask
    idx = np.int64(key % U(tt.shape[0]))
    entry = tt[idx]
    stored = np.int64(entry & U(255)) if (entry >> U(8)) == key else 0
    if stored != 0:
        if stored > MAX_SCORE - MIN_SCORE + 1:
            low = stored + 2 * MIN_SCORE - MAX_SCORE - 2
            if alpha < low:
                alpha = low
                if alpha >= beta:
                    return alpha
        else:
            high = stored + MIN_SCORE - 1
            if beta > high:
                beta = high
                if alpha >= beta:
                    return beta

    n = 0
    for i in range(W):
        move = possible & COLUMN[ORDER[i]]
        if move != ZERO:
            score = _popcount(_winning(position | move, mask))
            j = n
            while j > 0 and cand_score[moves, j - 1] < score:
                cand[moves, j] = cand[moves, j - 1]
                cand_score[moves, j] = cand_score[moves, j - 1]
                j -= 1
            cand[moves, j] = move
            cand_score[moves, j] = score
            n += 1

    for i in range(n):
        move = cand[moves, i]
        score = -_negamax(position ^ mask, mask | move, moves + 1, -beta, -alpha, tt, cand, cand_score, counter)
        if score >= beta:
            tt[idx] = (key << U(8)) | U(score + MAX_SCORE - 2 * MIN_SCORE + 2)
            return score
        if score > alpha:
            alpha = score

    if alpha - MIN_SCORE + 1 > 0:
        tt[idx] = (key << U(8)) | U(alpha - MIN_SCORE + 1)
    return alpha


@njit
def _sign(position, mask, moves, tt, cand, cand_score, counter):
    if moves == CELLS:
        return 0
    if (_winning(position, mask) & (mask + BOTTOM_MASK) & BOARD_MASK) != ZERO:
        return 1
    if _negamax(position, mask, moves, -1, 0, tt, cand, cand_score, counter) < 0:
        return -1
    if _negamax(position, mask, moves, 0, 1, tt, cand, cand_score, counter) > 0:
        return 1
    return 0


@njit
def _classify(position, mask, moves, tt, cand, cand_score, counter):
    signs = np.full(W, ILLEGAL, dtype=np.int64)
    possible = (mask + BOTTOM_MASK) & BOARD_MASK
    wins = _winning(position, mask)
    for col in range(W):
        move = possible & COLUMN[col]
        if move == ZERO:
            continue
        if (move & wins) != ZERO:
            signs[col] = 1
        elif moves + 1 == CELLS:
            signs[col] = 0
        else:
            signs[col] = -_sign(position ^ mask, mask | move, moves + 1, tt, cand, cand_score, counter)
    return signs


def board_to_bits(board, player):
    """board[y][x] with y = 0 at the top, player = the side to move. Returns (mover's stones, all stones, stones played)."""
    position = mask = moves = 0
    for x in range(W):
        for y in range(H):
            v = board[y][x]
            if v != 0:
                bit = 1 << (x * (H + 1) + (H - 1 - y))
                mask |= bit
                moves += 1
                if v == player:
                    position |= bit
    return position, mask, moves


def moves_to_bits(moves):
    """Columns played from the empty board, first player first."""
    position = mask = 0
    for col in moves:
        move = (mask + (1 << (col * (H + 1)))) & (((1 << H) - 1) << (col * (H + 1)))
        if not move:
            raise ValueError(f"column {col} is full in {list(moves)}")
        position ^= mask
        mask |= move
    return position, mask, len(moves)


def mirror_bits(bits):
    out = 0
    for col in range(W):
        out |= ((bits >> (col * (H + 1))) & ((1 << (H + 1)) - 1)) << ((W - 1 - col) * (H + 1))
    return out


def canonical_key(position, mask):
    """Same for a position and its left-right mirror."""
    return min(position + mask, mirror_bits(position) + mirror_bits(mask))


def prime_below(n):
    while any(n % d == 0 for d in range(2, int(n ** 0.5) + 1)):
        n -= 1
    return n


def create_shared_table(entries):
    """A table several solver processes can use at once. Each entry is one 64-bit word, so a write is never half seen."""
    from multiprocessing.shared_memory import SharedMemory
    entries = prime_below(entries)
    shm = SharedMemory(create=True, size=entries * 8)
    np.ndarray((entries,), dtype=np.uint64, buffer=shm.buf)[:] = 0
    return shm, entries


class Solver:
    def __init__(self, entries=TT_SIZE, shared=None):
        if shared is None:
            self.tt = np.zeros(prime_below(entries), dtype=np.uint64)
        else:
            from multiprocessing.shared_memory import SharedMemory
            self._shm = SharedMemory(name=shared[0])
            self.tt = np.ndarray((shared[1],), dtype=np.uint64, buffer=self._shm.buf)
        self.cand = np.zeros((CELLS + 1, W), dtype=np.uint64)
        self.cand_score = np.zeros((CELLS + 1, W), dtype=np.int64)
        self.counter = np.zeros(1, dtype=np.int64)

    def reset(self):
        self.tt[:] = 0

    def _args(self):
        return self.tt, self.cand, self.cand_score, self.counter

    def sign_bits(self, position, mask, moves):
        return int(_sign(U(position), U(mask), moves, *self._args()))

    def classify_bits(self, position, mask, moves):
        return _classify(U(position), U(mask), moves, *self._args())

    def sign(self, board, player):
        return self.sign_bits(*board_to_bits(board, player))

    def classify(self, board, player):
        return self.classify_bits(*board_to_bits(board, player))
