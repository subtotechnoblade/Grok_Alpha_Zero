import os
import time

from collections import deque
import numpy as np

np.seterr(all='raise')
import numba as nb
from numba import njit
from numba.extending import is_jitted

from Session_Cache import Cache_Wrapper
from tqdm import tqdm
from warnings import warn

import onnxruntime as rt
from Client_Server import Parallelized_Session, session_input_dtypes


def moves_left_utility(train_config):
    """(threshold, slope, max) for MCTS's moves_left_utility, or None when the config leaves it off."""
    if not (train_config.get("moves_left_head", False) and train_config.get("moves_left_utility", False)):
        return None
    return (float(train_config.get("moves_left_threshold", 0.6)), float(train_config.get("moves_left_slope", 0.004)),
            float(train_config.get("moves_left_max", 0.05)))


@njit("float32[:](float64[:], int64[:], float64[:], float32, float32, float32, float32)", cache=True, fastmath=True)
def _moves_left_bonus(child_values, child_visits, child_moves_left, parent_moves_left, threshold, slope, cap):
    """Q bonus per child: zero until |parent Q| passes threshold, then the side ahead prefers children with fewer
    expected plies left and the side behind more, ramping to full strength at |Q| = 1 and clipped to +-cap.
    A child is compared with the network's prediction at the parent less one ply; a negative parent_moves_left
    (unknown) compares with the visit-weighted mean of the children instead."""
    bonus = np.zeros(len(child_visits), dtype=np.float32)
    total = 0
    value_sum = 0.0
    moves_sum = 0.0
    for i in range(len(child_visits)):
        total += child_visits[i]
        value_sum += child_values[i]
        moves_sum += child_moves_left[i]
    if total == 0:
        return bonus
    q = value_sum / total
    strength = (abs(q) - threshold) / (1.0 - threshold)
    if strength <= 0.0:
        return bonus
    direction = -strength if q > 0.0 else strength
    parent_moves = parent_moves_left - 1.0 if parent_moves_left >= 0.0 else moves_sum / total
    for i in range(len(child_visits)):
        if child_visits[i] > 0:
            delta = slope * (child_moves_left[i] / child_visits[i] - parent_moves)
            bonus[i] = direction * min(max(delta, -cap), cap)
    return bonus


@njit(cache=True)
def _copy_flat(dst, src):
    # an element loop, numba's N-d slice assignment measured ~10x slower
    for i in range(src.size):
        dst[i] = src[i]


class Node:
    __slots__ = "child_id", "board", "action_history", "history_array", "current_player", "children", "child_legal_actions", "child_visits", "child_values", "child_draws", "child_moves_left", "moves_left", "child_prob_priors", "is_terminal", "parent", "child_inflight", "inflight_total"

    def __init__(self,
                 child_id: int,
                 board: np.array,
                 action_history: np.array,
                 current_player: int,
                 child_legal_actions: np.ndarray,
                 child_prob_priors: np.array,
                 is_terminal=None,
                 parent=None,
                 history_array=None):
        self.child_id = child_id
        self.board = board  # board, this is passed to get_state in order to compute the inputs for the neural network
        # deleted after it has produced a child node based on the current board
        # board can be all the previous and current board states in a list [board0, board1, ...]
        # self.board will be fed into get_state_MCTS in order to get the neural network input

        self.action_history = action_history
        self.history_array = history_array  # action_history as one array, so a child can extend it by a row
        self.current_player = current_player
        self.parent: None or Node or Root = parent

        self.children: list[Node] = []  # a list of node objects which are the children aka resulting future actions

        self.child_legal_actions = child_legal_actions  # actions sorted by prior, child i is action i, deleted once every child is expanded
        # numpy arrays handed straight to the jitted PUCT kernel
        self.child_visits = np.zeros(len(child_legal_actions), dtype=np.int64)
        self.child_values = np.zeros(len(child_legal_actions), dtype=np.float64)
        self.child_draws = None  # draw mass per child, only allocated when the search tracks draws
        self.child_moves_left = None  # sum of expected plies left per child, only when the search tracks moves left
        self.moves_left = -1.0  # the network's plies-left prediction for this position, -1 = unknown
        self.child_prob_priors = child_prob_priors
        self.child_inflight = None  # virtual loss counts, only allocated while a path below is in flight
        self.inflight_total = 0

        self.is_terminal = is_terminal  # this is the winning player None for not winning node, -1 and 1 for win, 0 for draw


class Root(Node):  # inheritance
    __slots__ = "visits", "raw_priors"

    def __init__(self,
                 board: np.array,
                 action_history: list or tuple or np.array,
                 current_player: int,
                 child_legal_actions: list[tuple[int]] or list[int],
                 child_prob_priors: np.array,
                 raw_priors: np.array = None):
        super().__init__(0,
                         board,
                         action_history,
                         current_player,
                         child_legal_actions,
                         child_prob_priors,
                         is_terminal=None,
                         parent=None)
        # root's child_id will always be 0 because it is not needed
        self.visits = 0
        self.raw_priors = raw_priors  # the network's priors before root noise, same order as child_prob_priors
        # don't need value because it isn't needed in PUCT calculations
        del self.child_id  # saved 24 bytes OMG


class MCTS:
    # will start from point where the game class left off
    # will update itself after every move assuming the methods are called in the right order
    _terminal_kernels = {}  # one compiled kernel per game per process, shared by every MCTS instance

    def __init__(self,
                 game,  # the annotation is for testing and debugging
                 session: rt.InferenceSession or Parallelized_Session or Cache_Wrapper or None = None,
                 use_njit=None,
                 c_puct_init: float = 2.5,
                 c_puct_base: float = 19_652,
                 fpu_reduction: float = 0.0,
                 virtual_loss: float = 1.0,
                 leaves_per_batch: int = 1,
                 max_collisions: int = None,
                 use_dirichlet=True,
                 dirichlet_alpha=1.11,
                 dirichlet_epsilon=0.25,  # don't change this value, its the weight of exploration noise
                 tau=1.0,
                 fast_find_win=False,  # this is for training, when exploiting change to True
                 track_draws=False,
                 forced_playouts=0.0,
                 explore_q_margin=None,
                 track_moves_left=False,
                 moves_left_utility=None,
                 ):
        """
        :param game: Your game class
        :param session: onnruntime session or a wrapper session which uses an onnxruntime session. None defaults to a random policy and value
        :param c_puct_init: Increase this to increase the exploration, too much can causes divergence
        :param c_puct_base: Don't touch, it's the value that determine how much alpha zero explores deeper down the tree
        :param fpu_reduction: Unvisited children score Q = (parent's mean child Q) - fpu_reduction. 0 = unvisited Q is 0
        :param virtual_loss: Value each in-flight visit counts as while its leaf waits for the network, as a loss.
        0 = in-flight visits only add visits
        :param leaves_per_batch: Leaves selected (under virtual loss) per network call. 1 = classic sequential search
        :param max_collisions: Selections that land on a leaf already in the batch before the batch is sent early.
        None = leaves_per_batch
        :param use_dirichlet: To use dirichlet exploration noise or not
        :param dirichlet_alpha: The exploration rate in the alpa zero paper, should be (average moves per game / 10)
        :param dirichlet_epsilon: The weighting that dirichlet noise has over the policy
        :param tau: Temperature which controls how a move is chosen, input tau to be a very small number to chose the move with highest probability
        :param track_draws: Back up the network's "draw" output alongside value. run() then appends each move's
        draw rate to its stats row. The session must provide a "draw" output
        :param forced_playouts: KataGo forced playouts k while root noise is on: each root child gets at least
        sqrt(k * prior * parent visits) visits, and those forced visits are pruned from the returned policy. 0 = off
        :param explore_q_margin: When tau > 0, only sample moves with at least 10% of the top visits whose Q is within
        this of the best of them. None = off
        :param track_moves_left: Back up the network's "moves_left" output (plies to the end) per child. run() then
        appends each move's expected plies left to its stats row, after the draw rate. The session must provide it
        :param moves_left_utility: (threshold, slope, max) adds the moves-left bonus to Q in selection, see
        _moves_left_bonus. Needs track_moves_left. None = off
        """
        self.game = game
        self.session = session
        self.track_draws = bool(track_draws)
        self.track_moves_left = bool(track_moves_left)
        if moves_left_utility is not None and not self.track_moves_left:
            raise ValueError("moves_left_utility needs track_moves_left")
        self.moves_left_utility = None if moves_left_utility is None else tuple(np.float32(v) for v in moves_left_utility)
        self._output_names = ["policy", "value"] + (["draw"] if self.track_draws else []) + \
                             (["moves_left"] if self.track_moves_left else [])
        self.cache_session = isinstance(self.session, Cache_Wrapper)
        self.fast_find_win = fast_find_win
        self._in_buf = None  # reused inference input buffer, see _fill_buf
        self._root_moves_left = -1.0

        self.use_njit = use_njit if use_njit is not None else True
        self.c_puct_init = c_puct_init  # determined experimentally
        self.c_puct_base = c_puct_base  # DO NOT CHANGE
        self.fpu_reduction = fpu_reduction
        self.forced_playouts = float(forced_playouts)
        self.explore_q_margin = explore_q_margin
        self.virtual_loss = virtual_loss
        if leaves_per_batch < 1:
            raise ValueError("leaves_per_batch must be >= 1")
        self.leaves_per_batch = int(leaves_per_batch)
        self.max_collisions = self.leaves_per_batch if max_collisions is None else int(max_collisions)
        if self.max_collisions < 1:
            raise ValueError("max_collisions must be >= 1")
        inner_session = getattr(session, "session", session)
        if self.leaves_per_batch > 1 and isinstance(inner_session, Parallelized_Session):
            raise NotImplementedError("Parallelized_Session takes one row per request, use Batched_Session")
        self._input_dtype = getattr(inner_session, "input_dtype", np.float32)
        if hasattr(inner_session, "get_inputs"):
            self._input_dtype = next(iter(session_input_dtypes(inner_session).values()))
        self._batch_buf = None
        self.search_stats = {"batches": 0, "network_rows": 0, "collisions": 0, "terminal": 0}

        self.use_dirichlet = use_dirichlet
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        # dirichlet_alpha can be choosen with (10 / average_moves_per_game), 10 / 9 = 1.11 for tic tac toe
        # see https://ai.stackexchange.com/questions/25939/alpha-zero-does-not-converge-for-connect-6-a-game-with-huge-branching-factor
        # for more info on what c_puct should be along with how dirichlet alpha should be calculated

        if tau != 0.0 and tau < 5e-3:
            warn("Tau cannot be smaller than 5e-3 as it will cause floating point errors")
            warn("If you want the most visited move, set tau = 0.0, defaulting tau to 0.0")
            tau = 0.0
        self.tau = tau  # temperature parameter in alpha zero

        njitable = is_jitted(self.game.get_legal_actions_MCTS) and is_jitted(
            self.game.do_action_MCTS) and is_jitted(self.game.check_win_MCTS)

        # Note that these are functions getting assigned and jitted
        kernel_key = (self.game.do_action_MCTS, self.game.check_win_MCTS, bool(njitable and self.use_njit))
        if kernel_key not in MCTS._terminal_kernels:
            MCTS._terminal_kernels[kernel_key] = self.make_terminal_actions_fn(*kernel_key)
        self.get_terminal_actions = MCTS._terminal_kernels[kernel_key]

        # perform inference call to initialize root
        self.create_expand_root()

    def update_hyperparams(self, **kwargs) -> None:
        c_puct_init = kwargs.get("c_puct_init")
        if c_puct_init is not None:
            if c_puct_init < 0.0:
                warn(f"c_puct_init value is invalid, {c_puct_init} cannot be negative.")
            else:
                self.c_puct_init = c_puct_init

        c_puct_base = kwargs.get("c_puct_base")
        if c_puct_base is not None:
            if c_puct_base <= 0:
                warn("c_puct_base cannot be negative")
            else:
                self.c_puct_base = c_puct_base

        fpu_reduction = kwargs.get("fpu_reduction")
        if fpu_reduction is not None:
            if fpu_reduction < 0.0:
                warn("fpu_reduction cannot be negative")
            else:
                self.fpu_reduction = fpu_reduction

        virtual_loss = kwargs.get("virtual_loss")
        if virtual_loss is not None:
            if virtual_loss < 0.0:
                warn("virtual_loss cannot be negative")
            else:
                self.virtual_loss = virtual_loss

        dirichlet_alpha = kwargs.get("dirichlet_alpha")
        if dirichlet_alpha is not None:
            if dirichlet_alpha <= 0.0:
                warn("dirichlet_alpha cannot be less than or equal to 0")
            else:
                self.dirichlet_alpha = dirichlet_alpha

        dirichlet_epsilon = kwargs.get("dirichlet_epsilon")
        if dirichlet_epsilon is not None:
            if dirichlet_epsilon < 0.0 or dirichlet_epsilon >= 1.0:
                warn("dirichlet_epsilon cannot be negative nor bigger than 1")
            else:
                self.dirichlet_epsilon = dirichlet_epsilon

        tau = kwargs.get("tau")
        if tau is not None:
            if tau != 0.0 and tau <= 5e-3: # this is to ensure that setting tau = 0 still works
                warn(f"Tau can't be less than 5e-3. Changing tau = 0.0")
                tau = 0.0
            self.tau = tau



    @staticmethod
    @njit("int64(float32[:], float64[:], int64[:], int64, float32, float32, float32)", cache=True, fastmath=True)
    def _get_best_PUCT_score_index(child_prob_priors: np.array,
                                   node_child_values: np.array,
                                   node_child_visits: np.array,
                                   parent_visits: int,
                                   c_puct_init: float,
                                   c_puct_base: float,
                                   fpu_reduction: float):
        child_values = node_child_values.astype(np.float32)
        child_visits = node_child_visits.astype(np.uint32)
        # note that np.log is actually math ln with base e (2.71)
        U = child_prob_priors * ((parent_visits ** 0.5) / (child_visits + 1)) * (
                c_puct_init + np.log((parent_visits + c_puct_base + 1) / c_puct_base))

        # U = c_puct_init * child_prob_priors * ((parent_visits ** 0.5) / (child_visits + 1))

        Q = child_values.copy()
        mask = child_visits > 0  # to ensure that we dont have divide by 0
        Q[mask] = child_values[mask] / child_visits[mask]
        if fpu_reduction > 0.0:
            total_visits = child_visits.sum()
            if total_visits > 0:
                Q[~mask] = child_values.sum() / total_visits - fpu_reduction

        PUCT_score = Q + U
        return np.argmax(PUCT_score)

    @staticmethod
    @njit("int64(float32[:], float64[:], int64[:], int64[:], int64, float32, float32, float32, float32)",
          cache=True, fastmath=True)
    def _get_best_PUCT_score_index_inflight(child_prob_priors: np.array,
                                            node_child_values: np.array,
                                            node_child_visits: np.array,
                                            node_child_inflight: np.array,
                                            parent_visits: int,
                                            c_puct_init: float,
                                            c_puct_base: float,
                                            fpu_reduction: float,
                                            virtual_loss: float):
        child_values = node_child_values.astype(np.float32) - virtual_loss * node_child_inflight.astype(np.float32)
        child_visits = (node_child_visits + node_child_inflight).astype(np.uint32)
        U = child_prob_priors * ((parent_visits ** 0.5) / (child_visits + 1)) * (
                c_puct_init + np.log((parent_visits + c_puct_base + 1) / c_puct_base))

        Q = child_values.copy()
        mask = child_visits > 0
        Q[mask] = child_values[mask] / child_visits[mask]
        if fpu_reduction > 0.0:
            total_visits = child_visits.sum()
            if total_visits > 0:
                Q[~mask] = child_values.sum() / total_visits - fpu_reduction

        PUCT_score = Q + U
        return np.argmax(PUCT_score)

    @staticmethod
    @njit("int64(float32[:], float64[:], int64[:], int64, float32, float32, float32, float32[:])",
          cache=True, fastmath=True)
    def _get_best_PUCT_score_index_bonus(child_prob_priors, node_child_values, node_child_visits, parent_visits,
                                         c_puct_init, c_puct_base, fpu_reduction, bonus):
        child_values = node_child_values.astype(np.float32)
        child_visits = node_child_visits.astype(np.uint32)
        U = child_prob_priors * ((parent_visits ** 0.5) / (child_visits + 1)) * (
                c_puct_init + np.log((parent_visits + c_puct_base + 1) / c_puct_base))
        Q = child_values.copy()
        mask = child_visits > 0
        Q[mask] = child_values[mask] / child_visits[mask]
        if fpu_reduction > 0.0:
            total_visits = child_visits.sum()
            if total_visits > 0:
                Q[~mask] = child_values.sum() / total_visits - fpu_reduction
        return np.argmax(Q + bonus + U)

    @staticmethod
    @njit("int64(float32[:], float64[:], int64[:], int64[:], int64, float32, float32, float32, float32, float32[:])",
          cache=True, fastmath=True)
    def _get_best_PUCT_score_index_inflight_bonus(child_prob_priors, node_child_values, node_child_visits,
                                                  node_child_inflight, parent_visits, c_puct_init, c_puct_base,
                                                  fpu_reduction, virtual_loss, bonus):
        child_values = node_child_values.astype(np.float32) - virtual_loss * node_child_inflight.astype(np.float32)
        child_visits = (node_child_visits + node_child_inflight).astype(np.uint32)
        U = child_prob_priors * ((parent_visits ** 0.5) / (child_visits + 1)) * (
                c_puct_init + np.log((parent_visits + c_puct_base + 1) / c_puct_base))
        Q = child_values.copy()
        mask = child_visits > 0
        Q[mask] = child_values[mask] / child_visits[mask]
        if fpu_reduction > 0.0:
            total_visits = child_visits.sum()
            if total_visits > 0:
                Q[~mask] = child_values.sum() / total_visits - fpu_reduction
        return np.argmax(Q + bonus + U)

    def _apply_virtual_loss(self, leaf: Node) -> None:
        node = leaf
        while node.parent is not None:
            node_id = node.child_id
            node = node.parent
            if node.child_inflight is None:
                node.child_inflight = np.zeros(len(node.child_visits), dtype=np.int64)
            node.child_inflight[node_id] += 1
            node.inflight_total += 1

    def _revert_virtual_loss(self, leaf: Node) -> None:
        node = leaf
        while node.parent is not None:
            node_id = node.child_id
            node = node.parent
            node.inflight_total -= 1
            if node.inflight_total == 0:
                node.child_inflight = None
            else:
                node.child_inflight[node_id] -= 1

    def _PUCT_select(self) -> Node:
        node = self.root
        parent_visits = self.root.visits + self.root.inflight_total

        # heavily optimized code
        while True:

            if node.children and node.children[0].is_terminal is not None:  # terminal parent
                if sum(node.child_values) > 0:
                    # meaning we have winning moves, if it was 0 then all the moves were a draw
                    terminal_nodes = [terminal_child for terminal_child in node.children if
                                      terminal_child.is_terminal != 0]
                else:
                    terminal_nodes = node.children
                # THIS RETURNS A CHILD
                return terminal_nodes[np.random.randint(low=0, high=len(terminal_nodes))]

            # expensive call here, use only if PUCT_scores are needed and are useful
            inflight = node.child_inflight
            bonus = None
            if self.moves_left_utility is not None and node.child_moves_left is not None:
                bonus = _moves_left_bonus(node.child_values, node.child_visits, node.child_moves_left,
                                          np.float32(node.moves_left), *self.moves_left_utility)
            if bonus is not None and inflight is None:
                best_index = self._get_best_PUCT_score_index_bonus(node.child_prob_priors, node.child_values,
                                                                   node.child_visits, parent_visits, self.c_puct_init,
                                                                   self.c_puct_base, self.fpu_reduction, bonus)
            elif bonus is not None:
                best_index = self._get_best_PUCT_score_index_inflight_bonus(node.child_prob_priors, node.child_values,
                                                                            node.child_visits, inflight, parent_visits,
                                                                            self.c_puct_init, self.c_puct_base,
                                                                            self.fpu_reduction, self.virtual_loss,
                                                                            bonus)
            elif inflight is None:
                best_index = self._get_best_PUCT_score_index(node.child_prob_priors,
                                                             node.child_values,
                                                             node.child_visits,
                                                             parent_visits,
                                                             self.c_puct_init,
                                                             self.c_puct_base,
                                                             self.fpu_reduction)
            else:
                best_index = self._get_best_PUCT_score_index_inflight(node.child_prob_priors,
                                                                      node.child_values,
                                                                      node.child_visits,
                                                                      inflight,
                                                                      parent_visits,
                                                                      self.c_puct_init,
                                                                      self.c_puct_base,
                                                                      self.fpu_reduction,
                                                                      self.virtual_loss)
            if node is self.root and self.forced_playouts and self.use_dirichlet:
                k = min(len(node.children) + 1, len(node.child_visits))
                visits = node.child_visits[:k] if inflight is None else node.child_visits[:k] + inflight[:k]
                deficit = np.sqrt(self.forced_playouts * node.child_prob_priors[:k] * parent_visits) - visits
                if deficit.max() > 0:
                    best_index = int(np.argmax(deficit))
            if best_index == len(node.children):
                return node

            # change the node pointer to the selected child at best_index
            parent_visits = node.child_visits[best_index]
            if inflight is not None:
                parent_visits += inflight[best_index]
            node: Node = node.children[best_index]
            if node.child_prob_priors is None:
                return node  # pending: reserved and waiting for the network

    def _compute_outputs(self, inputs, depth=0):
        if self.session is not None:
            kwargs = {
                "output_names": self._output_names,
                "input_feed": {"inputs": self._fill_buf(inputs)}
            }
            if self.cache_session:
                kwargs["depth"] = depth

            outputs = self.session.run(**kwargs)
            policy, value = outputs[:2]
            if self.track_moves_left:
                self._root_moves_left = max(float(outputs[-1][0][0]), 0.0)
            return policy[0].astype(np.float32, copy=False), value[0][0]
        self._root_moves_left = -1.0
        return self._get_dummy_outputs(inputs)

    def _fill_buf(self, inputs):
        # np.expand_dims allocates on every call. reusing one buffer is safe because
        # every consumer copies before returning: onnxruntime copies into the session,
        # Parallelized_Session into shared memory, Cache_Wrapper keys on .tobytes()
        if self._in_buf is None or self._in_buf.shape[1:] != inputs.shape:
            self._in_buf = np.empty((1, *inputs.shape), dtype=self._input_dtype)
        self._in_buf[0] = inputs
        return self._in_buf

    def _get_dummy_outputs(self, input_state):
        # return np.ones(self.game.policy_shape) / self.game.policy_shape[0], 0.0
        rand_policy = np.random.random(self.game.policy_shape).astype(np.float32, copy=False)
        rand_policy /= np.sum(rand_policy)
        return rand_policy, np.random.uniform(-1.0, 1.0)
        # return np.ones(self.game.policy_shape) / int(self.game.policy_shape[0]), 0.0,

    def _apply_dirichlet(self, legal_policy, epsilon):
        # small alphas draw components near 1e-100, flushing those to 0 in float32 is correct
        with np.errstate(under="ignore"):
            return ((1 - epsilon) * legal_policy + epsilon * np.random.dirichlet(
                self.dirichlet_alpha * np.ones_like(legal_policy))).astype(np.float32, copy=False)

    @staticmethod
    def make_terminal_actions_fn(do_action_fn, check_win_fn, use_njit):
        """Bakes the game's functions into the kernel as closure constants, so numba types
        them once at compile time instead of on every call."""
        if not use_njit:
            def get_terminal_actions(action_histories, board, next_player, fast_find_win=False):
                return MCTS.get_terminal_actions_fn(do_action_fn, check_win_fn, action_histories,
                                                    board, next_player, fast_find_win)
            return get_terminal_actions

        terminal_fn = nb.njit(MCTS.get_terminal_actions_fn)

        @nb.njit
        def get_terminal_actions(action_histories, board, next_player, fast_find_win=False):
            return terminal_fn(do_action_fn, check_win_fn, action_histories,
                               board, next_player, fast_find_win)
        return get_terminal_actions

    @staticmethod
    def get_terminal_actions_fn(do_action_fn,
                                check_win_fn,
                                action_histories,
                                board,
                                next_player,
                                fast_find_win=False) -> (np.array, np.array):
        """
        :param board: The board
        :param current_player: Current player we want to check for
        :param WIDTH: board width
        :param HEIGHT: board height
        :param fast_find_win: only returns 1 winning move if True for speed
        This should be False for training, because we want multiple winning moves to determine a better policy
        with more than 1 terminal move
        :return:
        """
        terminal_index = []  # includes winning and drawing actions
        terminal_mask = []  # a list of 0 and 1

        scratch_board = board.copy()  # do_action_fn writes into it, restored after every trial move
        scratch_flat = scratch_board.reshape(-1)
        board_flat = board.copy().reshape(-1)
        # where each index corresponds to a drawing action if 0, and a winning action if 1
        for action_id in range(len(action_histories)):
            # Try every legal action and check if the current player won
            legal_action = action_histories[action_id][-1]
            # legal_action = last_actions[action_id]

            result = check_win_fn(do_action_fn(scratch_board, legal_action, next_player),
                                  next_player,
                                  action_histories[action_id])
            _copy_flat(scratch_flat, board_flat)
            if result == -2:
                continue

            terminal_index.append(action_id)  # in any case as long as the result != -2, we have a terminal action
            if result == next_player:  # found a winning move
                terminal_mask.append(1.0)
                if fast_find_win:
                    break
            else:  # a drawing move
                terminal_mask.append(0.0)

        terminal_actions = action_histories[:, -1][np.array(terminal_index, dtype=np.int32)]
        mask_arr = np.array(terminal_mask, dtype=np.float32)
        if len(terminal_mask) == 0:  # if we don't have terminal actions
            return terminal_actions, mask_arr


        sort_idx = np.argsort(mask_arr)[::-1]
        return terminal_actions[sort_idx], mask_arr[sort_idx]

    def create_expand_root(self):
        action_history = np.array(self.game.action_history)
        legal_actions = self.game.get_legal_actions_MCTS(self.game.board,
                                                         -self.game.get_next_player(),
                                                         action_history)
        if self.game.action_history:
            future_action_histories = np.empty(
                (len(legal_actions), action_history.shape[0] + 1, *action_history.shape[1:]),
                dtype=action_history.dtype)
            future_action_histories[:, :-1] = action_history
            future_action_histories[:, -1] = legal_actions
        else:
            future_action_histories = np.expand_dims(legal_actions, 1)
        terminal_actions, terminal_mask = self.get_terminal_actions(future_action_histories,
                                                                    self.game.board,
                                                                    self.game.get_next_player(),
                                                                    fast_find_win=self.fast_find_win)

        if len(terminal_actions) > 0:
            if 1 in terminal_mask:
                value = 1
                child_policy = terminal_mask / len(terminal_mask)
            else:
                value = 0
                child_policy = np.ones(len(terminal_mask), dtype=np.float32) / len(terminal_mask)

            self.root = Root(self.game.board.copy(),
                             self.game.action_history.copy(),
                             -self.game.get_next_player(),
                             deque(terminal_actions),
                             child_policy)

            del self.root.board
            del self.root.child_legal_actions
            for terminal_action, mask_value in zip(terminal_actions, terminal_mask):
                terminal_player = self.game.get_next_player()
                terminal_node = Node(len(self.root.children),
                                     self.game.do_action_MCTS(self.game.board.copy(), terminal_action, terminal_player),
                                     self.game.action_history + [terminal_action],
                                     -self.game.get_next_player(),
                                     deque(),
                                     [],
                                     terminal_player if mask_value == 1 else 0,
                                     parent=self.root)
                del terminal_node.child_legal_actions, terminal_node.child_prob_priors

                self.root.children.append(terminal_node)
                self._back_propagate(terminal_node, 1.0 if mask_value == 1 else 0.0,
                                     draw=0.0 if mask_value == 1 else 1.0)
                # ^ back propagate each child's OWN outcome. Using the shared `value` gave
                # drawing moves a winrate of 1.0 whenever any winning move existed
        else:
            child_policy, child_value = self._compute_outputs(self.game.get_input_state(),
                                                                                 len(self.game.action_history))

            legal_actions, child_prob_prior = self.game.get_legal_actions_policy_MCTS(self.game.board,
                                                                                      -self.game.get_next_player(),
                                                                                      np.array(self.game.action_history),
                                                                                      # dtype is automatically inferred
                                                                                      child_policy,
                                                                          True, False)  # pass numba defaults, omitting them is 27x slower
            raw_prior = child_prob_prior
            if self.use_dirichlet:
                child_prob_prior = self._apply_dirichlet(child_prob_prior, self.dirichlet_epsilon)

            sorted_idx = np.argsort(child_prob_prior)[::-1]
            child_prob_prior = child_prob_prior[sorted_idx]
            legal_actions = legal_actions[sorted_idx]

            self.root = Root(self.game.board.copy(),
                             self.game.action_history.copy(),
                             self.game.get_next_player() * -1,  # current player for no moves placed
                             legal_actions,
                             child_prob_prior,
                             raw_priors=raw_prior[sorted_idx])
            if self.track_moves_left:
                self.root.moves_left = self._root_moves_left

    def _expand_with_terminal_actions(self, node, terminal_parent_board, terminal_parent_action, terminal_actions,
                                      terminal_mask):
        # winning actions must have at least 1 winning action

        if 1 in terminal_mask:  # if there is a win, then draw's probability should stay at 0
            # ^ this is essentially O(1), because for any NORMAL connect N game there usually is only 1-5 possible ways to win
            num_winning_actions = int(np.sum(terminal_mask))  # get the length of the array that is equal to 1
            terminal_parent_value = 1
            terminal_parent_visits = 1
            terminal_parent_prob_prior = terminal_mask / num_winning_actions
        else:  # there are only draws
            len_terminal_moves = len(terminal_actions)
            terminal_parent_value = 0
            terminal_parent_visits = 1
            terminal_parent_prob_prior = np.ones(len_terminal_moves,
                                                 dtype=np.float32) / len_terminal_moves  # winning policy
            # ^ this is just a formality, it really not needed, but when getting the stats
            # it's nice to see the some numbers that state that there is a win or loss
        terminal_parent_current_player = node.current_player * -1

        terminal_parent = Node(len(node.children),
                               terminal_parent_board,
                               node.action_history + [terminal_parent_action],
                               terminal_parent_current_player,
                               child_legal_actions=deque(terminal_actions),
                               child_prob_priors=terminal_parent_prob_prior,
                               is_terminal=None,
                               parent=node)
        node.children.append(terminal_parent)
        del terminal_parent.child_legal_actions

        terminal_parent.child_values = terminal_mask.astype(np.float64)  # 0 for draws and 1 for wins, thus perfect for child_values

        terminal_parent.child_visits = np.ones(len(terminal_mask), dtype=np.int64)  # formality so that we don't get division by 0 when calcing stats
        if self.track_draws:
            terminal_parent.child_draws = (terminal_mask == 0).astype(np.float64)
        if self.track_moves_left:
            terminal_parent.child_moves_left = np.zeros(len(terminal_mask), dtype=np.float64)

        for terminal_action, mask_value in zip(terminal_actions, terminal_mask):
            # terminal_board = self.game.do_action_MCTS(child_board, terminal_action)
            # ^ isn't needed because we don't need to use it for the children since is terminal

            terminal_child = Node(child_id=len(terminal_parent.children),
                                  board=None,
                                  action_history=terminal_parent.action_history + [terminal_action],
                                  current_player=node.current_player,
                                  # based on node.current_player because node's child's child is the same player as node
                                  child_legal_actions=deque(),
                                  child_prob_priors=None,
                                  is_terminal=node.current_player if mask_value == 1 else 0,
                                  parent=terminal_parent)
            # ^ node's child's child

            # deleting stuff because terminal nodes should have no children and thus any stats for the children
            del terminal_child.board
            del terminal_child.children
            del terminal_child.child_values
            del terminal_child.child_visits
            del terminal_child.child_prob_priors
            del terminal_child.child_legal_actions

            terminal_parent.children.append(terminal_child)

        return terminal_parent, -terminal_parent_value, terminal_parent_visits

        # negative because the child's POV won, thus the parent's POV lost in this searched path
        # don't backprop child as there could be multiple ways to win, but all backprop only cares
        # if someone wins

    def _reserve(self, node: Node):
        """CPU half of an expansion. Returns (terminal_parent, (value, visits), False) when the child
        resolves without the network, else (pending_child, (inputs, depth), True). The pending child is
        already in node.children with child_prob_priors None until _complete fills it."""
        # note that node is the parent of the child, and node will always be different and unique
        # create the child to expand
        child_action = node.child_legal_actions[len(node.children)]  # sorted by prior, so the next unexpanded child

        # Note that from now on, -current_player is the current_player for child_board
        child_board = self.game.do_action_MCTS(node.board.copy(), child_action, -node.current_player)
        # must copy, because each node child depends on the parent's board state and its action
        # changing the parent's board without copying will cause the parent's board to be changed too
        child_action_history = node.action_history + [child_action]
        parent_history = node.history_array
        if parent_history is None or parent_history.dtype != child_action.dtype:
            action_history = np.array(child_action_history, dtype=child_action.dtype)
        else:
            action_history = np.empty((parent_history.shape[0] + 1, *parent_history.shape[1:]), dtype=parent_history.dtype)
            action_history[:-1] = parent_history
            action_history[-1] = child_action
        legal_actions = self.game.get_legal_actions_MCTS(child_board,
                                                         -node.current_player,
                                                         action_history)

        future_action_histories = np.empty(
            (len(legal_actions), action_history.shape[0] + 1, *action_history.shape[1:]),
            dtype=action_history.dtype)
        future_action_histories[:, :-1] = action_history
        future_action_histories[:, -1] = legal_actions

        terminal_actions, terminal_mask = self.get_terminal_actions(future_action_histories,
                                                                    child_board,
                                                                    node.current_player,
                                                                    fast_find_win=self.fast_find_win)

        if len(terminal_actions) > 0:
            terminal_parent, value, visits = self._expand_with_terminal_actions(node, child_board, child_action,
                                                                                 terminal_actions, terminal_mask)
            return terminal_parent, (value, visits), False

        inputs = None
        if self.session is not None:
            inputs = self.game.get_input_state_MCTS(child_board, -node.current_player, action_history)
        depth = len(node.action_history)
        # ^ that depth argument is the PARENT's ply count, but the state being evaluated
        # is the child, one ply deeper. create_expand_root passes the depth of the state
        # it actually evaluates, so the two disagree by one: Cache_Wrapper's
        # max_cache_depth ends up storing one ply deeper here than the name suggests.
        # Harmless today because the cache is keyed by the state bytes and depth only
        # gates WHETHER we store, never what we look up. Pick one convention when the
        # cache gets reworked.

        child = Node(len(node.children),
                     child_board,
                     child_action_history,
                     node.current_player * -1,
                     legal_actions,
                     None,
                     None,
                     parent=node,
                     history_array=action_history)
        # we don't create every possible child nodes because as the tree gets bigger,
        # there will be more redundant children that do nothing (very unlikely to be visited)
        node.children.append(child)

        if len(node.children) == len(node.child_legal_actions):  # we will never use this parent again for generating children
            # because node.children is full
            # and there will no longer be any more legal moves cuz they all have been expanded
            del node.child_legal_actions  # saves a lot of memory as we no longer need it

            # since we got the policy and value from inputs node.board
            # we can delete it because the NN will not evaluate it again thus saving more memory
            del node.board
            del node.current_player
            node.history_array = None
        return child, (inputs, depth), True

    def _complete(self, child: Node, child_policy, child_value) -> float:
        """Network half of an expansion: fills a pending child's priors, returns the value to back up."""
        # note that child policy is the probabilities for the children of child
        # because we store the policy with the parent rather than in the children
        child_legal_actions, child_prob_prior = self.game.get_legal_actions_policy_MCTS(child.board,
                                                                                        child.current_player,
                                                                                        child.history_array,
                                                                                        child_policy,
                                                                                        True, False)  # pass numba defaults, omitting them is 27x slower
        sort_index = np.argsort(child_prob_prior)[::-1]
        child.child_prob_priors = child_prob_prior[sort_index]
        child.child_legal_actions = child_legal_actions[sort_index]
        return -child_value  # contact Brian if you don't understand why it is -value

    def _back_propagate(self, node: Node, value: float, visits=1, revert_virtual_loss=False, draw=0.0,
                        moves_left=0.0) -> None:
        """moves_left: plies from node's position to the end, it grows by one per level going up."""
        # python scalars keep the per level negation and root.visits cheap
        value = float(value)
        visits = int(visits)
        if self.track_moves_left:
            moves_left = float(moves_left)
            leaf = node
            while leaf.parent is not None:
                node_id, leaf = leaf.child_id, leaf.parent
                if leaf.child_moves_left is None:
                    leaf.child_moves_left = np.zeros(len(leaf.child_visits), dtype=np.float64)
                leaf.child_moves_left[node_id] += moves_left * visits
                moves_left += 1.0
        if self.track_draws:
            draw = float(draw) * visits
            leaf = node
            while leaf.parent is not None:
                node_id, leaf = leaf.child_id, leaf.parent
                if leaf.child_draws is None:
                    leaf.child_draws = np.zeros(len(leaf.child_visits), dtype=np.float64)
                leaf.child_draws[node_id] += draw
        # note that the node class is the child returned by expand or selection method
        while node.parent is not None:
            # stats are stored in parent
            # so in order to update stats we have to index the parent's
            # child value and child visits
            node_id = node.child_id
            node = node.parent
            # ^ does two things, 1. moves up the tree
            # 2. stores the pointer within in the variable rather than indexing twice
            node.child_values[node_id] += value
            node.child_visits[node_id] += visits
            if revert_virtual_loss:
                node.inflight_total -= 1
                if node.inflight_total == 0:
                    node.child_inflight = None
                else:
                    node.child_inflight[node_id] -= 1
            value *= -1  # negate for the opponent's move
        self.root.visits += visits

    def _evaluate(self, payloads):
        """One network call for every pending leaf. Returns (policy, value) per leaf, in order."""
        if self.session is None:
            return [(*self._get_dummy_outputs(None), 0.0, 0.0) for _ in payloads]
        n = len(payloads)
        shape = payloads[0][0].shape
        if self._batch_buf is None or self._batch_buf.shape[1:] != shape:
            self._batch_buf = np.empty((self.leaves_per_batch, *shape), dtype=self._input_dtype)
        buf = self._batch_buf[:n]
        for i, (inputs, _) in enumerate(payloads):
            buf[i] = inputs
        if self.cache_session:
            outputs = self.session.run_batch(self._output_names, buf, [depth for _, depth in payloads])
        else:
            outputs = self.session.run(output_names=self._output_names, input_feed={"inputs": buf})
        policy, value = outputs[0], outputs[1]
        draw = outputs[2] if self.track_draws else None
        moves_left = outputs[-1] if self.track_moves_left else None
        return [(policy[i].astype(np.float32, copy=False), value[i][0],
                 0.0 if draw is None else draw[i][0],
                 0.0 if moves_left is None else max(float(moves_left[i][0]), 0.0)) for i in range(n)]

    def _run_batch(self, target: int) -> int:
        """Selects up to target leaves under virtual loss, evaluates them in one call, backs them up.
        Returns the number of simulations completed (terminal ones resolve without the network)."""
        pending, payloads, with_loss = [], [], []
        done = 0
        collisions = 0
        while done + len(pending) < target and collisions < self.max_collisions:
            node = self._PUCT_select()
            if node.is_terminal is not None:
                self._back_propagate(node, 1 if (node.is_terminal == 1 or node.is_terminal == -1) else 0, 1,
                                     draw=1.0 if node.is_terminal == 0 else 0.0)
                self.search_stats["terminal"] += 1
                done += 1
                continue
            if node.child_prob_priors is None:
                collisions += 1
                continue
            leaf, payload, is_pending = self._reserve(node)
            if not is_pending:
                self._back_propagate(leaf, *payload, draw=1.0 if payload[0] == 0 else 0.0, moves_left=1.0)
                self.search_stats["terminal"] += 1
                done += 1
                continue
            pending.append(leaf)
            payloads.append(payload)
            last = done + len(pending) >= target
            with_loss.append(not last)  # nothing selects after the last leaf, so it needs no virtual loss
            if not last:
                self._apply_virtual_loss(leaf)
        self.search_stats["collisions"] += collisions

        if pending:
            outputs = self._evaluate(payloads)
            self.search_stats["batches"] += 1
            self.search_stats["network_rows"] += len(pending)
            for leaf, output, loss in zip(pending, outputs, with_loss):
                leaf.moves_left = output[3]
                self._back_propagate(leaf, self._complete(leaf, output[0], output[1]), 1, revert_virtual_loss=loss,
                                     draw=output[2], moves_left=output[3])
            done += len(pending)
        return done

    def _prune_forced(self, visits):
        """Root visits with forced playouts taken back wherever that keeps the child's PUCT below the best's."""
        root = self.root
        priors = np.asarray(root.child_prob_priors, dtype=np.float64)
        q = np.asarray(root.child_values, dtype=np.float64) / np.maximum(visits, 1.0)
        parent = float(root.visits)
        u_scale = priors * np.sqrt(parent) * (self.c_puct_init + np.log((parent + self.c_puct_base + 1) / self.c_puct_base))
        best = int(np.argmax(visits))
        gap = q[best] + u_scale[best] / (1.0 + visits[best]) - q
        floor = np.where(gap > 0, np.ceil(u_scale / np.maximum(gap, 1e-12) - 1.0), visits)
        pruned = np.clip(np.maximum(visits - np.sqrt(self.forced_playouts * priors * parent), floor), 0.0, visits)
        pruned[pruned <= 1.0] = 0.0
        pruned[best] = visits[best]
        return pruned

    def root_priors(self):
        """The network's priors for the root's children, before root noise."""
        return self.root.raw_priors if self.root.raw_priors is not None else self.root.child_prob_priors

    def root_value(self):
        """The network's value of the root position, from the player to move."""
        return float(self._compute_outputs(self.game.get_input_state(), len(self.game.action_history))[1])

    def run(self, iteration_limit: int or bool = None, time_limit: int or float = None, use_bar=True, exact=False):
        """
        :param iteration_limit: The number of iterations MCTS is allowed to run, default will be 5 * number of legal moves
        :param time_limit: The time limit MCTS is allowed to run, note that MCTS can go over the time limit by small amounts
        :param exact: Run exactly iteration_limit sims, even fewer than the number of legal moves
        :return: chosen_action, actions: list, probs: np.array
        where each action in actions corresponds to the prob in probs, actions[0]'s prob is probs[0] and so on
        returns the top action and action distribution for the storage buffer
        """

        # if iteration_limit is not True and iteration_limit is not None and iteration_limit < len(self.game.get_legal_actions()):
        #     warn(f"Iterations must be greater than or equal to {len(self.game.get_legal_actions())} "
        #          f"because all depth 1 actions must be visited to produce a valid policy"
        #          f"Changing iterations to the default {3 * len(self.game.get_legal_actions())}")

        len_legal_actions = len(self.game.get_legal_actions())
        if len_legal_actions == 1: # if there is only 1 move left
            iteration_limit = 1
        elif exact and iteration_limit is not True:
            pass
        elif (iteration_limit is not None and (iteration_limit is True or iteration_limit < len_legal_actions)) and time_limit is None:
            iteration_limit = len_legal_actions * 3
        elif iteration_limit is None and time_limit is True:
            time_limit = 30.0  # 30 seconds by default

        if use_bar:
            if iteration_limit and time_limit is None:
                bar = tqdm(total=iteration_limit)
            else:
                bar = tqdm(total=time_limit)

        current_iteration = 0
        start_time = time.time()

        while (((iteration_limit is None or current_iteration < iteration_limit) and (
                time_limit is None or time.time() - start_time < time_limit))):
            loop_start_time = time.time()

            target = self.leaves_per_batch
            if iteration_limit is not None:
                target = max(1, min(target, int(iteration_limit) - current_iteration))
            done = self._run_batch(target)

            if use_bar:
                if iteration_limit:
                    bar.update(done)
                else:
                    bar.update(time.time() - loop_start_time)
            current_iteration += done
        if use_bar:
            bar.close()

        move_probs = [0] * len(self.root.children)  # this speeds things up by a bit, compared to append
        target_visits = np.asarray(self.root.child_visits, dtype=np.float64)
        if self.forced_playouts and self.use_dirichlet:
            target_visits = self._prune_forced(target_visits)

        for child_id, (child, prob, winrate, value, visits, prob_prior) in enumerate(zip(self.root.children,
                                                                                         target_visits / target_visits.sum(),
                                                                                         np.asarray(self.root.child_values, dtype=np.float64) / np.maximum(np.asarray(self.root.child_visits, dtype=np.float64), 1.0), # winrate
                                                                                         self.root.child_values,
                                                                                         self.root.child_visits,
                                                                                         self.root.child_prob_priors)):
            move_probs[child_id] = [child.action_history[-1], prob, winrate, value, visits, prob_prior,
                                    self.root.visits, child.is_terminal]
        if self.track_draws:
            draws = self.root.child_draws if self.root.child_draws is not None else np.zeros(len(self.root.child_visits))
            for child_id in range(len(move_probs)):
                move_probs[child_id].append(float(draws[child_id]) / max(int(self.root.child_visits[child_id]), 1))
        if self.track_moves_left:
            moves = self.root.child_moves_left if self.root.child_moves_left is not None \
                else np.zeros(len(self.root.child_visits))
            for child_id in range(len(move_probs)):
                move_probs[child_id].append(float(moves[child_id]) / max(int(self.root.child_visits[child_id]), 1))

        expanded_visits = target_visits[:len(move_probs)]
        if self.tau == 0.0:
            prob_weights = np.zeros(len(expanded_visits), dtype=np.float64)
            prob_weights[np.argmax(expanded_visits)] = 1.0
        else:
            exp = np.array(1.0 / self.tau, dtype=np.float64)
            prob_weights = ((expanded_visits ** exp) / (
                    np.array(self.root.visits, np.float64) ** exp))
            if self.explore_q_margin is not None:
                raw = np.asarray(self.root.child_visits, dtype=np.float64)[:len(move_probs)]
                q = np.asarray(self.root.child_values, dtype=np.float64)[:len(move_probs)] / np.maximum(raw, 1.0)
                trusted = raw >= 0.1 * raw.max()
                allowed = trusted & (q >= q[trusted].max() - self.explore_q_margin) & (expanded_visits > 0)
                if (prob_weights * allowed).sum() > 0:
                    prob_weights = prob_weights * allowed
            prob_weights /= np.sum(prob_weights)  # normalize back into a probability distribution
            prob_weights = np.array(prob_weights, np.float64)

        chosen_index = np.random.choice(np.arange(len(move_probs)), size=1, replace=False, p=prob_weights)[0]
        move = move_probs[chosen_index][0]
        # stochastically sample a move with the weights affected by tau

        move_probs = sorted(move_probs, key=lambda x: x[4], reverse=True)

        return move, move_probs

    def _set_root(self, child: Node):
        # cannot delete action or child_legal_moves because there is a chance that they haven't been fully searched
        # don't worry they will be deleted in _expand when the time is right

        if child.is_terminal is None:
            if len(child.children) < len(child.child_visits):
                child_legal_actions = child.child_legal_actions
                child_current_player = child.current_player
            else:
                child_legal_actions = [0]  # this is only used as an initialization, will be overwritten
                child_current_player = None
            child_prob_priors = child.child_prob_priors
        else:
            child_legal_actions = [0]  # this is only used as an initialization, will be overwritten
            child_prob_priors = None
            child_current_player = None

        # Now that the noise no longer gets baked in during _expand, the re-used subtree
        # arrives here with clean priors. Re-draw the root noise on every move, which is
        # exactly where alpha zero applies it. Expanded children keep their order, only
        # the unexpanded tail is re-sorted.
        raw_priors = child_prob_priors
        if child.is_terminal is None and self.use_dirichlet:
            child_prob_priors = self._apply_dirichlet(child_prob_priors, self.dirichlet_epsilon)
            num_expanded = len(child.children)
            if len(child_prob_priors) - num_expanded > 1:
                tail_order = np.argsort(child_prob_priors[num_expanded:])[::-1]
                child_prob_priors[num_expanded:] = child_prob_priors[num_expanded:][tail_order]
                child_legal_actions = child_legal_actions.copy()
                child_legal_actions[num_expanded:] = child_legal_actions[num_expanded:][tail_order]
                raw_priors = raw_priors.copy()
                raw_priors[num_expanded:] = raw_priors[num_expanded:][tail_order]

        new_root = Root(board=self.game.board.copy(),
                        action_history=child.action_history,
                        current_player=child_current_player,
                        child_legal_actions=child_legal_actions,
                        child_prob_priors=child_prob_priors,
                        raw_priors=raw_priors)

        if child.is_terminal is None:
            new_root.children = child.children
            for grandchild in new_root.children:
                grandchild.parent = new_root
            new_root.child_values = child.child_values
            new_root.child_visits = child.child_visits
            new_root.child_draws = child.child_draws
            new_root.child_moves_left = child.child_moves_left
            new_root.moves_left = child.moves_left

            if len(child.children) == len(child.child_visits):
                del new_root.child_legal_actions, new_root.current_player

        if child.is_terminal is not None:
            del new_root.children, new_root.child_values, new_root.child_prob_priors, new_root.child_legal_actions, new_root.current_player

        new_root.visits = int(self.root.child_visits[child.child_id])
        self.root = new_root

    def prune_tree(self, action, create_new_root=False):
        # given the move set the root to the child that corresponds to the move played
        # then call set root as root is technically a different class from Node
        if not create_new_root:
            for child in self.root.children:
                if np.array_equal(child.action_history[-1], action):
                    self._set_root(child)
                    return

        # this assumes that the tree was initialized with the other person's perspective
        # and calling prune_tree wants MCTS to play from the opponents perspective,
        # this also assumes that self.game is already updated with the first player's move
        # thus we create a root and expand it

        self.create_expand_root()


if __name__ == "__main__":

    # from tqdm import tqdm
    # import multiprocessing as mp
    # from Gomoku.game import Gomoku
    # from Gomoku.config import build_config, train_config

    from TicTacToe.game import TicTacToe
    from TicTacToe.config import build_config, train_config
    from Connect4.game import Connect4

    # from Client_Server import Parallelized_Session, start_server, create_shared_memory, convert_to_single_info
    game = Connect4()
    # game = Gomoku()

    # game.do_action((7, 7))
    # game.do_action((6, 7))
    # game.do_action((7, 6))
    # game.do_action((6, 6))
    # game.do_action((7, 5))
    #
    # game.do_action((6, 5))
    # print(game.board)
    # mcts1 = MCTS(game,
    #              [],
    #              None,
    #              c_puct_init=1.25,
    #              tau=0,
    #              use_dirichlet=False,
    #              fast_find_win=False)
    # move, probs = mcts1.run(iteration_limit=100000)
    # print(move, probs)
    # game.do_action((6, 5))

    # game.do_action((7, 4))
    # game.do_action((6, 4))

    # game = TicTacToe()
    # game.do_action((0, 0))
    # game.do_action((1, 0))
    # game.do_action((1, 1))
    # print(game.board)
    # mcts1 = MCTS(game,
    #              [],
    #              None,
    #              c_puct_init=2.5,
    #              tau=0,
    #              use_dirichlet=True,
    #              fast_find_win=False)
    # move, probs = mcts1.run(iteration_limit=100000)
    # print(move, probs)
    #

    # max_shape, opt_shape = 12, 12
    # providers = [
    #     # ('TensorrtExecutionProvider', {
    #     #     # "trt_engine_cache_enable": True,
    #     #     # "trt_dump_ep_context_model": True,
    #     #     # "trt_builder_optimization_level": 5,
    #     #     # "trt_auxiliary_streams": 0,
    #     #     # "trt_ep_context_file_path": "Gomoku/Cache/",
    #     #     #
    #     #     # "trt_profile_min_shapes": f"inputs:1x15x15,input_state:{num_layers}x2x1x{embed_size},input_state_matrix:{num_layers}x1x{num_heads}x{embed_size // num_heads}x{embed_size // num_heads}",
    #     #     # "trt_profile_max_shapes": f"inputs:{max_shape}x15x15,input_state:{num_layers}x2x{max_shape}x{embed_size},input_state_matrix:{num_layers}x{max_shape}x{num_heads}x{embed_size // num_heads}x{embed_size // num_heads}",
    #     #     # "trt_profile_opt_shapes": f"inputs:{opt_shape}x15x15,input_state:{num_layers}x2x{opt_shape}x{embed_size},input_state_matrix:{num_layers}x{opt_shape}x{num_heads}x{embed_size // num_heads}x{embed_size // num_heads}",
    #     # }),
    #     # 'CUDAExecutionProvider',
    #     'CPUExecutionProvider'
    # ]
    # # sess_options = rt.SessionOptions()
    # # sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
    #
    # batched_inputs_feed_info = {"inputs": [[-1, 15, 15], np.float32]}
    #
    # batched_outputs_feed_info = {"policy": [-1, 225],
    #                              "value": [-1, 1]}

    # sess_options = rt.SessionOptions()
    # shms = create_shared_memory(batched_inputs_feed_info, batched_outputs_feed_info, num_workers=1)
    # No need for dtype for outputs info
    # server = mp.Process(target=start_server, args=(batched_inputs_feed_info,
    #                                    batched_outputs_feed_info,
    #                                    shms,
    #                                    providers,
    #                                    sess_options,
    #                                    "Gomoku/Grok_Zero_Train/0/model.onnx"))
    # server.start()
    # session = Parallelized_Session(0,
    #                                shms[0],
    #                                convert_to_single_info(batched_inputs_feed_info),
    #                                convert_to_single_info(batched_outputs_feed_info))

    # session = rt.InferenceSession("Gomoku/Cache/model_ctx.onnx",
    #                               # sess_options=sess_options,
    #                               providers=providers)

    # sess_options.intra_op_num_threads = 2
    # sess_options.inter_op_num_threads = 1
    # session = rt.InferenceSession("TicTacToe/Grok_Zero_Train/3/model.onnx", providers=providers)
    # # session = rt.InferenceSession("Gomoku/Grok_Zero_Train/1/TRT_cache/model_ctx.onnx", providers=providers)
    # # session = rt.InferenceSession("Gomoku/Test_model/9.onnx", providers=providers)
    #
    # winners = [0, 0, 0]
    # for game_id in range(1):
    #     game = TicTacToe()
        # game.do_action((1, 1))
        # game.do_action((0, 0))
        # game.do_action((1, 0))
        # game.do_action((1, 2))
        # game.do_action((0, 2))
        # game.do_action((2, 0))
        #
        # game.do_action((2, 2))
        # game.do_action((0, 1))
    #     mcts1 = MCTS(game,
    #                  # None,
    #                  session,
    #                  None,
    #                  c_puct_init=1.25,
    #                  tau=0.0,
    #                  use_dirichlet=False,
    #                  fast_find_win=False)
    #     # mcts2 = MCTS(game,
    #     #              None,
    #     #              # session,
    #     #              None,
    #     #              c_puct_init=2.5,
    #     #              tau=0.0,
    #     #              use_dirichlet=True,
    #     #              fast_find_win=False)
    #     print(f"Game: {game_id}")
    #     current_move_num = 0
    #     winner = -2
    #     print(game.board)
    #     while winner == -2:
    #
    #         if game.get_next_player() == -1:
    #             move, probs = mcts1.run(1, use_bar=False)
    #         else:
    #             # move, probs = mcts2.run(9, use_bar=False)
    #             move = game.input_action()
    #             probs = []
    #         # legal_actions = game.get_legal_actions()
    #         # index = np.random.choice(np.arange(len(legal_actions)), 1)[0]
    #         # move = legal_actions[index]
    #
    #         game.do_action(move)
    #         print(game.board)
    #         print(move, probs)
    #         current_move_num += 1
    #         winner = game.check_win()
    #         if winner != -2:
    #             # print(winner)
    #             winners[winner + 1] += 1
    #         if winner == -2:
    #             mcts1.prune_tree(move)
    #             # mcts2.prune_tree(move)
    #     # raise ValueError
    # print(winners)

    # print(game.board)
    # move1, probs1 = mcts1.run(100000, use_bar=False)
    # move2, probs2 = mcts2.run(100000, use_bar=False)
    #
    # print(move1, move2)
    # print(probs1)
    # print(probs2)

    # winners = [0, 0, 0]
    # for _ in range(100):
    #     game = TicTacToe()
    #     mcts1 = MCTS(game,
    #                 None,
    #                 c_puct_init=2.5,
    #                 tau=0.0,
    #                 use_dirichlet=True,
    #                 fast_find_win=False)
    #
    #     mcts2 = MCTS(game,
    #                 None,
    #                 c_puct_init=2.5,
    #                 tau=0.0,
    #                 use_dirichlet=True,
    #                 fast_find_win=False)
    #     print(game.board)
    #     winner = -2
    #     while winner == -2:
    #         # if game.get_next_player() == -1:
    #         move, probs = mcts1.run(iteration_limit=1000, time_limit=None, use_bar=False)
    #         # else:
    #         #     move, probs = mcts2.run(iteration_limit=1000, time_limit=None, use_bar=False)
    #         game.do_action(move)
    #         print(game.board)
    #         print(move)
    #         print()
    #         # print(probs)
    #         winner = game.check_win()
    #         assert winner == game.check_win_MCTS(game.board, np.array(game.action_history), -game.get_next_player())
    #         if winner == -2:
    #             mcts1.prune_tree(move)
    #             # mcts2.prune_tree(move)
    #     print(winner)
    #     winners[winner + 1] += 1
    # print(winners)

    # print(game.board)
    # winner = -2
    # while winner == -2:
    #     if game.get_next_player() == -1:
    #         move = game.input_action()
    #         print("You played", move)
    #         # mcts = MCTS(game,
    #         #             build_config,
    #         #             session,
    #         #             c_puct_init=2.5,
    #         #             tau=0.01,
    #         #             use_dirichlet=True,
    #         #             fast_find_win=True)
    #         # move, probs = mcts.run(iteration_limit=10000, time_limit=None)
    #         game.do_action(move)
    #         print(game.board)
    #         mcts.prune_tree(move)
    #         winner = game.check_win()
    #     else:
    #         # mcts = MCTS(game,
    #         #             build_config,
    #         #             session,
    #         #             c_puct_init=2.5,
    #         #             tau=0.01,
    #         #             use_dirichlet=True,
    #         #             fast_find_win=True)
    #         move, probs = mcts.run(iteration_limit=50000, time_limit=None)
    #         game.do_action(move)
    #         # print("AI played", move)
    #         # print(probs)
    #         print(game.board)
    #
    #         mcts.prune_tree(move)
    #         winner = game.check_win()
    # print("player", winner, "won")
    # server.terminate()
