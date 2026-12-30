import os
import time
import signal
from pathlib import Path

import h5py as h5
import numpy as np

from tqdm import tqdm
from warnings import warn

import multiprocessing as mp

from MCTS import MCTS, moves_left_utility
from MCTS_Gumbel import MCTS_Gumbel
from Playout_Cap import Playout_Cap, REASONS, completed_q_policy, policy_surprise

SEARCH_KINDS = REASONS + ("cheap",)

from Client_Server import Batched_Session, start_batch_server, create_wakeups
from Transport import ChannelSpec, create_slots

_stop_requested = {"value": False}


def _on_sigint(signum, frame):
    _stop_requested["value"] = True  # polled between moves


class Self_Play:
    def __init__(self,
                 game,
                 sess,
                 build_config: dict,
                 train_config: dict,
                 lock: mp.Lock,
                 folder_path: str,
                 generation: int):

        self.game = game
        self.sess = sess
        self.build_config = build_config
        self.train_config = train_config
        self.lock = lock
        self.folder_path = folder_path
        self.generation = generation
        self.wdl = bool(train_config.get("wdl_head", False))
        self.cap = Playout_Cap(train_config)
        self.use_cap = self.cap.enabled and generation > 0 and not train_config["use_gumbel"]
        self.record_cheap = self.use_cap and bool(train_config.get("cheap_policy_targets", False))
        self.surprise_weighting = bool(train_config.get("surprise_weighting", False)) and not train_config["use_gumbel"]
        self.full_completed_q = (bool(train_config.get("full_completed_q", False)) and generation > 0
                                 and not train_config["use_gumbel"])
        self.completed_q = dict(base=train_config.get("completed_q_base", 1.25),
                                power=train_config.get("completed_q_power", 0.4))

        leaves_per_batch = 1 if train_config["use_gumbel"] else self.train_config.get("leaves_per_batch", 1)
        self.cycles = self.train_config["MCTS_iteration_limit"] // leaves_per_batch
        self.iteration_limit = self.train_config["MCTS_iteration_limit"] if self.generation > 0 else self.cycles
        self.time_limit = self.train_config["MCTS_time_limit"]

        if train_config["use_gumbel"] is False:
            dirichlet_epsilon = 0.25
            self.mcts: MCTS = MCTS(game=self.game,
                                   session=self.sess if self.generation > 0 else None,
                                   use_njit=train_config["use_njit"],
                                   c_puct_init=self.train_config["c_puct_init"],
                                   fpu_reduction=self.train_config.get("fpu_reduction", 0.0),
                                   forced_playouts=self.train_config.get("forced_playouts", 0.0),
                                   explore_q_margin=self.train_config.get("explore_q_margin"),
                                   virtual_loss=self.train_config.get("virtual_loss", 1.0),
                                   leaves_per_batch=leaves_per_batch if self.generation > 0 else 1,
                                   max_collisions=self.train_config.get("max_collisions"),
                                   use_dirichlet=True,
                                   dirichlet_alpha=self.train_config["dirichlet_alpha"],
                                   dirichlet_epsilon=dirichlet_epsilon,
                                   tau=1.0,
                                   fast_find_win=False,
                                   track_draws=self.wdl,
                                   track_moves_left=bool(train_config.get("moves_left_head", False)),
                                   moves_left_utility=moves_left_utility(train_config))
        else:
            self.mcts_gumbel = self.create_MCTS_Gumbel()

    def create_MCTS_Gumbel(self):
        return MCTS_Gumbel(game=self.game,
                                 session=self.sess,
                                 use_gumbel_noise=True,
                                 use_njit=self.train_config["use_njit"],
                                 m=self.train_config["m"],
                                 c_visit=self.train_config["c_visit"],
                                 c_scale=self.train_config["c_scale"],
                                 activation_fn="stablemax" if self.build_config.get("use_stablemax") else "softmax")

    def _explore(self, ply):
        if ply % 2 == 0:
            return ply // 2 < self.train_config["num_explore_actions_first"]
        return (ply - 1) // 2 < self.train_config["num_explore_actions_second"]

    def _root_actions(self):
        root = self.mcts.root
        actions = [child.action_history[-1] for child in root.children]
        unexpanded = getattr(root, "child_legal_actions", None)
        if unexpanded is not None:
            actions += list(unexpanded[len(actions):])
        return actions

    def play(self):
        board_states = []
        improved_policies = []
        target_q = []
        target_d = []
        target_z = []
        plies, sample_weights, surprises, kinds = [], [], [], []
        search_counts = np.zeros(len(SEARCH_KINDS) + 2, dtype=np.int64)  # kinds..., moves, sims

        full = True  # the first root was built with noise
        actions_count = 0
        winner = -2
        capped = False
        while winner == -2 and actions_count < self.train_config["max_actions"]:
            if _stop_requested["value"]:
                return None  # Ctrl+C: drop the unfinished game, nothing is written
            state = self.game.get_input_state().copy()

            current_move_num = len(self.game.action_history)
            kind, net_value, sims = "random", 0.0, self.iteration_limit

            # using normal MCTS
            if not self.train_config["use_gumbel"]:
                explore = self._explore(current_move_num)
                self.mcts.update_hyperparams(tau=1.0 if explore else 0)

                if full or not self.use_cap:
                    kind = "explore" if explore else "random"
                    action, action_probs = self.mcts.run(
                        iteration_limit=self.iteration_limit,
                        time_limit=self.time_limit,
                        use_bar=False)
                else:
                    sims = self.cap.cheap_sims
                    action, action_probs = self.mcts.run(iteration_limit=sims, use_bar=False, exact=True)
                    root = self.mcts.root
                    if self.cap.needs_net_value or self.record_cheap:
                        net_value = self.mcts.root_value()
                    kind = self.cap.escalate(root.child_visits, root.child_values, self.mcts.root_priors(), net_value)
                    if kind is not None:
                        action, action_probs = self.mcts.run(iteration_limit=self.iteration_limit - sims,
                                                             use_bar=False, exact=True)
                        sims = self.iteration_limit

            # else if we are using gumbel we need to reset the tree class
            else:
                action, action_probs = self.mcts_gumbel.run(
                    iteration_limit=self.iteration_limit,
                    time_limit=self.time_limit, use_bar=False)

            search_counts[SEARCH_KINDS.index(kind or "cheap")] += 1
            search_counts[-2] += 1
            search_counts[-1] += sims

            if kind is not None or self.record_cheap:
                if kind is None:
                    root = self.mcts.root
                    policy = completed_q_policy(root.child_visits, root.child_values, self.mcts.root_priors(), net_value,
                                                **self.completed_q)
                    improved_policy = self.game.compute_policy_improvement(zip(self._root_actions(), policy))
                    sample_weights.append(self.train_config.get("cheap_target_weight", 0.25))
                    surprises.append(np.nan)
                else:
                    if self.full_completed_q:
                        root = self.mcts.root
                        policy = completed_q_policy(root.child_visits, root.child_values, self.mcts.root_priors(),
                                                    self.mcts.root_value(), **self.completed_q)
                        improved_policy = self.game.compute_policy_improvement(zip(self._root_actions(), policy))
                    else:
                        improved_policy = self.game.compute_policy_improvement(map(lambda x: x[:2], action_probs)) # This takes the first and seconds element of which is the [action, prob]
                    sample_weights.append(1.0)
                    if self.surprise_weighting:
                        root = self.mcts.root
                        surprises.append(policy_surprise(root.child_visits, self.mcts.root_priors()))
                    else:
                        surprises.append(np.nan)
                board_states.append(state)
                improved_policies.append(improved_policy)
                plies.append(current_move_num)
                kinds.append(kind or "cheap")

                # the played action's stats (gumbel doesn't always play the 0th action in action probs)
                played = next(entry for entry in action_probs if np.array_equal(entry[0], action))
                target_q.append(played[2])
                if self.wdl:
                    target_d.append(played[8])

                target_z.append(self.game.get_next_player())  # Important that this is before do_action()
                # the player that made this position's move, not the next player

            if current_move_num == 0 and self.train_config.get("opening_actions", False):
                sample_actions, weights = zip(*self.train_config["opening_actions"])
                sample_actions, weights = list(sample_actions), list(weights)
                sum_weights = sum(weights)
                if sum_weights < 1.0:
                    sample_actions.append(action)
                    weights.append(1.0 - sum_weights)
                sample_actions = np.array(sample_actions)

                idx = np.random.choice(len(sample_actions), size=1, p=weights, replace=False)[0]
                action = np.array(sample_actions[idx])

            self.game.do_action(action)

            winner = self.game.check_win()

            if winner == -2:  # or else there will be an error, because you are pruning a winning move
                if not self.train_config["use_gumbel"]:
                    if self.use_cap:
                        ply = len(self.game.action_history)
                        full = self._explore(ply) or self.cap.full_search(ply)
                        self.mcts.use_dirichlet = full  # root noise only on full searches
                    create_new_root = self.train_config.get("create_new_root", False)
                    self.mcts.prune_tree(action, create_new_root)
                else:
                    del self.mcts_gumbel
                    self.mcts_gumbel = self.create_MCTS_Gumbel()

            actions_count += 1
            if actions_count == self.train_config["max_actions"] and winner == -2:
                capped = True
                winner = 0 # simple cutoff in case the games get way too long.
                # winner == -2 guard: check_win already ran this ply, and a game can be
                # WON on the max_actions-th move. The unguarded version overwrote those
                # wins to draws - 188 games across gens 0-9, all stolen from player +1
                # (the mover on the final ply), zeroing their value targets and
                # inflating every draw rate in game_stats

        game_length = len(self.game.action_history)
        if not board_states:
            self._write(None, winner, game_length, search_counts)
            return 0
        board_states = np.array(board_states, dtype=self.game.board.dtype)
        improved_policies = np.array(improved_policies, dtype=np.float32)
        plies = np.array(plies, dtype=np.int64)

        target_q = np.array(target_q, dtype=np.float32).reshape((-1, 1))
        target_z = np.array(target_z, dtype=np.float32).reshape((-1, 1))
        target_z *= winner  # +1 where the mover won, -1 where it lost, 0 for a draw
        discount = self.train_config.get("value_discount", 1.0)
        if discount < 1.0:
            target_z *= (discount ** (game_length - 1 - plies)).astype(np.float32).reshape((-1, 1))

        sample_weights = np.array(sample_weights, dtype=np.float32)
        surprises = np.array(surprises, dtype=np.float64)
        full_rows = ~np.isnan(surprises)
        if self.surprise_weighting and full_rows.any() and surprises[full_rows].mean() > 0:
            sample_weights[full_rows] *= 0.5 + 0.5 * surprises[full_rows] / surprises[full_rows].mean()
        # augmentation

        # weighted average of q and z. q alone suffers from the horizon effect, z alone is
        # too noisy; q_weight = 0.5 is the even average from the oracle blog post
        q_weight = self.train_config.get("q_weight", 0.5)
        if self.generation == 0:
            # Generation 0 plays with NO network (session is None, see self_play_task), so
            # every non-terminal leaf evaluates to exactly 0.0 and rootQ carries only
            # whatever terminal outcomes the tree happened to reach. Blending that in does
            # not smooth z, it drags the target toward zero by a factor the later
            # generations never see. Warm up on the pure game outcome instead.
            q_weight = 0.0
        if self.wdl:
            z = target_z[:, 0]
            outcome = np.stack([(1 + z) / 2, (z == 0).astype(np.float32), (1 - z) / 2], axis=1).astype(np.float32)
            outcome[z == 0] = (0.0, 1.0, 0.0)
            q = target_q[:, 0]
            d = np.clip(np.array(target_d, dtype=np.float32), 0.0, 1.0 - np.abs(q))
            searched = np.stack([(1.0 - d + q) / 2, d, (1.0 - d - q) / 2], axis=1)
            target_values = ((1.0 - q_weight) * outcome + q_weight * searched).astype(np.float32)
        else:
            target_values = (1.0 - q_weight) * target_z + q_weight * target_q

        augmented_board_states, augmented_policies = self.game.augment_sample(board_states, improved_policies)
        augmented_values = np.repeat(np.expand_dims(target_values, 0), repeats=augmented_policies.shape[0], axis=0)
        opponent_policies = None
        if self.train_config.get("opponent_policy", False):
            perm = getattr(self.game, "opponent_policy_perm", None)
            opponent_policies = np.zeros_like(augmented_policies)
            consecutive = np.flatnonzero(plies[1:] == plies[:-1] + 1)
            following = augmented_policies[:, consecutive + 1]
            opponent_policies[:, consecutive] = following if perm is None else following[..., perm]
        aux_targets = None
        if self.train_config.get("aux_heads", False):
            aux_targets = self.game.compute_aux_targets(self.game.board, np.array(self.game.action_history))
            aux_targets = np.asarray(aux_targets, dtype=np.float32)[plies]
        moves_left = None
        if self.train_config.get("moves_left_head", False):
            moves_left = (game_length - plies).astype(np.float32)
            if capped:
                moves_left[:] = np.nan
        weighted = self.record_cheap or self.surprise_weighting
        rows = (augmented_board_states, augmented_policies, augmented_values, opponent_policies, aux_targets,
                sample_weights if weighted else None, moves_left)
        self._write(rows, winner, game_length, search_counts)
        return board_states.shape[0]

    def _write(self, rows, winner, game_length, search_counts):
        # Assume that a .h5 file has been created and the max moves dataset is already created
        with self.lock, h5.File(f"{self.folder_path}/Self_Play_Data.h5", "r+") as file:
            # [max_actions, total_actions, num_unaugmented_games, player -1 wins, draws, player 1 wins]
            if file["game_stats"][0] < game_length:
                file["game_stats"][0] = game_length

            file["game_stats"][2] += 1  # adds a game to num_unaugmented_games
            file["game_stats"][winner + 4] += 1  # adding winners/ draws

            if "search_stats" not in file:
                file.create_dataset("search_stats", data=np.zeros(len(search_counts), dtype=np.int64))
            file["search_stats"][...] = file["search_stats"][...] + search_counts

            if rows is None:
                return
            augmented_board_states, augmented_policies, augmented_values, opponent_policies, aux_targets, \
                sample_weights, moves_left = rows
            file["game_stats"][1] += augmented_board_states.shape[1]

            dataset_name = file.attrs.get("next_dataset")
            if dataset_name is None:
                dataset_name = sum(key.startswith("boards_") for key in file.keys())
            dataset_name = int(dataset_name)
            file.attrs["next_dataset"] = dataset_name + augmented_policies.shape[0]
            for inc in range(augmented_policies.shape[0]):
                file.create_dataset(f"boards_{dataset_name + inc}",
                                    maxshape=(None, *augmented_board_states[inc].shape[1:]),
                                    dtype=augmented_board_states[inc].dtype,
                                    data=augmented_board_states[inc],
                                    chunks=None)

                file.create_dataset(f"policies_{dataset_name + inc}",
                                    maxshape=(None, *augmented_policies[inc].shape[1:]),
                                    dtype=np.float32,
                                    data=augmented_policies[inc],
                                    chunks=None)

                file.create_dataset(f"values_{dataset_name + inc}",
                                    maxshape=(None, *augmented_values[inc].shape[1:]),
                                    dtype=np.float32,
                                    data=augmented_values[inc],
                                    chunks=None)

                if opponent_policies is not None:
                    file.create_dataset(f"opponent_policies_{dataset_name + inc}",
                                        maxshape=(None, *opponent_policies[inc].shape[1:]),
                                        dtype=np.float32,
                                        data=opponent_policies[inc],
                                        chunks=None)

                if aux_targets is not None:
                    file.create_dataset(f"aux_heads_{dataset_name + inc}",
                                        maxshape=(None, *aux_targets.shape[1:]),
                                        dtype=np.float32,
                                        data=aux_targets,
                                        chunks=None)

                if moves_left is not None:
                    file.create_dataset(f"moves_left_{dataset_name + inc}", maxshape=(None,), dtype=np.float32,
                                        data=moves_left, chunks=None)

                if sample_weights is not None:
                    file.create_dataset(f"sample_weights_{dataset_name + inc}",
                                        maxshape=(None,),
                                        dtype=np.float32,
                                        data=sample_weights,
                                        chunks=None)


def starting_game(game_class, train_config):
    game = game_class()
    book = train_config.get("opening_positions") or []
    roll = np.random.random()
    for moves, prob in book:
        if roll < prob:
            for move in moves:
                game.do_action(np.array(move, dtype=np.uint8))
            break
        roll -= prob
    return game


def self_play_task(worker_id,
                   info,
                   game_class,
                   channel_spec,
                   build_config: dict,
                   train_config: dict,
                   lock: mp.Lock,
                   folder_path: str,
                   generation: int,
                   claimed,
                   total: int,
                   progress,
                   stats_q,
                   request_ready=None,
                   response_ready=None,
                   count_positions=False):
    # This worker lives for the whole generation and pulls games until the shared counter
    # runs out. Everything before the loop is paid ONCE instead of once per game: the
    # process spawn, the session, the numba warm up, and the memo below.
    signal.signal(signal.SIGINT, _on_sigint)
    if train_config.get("worker_nice", 0) and hasattr(os, "nice"):
        os.nice(train_config["worker_nice"])
    np.random.seed()  # once per PROCESS. Never per game: pointless at best, and a fixed
    # value here would correlate every worker's games with each other.
    import onnxruntime as rt
    session = None
    if generation > 0:
        if train_config["use_inference_server"]:
            session = Batched_Session(channel_spec, info, request_ready, response_ready)
        else:
            providers, onnx_path = info
            if any("OpenVINO" in (p[0] if isinstance(p, tuple) else p) for p in providers):
                import openvino  # noqa: F401  without it onnxruntime silently drops to its own CPU path
            options = rt.SessionOptions()
            if train_config.get("cpu_inference_threads", 0) and providers[0] == "CPUExecutionProvider":
                options.intra_op_num_threads = train_config["cpu_inference_threads"]
                options.inter_op_num_threads = 1
            session = rt.InferenceSession(onnx_path, sess_options=options, providers=providers)

        if train_config.get("max_cache_depth", 0) not in [None, 0]: # so both 0 and None are excluded
            from Session_Cache import Cache_Wrapper
            average, random = train_config.get("symmetric_cache_evals"), train_config.get("random_symmetry_evals")
            session = Cache_Wrapper(session, train_config["max_cache_depth"],
                                    symmetries=game_class if average or random else None,
                                    average_symmetries=bool(average), random_symmetries=bool(random),
                                    max_rows=channel_spec.max_rows if train_config["use_inference_server"] else None)
            # Wrapped ONCE here, so this single memo is shared by every game this worker
            # plays AND by the whole search inside each game (Self_Play hands the same
            # session object to both trees). That sharing is the point, not an accident.

    while not _stop_requested["value"]:
        # Claim one game. The read and the increment must happen under the SAME lock
        # acquisition, otherwise two workers can both see the last index and the
        # generation overshoots total.
        if count_positions:
            with progress.get_lock():
                if progress.value >= total:
                    break
        else:
            with claimed.get_lock():
                if claimed.value >= total:
                    break
                claimed.value += 1

        num_positions = Self_Play(starting_game(game_class, train_config),
                                  session,
                                  build_config,
                                  train_config,
                                  lock,
                                  folder_path,
                                  generation).play()
        # a fresh Self_Play per game is intended, it owns self.game and mutates it
        if num_positions is None:
            break
        with progress.get_lock():
            progress.value += num_positions if count_positions else 1

    # Hand the memo stats to the parent rather than printing here: the tqdm bar is live
    # in the parent and its \r redraws overwrite anything a worker writes to the terminal.
    # Always put exactly one item so the parent knows how many to expect.
    if generation > 0 and train_config.get("max_cache_depth", 0) not in [None, 0]:
        stats_q.put((worker_id, session.stats()))
    else:
        stats_q.put((worker_id, None))

    if train_config["use_inference_server"] and generation > 0:
        if session is not None:
            getattr(session, "session", session).client.close()  # numpy views must go before the slot closes
        info.close()


def convert_shape(shape):
    assert len(shape) > 0
    str_shape = ""
    for dim in shape:
        str_shape += f"{dim}x"
    return str_shape[:-1]


def games_for_generation(train_config, generation):
    """Generation 0 may run a larger book than the rest. .get keeps plain-dict configs working."""
    initial = train_config.get("initial_games_per_generation")
    if generation == 0 and initial:
        return int(initial)
    return int(train_config["games_per_generation"])


def positions_for_generation(train_config, generation):
    """Position target for this generation, or None to stop on a game count instead."""
    initial = train_config.get("initial_positions_per_generation")
    if generation == 0 and initial:
        return int(initial)
    target = train_config.get("positions_per_generation")
    return None if target is None else int(target)


def run_self_play(game_class,
                  configs,
                  folder_path,
                  per_process_wait_time=1e-3,
                  on_progress=None):
    build_config, train_config, optimizer_config = configs
    if not os.path.exists(f"{folder_path}/Self_Play_Data.h5"):
        raise ValueError("Dataset file hasn't been created. Self play depends on that file!")

    generation = int(Path(folder_path).name)  # separator agnostic, see Dataloader
    target_positions = positions_for_generation(train_config, generation)
    count_positions = target_positions is not None
    target = target_positions if count_positions else games_for_generation(train_config, generation)
    unit = "positions" if count_positions else "games"

    with h5.File(f"{folder_path}/Self_Play_Data.h5") as dataset_file:
        num_left = int(target - dataset_file["game_stats"][1 if count_positions else 2])

    if num_left <= 0:
        print(f"Finished generating {target} {unit}!")
        return

    num_workers = train_config["num_workers"]
    if not count_positions and num_left < num_workers:
        num_workers = num_left

    game = game_class()
    input_state = game.get_input_state()
    inputs_shape = input_state.shape
    # integer and bool states travel as they are (int8 is 4x less than float32), anything else as float32
    wire_dtype = (np.dtype(train_config["nn_input_dtype"]) if train_config.get("nn_input_dtype")
                  else input_state.dtype if input_state.dtype.kind in "biu" else np.float32)
    policy_shape = game.policy_shape
    str_board_shape = convert_shape(inputs_shape)
    del game, input_state
    leaves_per_batch = train_config.get("leaves_per_batch", 1) if not train_config["use_gumbel"] else 1

    import onnxruntime as rt
    available_providers = rt.get_available_providers()
    onnx_file_path = f"{folder_path}/model.onnx"
    if train_config["use_gpu"]:
        if train_config["use_tensorrt"]:
            max_shape = train_config["num_workers"] * leaves_per_batch
            onnx_file_path = f"{folder_path}/TRT_cache/model_ctx.onnx"

            providers = [
                ('TensorrtExecutionProvider', {
                    "trt_engine_cache_enable": True,
                    "trt_dump_ep_context_model": True,
                    "trt_builder_optimization_level": 5,
                    "trt_auxiliary_streams": 0,

                    "trt_ep_context_file_path": f"{folder_path}/TRT_cache/",
                    "trt_profile_min_shapes": f"inputs:1x{str_board_shape}",
                    "trt_profile_max_shapes": f"inputs:{max_shape}x{str_board_shape}",
                    "trt_profile_opt_shapes": f"inputs:{max_shape}x{str_board_shape}",
                }),
                'CUDAExecutionProvider',
                'CPUExecutionProvider']
            # inference precision is independent of the TRAINING precision policy. falling
            # back to the old mixed_precision gate keeps games without the key unchanged
            if train_config.get("trt_fp16",
                                build_config.get("mixed_precision") == "mixed_float16"):
                providers[0][1]["trt_fp16_enable"] = True
        elif "CUDAExecutionProvider" in available_providers:
            providers = [
                'CUDAExecutionProvider',
                'CPUExecutionProvider']
        elif "DmlExecutionProvider" in available_providers:
            # on a machine with more than one DX12 adapter, DirectML picks one for you.
            # measured here: device 0 is the 760M igpu, device 1 is the rtx 2060, and the
            # default lands on the 2060. Set dml_device_id in train_config to pin it
            dml_device_id = train_config.get("dml_device_id")
            providers = [
                ('DmlExecutionProvider', {"device_id": dml_device_id})
                if dml_device_id is not None else 'DmlExecutionProvider',
                'CPUExecutionProvider']
        else:
            raise RuntimeError("No GPU execution providers available")
    elif train_config.get("use_openvino") and "OpenVINOExecutionProvider" in available_providers:
        threads = train_config.get("cpu_inference_threads", 0)
        providers = [('OpenVINOExecutionProvider', {"device_type": "CPU", **({"num_of_threads": str(threads)}
                                                                              if threads else {})}),
                     'CPUExecutionProvider']
    else:
        providers = ['CPUExecutionProvider']

    channel_spec = ChannelSpec({"inputs": (inputs_shape, wire_dtype)},
                               {"policy": (policy_shape, np.float32), "value": ((1,), np.float32),
                                **({"draw": ((1,), np.float32)} if train_config.get("wdl_head", False) else {}),
                                **({"moves_left": ((1,), np.float32)} if train_config.get("moves_left_head", False)
                                   else {})},
                               max_rows=leaves_per_batch)

    print(
        f"Running with {num_workers} workers for {num_left} {unit} with {onnx_file_path} for generation: {generation}!\n")
    bar = tqdm(total=num_left, desc=f"Generating self play {unit}")
    shms = []
    request_ready, response_events = None, [None] * num_workers
    use_server = train_config["use_inference_server"] and generation > 0
    if use_server:
        shms = create_slots(channel_spec, num_workers)
        request_ready, response_events = create_wakeups(num_workers)
        server = mp.Process(target=start_batch_server, args=(channel_spec,
                                                             shms,
                                                             providers,
                                                             onnx_file_path,
                                                             request_ready,
                                                             response_events,
                                                             train_config.get("dml_bucket_step", 4),
                                                             train_config.get("cpu_inference_threads", 0)))
        server.start()

    lock = mp.Lock()
    progress = mp.Value("i", 0)
    stats_q = mp.Queue()

    # Games are claimed one at a time from this counter instead of being split up front.
    # A static split makes the generation as long as its SLOWEST worker's share: whoever
    # finishes early exits and its cores idle while the stragglers grind out the tail.
    # Pulling on demand self-corrects for any cause of imbalance (slow core, unlucky run
    # of long games, worse memo hit rate) without needing to know which one it was, and
    # bounds the tail at one game instead of one share.
    #
    # This does NOT disturb what the old comment here protected: workers still spawn once
    # and live the whole generation, so worker i still owns shm slot i for its entire
    # life, which is the invariant Batched_Session wants. Only the loop bound moved.
    claimed = mp.Value("i", 0)

    jobs = []
    for worker_id in range(num_workers):
        worker = mp.Process(target=self_play_task,
                            args=(worker_id,
                                  shms[worker_id] if use_server else [providers,
                                                                                                onnx_file_path],
                                  game_class,
                                  channel_spec,
                                  build_config,
                                  train_config,
                                  lock,
                                  folder_path,
                                  generation,
                                  claimed,
                                  num_left,
                                  progress,
                                  stats_q,
                                  request_ready,
                                  response_events[worker_id],
                                  count_positions),
                            name=f"{worker_id}")
        worker.start()
        jobs.append(worker)

    last = 0
    try:
        while any(worker.is_alive() for worker in jobs):
            time.sleep(0.25)  # the old loop polled is_alive() with no sleep, pinning a core
            current = min(progress.value, num_left)
            if current > last:
                bar.update(current - last)
                last = current
                if on_progress is not None:
                    on_progress(lock)

            if use_server and not server.is_alive():
                # Without this the run hangs forever: Batched_Session.run waits on the
                # shared memory flag with no timeout, so a dead server leaves every worker
                # burning a core while still reporting is_alive() == True.
                for worker in jobs:
                    worker.terminate()
                for shm in shms:
                    shm.unlink()
                raise RuntimeError("Inference server died mid generation, self play cannot continue")
    except KeyboardInterrupt:
        bar.close()
        print("\nStopping: waiting for workers to finish any game they are saving...")
        for worker in jobs:
            worker.join()
        if use_server:
            server.terminate()
            for shm in shms:
                shm.unlink()
        raise
    bar.update(min(progress.value, num_left) - last)
    bar.close()

    # Drain before joining: a process that has queued items does not exit until they are
    # flushed, and the bar is closed now so these lines will not be overwritten.
    memo_stats = []
    for _ in range(len(jobs)):
        try:
            worker_id, s = stats_q.get(timeout=10)
            if s is not None:
                memo_stats.append((worker_id, s))
        except Exception:
            break  # a crashed worker never reported, the exitcode check below handles it
    for worker_id, s in sorted(memo_stats):
        print(f"worker {worker_id}: memo {s['hits']} hits / {s['misses']} misses "
              f"({s['hit_rate']:.1%} hit rate), {s['entries']} entries")

    for worker in jobs:
        worker.join()
        if worker.exitcode != 0:
            if use_server:
                server.terminate()
            for shm in shms:
                shm.unlink()
            raise RuntimeError("Main process stopped as self play worker ran into an error")

    if use_server:
        server.terminate()
        for shm in shms:
            shm.unlink()

    with h5.File(f"{folder_path}/Self_Play_Data.h5", "r") as file:
        done = int(file["game_stats"][1 if count_positions else 2])
    if done < target:
        warn(f"Generation ended {target - done} {unit} short. "
             f"Re-running this generation will top it up.")


if __name__ == "__main__":
    import os
    import shutil
    import time

    # os.environ["NUMBA_CACHE_DIR"] = "numba_cache/"
    # Testing code for validation
    # from Gomoku.game import Gomoku
    # from Gomoku.config import build_config, train_config
    from TicTacToe.game import TicTacToe
    from TicTacToe.config import build_config, train_config
    from Game_Tester import Game_Tester

    folder_path = "TicTacToe/Grok_Zero_Train/0"
    # Game_Tester(TicTacToe).test()

    if os.path.exists(f"{folder_path}/Self_Play_Data.h5"):
        os.remove(f"{folder_path}/Self_Play_Data.h5")

    if os.path.exists(f"{folder_path}/Cache"):
        shutil.rmtree(f"{folder_path}/Cache")  # stale folder from the old disk cache

    with h5.File(f"{folder_path}/Self_Play_Data.h5", "w", libver="latest") as file:
        # file.create_dataset(f"max_actions", maxshape=(1,), dtype=np.uint32, data=np.zeros(1,))
        # file.create_dataset(f"num_unaugmented_games", maxshape=(1,), dtype=np.uint32, data=np.zeros(1,))
        file.create_dataset(f"game_stats", maxshape=(6,), dtype=np.uint32, data=np.zeros(6, ))

    run_self_play(TicTacToe, build_config, train_config, folder_path)

    with h5.File(f"{folder_path}/Self_Play_Data.h5", "r") as file:
        # print(file.keys())
        # print(file["game_stats"][:])
        #
        #
        # print(file['boards_0'].shape)
        # print(file['policies_0'].shape)
        # print(file['values_0'].shape)
        #
        # print(file['boards_0'][:])
        # print(file['policies_0'][:].reshape((-1, 3, 3)))
        print((len(file.keys()) - 1) // 3)
        # for i in range(file["max_actions"][0]):
        #     print(file["boards_0"][i])
        # print(len(file["boards_1"]))

        # for i in range(train_config["num_workers"]):
        #     print(file[f'boards_{i}'][1])


    def Print_Stats(folder_path):
        with h5.File(f"{folder_path}/Self_Play_Data.h5", "r", libver="latest") as file:
            max_actions, total_actions, num_unaugmented_games, player1_wins, draws, player2_wins = file["game_stats"][:]
            print("---------Game Statistics---------")
            print(f"Longest game is: {max_actions} actions long!")
            print(f"Average moves: {round(total_actions / num_unaugmented_games, 4)}")
            print(f"Player -1 winrate: {round(player1_wins / num_unaugmented_games, 4)}")
            print(f"Draw rate: {round(draws / num_unaugmented_games, 4)}")
            print(f"Player 1 winrate: {round(player2_wins / num_unaugmented_games, 4)}\n")


    Print_Stats(folder_path)
