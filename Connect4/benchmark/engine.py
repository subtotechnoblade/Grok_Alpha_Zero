"""Shared pieces for the Connect 4 benchmark: positions, model sessions and the search used to pick a move."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
SEARCH = dict(c_puct_init=1.5, use_dirichlet=False, tau=0.0, fast_find_win=True)


def game_from(moves):
    from Connect4.game import Connect4
    game = Connect4()
    for col in moves:
        game.do_action(int(col))
    return game


def legal_columns(game):
    return [x for x in range(7) if game.board[0, x] == 0]


def model_path(run, gen):
    return str(Path(run) / str(gen) / "model.onnx")


def raw_session(path):
    import onnxruntime as rt
    return rt.InferenceSession(path, providers=PROVIDERS)


def channel_spec():
    from Connect4.game import Connect4
    from Transport import ChannelSpec
    return ChannelSpec({"inputs": (Connect4().get_input_state().shape, np.float32)},
                       {"policy": ((7,), np.float32), "value": ((1,), np.float32)}, max_rows=1)


def start_server(ctx, path, workers):
    from Client_Server import start_batch_server
    from Transport import create_slots, Wakeup
    spec = channel_spec()
    slots = create_slots(spec, workers)
    request_ready, events = Wakeup(ctx), [Wakeup(ctx) for _ in range(workers)]
    server = ctx.Process(target=start_batch_server, args=(spec, slots, PROVIDERS, path, request_ready, events),
                         daemon=True)
    server.start()
    return server, slots, [(slots[i], request_ready, events[i]) for i in range(workers)]


def client_session(channel):
    from Client_Server import Batched_Session
    slot, request_ready, event = channel
    return Batched_Session(channel_spec(), slot, request_ready, event)


def network_move(session, game):
    """The network's own pick: highest prior among legal moves, no search."""
    state = game.get_input_state()[None].astype(np.float32)
    policy, value = session.run(["policy", "value"], {"inputs": state})
    policy = np.asarray(policy[0], dtype=np.float64)
    legal = legal_columns(game)
    return int(legal[int(np.argmax(policy[legal]))]), policy, float(np.ravel(value)[0])


def search_move(session, game, sims, **overrides):
    """Most visited move after sims simulations from a fresh tree. session None = search without a network."""
    from MCTS import MCTS
    mcts = MCTS(game, session, True, **{**SEARCH, **overrides})
    move, stats = mcts.run(iteration_limit=sims, use_bar=False)
    visits = np.zeros(7, dtype=np.int64)
    for row in stats:
        visits[int(row[0])] = int(row[4])
    return int(move), visits
