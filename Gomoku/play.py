import pygame
import numpy as np
from typing import overload
from glob import glob
from tqdm import tqdm

import onnxruntime as rt
import threading
import time
from MCTS import MCTS

from Gomoku.game import Gomoku

pygame.init()

# import ctypes

# ctypes.windll.user32.SetProcessDPIAware()

screen = pygame.display.set_mode((1260, 800), flags=pygame.RESIZABLE)
LIME_GREEN = (120, 190, 33)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

tile_size = 800 / (15 + 1)

background = pygame.image.load('background.jpeg').convert()


class Button:
    def __init__(self, rect, return_value, color:tuple = (255, 255, 255), text: str = "", text_size=20):
        self.start_x, self.start_y, self.width, self.height = rect
        self.return_value = return_value
        self.color = color
        self.rect = pygame.Rect(rect)
        font = pygame.font.Font('freesansbold.ttf', text_size)
        self.text = font.render(str(text), True, BLACK)

    def Get_info(self):
        return self.rect, self.color, self.text

    def Clicked(self, mouse_x, mouse_y):
        if self.start_x <= mouse_x <= self.start_x + self.width and self.start_y <= mouse_y <= self.start_y + self.height:
            return self.return_value
        return False


class Button_Manager:
    def __init__(self, screen):
        self.screen = screen
        self.buttons = set()
        pass

    def Add_button(self, new_button: Button):
        assert isinstance(new_button, Button)
        assert new_button not in self.buttons
        self.buttons.add(new_button)

    def Render_button(self):
        for button in self.buttons:
            pygame.draw.rect(self.screen, button.color, button.rect)

    def Check_clicked(self, mouse_coords):
        mouse_x, mouse_y = mouse_coords
        for button in self.buttons:
            if return_value := button.Clicked(mouse_x, mouse_y):
                return return_value
        return None

    # @overload
    # def Check_clicked(self, mouse_x, mouse_y):
    #     for button in self.buttons:
    #         if return_value := button.Clicked(mouse_x, mouse_y):
    #             return return_value
    #     return None



def draw_background():
    screen.blit(background, (0, 0))


def draw_board():
    for y in range(15 + 1):
        pygame.draw.line(screen, BLACK, (tile_size, y * tile_size - 1), (15 * tile_size, y * tile_size - 1),
                         width=2)
    for x in range(15 + 1):
        pygame.draw.line(screen, BLACK, (x * tile_size - 1, tile_size), (x * tile_size - 1, (15 * tile_size)),
                         width=2)

    # Centre circle
    pygame.draw.circle(screen, BLACK, (400, 400), 10)

    for x in range(2):
        pygame.draw.circle(screen, BLACK, (200 + 400 * x, 200), 7)
    for x in range(2):
        pygame.draw.circle(screen, BLACK, (200 + 400 * x, 600), 7)


def draw_move(moves):
    if not moves:
        return
    x, y = moves[-1]
    pygame.draw.circle(screen, LIME_GREEN, (tile_size * (x + 1), tile_size * (y + 1)), 30)
    font = pygame.font.Font('freesansbold.ttf', 20)

    for move_num, move in enumerate(moves):
        move_num += 1
        x, y = move
        if move_num % 2 == 0:
            pygame.draw.circle(screen, WHITE, (tile_size * (x + 1), tile_size * (y + 1)), 20)
            render_move_num = font.render(str(move_num), True, BLACK)
            screen.blit(render_move_num, (tile_size * (x + 1) - 11, tile_size * (y + 1) - 10))
        else:
            pygame.draw.circle(screen, BLACK, (tile_size * (x + 1), tile_size * (y + 1)), 20)
            render_move_num = font.render(str(move_num), True, WHITE)
            screen.blit(render_move_num, (tile_size * (x + 1) - 11, tile_size * (y + 1) - 10))

    # pygame.display.update()


coord_list = []
for i in range(15):
    temp_list = []
    y = i * tile_size + 25
    for o in range(15):
        x = o * tile_size + 25
        temp_list.append([x, y, x + tile_size, y + tile_size])
    coord_list.append(temp_list)


def human_move(position, input_board):
    board = input_board.copy()
    cursor_x, cursor_y = position
    for y_move, row in enumerate(coord_list):
        for x_move, (start_x, start_y, end_x, end_y) in enumerate(row):
            if start_y <= cursor_y <= end_y and start_x <= cursor_x <= end_x:
                if board[y_move][x_move] == 0:
                    return x_move, y_move
                return None, None
    return None, None


w, h = 15, 15

game = Gomoku()
# game.do_action((7, 7))
# game.do_action((7, 8))
# game.do_action((8, 8))
# game.put((8, 6))
# game.put((7, 6))
# game.put((7, 5))
# game.put((5, 7))
# game.put((6, 7))
# game.put((6, 5))
# game.put((8, 7))
# game.put((8, 5))
# game.put((8, 9))
# game.put((7, 8))
# game.put((8, 10))
# game.put((8, 4))
# game.put((6, 8))
# game.put((9, 3))
# game.put((10, 2))
# game.put((9, 8))
# game.put((7, 10))
# game.put((7, 9))
# game.put((5, 8))
# game.put((4, 8))
# game.put((6, 9))
#
# game.put((7, 7))
# game.put((5, 7))
# game.put((8, 6))
# game.put((6, 8))
# game.put((7,9))
# game.put((6, 6))
# game.put((7, 5))
# game.put((7, 8))
# game.put((9, 7))
# game.put((10, 8))
# game.put((6, 4))
# game.put((5, 3))
# game.put((8, 8))
# game.put((6, 10))
# game.put((8, 7))
# game.put((6, 7))
# game.put((6, 9))
# game.put((5, 6))


# ---------------- settings ----------------
mode = 1
# mode 3, human_player_move = 1, for human against human
# mode 1 for the bottom
human_player_move = 1
# 1 for human becoming the first move
# 2 for human to become the second move
# 3 for AI to play against itself

OPENING = []
# OPENING = [(7, 7), (8, 7), (8, 3)]
# (x, y), y counted from the top; the engine opens (7, 7) itself when this is empty

total_iterations = 2000
time_limit = None
ponder = True  # keep searching on the human's turn, the tree carries over to the engine's move
ponder_limit = 200000  # stop pondering after this many sims to cap memory

show_overlay = False  # False starts with only the top move on the board, H toggles the full line either way

MCTS_KWARGS = dict(c_puct_init=2.0,
                   fpu_reduction=0.2,
                   tau=0.0,
                   dirichlet_alpha=0.05,
                   use_dirichlet=0,
                   fast_find_win=False,
                   leaves_per_batch=32,
                   virtual_loss=1.0)
# ------------------------------------------

providers = [
    # ('TensorrtExecutionProvider', {
    #     "trt_engine_cache_enable": True,
    #     "trt_dump_ep_context_model": True,
    #     "trt_builder_optimization_level": 5,
    #     "trt_auxiliary_streams": 0,
    #     # "trt_ep_context_file_path": "Gomoku/Cache/",
    #
    #     # "trt_profile_min_shapes": f"inputs:1x15x15,input_state:{num_layers}x2x1x{embed_size},input_state_matrix:{num_layers}x1x{num_heads}x{embed_size // num_heads}x{embed_size // num_heads}",
    #     # "trt_profile_max_shapes": f"inputs:{max_shape}x15x15,input_state:{num_layers}x2x{max_shape}x{embed_size},input_state_matrix:{num_layers}x{max_shape}x{num_heads}x{embed_size // num_heads}x{embed_size // num_heads}",
    #     # "trt_profile_opt_shapes": f"inputs:{opt_shape}x15x15,input_state:{num_layers}x2x{opt_shape}x{embed_size},input_state_matrix:{num_layers}x{opt_shape}x{num_heads}x{embed_size // num_heads}x{embed_size // num_heads}",
    # }),
    # 'CUDAExecutionProvider',
    'CPUExecutionProvider'
]
# session = rt.InferenceSession("Grok_Zero_Train/10/TRT_cache/model_ctx.onnx", providers=providers)
# session = rt.InferenceSession("Grok_Zero_Train/16/TRT_cache/model_ctx.onnx", providers=[("TensorrtExecutionProvider", {"trt_fp16_enable": True}), "CUDAExecutionProvider", "CPUExecutionProvider"])
session = rt.InferenceSession("Grok_Zero_Train/16/model.onnx", providers=["DmlExecutionProvider", "CPUExecutionProvider"])
# mcts = MCTS_Gumbel(game,
#                     # None,
#                     session,
#                     False,
#                     None,
#                     m=64,
#                     c_visit=50.0,
#                     c_scale=1.0,
#                     fast_find_win=False,
#                     activation_fn="softmax")
class Background_MCTS:
    """Compiles the search kernel in the background, builds the real tree from the current position on first use."""

    def __init__(self, *args, **kwargs):
        self._args, self._kwargs, self._mcts = args, kwargs, None
        self._warmup = threading.Thread(target=MCTS, args=(Gomoku(), None, True), daemon=True)
        self._warmup.start()

    def __getattr__(self, name):
        if self._mcts is None:
            self._warmup.join()
            self._mcts = MCTS(*self._args, **self._kwargs)
            if name == "prune_tree":
                return lambda *args, **kwargs: None
        return getattr(self._mcts, name)


mcts = Background_MCTS(game, session, True, **MCTS_KWARGS)

COLS = "ABCDEFGHIJKLMNO"
PANEL_X = 800
PANEL_BG = (28, 30, 34)
PANEL_TEXT = (225, 228, 232)
PANEL_DIM = (140, 146, 156)
PANEL_GOOD = (120, 200, 120)
CANDIDATE = (70, 150, 255)


def move_name(action):
    return f"{COLS[int(action[0])]}{15 - int(action[1])}"


def principal_variation(child, max_len=16):
    pv, node = [child.action_history[-1]], child
    while node.is_terminal is None and len(pv) < max_len:
        kids = node.children
        if not kids:
            break
        if kids[0].is_terminal is not None:
            node = next((c for c in kids if c.is_terminal != 0), kids[0])
            pv.append(node.action_history[-1])
            break
        visits = node.child_visits[:len(kids)]
        best = int(np.argmax(visits))
        if visits[best] == 0:
            break
        node = kids[best]
        pv.append(node.action_history[-1])
    return pv, node.is_terminal


def analyse(mcts, mover, base_len, top=8):
    root = mcts.root
    k = len(root.children)
    visits = np.asarray(root.child_visits[:k], dtype=np.float64)
    total = max(visits.sum(), 1.0)
    lines = []
    for i in np.argsort(-visits, kind="stable")[:top]:
        child = root.children[i]
        pv, result = principal_variation(child)
        lines.append({"action": child.action_history[-1], "visits": int(visits[i]), "share": visits[i] / total,
                      "q": float(root.child_values[i]) / max(visits[i], 1.0), "prior": float(root.child_prob_priors[i]),
                      "pv": pv, "result": result})
    return {"lines": lines, "mover": mover, "base_len": base_len, "tree": int(total)}


class Engine:
    """Runs the search in a thread so the panel can show the tree as it grows."""

    def __init__(self):
        self.thread = None
        self.result = None
        self.info = None
        self.sims = 0
        self.total = 0
        self.start_time = 0.0
        self.elapsed = 0.0
        self.last_poll = 0.0
        self.mcts = None
        self.mover = -1
        self.base_len = 0
        self.eval_history = []
        self.ponder_thread = None
        self.ponder_stop = False
        self.ponder_len = -1

    @property
    def thinking(self):
        return self.thread is not None and self.thread.is_alive()

    @property
    def pondering(self):
        return self.ponder_thread is not None and self.ponder_thread.is_alive()

    def reset(self):
        self.stop_ponder()
        self.thread = self.result = self.info = None
        self.eval_history = []
        self.ponder_len = -1

    def ponder(self, mcts, game):
        if self.thinking or self.pondering or self.ponder_len == len(game.action_history):
            return
        self.mcts, self.total, self.sims = mcts, ponder_limit, 0
        self.mover, self.base_len = game.get_next_player(), len(game.action_history)
        self.ponder_len = self.base_len
        self.ponder_stop = False
        self.ponder_thread = threading.Thread(target=self._ponder, args=(mcts,), daemon=True)
        self.ponder_thread.start()

    def _ponder(self, mcts):
        self.start_time = time.time()
        while not self.ponder_stop and self.sims < ponder_limit:
            self.sims += mcts._run_batch(mcts.leaves_per_batch)
            self.elapsed = time.time() - self.start_time

    def stop_ponder(self):
        if self.ponder_thread is not None:
            self.ponder_stop = True
            self.ponder_thread.join()
            self.ponder_thread = None

    def step(self, mcts, game, total):
        if self.result is not None:
            move, self.result, self.thread = self.result, None, None
            return move
        if self.thread is None:
            self.mcts, self.total, self.sims = mcts, total, 0
            self.mover, self.base_len = game.get_next_player(), len(game.action_history)
            self.info = None
            self.thread = threading.Thread(target=self._think, args=(mcts, total, self.mover, self.base_len), daemon=True)
            self.thread.start()
        return None, None

    def _think(self, mcts, total, mover, base_len):
        self.start_time = time.time()
        while self.sims < total:
            self.sims += mcts._run_batch(min(mcts.leaves_per_batch, total - self.sims))
            self.elapsed = time.time() - self.start_time
        info = analyse(mcts, mover, base_len)
        self.info = info
        best = info["lines"][0]
        q_black = best["q"] if mover == -1 else -best["q"]
        self.eval_history.append((base_len + 1, (q_black + 1) / 2))
        print(f"move {base_len + 1}  sims {self.sims}  {self.sims / max(self.elapsed, 1e-9):.0f}/s  "
              f"q {best['q']:+.3f}  pv {' '.join(move_name(a) for a in best['pv'])}")
        self.result = tuple(int(v) for v in best["action"])

    def poll(self):
        if (self.thinking or self.pondering) and self.sims > 0 and time.time() - self.last_poll > 0.15:
            self.last_poll = time.time()
            try:
                self.info = analyse(self.mcts, self.mover, self.base_len)
            except Exception:
                pass

engine = Engine()
overlay_on = True
best_only = not show_overlay
font_title = pygame.font.SysFont("consolas", 22, bold=True)
font_row = pygame.font.SysFont("consolas", 16, bold=True)
font_small = pygame.font.SysFont("consolas", 14)
font_label = pygame.font.SysFont("consolas", 14, bold=True)


def blit(text, font, colour, x, y):
    screen.blit(font.render(text, True, colour), (x, y))


def result_text(line, mover):
    if line["result"] is None:
        return None
    if line["result"] == 0:
        return "draw"
    winner = "Black" if line["result"] == -1 else "White"
    moves = (len(line["pv"]) + 1) // 2 if line["result"] == mover else len(line["pv"]) // 2
    return f"{winner} wins in {moves}"


def draw_coordinates():
    for i in range(15):
        label = font_label.render(COLS[i], True, BLACK)
        screen.blit(label, label.get_rect(center=(tile_size * (i + 1), tile_size * 0.45)))
        label = font_label.render(str(15 - i), True, BLACK)
        screen.blit(label, label.get_rect(center=(tile_size * 0.45, tile_size * (i + 1))))


def draw_overlay(game):
    info = engine.info
    if not overlay_on or info is None or not info["lines"] or turn != len(game.action_history):
        return
    played = len(game.action_history) - info["base_len"]
    if played > 1:
        return
    layer = pygame.Surface((800, 800), pygame.SRCALPHA)
    if played == 0 and not best_only:
        for rank, line in enumerate(info["lines"][1:5], 2):
            x, y = (int(v) for v in line["action"])
            centre = (tile_size * (x + 1), tile_size * (y + 1))
            pygame.draw.circle(layer, (*CANDIDATE, 230), centre, 12)
            label = font_label.render(str(rank), True, WHITE)
            layer.blit(label, label.get_rect(center=centre))
    for ply, action in enumerate(info["lines"][0]["pv"][:1 if best_only else 8]):
        x, y = (int(v) for v in action)
        if game.board[y][x] != 0:
            continue
        colour = BLACK if (info["mover"] == -1) == (ply % 2 == 0) else WHITE
        centre = (tile_size * (x + 1), tile_size * (y + 1))
        pygame.draw.circle(layer, (*colour, 165), centre, 20)
        pygame.draw.circle(layer, (*LIME_GREEN, 255) if ply == 0 else (90, 90, 90, 200), centre, 20, 3 if ply == 0 else 1)
        label = font_label.render(str(info["base_len"] + 1 + ply), True, WHITE if colour == BLACK else BLACK)
        layer.blit(label, label.get_rect(center=centre))
    screen.blit(layer, (0, 0))


def draw_panel(game):
    pygame.draw.rect(screen, PANEL_BG, (PANEL_X, 0, screen.get_width() - PANEL_X, screen.get_height()))
    x, y = PANEL_X + 16, 14
    info = engine.info
    status = "thinking" if engine.thinking else "pondering" if engine.pondering else "idle"
    rate = engine.sims / max(engine.elapsed, 1e-9)
    blit(f"Gen 12  {status}", font_title, PANEL_TEXT, x, y)
    y += 30
    tree = f"  tree {info['tree']:,}" if info else ""
    blit(f"sims {engine.sims}/{engine.total}  {rate:,.0f}/s  {engine.elapsed:.1f}s{tree}", font_small, PANEL_DIM, x, y)
    y += 24
    if info is None or not info["lines"]:
        blit("waiting for the engine's turn", font_small, PANEL_DIM, x, y)
        draw_eval_graph()
        return
    best = info["lines"][0]
    mover_name = "Black" if info["mover"] == -1 else "White"
    q_black = best["q"] if info["mover"] == -1 else -best["q"]
    black_share = (q_black + 1) / 2

    bar = pygame.Rect(x, y, 428, 26)
    pygame.draw.rect(screen, WHITE, bar)
    pygame.draw.rect(screen, BLACK, (x, y, int(bar.width * black_share), bar.height))
    pygame.draw.rect(screen, PANEL_DIM, bar, 1)
    y += 32
    verdict = result_text(best, info["mover"])
    headline = verdict or f"Black {black_share:.1%}   White {1 - black_share:.1%}"
    blit(headline, font_row, PANEL_GOOD if verdict else PANEL_TEXT, x, y)
    y += 22
    blit(f"{mover_name} to move (move {info['base_len'] + 1})   q {best['q']:+.3f}   depth {len(best['pv'])}",
         font_small, PANEL_DIM, x, y)
    y += 20
    blit("best line:", font_small, PANEL_DIM, x, y)
    y += 18
    pv = [move_name(a) for a in best["pv"]]
    for start in range(0, len(pv), 8):
        blit(" ".join(f"{info['base_len'] + 1 + start + i}.{m}" for i, m in enumerate(pv[start:start + 8])),
             font_small, PANEL_TEXT, x, y)
        y += 18
    y += 10
    blit(f"{'#':>2}  {'move':<5}{'visits':>7}  {'%':>5}  {'win%':>5}  {'prior':>5}", font_row, PANEL_DIM, x, y)
    y += 18
    pygame.draw.line(screen, PANEL_DIM, (x, y), (x + 428, y))
    y += 4
    for rank, line in enumerate(info["lines"], 1):
        colour = PANEL_GOOD if rank == 1 else PANEL_TEXT
        win = (line["q"] + 1) / 2
        verdict = result_text(line, info["mover"])
        blit(f"{rank:>2}  {move_name(line['action']):<5}{line['visits']:>7}  {line['share']:>5.1%}  "
             f"{win:>5.1%}  {line['prior']:>5.1%}", font_row, colour, x, y)
        y += 19
        tail = verdict + "  " if verdict else ""
        blit(tail + " ".join(move_name(a) for a in line["pv"][1:9]), font_small, PANEL_DIM, x + 34, y)
        y += 19
    draw_eval_graph()


def draw_eval_graph():
    blit("Black win% after each engine move", font_small, PANEL_DIM, PANEL_X + 16, 800 - 150)
    box = pygame.Rect(PANEL_X + 16, 800 - 130, 428, 110)
    pygame.draw.rect(screen, (40, 43, 48), box)
    area = box.inflate(-12, -12)
    pygame.draw.line(screen, PANEL_DIM, (area.left, area.centery), (area.right, area.centery))
    points = engine.eval_history
    if len(points) < 1:
        return
    first = points[0][0]
    span = max(points[-1][0] - first, 20)
    coords = [(area.left + area.width * (n - first) / span, area.bottom - area.height * share) for n, share in points]
    if len(coords) > 1:
        pygame.draw.lines(screen, PANEL_GOOD, False, coords, 2)
    for c in coords:
        pygame.draw.circle(screen, PANEL_GOOD, c, 3)


move_list = []

# button1 = Button((500, 500, 100, 50), "hi",)
# button_manager = Button_Manager(screen=screen)
# button_manager.Add_button(button1)


# I no longer know hos this piece of code works, and I probably never will
# When this code only God and I knew how it worked
# Now only God knows
if mode == 1:
    if human_player_move == 1:
        move_player_black = 0
        move_player_white = 1
    elif human_player_move == 2:
        move_player_black = 0
        move_player_white = 0
    elif human_player_move == 3:
        move_player_black = 0
        move_player_white = 0
else:
    if human_player_move == 1:
        move_player_black = 0
        move_player_white = 0

clock = pygame.time.Clock()



def apply_opening(game):
    for opening_move in OPENING:
        game.do_action(opening_move)
    # if not game.action_history and human_player_move != 1:
    #     game.do_action((7, 7))


apply_opening(game)
turn = len(game.action_history)
player_that_won = 0
won_player = -2
enter_pressed = 0
iterations = 0

shown_result = False


def take_back_to(n):
    global game, mcts, won_player, shown_result, turn
    engine.stop_ponder()
    history = list(game.action_history[:n])
    game = Gomoku()
    for action in history:
        game.do_action(action)
    mcts = MCTS(game, session, True, **MCTS_KWARGS)
    engine.thread = engine.result = engine.info = None
    engine.ponder_len = -1
    engine.eval_history = [p for p in engine.eval_history if p[0] <= n]
    won_player = game.check_win() if history else -2
    shown_result = False
    turn = n
    print(f"Took back to move {n}")


# clock = pygame.time.Clock()
running = True
while running:
    clock.tick(20)
    # draw the stuff, background and board
    screen.fill((255, 255, 255))
    draw_background()
    draw_board()

    # button_manager.Render_button()
    # if return_value := button_manager.Check_clicked(pygame.mouse.get_pos()):
    #     print(return_value)

    pygame_event = pygame.event.get()
    force_click = False
    if turn < len(game.action_history) and pygame.mouse.get_pressed()[0]:
        take_back_to(turn)
        force_click = True
    if won_player == -2 and turn == len(game.action_history):
        move = (None, None)
        current_player = game.get_next_player()
        if current_player == -1 and won_player == -2:
            if (1 if current_player == -1 else 2) % human_player_move == move_player_black:
                if pygame.mouse.get_pressed()[0]:
                    move = human_move(pygame.mouse.get_pos(), game.board)
                    # move, probs = mcts.run(iteration_limit=225)
                    # print(probs)
                if ponder:
                    engine.ponder(mcts, game)

            else:
                # while True:
                #     try:
                #         total_iterations = input("Iterations?").replace(" ", "")
                #         if total_iterations == "":
                #             break
                #         total_iterations = int(total_iterations)
                #     except:
                #         print("Try again")
                #         continue
                #
                #     if total_iterations <= 0:
                #         print(f"Iterations can't be less than 0: {total_iterations}")
                #     else:
                #         break
                if force_click:
                    move = human_move(pygame.mouse.get_pos(), game.board)
                else:
                    move = engine.step(mcts, game, total_iterations)

        elif current_player == 1 and won_player == -2:
            if (1 if current_player == -1 else 2) % human_player_move == move_player_white:
                if pygame.mouse.get_pressed()[0]:
                    # mcts.run(iteration_limit=100, use_bar=False)
                    move = human_move(pygame.mouse.get_pos(), game.board)
                if ponder:
                    engine.ponder(mcts, game)
            else:
                # while True:
                #     try:
                #         total_iterations = input("Iterations?").replace(" ", "")
                #         if total_iterations == "":
                #             break
                #         total_iterations = int(total_iterations)
                #     except:
                #         print("Try again")
                #         continue
                #
                #     if total_iterations <= 0:
                #         print(f"Iterations can't be less than 0: {total_iterations}")
                #     else:
                #         break
                if force_click:
                    move = human_move(pygame.mouse.get_pos(), game.board)
                else:
                    move = engine.step(mcts, game, total_iterations)

    if won_player == -2 and turn == len(game.action_history) and (*move,) != (None, None):
        print(move)
        engine.stop_ponder()
        game.do_action(move)
        if mode != 3:
            print("Pruned")
            mcts.prune_tree(move)
        won_player = game.check_win()
        turn += 1


    if won_player != -2 and not shown_result:
        if won_player == -1:
            print("BLACK has won")
        elif won_player == 1:
            print("WHITE has won")
        elif won_player == 0:
            print("GAME was a draw")
        shown_result = True

    # if len(game.moves) == 1:
    #     draw_move(game.moves)
    # # if len(game.moves) != 0 and len(game.moves) == 1:
    # #     draw_move(game.moves)
    # elif len(game.moves) > 1:
    draw_move(game.action_history[:turn])
    draw_coordinates()
    engine.poll()
    draw_overlay(game)
    draw_panel(game)

    keys = pygame.key.get_pressed()
    for event in pygame_event:
        if event.type == pygame.KEYDOWN:
            if keys[pygame.K_RETURN]:
                enter_pressed += 1
                # if enter_pressed % 1 == 1:
                #     game_number = len(glob("played_games/*.psq"))
                #     with open(f"played_games/{game_number}.psq", 'a') as data:
                #         for x, y in move_list:
                #             data.write(f"\n{str(x)},{str(y)}")
                if enter_pressed % 2 == 1 and not engine.thinking:
                    print(game.action_history)
                    engine.reset()
                    # reset the game
                    player_that_won = 0
                    won_player = -2
                    shown_result = False
                    # reset the board and move list
                    game = Gomoku()
                    apply_opening(game)
                    mcts = MCTS(game, session, True, **MCTS_KWARGS)
                    turn = len(game.action_history)



            elif event.key == pygame.K_a:
                overlay_on = not overlay_on
            elif event.key == pygame.K_h:
                best_only = not best_only
            elif event.key == pygame.K_SPACE and turn < len(game.action_history):
                take_back_to(turn)
            elif keys[pygame.K_LEFT]:
                if turn > 0 and not engine.thinking and engine.result is None:
                    engine.stop_ponder()
                    turn -= 1
            elif keys[pygame.K_RIGHT]:
                if turn < len(game.action_history):
                    turn += 1

    # print(pygame.mouse.get_pos())
    pygame.display.update()

    # pygame.display.flip()
    for event in pygame_event:
        if event.type == pygame.QUIT:
            running = False
    # clock.tick(65)
pygame.quit()
