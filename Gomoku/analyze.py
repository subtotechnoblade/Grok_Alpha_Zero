"""Step through a Gomoku game and analyse any position with an engine.
python Gomoku/analyze.py --model path/to/model.onnx --moves "H8 I8 I12 ..."
python Gomoku/analyze.py --model path/to/model.onnx --duel tmp/duel_x/games.jsonl --id 5
Left / Right step one move, Up / Down jump 10, Home / End jump to the start / end.
A toggles analysis, O toggles the board overlay, H toggles the full best line, S prints the moves up to here."""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as rt
import pygame

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from MCTS import MCTS
from Gomoku.game import Gomoku

COLS = "ABCDEFGHIJKLMNO"
LIME_GREEN = (120, 190, 33)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
PANEL_X = 800
PANEL_BG = (28, 30, 34)
PANEL_TEXT = (225, 228, 232)
PANEL_DIM = (140, 146, 156)
PANEL_GOOD = (120, 200, 120)
CANDIDATE = (70, 150, 255)
CURSOR = (230, 180, 60)
TILE = 800 / 16
MCTS_KWARGS = dict(c_puct_init=2.0, fpu_reduction=0.2, tau=0.0, use_dirichlet=False, fast_find_win=False,
                   leaves_per_batch=32, virtual_loss=1.0)


def parse_moves(text):
    moves = []
    for token in text.replace(",", " ").split():
        token = token.strip().upper()
        moves.append((COLS.index(token[0]), 15 - int(token[1:])))
    return moves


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
        if visits[i] == 0:
            break
        child = root.children[i]
        pv, result = principal_variation(child)
        lines.append({"action": child.action_history[-1], "visits": int(visits[i]), "share": visits[i] / total,
                      "q": float(root.child_values[i]) / max(visits[i], 1.0), "prior": float(root.child_prob_priors[i]),
                      "pv": pv, "result": result})
    return {"lines": lines, "mover": mover, "base_len": base_len, "tree": int(total)}


class Analyser:
    def __init__(self, session, limit):
        self.session, self.limit = session, limit
        self.thread, self.stop_flag = None, False
        self.mcts, self.info, self.ply = None, None, -1
        self.sims, self.elapsed, self.last_poll = 0, 0.0, 0.0
        self.evals = {}

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def stop(self):
        if self.thread is not None:
            self.stop_flag = True
            self.thread.join()
            self.thread = None

    def start(self, game, ply):
        self.stop()
        self.ply, self.info, self.sims, self.elapsed = ply, None, 0, 0.0
        if game.action_history and game.check_win() != -2:
            self.mcts = None
            return
        self.mcts = MCTS(game, self.session, True, **MCTS_KWARGS)
        self.mover = game.get_next_player()
        self.stop_flag = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        start = time.time()
        while not self.stop_flag and self.sims < self.limit:
            self.sims += self.mcts._run_batch(self.mcts.leaves_per_batch)
            self.elapsed = time.time() - start
        self.info = analyse(self.mcts, self.mover, self.ply)
        self._record()

    def _record(self):
        if self.info and self.info["lines"]:
            q = self.info["lines"][0]["q"]
            self.evals[self.ply] = ((q if self.mover == -1 else -q) + 1) / 2

    def poll(self):
        if self.running and self.sims > 0 and time.time() - self.last_poll > 0.15:
            self.last_poll = time.time()
            try:
                self.info = analyse(self.mcts, self.mover, self.ply)
                self._record()
            except Exception:
                pass


def result_text(line, mover):
    if line["result"] is None:
        return None
    if line["result"] == 0:
        return "draw"
    winner = "Black" if line["result"] == -1 else "White"
    moves = (len(line["pv"]) + 1) // 2 if line["result"] == mover else len(line["pv"]) // 2
    return f"{winner} wins in {moves}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--moves", default="")
    parser.add_argument("--file", default=None, help="text file of moves like 'H8 I8 I12'")
    parser.add_argument("--duel", default=None, help="duel games.jsonl")
    parser.add_argument("--id", type=int, default=None, help="game id inside --duel")
    parser.add_argument("--sims", type=int, default=200000, help="analysis stops at this many sims per position")
    parser.add_argument("--dml_device", type=int, default=None, help="DirectML adapter, default = Windows' choice")
    parser.add_argument("--name", default=None, help="engine name shown in the panel")
    args = parser.parse_args()

    title = ""
    if args.duel:
        games = [json.loads(line) for line in open(args.duel)]
        record = next(g for g in games if g["id"] == args.id) if args.id is not None else games[0]
        moves = parse_moves(" ".join(record["moves"]))
        result = {-1: "black wins", 1: "white wins", 0: "draw"}[record["winner"]]
        title = f"game {record['id']}: black {record['black']}, white {record['white']}, {result}"
    elif args.file:
        moves = parse_moves(Path(args.file).read_text())
    else:
        moves = parse_moves(args.moves)

    dml = ("DmlExecutionProvider", {"device_id": args.dml_device}) if args.dml_device is not None else "DmlExecutionProvider"
    session = rt.InferenceSession(args.model, providers=[dml, "CPUExecutionProvider"])
    engine_name = args.name or Path(args.model).parent.name
    analyser = Analyser(session, args.sims)

    pygame.init()
    screen = pygame.display.set_mode((1260, 800), flags=pygame.RESIZABLE)
    pygame.display.set_caption("Gomoku analysis")
    background = pygame.image.load(str(Path(__file__).resolve().parent / "background.jpeg")).convert()
    font_title = pygame.font.SysFont("consolas", 22, bold=True)
    font_row = pygame.font.SysFont("consolas", 16, bold=True)
    font_small = pygame.font.SysFont("consolas", 14)
    font_label = pygame.font.SysFont("consolas", 14, bold=True)
    font_stone = pygame.font.Font("freesansbold.ttf", 18)

    def blit(text, font, colour, x, y):
        screen.blit(font.render(text, True, colour), (x, y))

    def centre(x, y):
        return TILE * (x + 1), TILE * (y + 1)

    def draw_board():
        screen.blit(background, (0, 0))
        for i in range(1, 16):
            pygame.draw.line(screen, BLACK, (TILE, i * TILE - 1), (15 * TILE, i * TILE - 1), width=2)
            pygame.draw.line(screen, BLACK, (i * TILE - 1, TILE), (i * TILE - 1, 15 * TILE), width=2)
        pygame.draw.circle(screen, BLACK, (400, 400), 10)
        for cx in (200, 600):
            for cy in (200, 600):
                pygame.draw.circle(screen, BLACK, (cx, cy), 7)
        for i in range(15):
            label = font_label.render(COLS[i], True, BLACK)
            screen.blit(label, label.get_rect(center=(TILE * (i + 1), TILE * 0.45)))
            label = font_label.render(str(15 - i), True, BLACK)
            screen.blit(label, label.get_rect(center=(TILE * 0.45, TILE * (i + 1))))

    def draw_stones(ply):
        if ply:
            pygame.draw.circle(screen, LIME_GREEN, centre(*moves[ply - 1]), 26)
        for n, (x, y) in enumerate(moves[:ply], 1):
            black = n % 2 == 1
            pygame.draw.circle(screen, BLACK if black else WHITE, centre(x, y), 20)
            label = font_stone.render(str(n), True, WHITE if black else BLACK)
            screen.blit(label, label.get_rect(center=centre(x, y)))

    def draw_overlay(game, info):
        if not overlay_on or info is None or not info["lines"]:
            return
        layer = pygame.Surface((800, 800), pygame.SRCALPHA)
        for rank, line in enumerate(info["lines"][1:5], 2):
            c = centre(*(int(v) for v in line["action"]))
            pygame.draw.circle(layer, (*CANDIDATE, 230), c, 12)
            label = font_label.render(str(rank), True, WHITE)
            layer.blit(label, label.get_rect(center=c))
        for step, action in enumerate(info["lines"][0]["pv"][:8 if full_line else 1]):
            x, y = (int(v) for v in action)
            if game.board[y][x] != 0:
                continue
            colour = BLACK if (info["mover"] == -1) == (step % 2 == 0) else WHITE
            c = centre(x, y)
            pygame.draw.circle(layer, (*colour, 165), c, 20)
            pygame.draw.circle(layer, (*CURSOR, 255) if step == 0 else (90, 90, 90, 200), c, 20, 3 if step == 0 else 1)
            label = font_label.render(str(info["base_len"] + 1 + step), True, WHITE if colour == BLACK else BLACK)
            layer.blit(label, label.get_rect(center=c))
        screen.blit(layer, (0, 0))

    def draw_panel(game, ply):
        pygame.draw.rect(screen, PANEL_BG, (PANEL_X, 0, screen.get_width() - PANEL_X, screen.get_height()))
        x, y = PANEL_X + 16, 12
        status = "analysing" if analyser.running else ("off" if not analysis_on else "done")
        blit(f"{engine_name}  {status}", font_title, PANEL_TEXT, x, y)
        y += 28
        if title:
            blit(title, font_small, PANEL_DIM, x, y)
            y += 18
        played = f"  played: {move_name(moves[ply])}" if ply < len(moves) else ""
        blit(f"position {ply}/{len(moves)}{played}", font_small, PANEL_TEXT, x, y)
        y += 18
        rate = analyser.sims / max(analyser.elapsed, 1e-9)
        info = analyser.info
        tree = f"  tree {info['tree']:,}" if info else ""
        blit(f"sims {analyser.sims:,}/{analyser.limit:,}  {rate:,.0f}/s  {analyser.elapsed:.1f}s{tree}", font_small,
             PANEL_DIM, x, y)
        y += 22
        winner = game.check_win() if game.action_history else -2
        if winner != -2:
            blit({-1: "Black has won", 1: "White has won", 0: "Draw, board full"}[winner], font_row, PANEL_GOOD, x, y)
            draw_graph(ply)
            return
        if info is None or not info["lines"]:
            blit("press A to analyse" if not analysis_on else "starting...", font_small, PANEL_DIM, x, y)
            draw_graph(ply)
            return
        best = info["lines"][0]
        q_black = best["q"] if info["mover"] == -1 else -best["q"]
        black_share = (q_black + 1) / 2
        bar = pygame.Rect(x, y, 428, 24)
        pygame.draw.rect(screen, WHITE, bar)
        pygame.draw.rect(screen, BLACK, (x, y, int(bar.width * black_share), bar.height))
        pygame.draw.rect(screen, PANEL_DIM, bar, 1)
        y += 30
        verdict = result_text(best, info["mover"])
        blit(verdict or f"Black {black_share:.1%}   White {1 - black_share:.1%}", font_row,
             PANEL_GOOD if verdict else PANEL_TEXT, x, y)
        y += 22
        mover = "Black" if info["mover"] == -1 else "White"
        blit(f"{mover} to move (move {ply + 1})   q {best['q']:+.3f}   depth {len(best['pv'])}", font_small, PANEL_DIM, x, y)
        y += 20
        pv = [move_name(a) for a in best["pv"]]
        for start in range(0, len(pv), 8):
            blit(" ".join(f"{ply + 1 + start + i}.{m}" for i, m in enumerate(pv[start:start + 8])), font_small,
                 PANEL_TEXT, x, y)
            y += 18
        y += 8
        blit(f"{'#':>2}  {'move':<5}{'visits':>8}  {'%':>5}  {'win%':>5}  {'prior':>5}", font_row, PANEL_DIM, x, y)
        y += 18
        pygame.draw.line(screen, PANEL_DIM, (x, y), (x + 428, y))
        y += 4
        actual = moves[ply] if ply < len(moves) else None
        for rank, line in enumerate(info["lines"], 1):
            is_played = actual is not None and tuple(int(v) for v in line["action"]) == tuple(actual)
            colour = PANEL_GOOD if rank == 1 else CURSOR if is_played else PANEL_TEXT
            tag = " *" if is_played else ""
            blit(f"{rank:>2}  {move_name(line['action']):<5}{line['visits']:>8}  {line['share']:>5.1%}  "
                 f"{(line['q'] + 1) / 2:>5.1%}  {line['prior']:>5.1%}{tag}", font_row, colour, x, y)
            y += 18
            verdict = result_text(line, info["mover"])
            blit((verdict + "  " if verdict else "") + " ".join(move_name(a) for a in line["pv"][1:9]), font_small,
                 PANEL_DIM, x + 34, y)
            y += 18
        if actual is not None and not any(tuple(int(v) for v in l["action"]) == tuple(actual) for l in info["lines"]):
            blit(f"played {move_name(actual)} is not in the top {len(info['lines'])}", font_small, CURSOR, x, y)
        draw_graph(ply)

    def draw_graph(ply):
        blit("Black win% by position (analysed ones)", font_small, PANEL_DIM, PANEL_X + 16, 800 - 150)
        box = pygame.Rect(PANEL_X + 16, 800 - 130, 428, 110)
        pygame.draw.rect(screen, (40, 43, 48), box)
        area = box.inflate(-12, -12)
        pygame.draw.line(screen, PANEL_DIM, (area.left, area.centery), (area.right, area.centery))
        span = max(len(moves), 1)
        cx = area.left + area.width * ply / span
        pygame.draw.line(screen, CURSOR, (cx, area.top), (cx, area.bottom))
        points = sorted(analyser.evals.items())
        coords = [(area.left + area.width * n / span, area.bottom - area.height * share) for n, share in points]
        if len(coords) > 1:
            pygame.draw.lines(screen, PANEL_GOOD, False, coords, 2)
        for c in coords:
            pygame.draw.circle(screen, PANEL_GOOD, c, 3)

    def position(ply):
        game = Gomoku()
        for move in moves[:ply]:
            game.do_action(move)
        return game

    ply = len(moves)
    analysis_on, overlay_on, full_line = True, True, False
    game = position(ply)
    analyser.start(game, ply)
    clock = pygame.time.Clock()
    running = True
    while running:
        clock.tick(30)
        target = ply
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT:
                    target = max(0, target - 1)
                elif event.key == pygame.K_RIGHT:
                    target = min(len(moves), target + 1)
                elif event.key == pygame.K_UP:
                    target = max(0, target - 10)
                elif event.key == pygame.K_DOWN:
                    target = min(len(moves), target + 10)
                elif event.key == pygame.K_HOME:
                    target = 0
                elif event.key == pygame.K_END:
                    target = len(moves)
                elif event.key == pygame.K_a:
                    analysis_on = not analysis_on
                    if analysis_on:
                        analyser.start(game, ply)
                    else:
                        analyser.stop()
                elif event.key == pygame.K_h:
                    full_line = not full_line
                elif event.key == pygame.K_o:
                    overlay_on = not overlay_on
                elif event.key == pygame.K_s:
                    print(" ".join(move_name(m) for m in moves[:ply]))
        if target != ply:
            ply = target
            game = position(ply)
            if analysis_on:
                analyser.start(game, ply)
            else:
                analyser.stop()
                analyser.info = None
        analyser.poll()
        draw_board()
        draw_stones(ply)
        draw_overlay(game, analyser.info)
        draw_panel(game, ply)
        pygame.display.update()
    analyser.stop()
    pygame.quit()


if __name__ == "__main__":
    main()
