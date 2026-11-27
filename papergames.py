"""Plays Gomoku against the papergames.io robot through Chrome's DevTools protocol: no mouse, no screenshots,
keeps playing while the window is minimized. Ponders on the robot's time; after each game it leaves the room and
starts a new robot game. Draws the search's candidate moves (blue = ours, orange = the robot replies it ponders)
and an eval bar from our side into the page.
python papergames.py [--seconds 3] [--games 0] [--model path/to/model.onnx] [--headless] [--no_ponder] [--no_overlay]
(Windows, tensorflow_updated)
The first run opens a fresh Chrome profile; papergames asks for a guest nickname once (--nickname)."""
import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import websocket

ROOT = Path(__file__).resolve().parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PROFILE = Path.home() / ".papergames_chrome"
LOBBY = "https://papergames.io/en/gomoku"
MODEL_DIRS = [ROOT / "tmp" / "viewer_models",
              ROOT / "tmp" / "gomoku_run2_archive_gen0-16_balanced" / "Grok_Zero_Train",
              Path(r"\\wsl.localhost\Ubuntu\home\dev\grok_runs\gomoku_newtech\Grok_Zero_Train")]
MCTS_KWARGS = dict(c_puct_init=2.0, fpu_reduction=0.2, tau=0.0, use_dirichlet=False, fast_find_win=False,
                   leaves_per_batch=32, virtual_loss=1.0)
SIZE = 15
DROP_THRESHOLD = 0.08
DROP_SCALE = 5.0
DROP_MAX = 2.5
FIRST_CENTER = 0.35
FIRST_TEMP = 0.85
FIRST_MIN_SHARE = 0.25
FIRST_Q_MARGIN = 0.02

STATE_JS = """(() => {
  const visible = e => e && e.offsetParent !== null;
  const buttons = [...document.querySelectorAll('button, a, [role=button]')].filter(visible)
    .map(e => e.innerText.trim()).filter(t => t && t.length < 40);
  const dialog = [...document.querySelectorAll('mat-dialog-container, .modal-dialog')].filter(visible)
    .map(d => d.innerText.trim().slice(0, 300)).join(' | ');
  const board = document.querySelector('app-gomoku table.table-board');
  if (!board) return {url: location.href, buttons, dialog, cells: null};
  const cells = [...board.querySelectorAll('td')].map(td => {
    const [, r, c] = td.className.match(/cell-(\\d+)-(\\d+)/);
    const open = td.classList.contains('clickable');
    const stone = open ? null : td.querySelector('svg.symbol circle');
    return [+r, +c, stone ? (stone.classList.contains('circle-light') ? 'L' : 'D') : (open ? '.' : 'x')];
  });
  const blocks = [...document.querySelectorAll('app-room-players .row > div')];
  const user = ((document.querySelector('app-user-menu') || {}).innerText || '').trim().split(/\\s+/)[0];
  const me = blocks.find(b => user && [...b.querySelectorAll('span.text-truncate')].some(s => s.innerText.trim() === user)) || blocks[0];
  return {url: location.href, buttons, dialog, cells,
          mine: me.querySelector('app-player-symbol circle').classList.contains('circle-light') ? 'L' : 'D',
          turn: !!me.querySelector('svg.progress-circle'),
          clock: (me.querySelector('app-timer') || {innerText: ''}).innerText.replace(/\\s/g, '')};
})()"""

CLICK_TEXT_JS = """(text => {
  const hits = [...document.querySelectorAll('div, a, button, span')]
    .filter(e => e.offsetParent && e.innerText && e.innerText.trim() === text && !e.closest('app-sidenav'));
  if (!hits.length) return false;
  hits[hits.length - 1].click();
  return true;
})(%s)"""

RENDER_JS = """((marks, ours, mine, ourMove) => {
  document.querySelectorAll('.gz-mark').forEach(e => e.remove());
  const board = document.querySelector('app-gomoku table.table-board');
  let bar = document.getElementById('gz-eval');
  if (!board || ours === null) { if (bar) bar.remove(); return; }
  const stone = cls => {
    const c = board.querySelector(`svg.symbol circle.${cls}`) || document.querySelector(`app-player-symbol circle.${cls}`);
    return c ? getComputedStyle(c).fill : null;
  };
  const light = stone('circle-light') || 'rgb(232, 232, 232)', dark = stone('circle-dark') || 'rgb(34, 34, 34)';
  const mover = (ourMove === (mine === 'L')) ? light : dark;
  const rgb = (mover.match(/\\d+(\\.\\d+)?/g) || [128, 128, 128]).slice(0, 3).map(Number);
  const ink = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] > 150 ? '#111' : '#fff';
  marks.forEach(([x, y, share], i) => {
    const td = board.querySelector(`td.cell-${y}-${x}`);
    if (!td) return;
    td.style.position = 'relative';
    const m = document.createElement('div');
    m.className = 'gz-mark';
    m.style.cssText = `position:absolute;inset:10%;border-radius:50%;pointer-events:none;z-index:5;display:flex;` +
      `align-items:center;justify-content:center;font:bold 9px sans-serif;color:${ink};` +
      `background:rgba(${rgb.join(',')},${i === 0 ? 0.75 : 0.2 + 0.45 * share});` +
      `${i === 0 ? `box-shadow:0 0 0 2px rgb(${rgb.join(',')});` : ''}`;
    m.textContent = Math.round(share * 100);
    td.appendChild(m);
  });
  const r = board.getBoundingClientRect();
  if (!bar) {
    bar = document.createElement('div');
    bar.id = 'gz-eval';
    bar.innerHTML = '<div class="gz-fill"></div><div class="gz-label"></div>';
    document.body.appendChild(bar);
  }
  bar.style.cssText = `position:fixed;left:${Math.max(2, r.left - 28)}px;top:${r.top}px;width:20px;height:${r.height}px;` +
    `z-index:9999;border-radius:4px;overflow:hidden;pointer-events:none;box-shadow:0 0 0 1px #888;` +
    `background:${mine === 'L' ? dark : light};`;
  bar.firstChild.style.cssText = `position:absolute;left:0;right:0;bottom:0;height:${(ours + 1) * 50}%;` +
    `background:${mine === 'L' ? light : dark};transition:height .3s;`;
  bar.lastChild.style.cssText = `position:absolute;left:50%;top:50%;transform:translate(-50%,-50%) rotate(-90deg);` +
    `font:bold 11px sans-serif;color:#e33;white-space:nowrap;`;
  bar.lastChild.textContent = (ours >= 0 ? '+' : '') + ours.toFixed(2);
})(ARGS)"""


class Chrome:
    def __init__(self, port, headless, profile=PROFILE):
        self.port, self.next_id = port, 0
        if self._targets() is None:
            args = [CHROME, f"--remote-debugging-port={port}", f"--user-data-dir={profile}", "--no-first-run",
                    "--no-default-browser-check", "--disable-background-timer-throttling",
                    "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding", LOBBY]
            if headless:
                args.insert(1, "--headless=new")
            subprocess.Popen(args)
        pages = []
        for _ in range(150):
            pages = [t for t in self._targets() or [] if t["type"] == "page"]
            if pages:
                break
            time.sleep(0.2)
        if not pages:
            raise RuntimeError(f"Chrome did not open a debuggable page on port {port}")
        page = next((t for t in pages if "papergames.io" in t["url"]), pages[0])
        self.ws = websocket.create_connection(page["webSocketDebuggerUrl"], suppress_origin=True)
        self.call("Emulation.setFocusEmulationEnabled", enabled=True)
        if "papergames.io" not in page["url"]:
            self.goto(LOBBY)

    def _targets(self):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json", timeout=1) as response:
                return json.load(response)
        except OSError:
            return None

    def call(self, method, **params):
        self.next_id += 1
        self.ws.send(json.dumps({"id": self.next_id, "method": method, "params": params}))
        while True:
            message = json.loads(self.ws.recv())
            if message.get("id") == self.next_id:
                if "error" in message:
                    raise RuntimeError(message["error"])
                return message.get("result", {})

    def js(self, expression):
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"].get("exception", {}).get("description", result))
        return result["result"].get("value")

    def goto(self, url):
        self.call("Page.navigate", url=url)
        time.sleep(3)

    def click_text(self, text):
        return self.js(CLICK_TEXT_JS % json.dumps(text))

    def click_cell(self, row, col):
        self.js(f"document.querySelector('app-gomoku table.table-board td.cell-{row}-{col}').click()")

    def render(self, marks, ours, mine, our_move):
        self.js(RENDER_JS.replace("ARGS", ", ".join(json.dumps(v) for v in (marks, ours, mine, our_move))))

    def type_nickname(self, name):
        self.js("(i => { i.focus(); i.select(); })(document.querySelector('mat-dialog-container input, .modal-dialog input'))")
        self.call("Input.insertText", text=name)
        time.sleep(0.5)
        self.click_text("Continue")


def latest_model():
    for folder in MODEL_DIRS:
        gens = sorted((int(p.name) for p in folder.glob("*") if p.name.isdigit() and (p / "model.onnx").exists()),
                      reverse=True)
        if gens:
            return folder / str(gens[0]) / "model.onnx"
    raise FileNotFoundError("no Gomoku model.onnx found; pass --model")


def read_board(cells, mine):
    grid = np.zeros((SIZE, SIZE), dtype=np.int8)
    legal = set()
    for r, c, v in cells:
        if v in "LD":
            grid[r, c] = 1 if v == mine else 2
        elif v == ".":
            legal.add((c, r))
    return grid, legal


def to_game(grid, me):
    from Gomoku.game import Gomoku
    ours, theirs = np.argwhere(grid == 1), np.argwhere(grid == 2)
    first, second = (ours, theirs) if me == -1 else (theirs, ours)
    game = Gomoku()
    for i in range(len(first) + len(second)):
        r, c = (first if i % 2 == 0 else second)[i // 2]
        game.do_action(np.array((c, r), dtype=np.uint8))
    return game


def has_five(grid, value):
    line = (grid == value).astype(np.int8)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for r in range(SIZE):
            for c in range(SIZE):
                if all(0 <= r + k * dr < SIZE and 0 <= c + k * dc < SIZE and line[r + k * dr, c + k * dc]
                       for k in range(5)):
                    return True
    return False


def seconds_left(clock):
    try:
        minutes, seconds = clock.split(":")
        return int(minutes) * 60 + int(seconds)
    except ValueError:
        return None


class Engine:
    """One search tree per game: ponders on the opponent's time and keeps the subtree of the move they play."""

    def __init__(self, session, ponder_cap):
        self.session, self.ponder_cap = session, ponder_cap
        self.game = self.mcts = self.me = self.expected = None
        self.note = ""

    def sync(self, grid, our_turn):
        ours, theirs = int((grid == 1).sum()), int((grid == 2).sum())
        if abs(ours - theirs) > 1:
            return False
        if ours != theirs:
            me = -1 if ours > theirs else 1
        elif self.game is None or not self.game.action_history:
            me = -1 if our_turn else 1
        else:
            me = self.me
        if self.game is not None and me == self.me:
            want = np.where(grid == 1, self.me, np.where(grid == 2, -self.me, 0)).astype(np.int8)
            if self.game.action_history:
                c, r = self.game.action_history[-1]
                if want[r, c] == 0 and self.game.board[r, c] == self.me:
                    want[r, c] = self.me
            diff = np.argwhere(want != self.game.board)
            if len(diff) == 0:
                return True
            r, c = diff[0]
            if len(diff) == 1 and self.game.board[r, c] == 0 and want[r, c] == self.game.get_next_player() == -self.me:
                self.play((int(c), int(r)))
                return True
        self.me, self.expected = me, None
        self.game = to_game(grid, self.me)
        from MCTS import MCTS
        self.mcts = MCTS(self.game, self.session, True, **MCTS_KWARGS)
        return True

    def winner(self):
        return self.game.check_win() if self.game is not None and self.game.action_history else -2

    def play(self, move):
        action = np.array(move, dtype=np.uint8)
        self.game.do_action(action)
        if self.winner() == -2:
            self.mcts.prune_tree(action)

    def ponder(self, sims=256):
        if self.mcts is None or self.winner() != -2 or self.mcts.root.visits >= self.ponder_cap:
            return False
        self.mcts.run(iteration_limit=sims, use_bar=False, exact=True)
        return True

    def summary(self, top=6):
        try:
            root = self.mcts.root
            n = len(root.children)
            visits = np.asarray(root.child_visits[:n], dtype=np.float64)
            values = np.asarray(root.child_values[:n], dtype=np.float64)
        except (AttributeError, TypeError):
            return [], None
        if n == 0 or visits.sum() == 0:
            return [], None
        marks = []
        for i in np.argsort(visits)[::-1][:top]:
            if visits[i] > 0:
                x, y = root.children[i].action_history[-1]
                marks.append((int(x), int(y), visits[i] / visits.sum(), values[i] / visits[i]))
        q = marks[0][3]
        return marks, q if self.game.get_next_player() == self.me else -q

    def choose(self, legal, base, left=None, progress=None):
        soft, hard = base, 5 * base
        if left is not None:
            soft, hard = min(soft, left / 25), min(hard, left / 12)
        soft, hard = max(soft, abs(np.random.normal(1.8, .5))), max(hard, abs(np.random.normal(2.5, 1.2)))
        cap = left / 8 if left is not None else float("inf")
        before = int(self.mcts.root.visits)
        start = time.time()
        drop, stretch = 0.0, 1.0
        while True:
            action, probs = self.mcts.run(iteration_limit=256, use_bar=False, exact=True)
            spent = time.time() - start
            raw = np.asarray(self.mcts.root.child_visits, dtype=np.float64)
            order = np.argsort(raw)[::-1]
            visits = raw[order]
            q = np.asarray(self.mcts.root.child_values, dtype=np.float64)[order[:2]] / np.maximum(visits[:2], 1)
            if self.expected is not None:
                drop = self.expected - q[0]
                stretch = min(1 + DROP_SCALE * drop, DROP_MAX) if drop > DROP_THRESHOLD else 1.0
            panic = stretch > 1.0
            s_soft, s_hard = soft * stretch, min(hard * stretch, max(hard, cap))
            if len(legal) == 1 or len(visits) < 2 or spent >= s_hard:
                break
            rate = (self.mcts.root.visits - before) / max(spent, 1e-3)
            lead = visits[0] - visits[1]
            clear = visits[1] < 0.15 * visits[0] or (spent >= s_soft and abs(q[0] - q[1]) < 0.03)
            if abs(q[0]) >= 0.99 and visits[0] >= 100 and (spent >= s_soft or lead > rate * (s_soft - spent)):
                break
            if not panic and visits[0] > 0.9 * visits.sum() and visits.sum() >= 1500:
                break
            if clear and (spent >= s_soft or (not panic and lead > rate * (s_soft - spent))):
                break
            if not panic and lead > rate * (s_hard - spent):
                break
            if progress:
                progress()
        self.spent = time.time() - start
        self.note = f"  eval drop {drop:+.2f}, time x{stretch:.1f}" if stretch > 1.0 else ""
        move = (int(action[0]), int(action[1]))
        if not self.game.action_history:
            move = self.opening(probs, legal)
        if move not in legal:
            allowed = [p for p in probs if (int(p[0][0]), int(p[0][1])) in legal]
            move = ((int(allowed[0][0][0]), int(allowed[0][0][1])) if allowed
                    else min(legal, key=lambda m: abs(m[0] - SIZE // 2) + abs(m[1] - SIZE // 2)))
        chosen = next((p for p in probs if (int(p[0][0]), int(p[0][1])) == move), probs[0])
        self.expected = float(chosen[2])
        return move, chosen[2], before, int(self.mcts.root.visits)

    def opening(self, probs, legal):
        center = (SIZE // 2, SIZE // 2)
        if center in legal and np.random.random() < FIRST_CENTER:
            self.note += "  opening: center"
            return center
        options = [p for p in probs if (int(p[0][0]), int(p[0][1])) in legal and p[4] > 0]
        if not options:
            return center
        trusted = [p for p in options if p[4] >= FIRST_MIN_SHARE * max(q[4] for q in options)]
        best_q = max(p[2] for p in trusted)
        options = [p for p in trusted if p[2] >= best_q - FIRST_Q_MARGIN]
        weights = np.asarray([p[4] for p in options], dtype=np.float64) ** (1 / FIRST_TEMP)
        pick = options[np.random.choice(len(options), p=weights / weights.sum())]
        self.note += f"  opening: sampled from {len(options)} moves at temperature {FIRST_TEMP}"
        return int(pick[0][0]), int(pick[0][1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--seconds", type=float, default=3.0,
                        help="base search time per move: obvious moves stop early, close ones get up to 4x, "
                             "both shrink with the clock")
    parser.add_argument("--games", type=int, default=0, help="stop after this many games, 0 = keep playing")
    parser.add_argument("--nickname", default="GrokZero")
    parser.add_argument("--port", type=int, default=9333)
    parser.add_argument("--dml_device", type=int, default=0, help="DirectML adapter: 0 = 760M iGPU, 1 = RTX 2060")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--profile", type=Path, default=PROFILE,
                        help="Chrome user-data-dir to launch with (keeps your login); Chrome refuses remote control of "
                             "its default profile folder, so this must be a copy or a folder of its own")
    parser.add_argument("--no_ponder", action="store_true")
    parser.add_argument("--no_overlay", action="store_true", help="no candidate dots or eval bar in the page")
    parser.add_argument("--ponder_cap", type=int, default=50_000, help="stop pondering once the root has this many visits")
    args = parser.parse_args()

    import onnxruntime as rt
    from Gomoku.game import Gomoku
    from MCTS import MCTS
    model = args.model or latest_model()
    session = rt.InferenceSession(str(model), providers=[("DmlExecutionProvider", {"device_id": args.dml_device}),
                                                         "CPUExecutionProvider"])
    print(f"model {model} on {session.get_providers()[0]}", flush=True)
    MCTS(Gomoku(), session, True, **MCTS_KWARGS).run(iteration_limit=64, use_bar=False)

    chrome = Chrome(args.port, args.headless, args.profile)
    engine = Engine(session, 0 if args.no_ponder else args.ponder_cap)
    played, record = 0, {"won": 0, "lost": 0, "other": 0}
    acted, scored, drawn, last = None, None, 0.0, None
    while True:
        try:
            state = chrome.js(STATE_JS)
        except (websocket.WebSocketException, ConnectionError, OSError):
            print("Chrome closed, stopping", flush=True)
            return
        if state is None:
            time.sleep(0.5)
            continue
        if "Who are you" in state["dialog"]:
            chrome.type_nickname(args.nickname)
            continue
        if state["cells"] is None:
            chrome.render([], None, "L", False)
            if "Play again!" in state["buttons"]:
                if scored != state["url"] and last is not None and last[0] == state["url"]:
                    scored, grid = state["url"], last[1]
                    won = has_five(grid, 1) or (engine.game is not None and engine.winner() == engine.me)
                    result = "won" if won else "lost" if has_five(grid, 2) else "other"
                    record[result] += 1
                    played += 1
                    print(f"game {played}: {result} after {int((grid > 0).sum())} stones  {record}", flush=True)
                    if args.games and played >= args.games:
                        return
                engine.game = None
                if not chrome.click_text("Leave room"):
                    chrome.goto(LOBBY)
            elif "/en/r/" not in state["url"]:
                chrome.click_text("Play online")
            # elif "/en/r/" not in state["url"] and not (x := chrome.click_text("Play vs robot")):
            #     print(x)
                # chrome.goto(LOBBY)
            time.sleep(1.5)
            continue

        grid, legal = read_board(state["cells"], state["mine"])
        stones = int((grid > 0).sum())
        last = (state["url"], grid)
        if "Resign" not in state["buttons"] and "Abort game" not in state["buttons"]:
            time.sleep(0.3)
            continue

        if not engine.sync(grid, state["turn"]):
            time.sleep(0.3)
            continue
        ours = engine.game.get_next_player() == engine.me

        def show(force=False):
            nonlocal drawn
            if args.no_overlay or (not force and time.time() - drawn < 0.5):
                return
            marks, value = engine.summary()
            chrome.render(marks, value, state["mine"], engine.game.get_next_player() == engine.me)
            drawn = time.time()

        if state["turn"] and ours and legal and acted != (state["url"], stones):
            (x, y), q, pondered, visits = engine.choose(legal, args.seconds, seconds_left(state["clock"]), show)
            chrome.click_cell(y, x)
            engine.play((x, y))
            show(force=True)
            acted = (state["url"], stones)
            print(f"  move {stones + 1}: {'ABCDEFGHIJKLMNO'[x]}{SIZE - y}  q {q:+.2f}  {visits} visits "
                  f"({pondered} pondered)  {engine.spent:.1f}s  clock {state['clock']}{engine.note}", flush=True)
        elif not ours and engine.ponder():
            show()
        else:
            time.sleep(0.3)


if __name__ == "__main__":
    main()
