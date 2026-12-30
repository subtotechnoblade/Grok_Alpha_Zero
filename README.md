# AlphaZero from scratch

An AI that learns board games by playing against itself, written in Python and TensorFlow. It never sees a human game. So far I've trained it on Tic-Tac-Toe, Connect 4, Gomoku (five in a row on a 15x15 board) and Quoridor.

I started this in grade 10 after losing a game of Gomoku, before I knew how to code. Thank you to Henry, who told me about AlphaZero in the first place.

## Results

| What I measured | Result |
|---|---|
| Tree search speed on Gomoku, with Numba off and then on | 46 to about 4,400 iterations per second (about 95x) |
| Gomoku generation 13 against generation 9 | 34.5 to 15.5 over 50 games |
| Gomoku generation 13 against the last network from an earlier run | 25.5 to 24.5, basically a tie |
| Connect 4 moves that a perfect solver agrees with | **95.2%** with search, 85.9% from the network alone |

- Numba compiles the move scoring and the game rules. The speed test is the search only, without the neural network, on a Ryzen 5 7640U. It uses commit `62a155c` (November 2025).
- Both Gomoku matches used 2,000 simulations per move and balanced openings, with each side playing black and white equally.
- The first match shows it getting better than its older self. Neither says how strong it is against other engines.
- The Gomoku and Connect 4 networks here were trained on one RTX 2060.

### The Connect 4 test

Connect 4 is solved, so every move can be marked right or wrong. A move counts as right if it keeps the best result still possible: a win if there is one, otherwise a draw. The test has 2,478 positions where at least one move is wrong.

| Player | Right moves |
|---|---|
| Random moves | 41% |
| Search without a network, 250 simulations | 82% |
| Network without search | 85.9% |
| **Network with search, 250 simulations** | **95.2%** |

- **Training:** about 2.2 hours and 27,000 self-play games, the first 10,000 without a network. A small network (4 blocks, 64 filters) trained for 30 generations. Then a bigger one (8 blocks, 128 filters) learned from 14,500 of those games and ran five more generations.
- **Fairness:** the test positions were fixed before training, and every choice was made on a separate set. Only 215 of the 2,478 positions came up in the self-play games, mostly openings. On the other 2,263 it got 95.8%.
- **Against the solver:** going first is a win with perfect play. It won 187 of 200 games going first. All 13 losses came from the same mistake on its third move, and it makes that mistake every time. The solver doesn't try to drag out a lost game, so this shows how often the network keeps its win, not how it does against a tough opponent.
- **Weak spots:** the first 8 moves of a game (86.1%) and positions where the best result is a draw (89.7%).
- **Limits:** two earlier tries were stopped and the settings changed before this run. The final run hasn't been repeated.

The solver, the test positions and the scores are in `Connect4/benchmark`.

## How it works

```mermaid
graph LR
    A[Self-play workers] -->|positions| B[Inference server]
    B -->|policy and value| A
    A -->|finished games| C[Training]
    C -->|new network| B
```

1. **Self-play:** many processes play games at once. Each one uses Monte Carlo Tree Search (MCTS) to choose its moves.
2. **Inference server:** the workers share one server through shared memory, so the GPU loads the network once instead of once per worker. The server also groups their requests into batches.
3. **Training:** a small residual network learns from those games and is exported to ONNX. Then the next generation starts.

The network can run on TensorRT, CUDA, DirectML or the CPU.

## What went wrong

For a long time my Connect 4 runs trained but stopped improving. Three problems turned up:

- **Two bugs in my Connect 4 data.** One flipped the board upside down instead of left to right, and the other overwrote the input that tells the network whose turn it is. Nothing crashed, because the shapes were still right.
- **A learning rate about 30x too low.** On the same 10,000 games, raising it from 3e-4 to 1e-2 doubled how much the value head learned (its error was 14% below a constant guess, then 29%). That's one run per setting.
- **A value head that fooled itself.** It decided the centre opening was bad, so self-play almost stopped trying it, and it took several generations to correct itself. When I turned the value head off in a test search, the centre came straight back as the top move.

I also tried OrthoGrad and StableMax. OrthoGrad didn't help in my tests and I never measured a gain from StableMax, so both are off for Connect 4, Gomoku and Quoridor. The Gumbel version of the search (`MCTS_Gumbel.py`) is experimental and doesn't work properly yet.

## Who wrote what

- **Up to November 2025:** I wrote the engine, the search, the inference server, the ONNX export and my own Keras versions of the optimizers.
- **Since July 2026:** I've used an AI coding agent. It found the bugs above, and I fixed the two data bugs by hand. It has written most of the new code since then, including the batched search, the current version of the server, Quoridor, the Connect 4 solver test and the unit tests. I decide what to try and check the results.
- **Friends who worked on the games:** [C0rRuptedData](https://github.com/C0rRuptedData) (Tic-Tac-Toe), [cwsengai](https://github.com/cwsengai) (Connect 4), [estanzoo](https://github.com/estanzoo) (Ultimate Tic-Tac-Toe), and [zkdlfl](https://github.com/zkdlfl) and [adrianli9100](https://github.com/adrianli9100) (Chopsticks).

Ultimate Tic-Tac-Toe and Chopsticks aren't trained yet.

## Try it

I use Python 3.12. No trained network is included, so you train one first.

```bash
git clone https://github.com/subtotechnoblade/Grok_Alpha_Zero
cd Grok_Alpha_Zero
pip install -r requirements-training-directml.txt pygame==2.6.1
python pipeline.py --game Connect4
```

Training runs for up to 100 generations. You can stop it with Ctrl+C and run it again to resume. To play against it, open a second terminal:

```bash
python Connect4/play.py
```

Generation 0 is untrained, so wait for generation 1 or later if you want a real opponent.

The default settings are smaller than the run in Results. The settings for that run are in `Connect4/benchmark/runs/bench3.args` and `bench3L.args`.

These steps are for Windows with any DirectX 12 GPU. The GPU only speeds up self-play there, and training runs on the CPU. For NVIDIA on Linux or WSL, use `requirements-training-tensorrt.txt`. For CPU only, use `requirements-training-cpu.txt` and set `use_gpu = False` in `Connect4/config.py`. Install only one of them, because the ONNX Runtime packages overwrite each other.

To run the tests:

```bash
python -m unittest discover -s tests -t .
```

On Windows, a few Gomoku checks currently fail on tiny rounding differences.

To add your own game, copy the class in `Guide.py`, check it with `Game_Tester.py`, then copy `config.py` and `Build_Model.py` from `Connect4/`. The config inside `Guide.py` is out of date.

## Papers

- [AlphaZero](https://arxiv.org/abs/1712.01815), Silver et al., 2017
- [Gumbel AlphaZero](https://openreview.net/forum?id=bERaNdoegnO), Danihelka et al., 2022
- [Grokfast](https://arxiv.org/abs/2405.20233), Lee et al., 2024
- [Grokking at the Edge of Numerical Stability](https://arxiv.org/abs/2501.04697) (OrthoGrad and StableMax), Prieto et al., 2025
