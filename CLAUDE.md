# Grok_Zero

## GPU inference: always share one inference server per network

Every process that opens its own onnxruntime GPU session pays a full CUDA context (~200 MB VRAM plus
context-switch overhead). Many workers with their own sessions waste VRAM and run slower.

- Self play already routes all workers through `Client_Server.start_batch_server` (`use_inference_server = True`).
- `Gomoku/duel.py` does the same by default: one batching server per network, each worker holds a
  `Batched_Session` slot on both. Measured 2026-11-09 (gen 15 vs v0 gen 16, 12 workers, 2000 sims):
  0.6 GB VRAM and 2.2 min per 10 games, against 3.1 GB and 3.2 min with per-worker sessions (~1.45x faster).
  `--no_server` restores per-worker sessions.
- New multi-process GPU tools (evaluators, analysers) should use the same server pattern instead of a session per process.
- Under the `spawn` start method, create wakeups with `Transport.Wakeup(ctx)` from the spawn context:
  fork-context semaphores cannot be passed to spawned children.
- A server's `ChannelSpec` outputs must exist in every model it serves. Older exports (e.g. v0 run 2) only have
  `policy` and `value`, so request only what MCTS asks for.
