"""Supplementary check: did the gen-11 fine-tune spike touch policy/value?

Evaluates the pre-fine-tune gen-10 model and the three scrapped gen-11
fine-tune checkpoints on the same cached v0 held-out split. Only policy and
the value-derived scalar are compared; the opponent head is not exported to
ONNX. This is read-only with respect to the run folders.

Run after tmp/eval_heldout.py has created
/tmp/grok_eval_cache/v0_gen16_val_gens12_15.npz.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_heldout import evaluate_model, load_cached

CACHE = Path("/tmp/grok_eval_cache/v0_gen16_val_gens12_15.npz")

MODELS = {
    "gen10_base": "/home/dev/grok_runs/gomoku_movesleft/Grok_Zero_Train/10/model.onnx",
    "gen11_spiked_partial": "/home/dev/grok_runs/gomoku_movesleft_scrapped/gen11_spiked_partial/model.onnx",
    "gen11_clipped_suddengate": "/home/dev/grok_runs/gomoku_movesleft_scrapped/gen11_clipped_suddengate/model.onnx",
    "gen11_ramped_sharedopphead": "/home/dev/grok_runs/gomoku_movesleft_scrapped/gen11_ramped_sharedopphead/model.onnx",
}


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    split = load_cached(CACHE)
    results = {}
    for name, path in MODELS.items():
        print(f"=== {name} on first {limit} v0 held-out groups ===", flush=True)
        results[name] = evaluate_model(path, split, value_width=1, batch_size=2048,
                                       num_threads=8, limit=limit, label=name)
        print(json.dumps(results[name], indent=2), flush=True)
    print("=== summary ===")
    for name, result in results.items():
        print(f"{name:30s} policy_ce={result['policy_ce']:.4f} "
              f"policy_top1={result['policy_top1']:.4f} "
              f"value_mse={result['value_mse']:.4f} "
              f"sign_acc={result['sign_accuracy']:.4f}")


if __name__ == "__main__":
    main()
