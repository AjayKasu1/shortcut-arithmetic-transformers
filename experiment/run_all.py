"""Phase 5 driver - train all formats (and seeds) with one shared tokenizer.

Usage: python run_all.py --steps 4000 --seeds 0
       python run_all.py --steps 4000 --seeds 0 1 2
"""
import argparse
import json
import os

from train import run_experiment, RESULTS, DATA
from model import build_tokenizer_from_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    tok = build_tokenizer_from_files(
        [os.path.join(DATA, f"train_{f}.txt") for f in ("raw", "cot", "shortcut")])
    tok.save(os.path.join(RESULTS, "vocab.json"))
    print(f"vocab_size={tok.vocab_size} chars={''.join(tok.chars)!r}")

    for seed in args.seeds:
        for fmt in ("raw", "cot", "shortcut"):
            print(f"\n=== training fmt={fmt} seed={seed} steps={args.steps} ===",
                  flush=True)
            r = run_experiment(fmt, seed, args.steps, tok)
            line = {k: r.get(k) for k in
                    ("fmt", "seed", "train_seconds", "n_params")}
            for tf in ("test_in_distribution", "test_ood",
                       "test_shortcut", "test_nonshortcut"):
                line[tf] = r[tf]["overall"]
            print("RESULT", json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
