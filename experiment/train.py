"""Phase 4/5 - train one model on one data format, evaluate on all test sets.

Usage:
  python train.py --fmt raw|cot|shortcut --seed 0 --steps 7000
All three formats use IDENTICAL architecture, hyperparameters and step budget.
"""
import argparse
import json
import math
import os
import random
import time

import torch

from formats import prompt_of, render, extract_answer
from model import CharTokenizer, build_model, build_tokenizer_from_files, param_count

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.path.join(HERE, "..", "results")

BLOCK_SIZE = 80
BATCH_SIZE = 64
LR = 5e-4
WARMUP = 150
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
PROBE_EVERY = 500
MAX_NEW_TOKENS = 68

# CPU-only: MPS stalls pathologically on this workload on this machine
# (measured ~10 min wall for ~1.5 min of actual compute).
torch.set_num_threads(8)


def get_device():
    return torch.device("cpu")


# ----------------------------------------------------------------- data
def load_train_tensors(fmt, tok):
    path = os.path.join(DATA, f"train_{fmt}.txt")
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    N = len(lines)
    inp = torch.full((N, BLOCK_SIZE), tok.pad_id, dtype=torch.long)
    lab = torch.full((N, BLOCK_SIZE), -100, dtype=torch.long)
    for i, ln in enumerate(lines):
        ids = tok.encode(ln) + [tok.eos_id]
        assert len(ids) <= BLOCK_SIZE, f"line too long ({len(ids)}): {ln}"
        t = torch.tensor(ids, dtype=torch.long)
        inp[i, : len(ids)] = t
        lab[i, : len(ids)] = t
    return inp, lab


def load_problems(name):
    with open(os.path.join(DATA, name)) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


# ----------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, tok, problems, fmt, device, keep_samples=0):
    """Greedy-generate from each problem's prompt; check the final integer answer.

    Problems are grouped by prompt length so every batch is uniform-length
    (no padding, no left-padding position-id subtleties)."""
    model.eval()
    by_len = {}
    for idx, p in enumerate(problems):
        pr = prompt_of(p)
        by_len.setdefault(len(pr), []).append(idx)

    correct = [False] * len(problems)
    gen_text = [""] * len(problems)
    for plen, idxs in by_len.items():
        for s in range(0, len(idxs), 128):
            chunk = idxs[s : s + 128]
            prompts = [prompt_of(problems[i]) for i in chunk]
            ids = torch.tensor([tok.encode(pr) for pr in prompts], dtype=torch.long,
                               device=device)
            out = model.generate(
                ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                pad_token_id=tok.pad_id,
                eos_token_id=tok.eos_id,
            )
            for j, i in enumerate(chunk):
                full = tok.decode(out[j].tolist())
                comp = full[len(prompts[j]):].split("\n")[0]
                gen_text[i] = comp
                got = extract_answer(prompts[j] + comp)
                correct[i] = (got == problems[i]["answer"])

    records = []
    for i, p in enumerate(problems):
        records.append({
            "category": p["category"], "regime": p.get("regime", "id"),
            "a": p["a"], "b": p["b"], "answer": p["answer"],
            "generated": gen_text[i], "correct": bool(correct[i]),
        })
    model.train()
    return records


def summarize(records):
    """Accuracy overall and broken down by category and by regime."""
    def acc(rs):
        return round(sum(r["correct"] for r in rs) / len(rs), 4) if rs else None
    out = {"overall": acc(records), "n": len(records)}
    cats = sorted({r["category"] for r in records})
    out["by_category"] = {c: acc([r for r in records if r["category"] == c]) for c in cats}
    out["by_regime"] = {}
    for reg in ("id", "ood"):
        rs = [r for r in records if r["regime"] == reg]
        if rs:
            out["by_regime"][reg] = acc(rs)
    return out


# ----------------------------------------------------------------- optim
def make_optimizer(model):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95),
    )


def lr_at(step, total):
    if step < WARMUP:
        return LR * step / WARMUP
    prog = (step - WARMUP) / max(1, total - WARMUP)
    return LR * 0.1 + 0.5 * (LR - LR * 0.1) * (1 + math.cos(math.pi * prog))


# ----------------------------------------------------------------- run
def run_experiment(fmt, seed, steps, tok, sanity=False):
    device = get_device()
    rng = random.Random(1000 + seed)

    inp, lab = load_train_tensors(fmt, tok)
    if sanity:
        inp, lab = inp[:100], lab[:100]
    N = inp.size(0)

    model = build_model(tok.vocab_size, BLOCK_SIZE, seed).to(device)
    opt = make_optimizer(model)
    n_params = param_count(model)

    probe = load_problems("probe.jsonl")
    loss_curve, probe_curve = [], []
    model.train()
    t0 = time.time()
    running = 0.0

    for step in range(steps):
        idx = torch.tensor(rng.choices(range(N), k=BATCH_SIZE))
        x = inp[idx].to(device)
        y = lab[idx].to(device)
        mask = (x != tok.pad_id).long()

        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps)

        out = model(input_ids=x, attention_mask=mask, labels=y)
        loss = out.loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()

        running += loss.item()
        if (step + 1) % 50 == 0:
            loss_curve.append({"step": step + 1, "loss": round(running / 50, 5)})
            running = 0.0

        if not sanity and ((step + 1) % PROBE_EVERY == 0 or step == 0):
            recs = evaluate(model, tok, probe, fmt, device)
            s = summarize(recs)
            probe_curve.append({"step": step + 1, "acc": s["overall"],
                                "by_category": s["by_category"]})
            print(f"  [{fmt} s{seed}] step {step+1}/{steps} "
                  f"loss={loss.item():.4f} probe_acc={s['overall']:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    train_time = time.time() - t0

    result = {"fmt": fmt, "seed": seed, "steps": steps, "n_params": n_params,
              "train_seconds": round(train_time, 1), "loss_curve": loss_curve,
              "probe_curve": probe_curve}

    if not sanity:
        # in-distribution and ood are disjoint problem sets; evaluate each once,
        # then derive the shortcut / non-shortcut slices (they are subsets).
        rec_id = evaluate(model, tok, load_problems("test_in_distribution.jsonl"),
                          fmt, device)
        rec_ood = evaluate(model, tok, load_problems("test_ood.jsonl"),
                           fmt, device)
        both = rec_id + rec_ood
        all_records = {
            "test_in_distribution": rec_id,
            "test_ood": rec_ood,
            "test_shortcut": [r for r in both if r["category"] != "general"],
            "test_nonshortcut": [r for r in both if r["category"] == "general"],
        }
        for tf, recs in all_records.items():
            result[tf] = summarize(recs)
        run_dir = os.path.join(RESULTS, "runs", f"{fmt}_seed{seed}")
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "records.json"), "w") as f:
            json.dump(all_records, f)
        with open(os.path.join(run_dir, "result.json"), "w") as f:
            json.dump(result, f, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", required=True, choices=["raw", "cot", "shortcut"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--sanity", action="store_true")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    tok = build_tokenizer_from_files(
        [os.path.join(DATA, f"train_{f}.txt") for f in ("raw", "cot", "shortcut")])
    tok.save(os.path.join(RESULTS, "vocab.json"))

    r = run_experiment(args.fmt, args.seed, args.steps, tok, sanity=args.sanity)
    print(json.dumps({k: v for k, v in r.items()
                      if k not in ("loss_curve", "probe_curve")}, indent=2))


if __name__ == "__main__":
    main()
