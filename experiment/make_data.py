"""Phase 3 - dataset construction.

Builds disjoint per-category problem pools (train / id-test / ood-test), then:
  - 3 training files (raw / cot / shortcut), ~50k examples each, SAME problems.
  - 4 held-out test files (in-distribution / ood / shortcut-applicable / non-shortcut).
  - a small probe file for the during-training convergence curve.
  - meta.json with all counts.
"""
import json
import random
import os
from formats import render, answer_of

SEED = 1234
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA, exist_ok=True)

rng = random.Random(SEED)


def split(items, frac_train):
    items = list(items)
    rng.shuffle(items)
    k = int(round(len(items) * frac_train))
    return items[:k], items[k:]


def general_valid(a, b):
    for v in (a, b):
        if v in (9, 11, 99):
            return False
    if a == b and a % 10 == 5:
        return False
    return True


# ----------------------------------------------------------------- build pools
# Each pool entry is a problem dict {category, a, b}.
pools = {}  # name -> {"train": [...], "id": [...], "ood": [...]}

# --- sq5: n = 10k+5, k in [1,150]
sq5_train_k, sq5_id_k = split(range(1, 101), 0.70)
sq5_ood_k = list(range(101, 151))
mk_sq5 = lambda k: {"category": "sq5", "a": 10 * k + 5, "b": 10 * k + 5}
pools["sq5"] = {
    "train": [mk_sq5(k) for k in sq5_train_k],
    "id": [mk_sq5(k) for k in sq5_id_k],
    "ood": [mk_sq5(k) for k in sq5_ood_k],
}

# --- x11: n*11, n in [10,999]; ood = 3-digit n
x11_train_n, x11_id_n = split(range(10, 100), 0.75)
x11_ood_n = list(range(100, 1000))
mk_x11 = lambda n: {"category": "x11", "a": n, "b": 11}
pools["x11"] = {
    "train": [mk_x11(n) for n in x11_train_n],
    "id": [mk_x11(n) for n in x11_id_n],
    "ood": [mk_x11(n) for n in x11_ood_n],
}

# --- x9s: n*9 and n*99, n in [10,999]; ood = 3-digit n
x9_train_n, x9_id_n = split(range(10, 100), 0.75)
x9_ood_n = list(range(100, 401))
mk_x9 = lambda n, op: {"category": "x9s", "a": n, "b": op}
pools["x9s"] = {
    "train": [mk_x9(n, op) for n in x9_train_n for op in (9, 99)],
    "id": [mk_x9(n, op) for n in x9_id_n for op in (9, 99)],
    "ood": [mk_x9(n, op) for n in x9_ood_n for op in (9, 99)],
}

# --- near100: a,b in [100,130]; train/id = both in [100,115]; ood = at least one in [116,130]
near_inner = [(a, b) for a in range(100, 116) for b in range(100, 116)]
near_train_p, near_id_p = split(near_inner, 0.70)
near_ood_p = [(a, b) for a in range(100, 131) for b in range(100, 131)
              if not (a <= 115 and b <= 115)]
mk_near = lambda ab: {"category": "near100", "a": ab[0], "b": ab[1]}
pools["near100"] = {
    "train": [mk_near(ab) for ab in near_train_p],
    "id": [mk_near(ab) for ab in near_id_p],
    "ood": [mk_near(ab) for ab in near_ood_p],
}

# --- general: 2x2 multiplication with no shortcut; ood = 3-digit x 2-digit
gen_inner = [(a, b) for a in range(11, 100) for b in range(11, 100) if general_valid(a, b)]
rng.shuffle(gen_inner)
gen_train_p = gen_inner[:4000]
gen_id_p = gen_inner[4000:4800]
gen_ood_all = [(a, b) for a in range(100, 401) for b in range(11, 100) if general_valid(a, b)]
rng.shuffle(gen_ood_all)
gen_ood_p = gen_ood_all[:600]
mk_gen = lambda ab: {"category": "general", "a": ab[0], "b": ab[1]}
pools["general"] = {
    "train": [mk_gen(ab) for ab in gen_train_p],
    "id": [mk_gen(ab) for ab in gen_id_p],
    "ood": [mk_gen(ab) for ab in gen_ood_p],
}

# disjointness check (train vs id vs ood, per category, on (cat,a,b))
for cat, d in pools.items():
    keys = {k: {(p["a"], p["b"]) for p in d[k]} for k in ("train", "id", "ood")}
    assert not (keys["train"] & keys["id"]), f"{cat}: train/id overlap"
    assert not (keys["train"] & keys["ood"]), f"{cat}: train/ood overlap"
    assert not (keys["id"] & keys["ood"]), f"{cat}: id/ood overlap"

# ----------------------------------------------------------------- training set
# ~50k examples; sample with replacement from each category's train pool.
TRAIN_ALLOC = {"sq5": 8000, "x11": 8000, "x9s": 8000, "near100": 8000, "general": 18000}
train_problems = []
for cat, n in TRAIN_ALLOC.items():
    pool = pools[cat]["train"]
    train_problems += [rng.choice(pool) for _ in range(n)]
rng.shuffle(train_problems)

for fmt in ("raw", "cot", "shortcut"):
    with open(os.path.join(DATA, f"train_{fmt}.txt"), "w") as f:
        for p in train_problems:
            f.write(render(p, fmt) + "\n")

# ----------------------------------------------------------------- test sets
def sample_pool(cat, regime, n):
    pool = pools[cat][regime]
    if n >= len(pool):
        return list(pool)
    return rng.sample(pool, n)

# in-distribution: held-out problems, same ranges as training
test_id = []
for cat, n in [("sq5", 999), ("x11", 999), ("x9s", 999),
               ("near100", 150), ("general", 250)]:
    test_id += sample_pool(cat, "id", n)

# out-of-distribution: larger operands than training
test_ood = []
for cat, n in [("sq5", 999), ("x11", 200), ("x9s", 200),
               ("near100", 200), ("general", 200)]:
    test_ood += sample_pool(cat, "ood", n)

# shortcut-applicable: the four shortcut families, id + ood mixed
test_shortcut = [p for p in (test_id + test_ood) if p["category"] != "general"]

# non-shortcut: general only, id + ood mixed
test_nonshortcut = [p for p in (test_id + test_ood) if p["category"] == "general"]

# probe set for the during-training convergence curve (small, fast)
probe = []
for cat in ("sq5", "x11", "x9s", "near100", "general"):
    probe += sample_pool(cat, "id", 24)


def write_jsonl(name, problems):
    with open(os.path.join(DATA, name), "w") as f:
        for p in problems:
            rec = {"category": p["category"], "a": p["a"], "b": p["b"],
                   "regime": None, "answer": answer_of(p)}
            f.write(json.dumps(rec) + "\n")


# tag regime onto each test record
def tag(problems, regime):
    out = []
    for p in problems:
        q = dict(p)
        q["_regime"] = regime
        out.append(q)
    return out


def write_jsonl_tagged(name, problems):
    with open(os.path.join(DATA, name), "w") as f:
        for p in problems:
            rec = {"category": p["category"], "a": p["a"], "b": p["b"],
                   "regime": p.get("_regime", "id"), "answer": answer_of(p)}
            f.write(json.dumps(rec) + "\n")


write_jsonl_tagged("test_in_distribution.jsonl", tag(test_id, "id"))
write_jsonl_tagged("test_ood.jsonl", tag(test_ood, "ood"))
write_jsonl_tagged("test_shortcut.jsonl",
                   tag([p for p in test_id if p["category"] != "general"], "id")
                   + tag([p for p in test_ood if p["category"] != "general"], "ood"))
write_jsonl_tagged("test_nonshortcut.jsonl",
                   tag([p for p in test_id if p["category"] == "general"], "id")
                   + tag([p for p in test_ood if p["category"] == "general"], "ood"))
write_jsonl_tagged("probe.jsonl", tag(probe, "id"))

# ----------------------------------------------------------------- meta + summary
def cat_counts(problems):
    c = {}
    for p in problems:
        c[p["category"]] = c.get(p["category"], 0) + 1
    return c

meta = {
    "seed": SEED,
    "train_total": len(train_problems),
    "train_alloc": TRAIN_ALLOC,
    "distinct_train_pool": {cat: len(pools[cat]["train"]) for cat in pools},
    "distinct_id_pool": {cat: len(pools[cat]["id"]) for cat in pools},
    "distinct_ood_pool": {cat: len(pools[cat]["ood"]) for cat in pools},
    "test_in_distribution": cat_counts(test_id),
    "test_ood": cat_counts(test_ood),
    "test_shortcut_n": len(test_shortcut),
    "test_nonshortcut_n": len(test_nonshortcut),
    "probe_n": len(probe),
}
with open(os.path.join(DATA, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(json.dumps(meta, indent=2))
print("\ntrain category counts:", cat_counts(train_problems))
print("samples:")
for fmt in ("raw", "cot", "shortcut"):
    with open(os.path.join(DATA, f"train_{fmt}.txt")) as f:
        print(f"  {fmt:9s}", f.readline().strip())
