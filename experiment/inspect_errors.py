"""Phase 6 - inspect HOW each model fails (interesting vs boring errors).

For every wrong prediction we classify the failure:
  - parse_fail   : no integer answer could be extracted
  - format_break : generation does not follow the format's expected skeleton
  - rule_slip    : format skeleton is intact but an internal sub-result is wrong
                   (shortcut/cot only) -> model "tried the right method, miscalculated"
  - clean_wrong  : skeleton intact, but final answer wrong with no detectable sub-slip
We also report the relative error magnitude distribution.
"""
import json
import os
import re
import sys

from formats import render, extract_answer

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")


def skeleton(text):
    """Replace digit runs with '#'; reveals whether the format template is intact."""
    return re.sub(r"\d+", "#", text)


def classify(fmt, rec):
    a, b = rec["a"], rec["b"]
    p = {"category": rec["category"], "a": a, "b": b}
    target = render(p, fmt)
    target_comp = target.split("=", 1)[1] if "=" in target else target
    gen = rec["generated"]
    got = extract_answer(f"{a}*{b}=" + gen)

    if got is None:
        return "parse_fail"
    if skeleton(gen) != skeleton(target_comp):
        return "format_break"
    # skeleton matches -> compare internal numbers; if any internal token differs
    # from the target's, the model used the right method but slipped a sub-step.
    gen_nums = re.findall(r"\d+", gen)
    tgt_nums = re.findall(r"\d+", target_comp)
    if gen_nums != tgt_nums:
        return "rule_slip"
    return "clean_wrong"


def main():
    for fmt in ("raw", "cot", "shortcut"):
        # use seed 0
        rp = os.path.join(RUNS, f"{fmt}_seed0", "records.json")
        if not os.path.exists(rp):
            continue
        with open(rp) as f:
            allrecs = json.load(f)
        print(f"\n===== {fmt} (seed 0) =====")
        for ts in ("test_shortcut", "test_nonshortcut", "test_ood"):
            recs = allrecs.get(ts, [])
            wrong = [r for r in recs if not r["correct"]]
            if not recs:
                continue
            buckets = {}
            relerrs = []
            for r in wrong:
                c = classify(fmt, r)
                buckets[c] = buckets.get(c, 0) + 1
                got = extract_answer(f'{r["a"]}*{r["b"]}=' + r["generated"])
                if got is not None and r["answer"]:
                    relerrs.append(abs(got - r["answer"]) / r["answer"])
            close = sum(1 for e in relerrs if e <= 0.05)
            print(f"  {ts:22s} acc={1-len(wrong)/len(recs):.3f} "
                  f"wrong={len(wrong)}/{len(recs)}  {buckets}  "
                  f"close(<=5%)={close}")
        # a few concrete wrong examples on shortcut-applicable problems
        wrong_sc = [r for r in allrecs.get("test_shortcut", []) if not r["correct"]]
        print(f"  -- sample wrong (shortcut-applicable), up to 8 --")
        for r in wrong_sc[:8]:
            tgt = render({"category": r["category"], "a": r["a"], "b": r["b"]}, fmt)
            print(f"     {r['category']:8s} {r['a']}*{r['b']}  want={r['answer']}")
            print(f"        target : {tgt}")
            print(f"        gen    : {r['a']}*{r['b']}={r['generated']}")


if __name__ == "__main__":
    main()
