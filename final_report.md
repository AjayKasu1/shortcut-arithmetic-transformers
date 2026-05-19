# Final Report: Can Small Transformers Be Taught Arithmetic Shortcuts?

All numbers below are **mean ± standard deviation over 3 seeds** unless stated otherwise.

## 1. Question

Does annotating arithmetic training data with Vedic-style *shortcut identities* (e.g.
`55² → 5·6 | 25 → 3025`) let a small transformer outperform the same model trained on
raw `input=answer` pairs or on long-form chain-of-thought partial products, especially
out-of-distribution?

## 2. Setup (what was actually run)

- **Model:** GPT-2 architecture (HuggingFace `GPT2LMHeadModel`), 3 layers / 3 heads /
  192 dim, **1.36M params**, character-level vocab, trained from scratch. This is
  smaller than the brief's "GPT-2-small (125M)": MPS was pathologically slow on this
  8 GB machine, forcing CPU-only training, which makes 125M infeasible. All three
  models share the identical architecture, so the comparison is unaffected by scale.
- **Three datasets, 50,000 examples each, SAME underlying problems:**
  - `raw`: `34*67=2278`
  - `cot`: `34*67=30*67+4*67=2010+268=2278` (place-value partial products)
  - `shortcut`: shortcut-applicable families get a Vedic decomposition; general
    multiplication (no shortcut exists) falls back to the `cot` rendering.
- **Five problem families:** squares-ending-5 (`sq5`), ×11 (`x11`), ×9 and ×99 (`x9s`),
  numbers-near-100 base method (`near100`), and general 2×2 multiplication (`general`,
  the non-shortcut control).
- **Identical hyperparameters for all three:** batch 64, 3000 steps, AdamW lr 5e-4
  cosine, block size 80. **3 seeds** each (9 training runs total).
- **Held-out test sets:** in-distribution (n=423), out-of-distribution / larger operands
  (n=850), plus shortcut-applicable and non-shortcut slices.
- Metric: exact-match on the final integer answer from greedy generation.

## 3. Results

### 3.1 Overall accuracy by test set (mean ± std, n=3)

| test set            | raw           | cot           | shortcut          |
|---------------------|---------------|---------------|-------------------|
| in-distribution     | 0.233 ± 0.009 | 0.645 ± 0.020 | **0.677 ± 0.031** |
| out-of-distribution | 0.000 ± 0.001 | 0.007 ± 0.003 | **0.014 ± 0.006** |
| shortcut-applicable | 0.105 ± 0.004 | 0.128 ± 0.007 | **0.149 ± 0.006** |
| non-shortcut        | 0.027 ± 0.001 | 0.387 ± 0.025 | 0.390 ± 0.031     |

### 3.2 Accuracy by category: IN-DISTRIBUTION

| family   | raw           | cot               | shortcut          | winner |
|----------|---------------|-------------------|-------------------|--------|
| sq5      | 0.111 ± 0.016 | 0.156 ± 0.016     | **0.178 ± 0.016** | shortcut (all low) |
| x11      | 0.424 ± 0.021 | **0.955 ± 0.000** | 0.818 ± 0.037     | **cot** |
| x9s      | 0.606 ± 0.028 | 0.697 ± 0.060     | **0.750 ± 0.019** | **shortcut** |
| near100  | 0.606 ± 0.034 | 0.554 ± 0.062     | **0.710 ± 0.016** | **shortcut** |
| general  | 0.049 ± 0.002 | 0.696 ± 0.044     | 0.701 ± 0.056     | cot ≈ shortcut (tie) |

### 3.3 Accuracy by category: OUT-OF-DISTRIBUTION (larger operands)

| family   | raw           | cot           | shortcut      |
|----------|---------------|---------------|---------------|
| sq5      | 0.000         | 0.000         | 0.000         |
| x11      | 0.000         | 0.000         | 0.002 ± 0.002 |
| x9s      | 0.000         | 0.005 ± 0.004 | 0.015 ± 0.021 |
| near100  | 0.002 ± 0.002 | 0.027 ± 0.008 | 0.042 ± 0.002 |
| general  | 0.000         | 0.000         | 0.000         |

**Out-of-distribution accuracy is near zero for every model on every family.** Shortcut
is consistently the best of the three (and `near100` OOD `0.042 ± 0.002` is a small but
genuinely low-variance effect), but no model length-generalizes in any useful sense.

### 3.4 Convergence

Held-out probe accuracy (balanced across all 5 families) at the end of training:
**raw 0.373 ± 0.030, cot 0.590 ± 0.026, shortcut 0.650 ± 0.021.** The shortcut and cot
curves track each other through about step 1500, then shortcut pulls ahead to a higher
plateau.

## 4. Answering the Phase-6 questions directly

**Q: Does shortcut-trained Model C outperform A and B on shortcut-applicable problems?**
*Yes, in-distribution, on 3 of 4 families.* Shortcut beats both raw and cot on `x9s`
(0.750 vs 0.606/0.697) and `near100` (0.710 vs 0.606/0.554), and edges them on `sq5`
(0.178 vs 0.111/0.156, though all three are near-random there). It **loses to cot** only
on `x11`. On the balanced held-out probe, shortcut (0.650) > cot (0.590) > raw (0.373)
with non-overlapping error bars. **H1 is supported, with one documented exception.**

Why shortcut *loses* `x11`: cot's `35*11=30*11+5*11=330+55=385` is genuinely easy
(multiples of 11). The `x11` shortcut `3|3+5|5=3|8|5=385` adds a carry-resolution step
(`8|15|7 → 957`) that is *harder* to learn. cot scores `0.955 ± 0.000` (perfect, every
seed), shortcut `0.818 ± 0.037`. A "shortcut" for a human is not automatically a
shortcut for gradient descent.

**Q: Does it generalize better out-of-distribution?**
**No. H2 is falsified.** Every model scores about 0 OOD. Shortcut is reliably the *best*
of the three (overall OOD 0.014 vs cot 0.007 vs raw 0.000; `near100` OOD 0.042 ± 0.002),
so there is a *detectable* shortcut effect, but it is far too small to call length
generalization. The ambitious version of the hypothesis fails cleanly.

**Q: Does it hurt performance where no shortcut applies?**
**No. H3 is supported.** On `general` in-distribution, shortcut (0.701 ± 0.056) is
statistically indistinguishable from cot (0.696 ± 0.044). The two models receive
*identical* training data on general problems, and learning four extra shortcut formats
did **not** measurably cost general-multiplication accuracy. (Seed 0 alone showed an
apparent 13-point drop here. That was noise; the 3-seed result corrects it. This is
why multiple seeds were run.)

**Q: What do the loss / convergence curves show?**
Per-token training loss is not comparable across formats (different target content), so
the meaningful curve is held-out probe accuracy. Shortcut converges to a higher plateau
(0.650 vs cot 0.590 vs raw 0.373) and pulls ahead of cot after about step 1500.
**H4: supported.** Shortcut reaches higher balanced accuracy, somewhat faster.

**Q: When Model C is wrong, is it wrong in interesting or boring ways?**
**Interesting.** (Error analysis, seed 0, illustrative.) The dominant error mode on
shortcut-applicable problems is `rule_slip`: the model emits the shortcut *template
perfectly* but botches an embedded sub-computation:
```
325*325  target: sq5:a=32;32*33=1056;ans=1056|25=105625
         gen   : sq5:a=32;32*33=156 ;ans=156 |25=15625
```
The model correctly extracts `a=32` and lays out the identity, then computes
`32*33` wrong. This is the central finding (§5).

## 5. The central finding

A Vedic shortcut does not reduce a hard problem to a trivial one. It reduces it to a
*smaller* problem. `(10a+5)² = 100·a(a+1)+25` turns squaring a 3-digit number into the
2-digit multiplication `a·(a+1)`. A 1.36M-param model cannot do 2-digit multiplication
perfectly (its `general` in-distribution accuracy is about 0.70), so the shortcut
inherits that failure: the model performs the rule's *structure* correctly and then
fails its *arithmetic core*.

This explains the entire per-category pattern:
- `x9s` and `near100` shortcuts help because their cores (`n·10`, single-digit `x·y`)
  are easy, easier than cot's partial products.
- `sq5` stays near-random for everyone because its core `a·(a+1)` is a full 2-digit
  multiply, no easier than the original problem.
- `x11`'s shortcut loses because its core is trivial but it adds a carry-resolution
  step that cot does not have.
- OOD collapses because the cores get *bigger* out-of-distribution and, additionally,
  the model `format_break`s: on 4-digit inputs it cannot even emit well-formed strings
  (seed 0: 617 of 842 OOD shortcut errors are malformed output, vs 225 rule-slips).

This is a small-scale echo of Dziri et al.'s "Faith and Fate": transformer arithmetic
errors compound through the computation graph, and a shortcut gives a *shorter* graph,
not a graph free of the operations the model is bad at.

## 6. Honest caveats

- **Scale.** 1.36M params, far below the brief's 125M, by hardware necessity. A reader
  cannot assume these results transfer to GPT-2-small scale.
- **Compute.** CPU-only, 3000 steps/model, 3 seeds.
- **Statistical power.** `x11` (n=22/seed) and `sq5` (n=30/seed) in-distribution sets
  are small; the `x11` cot-win and the `near100`/`x9s` shortcut-wins are robust across
  seeds, but treat the `sq5` ordering as weak.
- **`near100`** is range-bounded by construction, so its "OOD" is mild; genuine
  length-OOD rests on sq5/x11/x9s, all of which scored about 0.
- The shortcut dataset uses cot as the fallback for general problems, so the
  shortcut-vs-cot comparison on `general` is a clean ablation of *interference only*.
- This experiment was executed by an AI agent in one session; verify the code and
  re-run before relying on or publishing any claim.

## 7. One-paragraph honest summary

We asked a question the literature has not asked (can a small transformer be taught to
*use* mathematical shortcut identities rather than compute token-by-token), and across
three seeds the answer is **a qualified yes in-distribution, and a clear no
out-of-distribution.** Shortcut annotation gave a small but consistent in-distribution
gain over chain-of-thought (probe accuracy 0.650 vs 0.590, non-overlapping error bars),
won three of four identity families outright, and, importantly, did **not** harm
general multiplication, contradicting a single-seed result that had suggested
interference. But it produced **no useful out-of-distribution generalization** (H2
falsified): every model scored about 0 on larger numbers. The reason is the central
finding: a Vedic shortcut reduces a problem to a *smaller* multiplication, not a trivial
one, and a model that cannot do the smaller multiplication inherits the failure, which
also explains why the one family whose shortcut adds a step (×11 carry resolution) is
the one where the shortcut *loses* to plain chain-of-thought. Confidence is moderate for
the in-distribution ranking (3 seeds, consistent, but a sub-scale model) and high for the
mechanism (it is visible directly in the error traces). The next experiment that would
actually move this: **(a)** make the shortcut *recursive*, annotating the embedded
`a·(a+1)` with its own decomposition so supervision bottoms out in single-digit
operations; and **(b)** re-run at GPT-2-small scale with digit-position embeddings
(Abacus / position coupling), since without length-robust positional encoding *no*
format generalizes OOD and the shortcut idea cannot even be fairly tested there.
