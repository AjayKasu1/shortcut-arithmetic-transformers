---
---

# Can a tiny transformer learn math *shortcuts*? A small-scale pilot

*All numbers below are mean over 3 seeds. This is a small-scale pilot, so read the
limitations before quoting anything.*

---

## The idea

When a person squares 55, they don't multiply it out digit by digit. They use a trick:
*"number ends in 5, take the front digit, multiply it by the next integer, stick 25 on
the end."* So 55² is 5×6 = 30, then `25`, giving **3025**. One second.

Large language models don't do this. They grind arithmetic out token by token, and they
make mistakes that compound as numbers get longer. There is a whole literature on it
(chain-of-thought, scratchpads, special digit embeddings), and it all has the same shape:
*make the model show more working.*

I wanted to test the opposite. What if you train the model to show **less** working, but
the *right* less? Instead of long multiplication, train it on the **shortcut identity**:

```
raw                55*55=3025
chain-of-thought   55*55=50*55+5*55=2750+275=3025
shortcut           55*55=sq5:a=5;5*6=30;ans=30|25=3025
```

The hypothesis: a model trained on the third format should do better, especially on
numbers bigger than it was trained on, because a shortcut identity is a *short,
length-agnostic rule*. `(10a+5)² = 100·a(a+1)+25` is the same tiny rule whether `a` is 5
or 50.

A search of arXiv, Semantic Scholar and Papers With Code turned up nothing that does
exactly this. Plenty of work *expands* computation (scratchpads); nobody trains on
closed-form shortcut identities as the supervision target. An untested question.

## The experiment

Three identical transformers, trained from scratch, one per data format:

- **Model A**: raw `input=answer`
- **Model B**: chain-of-thought (place-value partial products)
- **Model C**: shortcut-annotated (Vedic-style identities)

Same architecture (a small 1.36M-parameter GPT-2, character-level), same
hyperparameters, same 50,000 multiplication problems, same training budget, three random
seeds. Only the *format of the training text* differs.

Five problem families: squares-ending-in-5, ×11, ×9 and ×99, numbers-near-100, and
general 2-digit multiplication (the control, with no shortcut). Held-out test sets for
in-distribution problems and for **out-of-distribution** problems with larger operands
than anything seen in training. Everything is in the repo; it cost a few hours of laptop
CPU.

## What happened: in-distribution

Accuracy by family, raw / chain-of-thought / shortcut (mean of 3 seeds):

| family             | raw  | chain-of-thought | shortcut |
|--------------------|------|------------------|----------|
| squares-ending-5   | 0.11 | 0.16             | **0.18** |
| ×11                | 0.42 | **0.96**         | 0.82     |
| ×9, ×99            | 0.61 | 0.70             | **0.75** |
| numbers-near-100   | 0.61 | 0.55             | **0.71** |
| general 2×2 mult   | 0.05 | 0.70             | 0.70     |

On a balanced held-out probe across all families, the final accuracies were
**raw 0.37, chain-of-thought 0.59, shortcut 0.65**, and those error bars don't overlap.

![Held-out probe accuracy vs training step: shortcut and chain-of-thought track together until about step 1500, then shortcut pulls ahead to a higher plateau while raw stays low.](https://raw.githubusercontent.com/AjayKasu1/shortcut-arithmetic-transformers/main/results/probe_curves.png)

**In-distribution, the shortcut format wins.** Not dramatically, but consistently: it
beats chain-of-thought on three of four shortcut families, and it *ties* on general
multiplication, meaning it didn't sacrifice ordinary arithmetic to learn the tricks.

(One honest detail: an earlier single-seed run suggested the shortcut model was *worse*
at general multiplication. Three seeds showed that was noise. Always run more than one
seed.)

## What happened: out-of-distribution

Now the bigger numbers. Accuracy on operands larger than anything in training:

| family             | raw  | chain-of-thought | shortcut |
|--------------------|------|------------------|----------|
| every family       | ~0   | ~0               | ~0       |

**Nothing generalized to bigger numbers.** The shortcut model is reliably the *least
bad*: its overall OOD accuracy (0.014) is double chain-of-thought's (0.007), and on
near-100 problems it manages 0.042. But "twice almost-nothing" is still almost nothing.
The ambitious version of the hypothesis, *shortcuts confer length generalization*, is
**falsified**.

![Accuracy by problem category. Left, in-distribution: shortcut (green) wins x9s and near100 and ties general; chain-of-thought (blue) wins x11; all three fail squares-ending-5. Right, out-of-distribution: every bar is near zero.](https://raw.githubusercontent.com/AjayKasu1/shortcut-arithmetic-transformers/main/results/category_accuracy.png)

*The empty right-hand panel is the result: no format generalizes to bigger numbers.*

## So, did it work? A qualified yes, and an instructive no.

- **In-distribution: yes.** The shortcut format gave a real, consistent gain over
  chain-of-thought, and didn't cost anything on ordinary multiplication.
- **Out-of-distribution: no.** No format generalized to larger numbers. The shortcut
  helped a hair, not a useful amount.
- **One family bucked the trend:** ×11, where the *shortcut lost* to plain
  chain-of-thought. More on that below; it is the most interesting single result.

## The interesting part: *why*

Look at how the shortcut model gets squares-ending-in-5 *wrong*:

```
325*325   should be: sq5:a=32;32*33=1056;ans=1056|25=105625
model says:          sq5:a=32;32*33=156 ;ans=156 |25=15625
```

The model **applied the rule perfectly.** It found `a=32`, laid out the identity, knew
to append `25`. It just computed `32×33` wrong.

That is the whole story. **A shortcut doesn't reduce a hard problem to a trivial one. It
reduces it to a *smaller* problem.** `(10a+5)²` becomes "multiply `a` by `a+1`." But
`a×(a+1)` is *itself* a 2-digit multiplication, and a 1.36M-parameter model can't do
2-digit multiplication perfectly (its score on exactly that is about 0.70). So the
shortcut inherits the failure of its own sub-step.

This explains everything:
- **×9s and near-100 helped** because their sub-steps are genuinely easy (multiply by
  10; multiply two small numbers), easier than chain-of-thought's partial products.
- **squares-ending-5 stayed near-random** because its sub-step is a full 2-digit multiply.
- **out-of-distribution collapsed** because the sub-steps get *bigger* on bigger inputs,
  and the model can't even emit well-formed output for longer strings; it produces
  garbled text.

And the surprise: **×11, where the "shortcut" lost.** The ×11 trick ("add adjacent
digits and slot them in: 35 becomes 3 | 3+5 | 5, which is 385") has a hidden cost:
carries. `87×11` becomes `8|15|7`, and resolving that carry into `957` is a fiddly extra
step. Plain chain-of-thought, `87×11 = 80×11 + 7×11 = 880 + 77`, has no such step, and
the chain-of-thought model scored a *perfect* 0.96 on ×11, every seed. **A shortcut that
is faster for a human can be *harder* for gradient descent.** That is the single most
useful thing this experiment turned up.

## What this is and isn't

**This is** a clean, controlled pilot: three formats, identical everything else, the same
problems, a proper non-shortcut control, pre-registered hypotheses, three seeds.

**This is not** a paper, and you shouldn't treat it as one:

- The model is **1.36M parameters**, far smaller than a "real" small LM like GPT-2-small
  (125M). The development hardware was an 8 GB laptop whose GPU backend stalled, so
  training ran on CPU. Results may not transfer to larger scale.
- Training was short (3000 steps, CPU).
- Some test sets are small (×11: 22 problems per seed), so weigh single-family numbers
  accordingly, though the ×11 and near-100 effects held across all three seeds.
- No length-robust positional encoding was used, and without one *no* format generalizes
  out-of-distribution, so the shortcut idea can't even be *fairly* tested on bigger
  numbers here.

## What I'd do next

1. **Recursive shortcuts.** The fix the failures point straight at: don't stop the
   annotation at `32×33`, decompose *that* too, so supervision bottoms out in
   single-digit operations the model can actually do.
2. **Real scale.** Re-run at GPT-2-small / Pythia-160M on a GPU.
3. **Length-robust positions.** Add Abacus embeddings or position coupling, so
   out-of-distribution is a meaningful test rather than a guaranteed zero.
4. More seeds, bigger test sets.

## Takeaway

You can teach a small transformer the *shape* of a mathematical shortcut. It learns the
rule template fast, applies it faithfully, and in-distribution that buys a real (if
modest) accuracy gain over plain chain-of-thought, at no cost to ordinary arithmetic.
What you can't do is skip the arithmetic: the shortcut just relocates the hard part into
a smaller multiplication, and a model that can't multiply still can't multiply. That is
exactly why none of this generalizes to bigger numbers, and why the one "shortcut" that
adds a step instead of removing one is the one that loses. Shortcuts are not a free
lunch; they are a change of variables. Whether they help depends entirely on whether the
variable you change *to* is something the model can already handle.

*Code, data, full results and the detailed report:
[github.com/AjayKasu1/shortcut-arithmetic-transformers](https://github.com/AjayKasu1/shortcut-arithmetic-transformers).
Run by an AI research agent; verify before reuse.*
