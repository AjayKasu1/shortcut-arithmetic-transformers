# Hypothesis

## Background (from Phase 1)

Two findings from the literature shape this hypothesis:

1. **CoT/scratchpad helps small models trained from scratch.** Lee et al. (2307.03381)
   show detailed scratchpad reaches 100% on 3-digit addition with ~1k samples where the
   raw format plateaus at ~85%. This is the *opposite* of the Wei et al. (2201.11903)
   prompting result where CoT only helps ≥100B models. So our chain-of-thought model
   (Model B) is a **strong** baseline, not a strawman.

2. **Short, length-agnostic programs length-generalize.** Zhou et al.'s RASP-Generalization
   Conjecture (2310.16028) predicts a transformer length-generalizes on a task iff the task
   has a short RASP program independent of input length. A Vedic shortcut identity is
   exactly such a program: `(10a+5)² = 100·a·(a+1) + 25` has a fixed, tiny structure
   regardless of how large `a` is. Raw multiplication does not. This gives the OOD claim
   a theoretical basis rather than being a hopeful guess.

## Primary hypothesis (H1)

> A small transformer (~10M-param GPT-2-architecture model, character-level, trained from
> scratch) trained on arithmetic where shortcut-applicable problems are annotated with a
> Vedic-style shortcut decomposition will achieve **higher final-answer accuracy on
> held-out shortcut-applicable problems** than (a) the same model trained on raw
> `input=answer` pairs and (b) the same model trained on long-form chain-of-thought
> partial-products decompositions, under identical architecture, hyperparameters, and
> number of training steps.

## Secondary hypotheses

- **H2 (out-of-distribution).** The shortcut-trained model's advantage on shortcut-applicable
  problems **widens** on operands larger than any seen in training, because the shortcut is a
  length-agnostic program while raw/CoT computation is not.

- **H3 (no harm on non-shortcut problems).** On general multiplication problems where no
  shortcut applies, the shortcut-trained model performs **no worse** than the CoT model.
  (In our design the two models receive *identical* training data on non-shortcut problems,
  so any gap measures interference/capacity competition from also learning shortcuts, not a
  data-format difference.)

- **H4 (convergence).** Final-answer accuracy on shortcut-applicable problems rises **earlier
  in training** for the shortcut model than for raw/CoT, consistent with learning a compact
  rule rather than memorizing input→output tables.

## What would falsify each

- **H1 falsified** if Model C ≤ max(Model A, Model B) on the shortcut-applicable test set.
- **H2 falsified** if C's margin over A/B does not grow (or shrinks) from in-distribution
  to OOD.
- **H3 falsified** if C is meaningfully worse than B on the non-shortcut test set
  (operationally: >3 percentage points below B, outside seed noise).
- **H4 falsified** if C's accuracy curve does not lead A's and B's.

## Predicted failure modes (registered in advance, to keep us honest)

- The shortcut format still requires the model to emit the final answer digits; if it
  learns the shortcut *structure* but botches the embedded single-digit multiply
  (`a×(a+1)`), it will be "wrong in an interesting way". We will inspect this in Phase 6.
- The shortcut format is *shorter* than CoT. A shorter target trivially has fewer tokens
  to get wrong. This is a real confound; we mitigate it by (i) also comparing against raw
  (which is even shorter) and (ii) reporting per-category results, not just aggregate.
- "Near-100 base method" problems live in a narrow numeric band, so genuine length-OOD is
  not well-defined for that family, and OOD claims rest mainly on squares-ending-5,
  multiply-by-11, and multiply-by-9s.

## Metric

Exact-match accuracy on the **final integer answer** produced by greedy generation from the
problem prompt, evaluated for each model in the data format it was trained on. Reported per
test set and per problem category.
