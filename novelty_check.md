# Novelty Re-check (Phase 7)

After implementing the experiment, I re-searched arXiv / Semantic Scholar / Google
Scholar / Papers With Code using the *exact* terminology the implementation settled on:

- "shortcut-annotated" arithmetic training data
- Vedic-style closed-form identities: squares-ending-in-5 `(10a+5)² = 100·a(a+1)+25`,
  multiply-by-11 digit-insertion, numbers-near-100 base method, multiply-by-9s as
  `n·10-n` / `n·100-n`
- "shortcut" / "trick" / "identity" as the *supervision target* (vs. raw or long-form CoT)

## What the searches turned up

**1. The word "shortcut" is already taken, with the opposite meaning.**
"Implicit Reasoning in Transformers is Reasoning through Shortcuts" (Lin et al., 2025,
ACL Findings, arXiv:2503.07604) uses "shortcut" pejoratively: a *degenerate* pattern-match
the model falls into instead of real step-by-step reasoning, which then fails to
generalize. Our "shortcut" is the opposite: a deliberate, *correct* mathematical
identity supplied as supervision. Any write-up must disambiguate this term explicitly,
because the collision is total and confusing.

**2. The closest methodological ancestor remains Lee et al. (arXiv:2307.03381),**
"Teaching Arithmetic to Small Transformers." It studies the *data-format axis*
(plain / reversed / simplified-scratchpad / detailed-scratchpad) for small from-scratch
transformers. Our raw and CoT conditions are essentially their plain and scratchpad
formats. Their work does **not** include a closed-form-identity ("shortcut") format;
all their non-plain formats *expand* computation. Our shortcut format is a genuine
third point on that axis.

**3. Decomposition-based work is adjacent but distinct.**
- Goat (Liu & Low, 2023, arXiv:2305.14201) decomposes multiplication into sub-tasks,
  but the decomposition is restructured *long* multiplication (distributive), not
  case-specialized identities.
- "From Explicit to Implicit CoT" (Deng et al., 2024, arXiv:2405.14838) compresses a
  *standard* CoT by deleting tokens; it does not substitute an identity.

**4. Descriptive / mechanistic work on how LLMs already do arithmetic.**
- "Arithmetic Without Algorithms: Language Models Solve Math with a Bag of Heuristics"
  (Nikankin et al., 2024, arXiv:2410.21272): LLMs use many memorized heuristics, not
  algorithms. Descriptive, not a training method.
- "Unraveling Arithmetic in LLMs: The Role of Algebraic Structures"
  (arXiv:2411.16260): algebraic-structure framing; related vocabulary, different aim.

**5. "Vedic mathematics" + neural networks exists only as a HARDWARE literature.**
Urdhva-Tiryagbhyam / Anurupyena multiplier *circuits* used to speed up MAC units in
NN accelerators. It optimizes arithmetic hardware, never training data. (Confirmed
again here; multiple hits, all hardware.)

## Verdict

To the extent of three independent search passes (two in Phase 1, one here), **there is
no published work that trains a transformer with closed-form Vedic-style shortcut
identities as the supervision target**, and there is no established name for the idea.
The gap identified in Phase 1 holds.

**Honest caveat.** Novelty of the *question* is not novelty of a *result*. Our
experiment's answer is largely null/mixed (see final_report.md): the shortcut format
helps two of four identity families in-distribution, helps none out-of-distribution,
and does not measurably harm general multiplication. So the contribution is "we asked an
unasked question and the answer is mostly no, for an instructive reason," not "we
found a new method that works." The instructive reason, that a shortcut identity still
bottoms out in a smaller multiplication a small model cannot do, is itself the
closest thing to a novel finding, and it is consistent with (a small-scale echo of)
Dziri et al.'s "Faith and Fate" claim that transformer arithmetic errors compound
through the computation graph.

## Sources
- Implicit Reasoning is Reasoning through Shortcuts, arXiv:2503.07604
- Teaching Arithmetic to Small Transformers, arXiv:2307.03381
- Goat, arXiv:2305.14201
- From Explicit to Implicit CoT, arXiv:2405.14838
- Arithmetic Without Algorithms (Bag of Heuristics), arXiv:2410.21272
- Unraveling Arithmetic in LLMs / Algebraic Structures, arXiv:2411.16260 (ID uncertain)
