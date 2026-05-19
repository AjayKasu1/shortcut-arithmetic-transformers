# Literature Map: Shortcut-Trained Arithmetic in Small Transformers

Compiled 2026-05-17 from arXiv / Semantic Scholar / Papers With Code searches.
18 papers. arXiv IDs verified by search except where marked "ID uncertain".

---

## A. Training small transformers to do arithmetic

### 1. Teaching Arithmetic to Small Transformers (Lee, Sreenivasan, Lee, Lee, Papailiopoulos; 2023, ICLR 2024, arXiv:2307.03381)
- **Core claim:** Data *format* matters more than scale; formatting changes let small transformers learn arithmetic from random init far more sample-efficiently.
- **Method:** Train NanoGPT (~10.6M params, 6L/6H/384d) and GPT-2/3 from scratch on synthetic arithmetic, next-token prediction; compare plain / reversed-digit / chain-of-thought / detailed-scratchpad formats.
- **Achieved:** Plain format plateaus ~85% on 3-digit addition even at 10k samples; reversed-output hits 100% with a sharp phase transition at 1k-4k samples; detailed scratchpad reaches 100% with ~1k samples.
- **Cannot do:** Multiplication remains much harder than addition even with formatting; results are in-distribution, and length generalization is weak; gains depend on hand-designed formats.
- **Most relevant baseline for this project.** Our model architecture mirrors theirs.

### 2. Show Your Work: Scratchpads for Intermediate Computation (Nye et al.; 2021, arXiv:2112.00114)
- **Core claim:** Emitting intermediate steps to a "scratchpad" dramatically improves multi-step computation.
- **Method:** Fine-tune/prompt LMs to produce intermediate computation tokens before the final answer.
- **Achieved:** Large gains on long addition, polynomial evaluation, program execution vs. direct-answer.
- **Cannot do:** Still fails to generalize to much longer inputs than trained; scratchpad must be supervised/designed.

### 3. Goat: Fine-tuned LLaMA Outperforms GPT-4 on Arithmetic (Liu & Low; 2023, arXiv:2305.14201)
- **Core claim:** Decomposing "unlearnable" operations into learnable sub-tasks lets a 7B model beat GPT-4 on arithmetic.
- **Method:** LoRA fine-tune LLaMA-7B; classify tasks by learnability; decompose multi-digit mult/div into learnable CoT steps.
- **Achieved:** Near-perfect large-number add/sub; zero-shot Goat-7B matches few-shot PaLM-540B; SOTA on BIG-bench arithmetic.
- **Cannot do:** Multi-digit mult/div "unlearnable" directly; they *require* hand-designed CoT decomposition; relies on LLaMA digit tokenization.
- **Note:** Goat's decomposition is restructured *long* multiplication (distributive), NOT special-case identities. Distinct from our shortcut idea.

### 4. From Explicit CoT to Implicit CoT: Internalize CoT Step by Step (Deng, Choi, Shieber; 2024, arXiv:2405.14838)
- **Core claim:** A model can internalize reasoning by gradually deleting CoT tokens during fine-tuning.
- **Method:** "Stepwise internalization": start from explicit-CoT model, progressively remove intermediate steps and re-finetune.
- **Achieved:** GPT-2 Small solves 9x9-digit multiplication up to 99%; direct training fails beyond 4x4.
- **Cannot do:** Curriculum is delicate; internalized reasoning is opaque; task-specific to trained op/length.

### 5. Why Can't Transformers Learn Multiplication? (2025, arXiv:2510.00184, authors uncertain)
- **Core claim:** Multiplication failure stems from GD + autoregressive loss not encouraging the right long-range dependencies.
- **Method:** Reverse-engineer implicit-CoT models that succeed at multiplication; analyze attention.
- **Achieved:** Successful models build a sparse binary-tree attention graph selecting digit pairs / caching partial products.
- **Cannot do:** Standard training does not find this solution alone; diagnostic, not a general recipe.

---

## B. Chain-of-thought & math benchmarks

### 6. Chain-of-Thought Prompting Elicits Reasoning (Wei et al.; 2022, NeurIPS 2022, arXiv:2201.11903)
- **Core claim:** Prompting large models with worked reasoning chains unlocks multi-step reasoning (emergent).
- **Method:** Few-shot prompting (8 CoT exemplars), no fine-tuning.
- **Achieved:** PaLM-540B + CoT reached SOTA on GSM8K; GSM8K perf >2x for largest models.
- **Cannot do:** Only helps at large scale (~100B); small models gain little or are hurt; no faithfulness guarantee.
- **Important caveat for us:** CoT historically *hurts* small models; our Model B is testing exactly this.

### 7. Training Verifiers to Solve Math Word Problems (GSM8K) (Cobbe et al.; 2021, arXiv:2110.14168)
- **Core claim:** Training a verifier to rank sampled solutions beats plain fine-tuning on grade-school math.
- **Method:** GSM8K (8.5k word problems w/ step solutions); sample many solutions, rank by trained verifier.
- **Achieved:** Verification substantially outperforms fine-tuning baseline; scales better with data.
- **Cannot do:** Far from reliably solving GSM8K; verifier needs many test-time samples; arithmetic execution errors persist.

### 8. Measuring Mathematical Problem Solving With MATH (Hendrycks et al.; 2021, NeurIPS 2021, arXiv:2103.03874)
- **Core claim:** Competition-level math is far beyond current models; a hard benchmark is needed.
- **Method:** MATH (12.5k competition problems w/ step solutions) + AMPS pretraining corpus.
- **Achieved:** Calibrated difficulty benchmark; step-solution supervision.
- **Cannot do:** 2021 models scored very low; authors note scaling yields impractically slow MATH gains.

### 9. Faith and Fate: Limits of Transformers on Compositionality (Dziri et al.; 2023, NeurIPS 2023, arXiv:2305.18654)
- **Core claim:** Transformers solve compositional tasks via "linearized subgraph matching" / memorization, not systematic algorithms.
- **Method:** Test GPT-3/GPT-4 on multi-digit multiplication, logic puzzles, DP task; analyze computation graphs.
- **Achieved:** GPT-4 only ~59% on 3x3-digit multiplication; accuracy collapses as operand size grows.
- **Cannot do (its admission):** Cannot reliably generalize multi-step arithmetic; errors compound multiplicatively, a fundamental limit.

---

## C. Length generalization & positional encoding

### 10. Transformers Can Do Arithmetic with the Right Embeddings (Abacus) (McLeish et al.; 2024, NeurIPS 2024, arXiv:2405.17399)
- **Core claim:** Length-gen fails because transformers lose digit positions; a per-digit "Abacus" embedding largely fixes it.
- **Method:** Learned positional embeddings encoding the index of each digit within a numeric span.
- **Achieved:** Trained at most 20 digits, generalized to 120-digit addition (6x); up to 99% on 100-digit addition in ~1 GPU-day.
- **Cannot do:** Strongest for addition; multiplication remains harder/less reliable; task-specific embeddings.

### 11. Position Coupling (Cho, Jo et al.; 2024, NeurIPS 2024, arXiv:2405.20671)
- **Core claim:** Embedding task structure into positional IDs enables strong length generalization.
- **Method:** Assign the *same* position ID to "relevant" tokens (digits of equal significance across operands).
- **Achieved:** Trained on 1-30 digit addition, generalized to 200 digits (6.67x). 1-layer transformer provably solves exponentially long addition.
- **Cannot do:** Hand-designed coupling per task; general NxN multiplication not solved.

### 12. Impact of Positional Encoding on Length Generalization (NoPE) (Kazemnejad et al.; 2023, NeurIPS 2023, arXiv:2305.19466)
- **Core claim:** Common PEs hurt length generalization; *no* positional encoding (NoPE) generalizes best.
- **Method:** Systematic comparison of APE / T5-rel / ALiBi / Rotary / NoPE in decoder-only transformers.
- **Achieved:** NoPE beats all explicit PEs on length-gen at no extra compute; trained NoPE resembles T5-relative.
- **Cannot do:** NoPE's advantage is task-dependent; modest vs. specialized Abacus/coupling.

### 13. Exploring Length Generalization in Large Language Models (Anil et al.; 2022, NeurIPS 2022, arXiv:2207.04901)
- **Core claim:** Naive finetuning fails to length-generalize regardless of scale; in-context + scratchpad helps.
- **Method:** Combine few-shot prompting with scratchpad (step-by-step) prompting.
- **Achieved:** Large length-gen improvements on parity & arithmetic via scratchpad + in-context examples.
- **Cannot do:** Generalization remains imperfect; finetuning alone has scale-independent generalization deficiencies.

### 14. Length Generalization in Arithmetic Transformers (Jelassi, d'Ascoli, Charton et al.; 2023, arXiv:2306.15400)
- **Core claim:** Relative PEs give addition length-gen; multiplication needs "train-set priming."
- **Method:** Relative position embeddings + priming (inject 10 to 50 long examples into training).
- **Achieved:** 5-digit-trained models reach 15-digit addition; priming lets 5x3-digit mult generalize to 35x3.
- **Cannot do:** Relative PEs fail on multiplication without priming; priming needs some long examples.

### 15. Randomized Positional Encodings Boost Length Generalization (Ruoss et al.; 2023, ACL 2023, arXiv:2305.16843)
- **Core claim:** Length-gen failure is PEs being OOD at test length; randomize positions to fix.
- **Method:** Sample position indices from a longer range, take an ordered random subset matching seq length.
- **Achieved:** Across 6000 models / 15 tasks, +12.0% avg test accuracy on unseen lengths.
- **Cannot do:** Average gains, not perfect generalization; needs an assumed max test length.

---

## D. Algorithmic-reasoning theory

### 16. Neural Networks and the Chomsky Hierarchy (Delétang et al.; 2022, ICLR 2023, arXiv:2207.02098)
- **Core claim:** A task's Chomsky-hierarchy position predicts whether an architecture length-generalizes.
- **Method:** 20,910 models / 15 algorithmic tasks; tie architectures to formal language classes.
- **Achieved:** RNNs/Transformers fail above regular level; only stack/tape-memory models handle context-free/-sensitive.
- **Cannot do:** Plain transformers cannot length-generalize on tasks above regular, a structural limit.

### 17. What Algorithms Can Transformers Learn? (RASP-Generalization Conjecture) (Zhou et al.; 2023, ICLR 2024, arXiv:2310.16028)
- **Core claim:** Transformers length-generalize on a task iff it has a short, length-agnostic RASP program.
- **Method:** Characterize learnable algorithms via RASP (transformer-computation language).
- **Achieved:** Conjecture explains most known length-gen cases; explains why reverse-order addition + index hints help (shorter RASP).
- **Cannot do:** A conjecture, not a theorem; predicts forward-order addition & complex multiplication won't generalize.

### 18. Arithmetic Without Algorithms: Bag of Heuristics (Nikankin et al.; 2024, arXiv:2410.21272, ID uncertain)
- **Core claim:** LLMs do arithmetic via many memorized pattern-matching heuristics, not a learned algorithm.
- **Method:** Mechanistic interpretability / circuit analysis identifying "heuristic neurons".
- **Achieved:** Correct answers emerge from combinations of narrow heuristic neurons.
- **Cannot do:** Heuristic bag does not generalize cleanly to unseen number ranges/lengths.

---

## The gap

Two independent literature searches (arXiv, Semantic Scholar, Google Scholar, Papers With Code)
agree on the following:

**No published work trains a small transformer on arithmetic data where the supervision
target is a mathematical *shortcut identity* (Vedic-style, e.g. `55² → 5×6 | 25 → 3025`,
the "near-100 base method", or "multiply-by-11" rules) instead of either (a) a raw
input-to-answer pair or (b) a long-form digit-by-digit scratchpad.**

Adjacent-but-distinct work:
- **Scratchpad / CoT (Nye 2021, Lee 2023, Anil 2022):** these *expand* computation
  step-by-step. A shortcut does the opposite: it *compresses* via a closed-form identity.
  Our Model B (CoT) replicates this line; our Model C is the unexplored direction.
- **Goat (Liu & Low 2023):** decomposes multiplication, but into restructured *long*
  multiplication (distributive expansion), not case-specialized identities.
- **Vedic mathematics + neural networks** exists only as *hardware* literature (Vedic
  multiplier circuits, Urdhva-Tiryagbhyam, for fast MAC units); it optimizes arithmetic
  *circuits*, never *training data*.

**This project tests that gap directly.** The honest framing: shortcut annotation is a
*third* data format alongside raw and CoT. The open question is whether a small model can
learn to *recognize when a shortcut applies* and *apply the compact rule*, and whether that
buys accuracy or out-of-distribution generalization that raw/CoT training does not.
