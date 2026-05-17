# Research Log — Shortcut-Trained Arithmetic in Small Transformers

Goal: Test whether small transformers trained on *shortcut-annotated* arithmetic
(Vedic-style identities) outperform raw- and chain-of-thought-trained models,
especially out-of-distribution.

## Environment
- 2026-05-17 — macOS (Darwin 25.4.0), Python 3.11.4, torch 2.9.1, MPS available, no CUDA.
- transformers 4.57.5, numpy 2.4.1, pandas 2.3.3, matplotlib 3.10.8. `datasets` NOT installed.
- Hardware: 8 CPU cores, 8 GB unified memory. This is the binding constraint on model size.

## Phase 1 — Reconnaissance
- 2026-05-17 — Started literature search across arXiv / Google Scholar / Papers With Code.
- 2026-05-17 — Two parallel literature-search agents returned 18 papers. Wrote literature_map.md.
- GAP CONFIRMED (both searches independently): no published work trains a small transformer
  on arithmetic where the supervision target is a Vedic-style *shortcut identity*. Scratchpad/
  CoT work *expands* computation; Goat decomposes into long multiplication; "Vedic + neural
  net" exists only as hardware (multiplier circuits). Shortcut-as-training-data is unexplored.
- Phase 1 COMPLETE.

## Phase 2 — Hypothesis
- 2026-05-17 — Wrote hypothesis.md. Key refinement from Phase 1: CoT/scratchpad *helps* small
  models when trained from scratch (Lee et al.) — so Model B is a STRONG baseline, not a weak
  one. Theoretical hook: a shortcut identity is a short, length-agnostic program (Zhou et al.
  RASP conjecture) → predicted to length-generalize where raw multiplication does not.
- Phase 2 COMPLETE.

## Phase 3 — Dataset Construction
- 2026-05-17 — Wrote experiment/formats.py (3 renderers + answer extractor). Self-test:
  all 13 problems × 3 formats encode the correct answer.
- 2026-05-17 — Wrote experiment/make_data.py. Generated 50,000 train examples × 3 formats
  (SAME problems across formats) + 4 test files + probe. Disjointness asserted.
- DISTINCT problem pools (train): sq5=70, x11=68, x9s=136, near100=179, general=4000.
  Shortcut families are intrinsically narrow (1-parameter), so the 8k examples/family are
  high-repetition. This is identical across all 3 formats, so the A/B/C comparison stays
  controlled — it just means shortcut families test sample efficiency from <200 distinct
  problems. Logged in data/meta.json.
- Test sets: in_distribution n=423, ood n=850, shortcut-applicable n=823, non-shortcut n=450.
  Small-family ID tests (x11=22, sq5=30, x9s=44) have limited statistical power — noted.
- Phase 3 COMPLETE.

## Phase 4 — Implementation
- 2026-05-17 — Wrote model.py (char tokenizer + HF GPT2LMHeadModel), train.py, run_all.py,
  aggregate.py, inspect_errors.py.
- COMPUTE PROBLEM: MPS stalled pathologically (10 min wall for ~1.5 min compute on a 10M
  model). Forced CPU-only. CPU timing sweep: 1.36M model (3L/192d) = ~4 steps/s (256 ex/s).
- DEVIATION FROM BRIEF (documented honestly): brief asked for GPT-2-small (125M) / Pythia-160M;
  that is infeasible CPU-only here. Using GPT-2 architecture at 1.36M params (3L/3H/192d),
  matching the spirit of Lee et al.'s NanoGPT. All 3 models identical architecture →
  the A/B/C comparison is unaffected. HARD RULE applied: "if something fails, simplify."
- Final config: block_size=80, batch=64, lr=5e-4 cosine, 3000 steps, 1 seed primary.
- Sanity check (100 examples, 120 steps): trains cleanly, 1,355,328 params, 33.7s.
- Generation/eval smoke test passed (untrained model -> 0% as expected, pipeline sound).
- Phase 4 COMPLETE.

## Phase 5 — Run
- 2026-05-17 — First launch monitored via a buffering `grep` pipe that hid progress; the
  run was actually fine (step-1 probe = 1s). Relaunched with unbuffered logging.
- Training run started: raw -> cot -> shortcut, 3000 steps each, seed 0.
- RAW model done (781s, 3000 steps, final loss 0.66, probe acc 0.415). Test results:
  in_distribution=0.244, ood=0.000, shortcut-applicable=0.109, non-shortcut=0.029.
  Raw multiplication: weak in-distribution, ZERO out-of-distribution, near-zero on
  general 2-digit multiplication. This is the expected weak baseline.
- COT model done (745s, final loss 0.18, probe acc 0.568). Test results:
  in_distribution=0.674, ood=0.004, shortcut-applicable=0.122, non-shortcut=0.418.
  CoT strongly beats raw in-distribution (0.67 vs 0.24) and on general multiplication
  (0.42 vs 0.03) — confirms Lee et al. (CoT helps small from-scratch models). But CoT
  OOD is still ~0 — long-form partial products do NOT length-generalize.
  NB: test_shortcut aggregate is ~79% OOD problems, so its low value mostly reflects
  OOD failure; per-category id/ood breakdown (Phase 6) is the meaningful comparison.
- SHORTCUT model done (722s, final loss 0.17, probe acc 0.644). Test results:
  in_distribution=0.634, ood=0.009, shortcut-applicable=0.146, non-shortcut=0.347.
- Phase 5 COMPLETE (seed 0). Ran aggregate.py + inspect_errors.py.

## Phase 6 — Analysis (seed 0; seeds 1-2 training in background for error bars)
- Per-category IN-DISTRIBUTION accuracy (raw / cot / shortcut):
  sq5 0.13/0.13/0.17 | x11 0.41/0.95/0.82 | x9s 0.64/0.61/0.75 |
  near100 0.64/0.58/0.73 | general 0.05/0.75/0.62
- Per-category OOD: essentially 0 everywhere (near100 ood: 0/0.015/0.040 is the only
  non-zero). NOTHING length-generalizes.
- HEADLINE (honest, mixed result):
  * H1 PARTIAL: shortcut beats raw+cot on x9s & near100 ID; LOSES to cot on x11
    (cot's partial-products for x11 are simpler than the carry-resolving shortcut);
    sq5 ~random for all.
  * H2 FALSIFIED: shortcut confers no out-of-distribution generalization.
  * H3 likely FALSIFIED: shortcut model general-mult ID 0.62 vs cot 0.75 — interference.
  * H4 PARTIAL: shortcut probe accuracy converges higher (0.644 vs cot 0.568) on the
    balanced probe, pulling ahead after step ~2000.
- ERROR MODES: shortcut model's wrong answers are mostly "rule_slip" — the rule
  template is emitted correctly but an embedded sub-multiplication a*(a+1) is wrong
  (e.g. 32*33 -> 156 instead of 1056). KEY INSIGHT: the shortcut does not bottom out
  in a trivial op; it bottoms out in a SMALLER multiplication the tiny model still
  cannot do reliably. OOD failure is dominated by format_break (model cannot even
  emit well-formed strings for longer inputs).
- 2026-05-17 — Seeds 1 & 2 completed (9 training runs total). Re-aggregated.
- FINAL 3-SEED RESULTS (mean±std) — these REVISE the seed-0 picture:
  * in-distribution overall: raw 0.233±0.009, cot 0.645±0.020, shortcut 0.677±0.031
    -> shortcut now BEATS cot in-distribution (seed-0 alone had it below).
  * probe final: raw 0.373±0.030, cot 0.590±0.026, shortcut 0.650±0.021 (clear gap).
  * per-category ID winner: shortcut wins sq5/x9s/near100, cot wins x11.
  * general (non-shortcut) ID: cot 0.696±0.044 vs shortcut 0.701±0.056 -> TIED. The
    seed-0 "interference" finding was NOISE. H3 is SUPPORTED, not falsified.
  * OOD: still ~0 everywhere (shortcut consistently least-bad; near100 ood
    0.042±0.002). H2 still falsified — no useful length generalization.
- REVISED VERDICT: H1 supported (3/4 families), H2 falsified, H3 supported,
  H4 supported. Overall: shortcut training is a modest in-distribution win at no
  cost to general arithmetic, but confers no out-of-distribution generalization.
  Lesson: seed-0 alone gave TWO wrong conclusions — multi-seed mattered.
- Rewrote final_report.md with 3-seed numbers. Wrote BLOG_DRAFT.md.
- Phase 6 COMPLETE.

## Deliverables also prepared for publication (user request)
- README.md, requirements.txt, .gitignore — repo is GitHub-ready.
- BLOG_DRAFT.md — publish-ready post for GitHub Pages / HuggingFace blog.
- All files copied to /Users/ajaykasu/Documents/EXP1/.

## Phase 7 (partial, done in parallel) — Novelty re-check searches
- 2026-05-17 — Ran arXiv/Scholar searches with implementation terminology. Key hit:
  "Implicit Reasoning in Transformers is Reasoning through Shortcuts" (arXiv:2503.07604,
  ACL Findings 2025) — but its "shortcut" means the OPPOSITE of ours: a degenerate
  pattern-match that fails to generalize. Our "shortcut" = a deliberate correct identity.
  No paper found that uses shortcut identities as the supervision target. Gap holds.
