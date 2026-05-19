# Can Small Transformers Be Taught Arithmetic Shortcuts?

A small-scale pilot study testing whether a transformer trained on **Vedic-style
mathematical shortcut identities** (e.g. `55² → 5·6 | 25 → 3025`) learns arithmetic
better than the same model trained on raw `input=answer` pairs or on long-form
chain-of-thought working, especially out-of-distribution.

> **Status: pilot / negative result.** Read [`final_report.md`](final_report.md) before
> anything else. The headline hypothesis did **not** hold. This is an honest small-scale
> experiment, not a finished paper; see *Limitations* below.

## TL;DR result

Three identical 1.36M-parameter GPT-2-style models were trained from scratch, one per
data format (raw / chain-of-thought / shortcut), on the same 50,000 multiplication
problems.

- Shortcut annotation **helped** two of four identity families in-distribution
  (×9s, numbers-near-100).
- It **lost** to plain chain-of-thought on ×11 (the "shortcut" there is actually
  harder to learn than partial products).
- It was **no better than random** on squares-ending-in-5.
- It produced **zero out-of-distribution generalization**, falsifying the central
  hypothesis.

**Why:** a shortcut identity reduces a problem to a *smaller* multiplication, not a
trivial one. `(10a+5)² = 100·a(a+1)+25` still requires computing `a·(a+1)`, and a
1.36M-param model cannot do 2-digit multiplication reliably, so the shortcut inherits
that failure.

## Repository layout

```
research_log.md       chronological log of every step
literature_map.md     18-paper literature review + the identified gap
hypothesis.md         pre-registered, falsifiable hypotheses (H1-H4)
final_report.md       results, analysis, honest conclusions   <-- start here
novelty_check.md      post-hoc novelty re-check

data/                 3 training sets (50k each) + 4 held-out test sets
  train_raw.txt       "34*67=2278"
  train_cot.txt       "34*67=30*67+4*67=2010+268=2278"
  train_shortcut.txt  "55*55=sq5:a=5;5*6=30;ans=30|25=3025"
  test_*.jsonl        in-distribution / ood / shortcut / non-shortcut
  meta.json           dataset statistics

experiment/
  formats.py          the 3 data-format renderers + answer extractor
  make_data.py        dataset generation (seeded, disjoint train/test pools)
  model.py            char tokenizer + HF GPT2LMHeadModel builder
  train.py            train one model, evaluate on all test sets
  run_all.py          driver: train all 3 formats x N seeds
  aggregate.py        results into CSVs + plots
  inspect_errors.py   classifies how each model fails

results/
  headline.csv, accuracy_*.csv     metrics
  *.png                            loss / probe / accuracy plots
  runs/<fmt>_seed<n>/              per-run result.json + records.json
```

## Reproduce

```bash
pip install -r requirements.txt
cd experiment
python make_data.py            # builds data/
python run_all.py --steps 3000 --seeds 0 1 2
python aggregate.py            # writes results/ CSVs + plots
python inspect_errors.py       # error-mode breakdown
```

Training is CPU-only by default (MPS stalled badly on the development machine; see
`research_log.md`). One model takes about 13 min on an 8-core CPU.

## Limitations (read these before citing)

- **Scale.** 1.36M parameters, *not* GPT-2-small (125M). CPU-only hardware made 125M
  infeasible. A negative result at this scale may simply reflect "model too small."
- **Compute.** CPU-only, 3000 steps per model.
- **Statistical power.** Some in-distribution test sets are tiny (×11: n=22,
  sq5: n=30). 3 seeds are used; treat single-family gaps below ~10 points as noise.
- **OOD.** No length-robust positional encoding (Abacus / position coupling) was used,
  so *no* format generalizes out-of-distribution, and the shortcut idea cannot be fairly
  tested OOD here.
- This experiment was executed by an AI agent in a single session. Verify the code and
  re-run it before relying on or publishing any claim.

## Suggested next experiments

1. Re-run at GPT-2-small / Pythia-160M scale on a GPU.
2. Add Abacus embeddings or position coupling so OOD is testable at all.
3. Make the shortcut **recursive**: annotate the embedded `a·(a+1)` with its own
   decomposition so supervision bottoms out in single-digit operations.
4. Larger test sets, 5+ seeds.

## License

Released for research use. No warranty.
