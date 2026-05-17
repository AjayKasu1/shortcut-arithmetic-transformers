---
title: Neural Net Archaeology
emoji: 🧱
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 6.13.0
app_file: app.py
pinned: false
license: mit
short_description: Reassembling a shattered neural net - interactively
---

# 🧱 Neural Net Archaeology

Interactive, animated, 3D reconstruction of Jane Street's [*I Dropped a Neural Net*](https://huggingface.co/spaces/jane-street/droppedaneuralnet) puzzle.

**Built to be understandable to a 10th grader.**

## Six chapters

1. **🎬 The Story** — narrative intro. What happened, and how we're going to fix it.
2. **🧩 The Pieces** — pick any of the 97 pieces and see its weights as a rotating **3D landscape**.
3. **🔗 The Matching Game** — **3D surface** of all 2,304 possible pair scores. The 48 correct pairs form clear peaks.
4. **🏗️ Build the Tower** — **animated rebuild**: press ▶️ and watch a random jumble fix itself in ~50 steps while MSE plummets on a log scale.
5. **🌊 Watch It Think** — pick an input row and watch the 48-dim signal flow through all 48 blocks. 3D PCA trajectory included.
6. **🎉 Success** — 3D scatter of predictions vs truth across all 10,000 rows (final MSE: `1.7e-14`).

## How the puzzle was solved

- **Classify** pieces by shape → 48 `inp` + 48 `out` + 1 final (piece 85).
- **Pair** each `inp` to its `out` partner using the dynamic-isometry fingerprint `diag(W_out · W_in)` + Hungarian matching. Unambiguous — 48-for-48 with margin ≥ 5.8.
- **Order** the 48 blocks by minimising MSE vs the original predictions: 2-opt swaps + insertion moves + float64 polish → converges to machine precision.

Total compute: a few minutes of CPU. Search space was (48!)² ≈ 10¹²² — more than atoms in the universe.

## Credits

Puzzle: Jane Street. Visualization & solution: [AJAYKASU](https://huggingface.co/AJAYKASU).
