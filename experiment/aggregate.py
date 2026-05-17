"""Phase 5/6 - aggregate per-run results into CSVs and plots."""
import csv
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
RUNS = os.path.join(RESULTS, "runs")
FMTS = ["raw", "cot", "shortcut"]
TESTSETS = ["test_in_distribution", "test_ood", "test_shortcut", "test_nonshortcut"]
COLORS = {"raw": "#d62728", "cot": "#1f77b4", "shortcut": "#2ca02c"}


def load_runs():
    runs = {}
    for d in sorted(os.listdir(RUNS)):
        rp = os.path.join(RUNS, d, "result.json")
        if not os.path.exists(rp):
            continue
        with open(rp) as f:
            r = json.load(f)
        runs.setdefault(r["fmt"], []).append(r)
    return runs


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return statistics.mean(xs), (statistics.pstdev(xs) if len(xs) > 1 else 0.0)


def main():
    runs = load_runs()
    if not runs:
        print("no runs found in", RUNS)
        return

    # ---- CSV 1: overall accuracy per format/seed/testset
    with open(os.path.join(RESULTS, "accuracy_overall.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fmt", "seed", "test_set", "overall_accuracy", "n"])
        for fmt in FMTS:
            for r in runs.get(fmt, []):
                for ts in TESTSETS:
                    w.writerow([fmt, r["seed"], ts, r[ts]["overall"], r[ts]["n"]])

    # ---- CSV 2: accuracy by category
    with open(os.path.join(RESULTS, "accuracy_by_category.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fmt", "seed", "test_set", "category", "accuracy"])
        for fmt in FMTS:
            for r in runs.get(fmt, []):
                for ts in TESTSETS:
                    for cat, acc in r[ts]["by_category"].items():
                        w.writerow([fmt, r["seed"], ts, cat, acc])

    # ---- CSV 3: headline table (mean over seeds)
    with open(os.path.join(RESULTS, "headline.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_set", "metric"] + FMTS + ["n_seeds"])
        for ts in TESTSETS:
            row_mean = [ts, "mean_acc"]
            row_std = [ts, "std"]
            ns = 0
            for fmt in FMTS:
                vals = [r[ts]["overall"] for r in runs.get(fmt, [])]
                m, s = mean_std(vals)
                ns = max(ns, len(vals))
                row_mean.append(round(m, 4) if m is not None else None)
                row_std.append(round(s, 4) if s is not None else None)
            w.writerow(row_mean + [ns])
            w.writerow(row_std + [ns])

        # by regime, for the shortcut test set, per category
        w.writerow([])
        w.writerow(["shortcut-applicable categories: id vs ood mean accuracy"])
        w.writerow(["category", "regime"] + FMTS)
        rec = {}
        for fmt in FMTS:
            for r in runs.get(fmt, []):
                for ts in ("test_in_distribution", "test_ood"):
                    regime = "id" if ts == "test_in_distribution" else "ood"
                    for cat, acc in r[ts]["by_category"].items():
                        rec.setdefault((cat, regime), {}).setdefault(fmt, []).append(acc)
        for cat in ["sq5", "x11", "x9s", "near100", "general"]:
            for regime in ("id", "ood"):
                row = [cat, regime]
                for fmt in FMTS:
                    vals = rec.get((cat, regime), {}).get(fmt, [])
                    m, _ = mean_std(vals)
                    row.append(round(m, 4) if m is not None else None)
                w.writerow(row)

    # ---- helper: align a per-checkpoint curve across all seeds of a format
    def curve(fmt, key, yk):
        rs = runs.get(fmt, [])
        if not rs:
            return None, None, None
        series = [[p[yk] for p in r[key]] for r in rs]
        n = min(len(s) for s in series)
        steps = [p["step"] for p in rs[0][key]][:n]
        series = [s[:n] for s in series]
        means = [statistics.mean(col) for col in zip(*series)]
        return steps, series, means

    # ---- Plot 1: training loss curves (every seed, thin; mean, bold)
    plt.figure(figsize=(7, 4.5))
    for fmt in FMTS:
        steps, series, means = curve(fmt, "loss_curve", "loss")
        if steps is None:
            continue
        for s in series:
            plt.plot(steps, s, color=COLORS[fmt], alpha=0.25, lw=1)
        plt.plot(steps, means, color=COLORS[fmt], lw=2.2,
                 label=f"{fmt} (mean of {len(series)} seeds)")
    plt.xlabel("training step")
    plt.ylabel("per-token train loss")
    plt.title("Training loss (per-token CE; not cross-format comparable in absolute terms)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "loss_curves.png"), dpi=120)
    plt.close()

    # ---- Plot 2: probe accuracy curves (every seed, thin; mean, bold)
    plt.figure(figsize=(7, 4.5))
    for fmt in FMTS:
        steps, series, means = curve(fmt, "probe_curve", "acc")
        if steps is None:
            continue
        for s in series:
            plt.plot(steps, s, color=COLORS[fmt], alpha=0.25, lw=1)
        plt.plot(steps, means, color=COLORS[fmt], lw=2.2, marker="o", ms=3,
                 label=f"{fmt} (mean of {len(series)} seeds)")
    plt.xlabel("training step")
    plt.ylabel("probe accuracy (held-out)")
    plt.title("Convergence: held-out answer accuracy vs training step (all seeds shown)")
    plt.ylim(-0.02, 1.02)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "probe_curves.png"), dpi=120)
    plt.close()

    n_seeds = max((len(runs.get(f, [])) for f in FMTS), default=0)

    # ---- Plot 3: test accuracy bars (mean, std whiskers over seeds)
    plt.figure(figsize=(8, 4.5))
    x = range(len(TESTSETS))
    width = 0.25
    for i, fmt in enumerate(FMTS):
        means, stds = [], []
        for ts in TESTSETS:
            m, s = mean_std([r[ts]["overall"] for r in runs.get(fmt, [])])
            means.append(m or 0)
            stds.append(s or 0)
        plt.bar([p + i * width for p in x], means, width, yerr=stds, capsize=4,
                label=fmt, color=COLORS[fmt])
    plt.xticks([p + width for p in x],
               [t.replace("test_", "") for t in TESTSETS])
    plt.ylabel("accuracy")
    plt.title(f"Final-answer accuracy by test set "
              f"(bar = mean, whisker = std over {n_seeds} seeds)")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "test_accuracy_bars.png"), dpi=120)
    plt.close()

    # ---- Plot 4: per-category accuracy, id vs ood (mean, std whiskers)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    cats = ["sq5", "x11", "x9s", "near100", "general"]
    for ax, ts, title in [(axes[0], "test_in_distribution", "In-distribution"),
                          (axes[1], "test_ood", "Out-of-distribution")]:
        x = range(len(cats))
        for i, fmt in enumerate(FMTS):
            means, stds = [], []
            for cat in cats:
                vals = [r[ts]["by_category"].get(cat) for r in runs.get(fmt, [])]
                vals = [v for v in vals if v is not None]
                m, s = mean_std(vals)
                means.append(m or 0)
                stds.append(s or 0)
            ax.bar([p + i * width for p in x], means, width, yerr=stds, capsize=4,
                   label=fmt, color=COLORS[fmt])
        ax.set_xticks([p + width for p in x])
        ax.set_xticklabels(cats)
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("accuracy")
    axes[0].legend()
    plt.suptitle(f"Accuracy by problem category "
                 f"(bar = mean, whisker = std over {n_seeds} seeds)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "category_accuracy.png"), dpi=120)
    plt.close()

    print(f"wrote CSVs and 4 plots ({n_seeds} seeds) to", RESULTS)
    with open(os.path.join(RESULTS, "headline.csv")) as f:
        print(f.read())


if __name__ == "__main__":
    main()
