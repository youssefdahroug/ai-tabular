"""Render the 1280x860 dark demo card for Day 25 from results.json."""
import json
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results.json"))
BG, FG, DIM = "#0d1117", "#c9d1d9", "#8b949e"
plt.rcParams.update({"font.family": "DejaVu Sans Mono", "text.color": FG,
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": "#30363d"})


def f1(x):
    return str(Decimal(repr(round(x * 100, 4))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


fig = plt.figure(figsize=(12.8, 8.6), dpi=100, facecolor=BG)
fig.text(0.045, 0.945, "DAY 25  |  87.5% ON ADULT CENSUS, TREES STILL WIN", fontsize=24,
         weight="bold", color="#ffffff")
fig.text(0.045, 0.893, "Adult income, 32,561 train / 16,281 official test - chosen on a 3,256-row validation split, test scored once",
         fontsize=11.5, color=DIM)

rows = [
    ("majority class", R["data"]["majority_baseline_test"], 0.5, "#484f58"),
    ("logistic regression", R["logreg"]["test_accuracy"], R["logreg"]["test_auc"], "#58a6ff"),
    ("MLP + embeddings", R["mlp"]["test_accuracy"], R["mlp"]["test_auc"], "#d29922"),
    ("random forest", R["random_forest"]["test_accuracy"], R["random_forest"]["test_auc"], "#58a6ff"),
    ("gradient boosting", R["hist_gbm"]["test_accuracy"], R["hist_gbm"]["test_auc"], "#3fb950"),
]
names = [r[0] for r in rows]
accs = [r[1] * 100 for r in rows]
aucs = [r[2] for r in rows]
cols = [r[3] for r in rows]

ax = fig.add_axes([0.28, 0.36, 0.30, 0.47])
ax.set_facecolor("#11161d")
y = np.arange(len(rows))[::-1]
ax.barh(y, accs, 0.6, color=cols)
for yy, v in zip(y, accs):
    ax.text(v + 1.0, yy, f1(v / 100) + "%", va="center", fontsize=11, color="#ffffff")
ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=11.5)
ax.set_xlim(0, 100)
ax.set_xlabel("test accuracy (%)", fontsize=11)
ax.grid(axis="x", color="#21262d", lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(axis="x", labelsize=10)

ax2 = fig.add_axes([0.66, 0.36, 0.30, 0.47])
ax2.set_facecolor("#11161d")
ax2.barh(y, [a if a > 0.5 else 0 for a in aucs], 0.6,
         color=[c if a > 0.5 else "#30363d" for a, c in zip(aucs, cols)])
for yy, a in zip(y, aucs):
    if a > 0.5:
        ax2.text(a + 0.006, yy, f"{a:.3f}", va="center", fontsize=11, color="#ffffff")
ax2.set_yticks(y)
ax2.set_yticklabels([])
ax2.set_xlim(0.5, 1.0)
ax2.set_xlabel("test ROC-AUC", fontsize=11)
ax2.grid(axis="x", color="#21262d", lw=0.8)
ax2.set_axisbelow(True)
ax2.tick_params(axis="x", labelsize=10)

gap = Decimal(f1(R["hist_gbm"]["test_accuracy"])) - Decimal(f1(R["mlp"]["test_accuracy"]))
fig.text(0.045, 0.255, f"Gradient boosting {f1(R['hist_gbm']['test_accuracy'])}% vs the neural net's "
         f"{f1(R['mlp']['test_accuracy'])}%: +{gap} points for trees, on the same features.",
         fontsize=14, color="#3fb950", weight="bold")
fig.text(0.045, 0.195, f"The net ({R['mlp']['params']:,} parameters) lands between logistic regression "
         f"({f1(R['logreg']['test_accuracy'])}%) and a random forest ({f1(R['random_forest']['test_accuracy'])}%).",
         fontsize=12.5, color="#d29922", weight="bold")
fig.text(0.045, 0.135, "Class balance: 24.1% above 50K in train, 23.6% in test. One CPU core, seed 0.",
         fontsize=12.5, color="#58a6ff", weight="bold")
fig.text(0.045, 0.085, "github.com/youssefdahroug/ai-tabular   16,281 official test rows, seed 0",
         fontsize=11, color=DIM)
fig.text(0.045, 0.035, "All hyperparameters chosen on the validation split; the official test file scored once, after locking.",
         fontsize=10, color="#8b949e")

fig.savefig("demo.png", facecolor=BG)
print("wrote demo.png")
