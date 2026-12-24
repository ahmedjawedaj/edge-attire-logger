"""Draw docs/images/results.png from the numbers in docs/BENCHMARK.md and docs/RESULTS.md (accuracy, latency per path)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "docs" / "images" / "results.png"

models = ["Always the commonest answer", "Run B", "Run F", "Run H"]
fields = ["Upper", "Lower", "Outerwear", "Bag", "Glasses", "Overall"]
acc = {
    "Always the commonest answer": [31.7, 40.0, 86.7, 100.0, 71.1, 65.9],
    "Run B": [43.1, 66.2, 78.2, 97.9, 65.9, 70.7],
    "Run F": [79.7, 69.7, 90.8, 96.8, 62.3, 79.9],
    "Run H": [80.8, 69.1, 92.5, 99.0, 72.2, 82.8],
}
colours = ["#b0b7c3", "#a9bfdc", "#6f8fb8", "#1f4e8c"]
paths = ["Baseline VLM\n(2B, full frame)", "VLM path\n(0.8B LoRA)", "Fast path\n(no VLM)"]
seconds = [16.0, 0.77, 0.47]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [2.3, 1]})
width = 0.2
for i, m in enumerate(models):
    xs = [x + (i - 1.5) * width for x in range(len(fields))]
    a1.bar(xs, acc[m], width, label=m, color=colours[i])
a1.set_xticks(range(len(fields)), fields)
a1.set_ylim(0, 105)
a1.set_ylabel("Accuracy (%)")
a1.axhline(90, color="#c0392b", lw=1, ls="--")
a1.text(5.45, 91.5, "90% target", color="#c0392b", ha="right", fontsize=9)
a1.set_title("Clothing accuracy, 180 visits, 28 outfits, 16 held-out people", fontsize=11)
a1.legend(frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.07))
bars = a2.bar(paths, seconds, color=["#b0b7c3", "#1f4e8c", "#6f8fb8"])
a2.set_yscale("log")
a2.set_ylabel("Seconds per new person (log scale)")
a2.set_title("Latency on Raspberry Pi 5", fontsize=11)
for b, s in zip(bars, ["13 to 19 s", "0.77 s", "0.47 s"]):
    a2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.12, s, ha="center", fontsize=10)
a2.set_ylim(0.2, 60)
for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=140)
print(OUT)
