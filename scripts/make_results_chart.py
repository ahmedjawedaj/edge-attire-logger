"""Draw docs/images/results.png from the numbers in docs/RESULTS.md (accuracy per model, latency per path)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "docs" / "images" / "results.png"

models = ["Original LoRA", "Fine-tuned A", "Fine-tuned B"]
fields = ["Upper", "Lower", "Outerwear", "Bag", "Glasses", "Overall"]
acc = {
    "Original LoRA": [41.2, 32.4, 88.2, 91.2, 67.6, 64.1],
    "Fine-tuned A": [50.0, 56.2, 96.9, 100.0, 75.0, 75.6],
    "Fine-tuned B": [53.1, 56.2, 100.0, 100.0, 90.6, 80.0],
}
colours = ["#b0b7c3", "#6f8fb8", "#1f4e8c"]
paths = ["Baseline VLM\n(2B, full frame)", "VLM path\n(0.8B LoRA)", "Fast path\n(no VLM)"]
seconds = [16.0, 0.98, 0.47]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [2.3, 1]})
width = 0.26
for i, m in enumerate(models):
    xs = [x + (i - 1) * width for x in range(len(fields))]
    a1.bar(xs, acc[m], width, label=m, color=colours[i])
a1.set_xticks(range(len(fields)), fields)
a1.set_ylim(0, 105)
a1.set_ylabel("Accuracy (%)")
a1.axhline(90, color="#c0392b", lw=1, ls="--")
a1.text(5.45, 91.5, "90% target", color="#c0392b", ha="right", fontsize=9)
a1.set_title("Clothing accuracy, 8 held-out people (95% CI about \u00b112 points)", fontsize=11)
a1.legend(frameon=False, loc="upper left", ncol=1, bbox_to_anchor=(0.0, 0.82))
bars = a2.bar(paths, seconds, color=["#b0b7c3", "#1f4e8c", "#6f8fb8"])
a2.set_yscale("log")
a2.set_ylabel("Seconds per new person (log scale)")
a2.set_title("Latency on Raspberry Pi 5", fontsize=11)
for b, s in zip(bars, ["13 to 19 s", "0.98 s", "0.47 s"]):
    a2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.12, s, ha="center", fontsize=10)
a2.set_ylim(0.2, 60)
for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=140)
print(OUT)
