"""Draw docs/images/numbers.png, results.png and label_source.png from the numbers in docs/RESULTS.md."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
OLD, MID, NEW = "#b0b7c3", "#6f8fb8", "#1f4e8c"


def save(fig, name, **kw):
    fig.savefig(OUT / name, dpi=150, **kw)
    plt.close(fig)
    print(OUT / name)


def numbers():
    items = [("0.80 s", "new person, first seen\nto record (median)"), ("2.2 s", "the same in a crowd,\nbefore 11 s"),
             ("87.3%", "right details on the video,\n89.3% in the crowds"), ("32 of 32", "visits logged,\n90 to 92 of 98 in the crowds"), ("2.7 W", "board power\nwhile running")]
    fig = plt.figure(figsize=(12, 2.1), facecolor="#0d141c")
    for i, (big, small) in enumerate(items):
        x = .025 + i * .197
        fig.text(x, .60, big, color="white", fontsize=27, fontweight="bold")
        fig.text(x, .30, small, color="#c3ccd6", fontsize=10.5, linespacing=1.35)
    fig.text(.025, .08, "Recommended setup on a Raspberry Pi 5, CPU only, no cloud. Mean or median of four starts of the test videos, 27 December 2026", color="#8d99a6", fontsize=9.5)
    save(fig, "numbers.png", facecolor=fig.get_facecolor())


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def results():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
    names = ["Run B", "Run F", "Run H\n(V14)", "V15", "0.8B\nnow", "2B check\nnow"]
    values = [70.7, 79.9, 82.5, 84.3, 86.6, 87.9]
    bars = a.bar(names, values, color=[OLD, OLD, OLD, OLD, NEW, NEW], width=.62)
    a.bar_label(bars, fmt="%.1f", padding=3)
    a.set_ylim(60, 95)
    a.axhline(90, color="#c0392b", lw=1, ls="--")
    a.text(-.4, 90.6, "90% target", color="#c0392b", fontsize=9)
    a.set_ylabel("Right details (%), axis starts at 60")
    a.set_title("180 labelled visits, 16 people, single pictures", fontsize=11)
    names = ["First version\n(2B, full frame)", "V14", "Now, new\nperson", "V15,\nin a crowd", "Now,\nin a crowd"]
    seconds, text = [16., 1.09, .80, 11., 2.2], ["13 to 19 s", "1.09 s", "0.80 s", "11 s", "2.2 s"]
    bars = b.bar(names, seconds, color=[OLD, OLD, NEW, OLD, NEW], width=.62)
    b.set_yscale("log")
    b.set_ylim(.4, 40)
    b.set_ylabel("Seconds until the record (log scale)")
    b.set_title("Waiting time on a Raspberry Pi 5, median", fontsize=11)
    for r, s in zip(bars, text):
        b.text(r.get_x() + r.get_width() / 2, r.get_height() * 1.1, s, ha="center", fontsize=10)
    b.tick_params(axis="x", labelsize=8.5)
    for ax in (a, b):
        clean(ax)
    fig.tight_layout()
    save(fig, "results.png")


def label_source():
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    rows = ["2B taught by the same\nmachine labels", "2B taught by\nhuman labels"]
    repeat, right = [72.7, 29.2], [15.5, 56.0]
    other = [100 - r - g for r, g in zip(repeat, right)]
    left = [0, 0]
    for v, c, name in ((repeat, "#c0564a", "repeats the mistake"), (other, OLD, "another wrong colour"), (right, NEW, "corrects it")):
        bars = ax.barh(rows, v, left=left, color=c, label=name, height=.55)
        ax.bar_label(bars, fmt="%.0f%%", label_type="center", color="white" if c != OLD else "black", fontsize=11)
        left = [x + y for x, y in zip(left, v)]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_title("920 wrong colours of the small model: what does the large model say?", fontsize=11, loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.45, -.02))
    fig.tight_layout()
    save(fig, "label_source.png")


if __name__ == "__main__":
    numbers()
    results()
    label_source()
