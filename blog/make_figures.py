"""Make every figure in the blog post, in one consistent seaborn style.

All numbers are copied from the project notebooks:
- class distribution:      part1/project.ipynb (train + validation, 18,000 tweets)
- top words per emotion:   part1/project.ipynb (indicator__logistic, mean weight over 5 folds)
- letter vs name:          part3/project.ipynb ("Answer format: letter vs. class name")
- macro-F1 vs size:        part3/project.ipynb ("Cost and performance")
- stress tests:            part3/project.ipynb (domain shift, paraphrases, typos)

Run from the repository root:  python blog/make_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

OUT = Path(__file__).parent / "images"
OUT.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05,
              rc={"grid.color": "#e8e8e8", "axes.edgecolor": "#cccccc",
                  "axes.titleweight": "regular", "axes.titlelocation": "left"})
TEXT, TEXT_SECONDARY = "#191919", "#666666"

# Colours. Both palettes come from seaborn's "colorblind" palette and were checked with the
# dataviz skill's validator; every chart also labels its marks directly, so colour is never alone.
CB = sns.color_palette("colorblind").as_hex()
EMOTION_COLORS = {"joy": CB[0], "sadness": CB[1], "anger": CB[2],
                  "fear": CB[3], "love": CB[4], "surprise": CB[9]}
SYSTEM_COLORS = {"Project 1: logistic regression": CB[0], "Project 2: BiLSTM": CB[1],
                 "0.5B zero-shot": CB[2], "0.5B + LoRA": CB[3]}
SYSTEM_MARKERS = {"Project 1: logistic regression": "o", "Project 2: BiLSTM": "s",
                  "0.5B zero-shot": "^", "0.5B + LoRA": "D"}
OTHER = CB[7]  # grey for systems that are context, not the story


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT / name}")


# --------------------------------------------------------------------------------------------
# 1. Class distribution: one 100% bar
# --------------------------------------------------------------------------------------------
def class_distribution():
    counts = {"joy": 6066, "sadness": 5216, "anger": 2434, "fear": 2149, "love": 1482, "surprise": 653}
    total = sum(counts.values())
    fig, ax = plt.subplots(figsize=(9, 1.9))
    left = 0.0
    for i, (name, count) in enumerate(counts.items()):
        share = 100 * count / total
        ax.barh(0, share - 0.25, left=left, height=0.5, color=EMOTION_COLORS[name])
        if i == len(counts) - 1:  # too narrow to label underneath
            ax.text(left + share + 1, 0.04, name, ha="left", va="bottom", fontsize=10, color=TEXT)
            ax.text(left + share + 1, -0.04, f"{share:.1f}%", ha="left", va="top", fontsize=10, color=TEXT_SECONDARY)
        else:
            centre = left + share / 2
            ax.text(centre, -0.36, name, ha="center", va="top", fontsize=10, color=TEXT)
            ax.text(centre, -0.62, f"{share:.1f}%", ha="center", va="top", fontsize=10, color=TEXT_SECONDARY)
        left += share
    ax.set_xlim(0, 109)
    ax.set_ylim(-0.95, 0.4)
    ax.axis("off")
    ax.set_title(f"Training tweets per emotion (n = {total:,})", fontsize=12, color=TEXT)
    save(fig, "class-distribution.png")


# --------------------------------------------------------------------------------------------
# 2. Letter vs name answers (zero-shot)
# --------------------------------------------------------------------------------------------
def letter_vs_name():
    folds = {
        ("Qwen2.5-0.5B", "Letter (A–F)"): [0.0177, 0.0157, 0.0187, 0.0162, 0.0197],
        ("Qwen2.5-0.5B", "Emotion name"): [0.2398, 0.2384, 0.2439, 0.2424, 0.2435],
        ("Qwen3-4B", "Letter (A–F)"): [0.4086, 0.3918, 0.3940, 0.3764, 0.3988],
        ("Qwen3-4B", "Emotion name"): [0.4701, 0.4546, 0.4730, 0.4557, 0.4790],
    }
    df = pd.DataFrame([{"model": m, "format": f, "macro_f1": v}
                       for (m, f), values in folds.items() for v in values])
    palette = {"Letter (A–F)": OTHER, "Emotion name": CB[0]}

    fig, ax = plt.subplots(figsize=(6.5, 4))
    sns.barplot(df, x="model", y="macro_f1", hue="format", palette=palette, errorbar=None,
                width=0.7, gap=0.08, ax=ax)
    sns.stripplot(df, x="model", y="macro_f1", hue="format", dodge=True, palette=["#333333"] * 2,
                  size=3.5, alpha=0.6, jitter=0.08, legend=False, ax=ax)
    for container in ax.containers:
        for bar in container:
            h = bar.get_height()
            x = bar.get_x() + bar.get_width() / 2
            if h > 0.1:   # label inside the bar, clear of the fold dots at the top
                ax.text(x, h / 2, f"{h:.2f}", ha="center", va="center", fontsize=11, color="white")
            else:         # too short: label above
                ax.text(x, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=11, color=TEXT)
    ax.set(xlabel="", ylabel="Macro-F1", ylim=(0, 0.6))
    ax.set_title("Zero-shot macro-F1 by answer format (dots = folds)", fontsize=12, color=TEXT)
    ax.legend(title="", frameon=False, loc="upper left")
    sns.despine(ax=ax, left=True)
    save(fig, "letter-vs-name.png")


# --------------------------------------------------------------------------------------------
# 2b. Letter variants for Qwen2.5-0.5B against random guessing
# --------------------------------------------------------------------------------------------
def letter_variants():
    # Means over the five validation folds.
    #   hints:        part3/extra_experiments/new_experiments.ipynb ("Does reversing the hint...")
    #   probabilities: part3/extra_experiments/letter_calibration.ipynb (raw vs calibrated)
    #   emotion name: part3/project.ipynb (answer-format comparison)
    rows = [
        ("Generated letter", "Original hint (A/B/C/D/E/F)", 0.0181),
        ("Generated letter", "No hint", 0.0445),
        ("Generated letter", "Reversed hint (F/E/D/C/B/A)", 0.1107),
        ("Letter probabilities", "Raw", 0.0371),
        ("Letter probabilities", "Calibrated", 0.1398),
        ("Emotion name", "Generated name", 0.2416),
    ]
    # Expected macro-F1 of guessing uniformly at random, given the class shares of the validation folds.
    chance = 0.147

    # y positions top to bottom, with extra space before each new group for its heading.
    y, pos, previous = [], 0.0, None
    for group, _, _ in rows:
        if previous is not None:
            pos -= 1.0 if group == previous else 1.8
        y.append(pos)
        previous = group

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    previous = None
    for yi, (group, label, value) in zip(y, rows):
        ax.barh(yi, value, height=0.62, color=CB[0] if group == "Emotion name" else OTHER)
        ax.text(value + 0.004, yi, f"{value:.3f}", va="center", fontsize=10, color=TEXT,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
        if group != previous:  # group heading above its first bar
            ax.text(-0.012, yi + 0.62, group, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=10, color=TEXT_SECONDARY, fontweight="bold")
            previous = group
    ax.set_yticks(y, [label for _, label, _ in rows])
    ax.axvline(chance, color=TEXT, linestyle="--", linewidth=1.3, zorder=3)
    ax.text(chance + 0.003, y[0] + 0.75, f"random guessing ({chance:.2f})", fontsize=9.5, color=TEXT, va="center")
    ax.set_xlim(0, 0.28)
    ax.set_ylim(y[-1] - 0.6, y[0] + 1.1)
    ax.set_xlabel("Macro-F1 (mean over 5 folds)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_title("Qwen2.5-0.5B: no letter variant beats random guessing", fontsize=12, color=TEXT)
    sns.despine(ax=ax, left=True)
    save(fig, "letter-variants.png")


# --------------------------------------------------------------------------------------------
# 3. Macro-F1 against model size
# --------------------------------------------------------------------------------------------
def macro_f1_vs_size():
    # One score per model: the test score where we have it, otherwise cross-validation
    # (the 4B models and few-shot prompting were only run on the cross-validation folds).
    rows = [
        # label, parameters, macro-F1, colour key, label offset in points
        ("Project 1: logistic regression", 30_030, 0.8095, "Project 1: logistic regression", (8, -14)),
        ("Project 2: BiLSTM", 969_976, 0.8490, "Project 2: BiLSTM", (8, -14)),
        ("0.5B + LoRA", 498_358_144, 0.8820, "0.5B + LoRA", (10, -4)),
        ("0.5B zero-shot", 494_032_768, 0.2260, "0.5B zero-shot", (10, -4)),
        ("0.5B few-shot (8 per class)", 494_032_768, 0.3693, None, (10, -4)),
        ("Qwen3-4B zero-shot", 4_022_468_096, 0.4665, None, (-10, -5)),
        ("Gemma 4 E4B zero-shot", 7_941_100_832, 0.4667, None, (10, -4)),
        ("OpenJev 4B zero-shot", 4_539_273_216, 0.5111, None, (-10, 3)),
    ]
    # Pareto front: no other model is both smaller and better.
    front = sorted((params, f1) for _, params, f1, _, _ in rows
                   if not any(p2 <= params and f2 > f1 for _, p2, f2, _, _ in rows))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(*zip(*front), linestyle="--", linewidth=1.5, color=TEXT_SECONDARY, zorder=2,
            label="Pareto front")
    for label, params, f1, key, (dx, dy) in rows:
        ax.scatter(params, f1, s=80, color=SYSTEM_COLORS[key] if key else OTHER,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(label, (params, f1), xytext=(dx, dy), textcoords="offset points", fontsize=9,
                    color=TEXT, ha="left" if dx > 0 else "right")
    ax.set_xscale("log")
    ax.set(xlabel="Parameters (log scale)", ylabel="Macro-F1", ylim=(0, 1), xlim=(1e4, 6e10))
    ax.set_title("Macro-F1 against model size", fontsize=12, color=TEXT)
    ax.legend(frameon=False, loc="lower right")
    sns.despine(ax=ax)
    save(fig, "macro-f1-vs-size.png")


# --------------------------------------------------------------------------------------------
# 4. Stress tests: slope charts
# --------------------------------------------------------------------------------------------
def dodge(values, gap=0.05):
    """Label positions: the values, pushed apart to at least `gap` and re-centred."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    positions = list(values)
    for previous, current in zip(order, order[1:]):
        positions[current] = max(positions[current], positions[previous] + gap)
    shift = (sum(positions) - sum(values)) / len(values)
    return [p - shift for p in positions]


def stress_tests():
    panels = {
        "Reddit comments": (("Test", "Reddit"), {
            "Project 1: logistic regression": (0.8095, 0.3318),
            "Project 2: BiLSTM": (0.8490, 0.4053),
            "0.5B zero-shot": (0.2260, 0.4509),
            "0.5B + LoRA": (0.8820, 0.4496)}),
        "Paraphrases": (("Original", "Paraphrased"), {
            "0.5B zero-shot": (0.2774, 0.2407),
            "0.5B + LoRA": (0.8985, 0.7175)}),
        "Typos": (("Clean", "40% typos"), {
            "Project 1: logistic regression": (0.8095, 0.5948),
            "Project 2: BiLSTM": (0.8490, 0.6066),
            "0.5B zero-shot": (0.2260, 0.1729),
            "0.5B + LoRA": (0.8820, 0.6571)}),
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    for ax, (title, (labels, values)) in zip(axes, panels.items()):
        names = list(values)
        for name, label_y in zip(names, dodge([values[n][1] for n in names])):
            clean, stressed = values[name]
            ax.plot([0, 1], [clean, stressed], color=SYSTEM_COLORS[name], linewidth=2.2,
                    marker=SYSTEM_MARKERS[name], markersize=8, markeredgecolor="white",
                    markeredgewidth=1.5, zorder=3)
            ax.text(1.08, label_y, f"{stressed:.2f}", va="center", fontsize=10, color=TEXT)
        ax.set_title(title, fontsize=12, color=TEXT)
        ax.set_xticks([0, 1], labels)
        ax.set_xlim(-0.2, 1.35)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax, left=True)
    axes[0].set_ylabel("Macro-F1")
    axes[1].text(0.5, 0.03, "Balanced 600-tweet subset, LLM systems only", transform=axes[1].transAxes,
                 ha="center", fontsize=9, color=TEXT_SECONDARY)
    handles = [plt.Line2D([], [], color=SYSTEM_COLORS[n], marker=SYSTEM_MARKERS[n], linewidth=2.2,
                          markersize=8, markeredgecolor="white", markeredgewidth=1.5) for n in SYSTEM_COLORS]
    fig.legend(handles, SYSTEM_COLORS.keys(), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "stress-tests.png")


# --------------------------------------------------------------------------------------------
# 5. Top words per emotion (Project 1 logistic regression)
# --------------------------------------------------------------------------------------------
def top_words():
    weights = {
        "sadness": [("lethargic", 3.261), ("unwelcome", 3.074), ("troubled", 3.072), ("groggy", 3.056), ("melancholy", 3.053)],
        "joy": [("superior", 2.806), ("divine", 2.663), ("sincere", 2.601), ("valued", 2.574), ("convinced", 2.573)],
        "love": [("sympathetic", 4.695), ("nostalgic", 4.657), ("horny", 4.531), ("naughty", 4.451), ("fond", 4.408)],
        "anger": [("offended", 3.854), ("resentful", 3.814), ("irritable", 3.809), ("rushed", 3.732), ("dangerous", 3.647)],
        "fear": [("pressured", 4.571), ("shaken", 4.348), ("terrified", 4.141), ("vulnerable", 4.131), ("apprehensive", 4.054)],
        "surprise": [("curious", 6.181), ("impressed", 6.035), ("amazed", 5.999), ("dazed", 5.849), ("surprised", 5.748)],
    }
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.2), sharex=True)
    for ax, (emotion, pairs) in zip(axes.flat, weights.items()):
        words, w = zip(*pairs)
        ax.barh(words, w, color=EMOTION_COLORS[emotion], height=0.65)
        ax.invert_yaxis()
        for y, value in enumerate(w):
            ax.text(value + 0.1, y, f"{value:.1f}", va="center", fontsize=9, color=TEXT_SECONDARY)
        ax.set_title(emotion, fontsize=12, color=TEXT)
        ax.tick_params(axis="y", length=0, labelsize=11)
        ax.grid(axis="y", visible=False)
        sns.despine(ax=ax, left=True)
    axes[0, 0].set_xlim(0, 7)
    fig.supxlabel("Mean logistic-regression weight (averaged over 5 folds)", fontsize=11, color=TEXT_SECONDARY)
    fig.tight_layout(h_pad=1.5)
    save(fig, "top-words.png")


if __name__ == "__main__":
    class_distribution()
    letter_vs_name()
    letter_variants()
    macro_f1_vs_size()
    stress_tests()
    top_words()
