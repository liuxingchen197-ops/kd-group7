import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "results"
FIG = RESULT / "figures"
BLUE = "#2B4F79"
GREEN = "#167B6B"
GOLD = "#9F6B32"
GREY = "#536576"


def configure_font(custom_font):
    if custom_font is not None:
        font_manager.fontManager.addfont(custom_font)
        family = font_manager.FontProperties(fname=custom_font).get_name()
    else:
        available = {entry.name for entry in font_manager.fontManager.ttflist}
        family = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC",
                                         "SimHei", "WenQuanYi Zen Hei") if name in available), None)
        if family is None:
            raise RuntimeError("Supply a Chinese-capable font using --font.")
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#BCC9D4", "text.color": "#243747"})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=165, bbox_inches="tight", pad_inches=.12, facecolor="white")
    plt.close(fig)


def history(run):
    with (RESULT / f"runs/{run}/history.csv").open(encoding="utf-8") as source:
        return [float(row["val_acc"]) for row in csv.DictReader(source)]


def curves():
    fig, ax = plt.subplots(figsize=(7.7, 3.02), layout="constrained")
    for name, desc, color in (("teacher_s71", "教师", GREY), ("ce_s17", "普通学生", BLUE), ("joint_s17", "双蒸馏学生", GREEN)):
        values = history(name)
        rounds = np.arange(1, len(values) + 1)
        ax.plot(rounds, values, label=desc, color=color, lw=2)
        index = np.argmax(values)
        ax.scatter(rounds[index], values[index], color=color, s=25, zorder=5)
    ax.set(xlim=(1, 32), xlabel="训练轮数", ylabel="验证 Top-1（%）", xticks=[1, 4, 8, 12, 16, 20, 24, 28, 32])
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "curves")


def paired(report):
    fig, ax = plt.subplots(figsize=(5.6, 3), layout="constrained")
    groups = report["paired"]["clean"]["top1"]
    a, b = (groups[key]["values"] for key in ("ce", "joint"))
    for i, (left, right) in enumerate(zip(a, b)):
        ax.plot([0, 1], [left, right], color=(BLUE, GREEN, GOLD)[i], marker="o", lw=2, label=f"种子 {(17,29,43)[i]}")
    ax.set_ylabel("测试 Top-1（%）")
    ax.set_xlim(-.22, 1.65)
    ax.set_xticks([0, 1], ["普通学生", "双蒸馏学生"])
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="center right", frameon=False, fontsize=9)
    save(fig, "paired")


def scenes(report):
    fig, ax = plt.subplots(figsize=(6.5, 3.1), layout="constrained")
    labels = ["原始", "64 px", "32 px"]
    x = np.arange(len(labels))
    for k, color, mark, label in (("ce", BLUE, "s", "普通学生"), ("joint", GREEN, "o", "双蒸馏学生")):
        groups = [report["paired"][scene]["top1"][k] for scene in ("clean", "low64", "low32")]
        ax.errorbar(x, [g["mean"] for g in groups], yerr=[g["sd"] for g in groups],
                    color=color, label=label, marker=mark, lw=2, capsize=3)
    ax.set(xlabel="降采样后再恢复到模型输入尺寸", ylabel="测试 Top-1（%）")
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False)
    save(fig, "scenes")


def confusion(report):
    data = np.mean([report["runs"][f"joint_s{s}"]["metrics"]["clean"]["confusion"]
                    for s in (17, 29, 43)], axis=0)
    data = data / data.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.9, 4.75), layout="constrained")
    plot = ax.imshow(data, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set(xlabel="预测品种编号（0–36）", ylabel="真实品种编号（0–36）")
    ax.set_xticks([0, 9, 18, 27, 36])
    ax.set_yticks([0, 9, 18, 27, 36])
    fig.colorbar(plot, ax=ax, shrink=.82, label="行内比例")
    save(fig, "confusion")


def long_curves():
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, layout="constrained")
    for seed, ax in zip((17, 29, 43), axs):
        for mode, desc, color in (("ce", "普通训练", BLUE), ("logit", "仅输出", GOLD), ("joint", "双蒸馏", GREEN)):
            val = history(f"long_{mode}_s{seed}")
            x = np.arange(1, len(val)+1)
            ax.plot(x, val, lw=1.55, color=color, label=desc)
            k = np.argmax(val)
            ax.scatter(k+1, val[k], s=19, color=color, zorder=3)
        ax.set_title(f"种子 {seed}")
        ax.set_xlabel("训练轮数")
        ax.set_xticks([1, 14, 28, 42, 56])
        ax.grid(axis="y", alpha=.24)
    axs[0].set_ylabel("验证 Top-1（%）")
    axs[-1].legend(frameon=False, loc="lower right")
    save(fig, "long_curves")


def latency():
    names = ["teacher_s71", "ce_s17", "joint_s17"]
    labels = ["教师", "普通学生", "双蒸馏学生"]
    data = {k:[] for k in names}
    with (RESULT / "latency.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            data[row["model"]].append(float(row["ms"]))
    fig, ax = plt.subplots(figsize=(6.6, 3.45), layout="constrained")
    for name, label, color in zip(names, labels, (GREY, BLUE, GREEN)):
        v = np.sort(data[name])
        ax.step(v, np.arange(1, len(v)+1)/len(v)*100, lw=1.9, color=color, label=label)
    ax.set(xlabel="单张 CPU 前向时间（ms）", ylabel="累计比例（%）", xscale="log", ylim=(0,102))
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="both", alpha=.18)
    save(fig, "latency")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render the course report figures from saved results.")
    parser.add_argument("--results", type=Path, default=RESULT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    RESULT = args.results
    FIG = args.out or RESULT / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    configure_font(args.font)
    curves()
    if (RESULT / "evaluation.json").exists():
        data = json.loads((RESULT / "evaluation.json").read_text(encoding="utf-8"))
        paired(data)
        scenes(data)
        confusion(data)
        latency()
    if (RESULT / "budget_evaluation.json").exists():
        long_curves()
