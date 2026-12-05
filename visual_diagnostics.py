"""Create slide evidence directly from the prepared data and trained weights."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image
import torch

from pet_models import attention_map, load_checkpoint
from plot_results import configure_font
from train import center, norm


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=165, bbox_inches="tight", pad_inches=.14, facecolor="white")
    plt.close(fig)


def atlas(results, cache, out):
    with np.load(cache / "labels.npz") as meta:
        labels = meta["test_labels"]
    images = np.load(cache / "test_images.npy", mmap_mode="r")
    # Fixed class IDs and first test sample of each class.
    breeds = [(9, "英国短毛猫"), (11, "埃及猫"), (23, "波斯猫"), (26, "布偶猫"),
              (1, "美国斗牛犬"), (8, "拳师犬"), (15, "大白熊犬"), (29, "萨摩耶犬")]
    fig, axes = plt.subplots(2, 4, figsize=(8.6, 4.45), layout="constrained")
    for ax, (label, title) in zip(axes.flat, breeds):
        idx = int(np.flatnonzero(labels == label)[0])
        ax.imshow(images[idx, 8:-8, 8:-8])
        ax.set_title(title, fontsize=14)
        ax.set_axis_off()
    save(fig, out, "breed_atlas")


@torch.inference_mode()
def heatmaps(results, out):
    records = json.loads((results / "evaluation.json").read_text(encoding="utf-8"))["cases"]
    correction = next(row for row in records if row["case"] == "correction")
    with Image.open(results / "examples" / correction["file"]) as source:
        photo = np.array(source.convert("RGB"))
    x = norm(torch.from_numpy(photo)[None])
    labels = ("输入图像", "教师注意力", "普通学生注意力", "双蒸馏学生注意力")
    models = (("teacher", "teacher_s71"), ("student", "ce_s17"), ("student", "joint_s17"))
    fig, axs = plt.subplots(1, 4, figsize=(11.1, 2.8), layout="constrained")
    for ax, title in zip(axs, labels):
        ax.set_title(title, fontsize=15)
        ax.imshow(photo)
        ax.axis("off")
    for ax, (role, run) in zip(axs[1:], models):
        model = load_checkpoint(role, results / "runs" / run / "weights.pt")
        _, fmap = model(x, features=True)
        w, h = fmap.shape[-2:]
        energy = attention_map(fmap)[0].reshape(h, w)
        energy = torch.nn.functional.interpolate(energy[None, None], size=(128,128),
                                                 mode="bilinear", align_corners=False)[0, 0]
        ax.imshow(energy.numpy(), cmap="magma", norm=Normalize(vmin=0, vmax=.36), alpha=.62)
    save(fig, out, "attention_maps")


def deltas(results, out):
    d = json.loads((results / "evaluation.json").read_text(encoding="utf-8"))
    groups = d["paired"]["clean"]["top1"]
    order = ("logit", "attention", "joint")
    tags = ("仅输出", "仅注意力", "双蒸馏")
    paired = [[m-b for m, b in zip(groups[k]["values"], groups["ce"]["values"])] for k in order]
    fig, ax = plt.subplots(figsize=(6.05, 3.2), layout="constrained")
    ax.axvline(0, color="#66788A", ls=":", lw=1.35)
    for i, (tag, runs) in enumerate(zip(tags, paired)):
        ax.hlines(i, min(runs), max(runs), colors="#9AB5CD", lw=3)
        ax.scatter(runs, [i]*3, c=["#295476", "#6991AE", "#9AB5CD"], s=40, zorder=2)
        ax.scatter(np.mean(runs), i, marker="D", c="#097564", s=55, zorder=3)
        ax.text(max(runs)+.13, i, f"{np.mean(runs):+.2f}", va="center", fontsize=11, color="#185B53")
    ax.set_yticks(range(3), tags)
    ax.invert_yaxis()
    ax.set(xlim=(-1.8,3.55), xlabel="相对同种子普通训练的 Top-1 变化（pp）")
    ax.grid(axis="x", alpha=.18)
    save(fig, out, "ablation_deltas")


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=root / "results")
    p.add_argument("--cache", type=Path, default=root / "data/cache")
    p.add_argument("--font", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    configure_font(a.font)
    out = a.results / "figures"
    out.mkdir(exist_ok=True)
    atlas(a.results, a.cache, out)
    heatmaps(a.results, out)
    deltas(a.results, out)


if __name__ == "__main__":
    main()
