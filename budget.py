"""Evaluate the fixed 56-epoch extension and extract reproducible examples."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch

from evaluate import SCENARIOS, perturb, predictions, rows, score, spread
from pet_data import CLASSES, write_json, sha256
from pet_models import load_checkpoint
from train import ROOT, SEEDS, center, set_runtime

MODES = ("ce", "logit", "joint")


def add_cases(out, data, labels, ids):
    def logits(run, scene):
        with np.load(out / "predictions" / f"{run}.npz") as file:
            return file[scene]

    original = [logits(name, "clean") for name in ("teacher_s71","ce_s17","logit_s17","joint_s17")]
    t, b, kd, j = [x.argmax(1) for x in original]
    low = logits("joint_s17", "low32")
    lp = low.argmax(1)
    patterns = {
        "both_distill_fix": (b != labels) & (kd == labels) & (j == labels),
        "logit_only_fix": (b != labels) & (kd == labels) & (j != labels),
        "joint_only_fix": (b != labels) & (kd != labels) & (j == labels),
        "teacher_wrong_student_right": (t != labels) & (j == labels),
        "low32_failure": (j == labels) & (lp != labels),
        "low32_survives": (j == labels) & (lp == labels),
    }
    directory = out / "examples"
    cases = []
    base_report = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
    used = {case["test_index"] for case in base_report["cases"]}
    for tag, condition in patterns.items():
        indices = np.flatnonzero(condition)
        if not len(indices):
            continue
        i = next((int(x) for x in indices if int(x) not in used), int(indices[0]))
        used.add(i)
        name = tag + ".png"
        original_image = Image.fromarray(data[i])
        original_image.save(directory / name)
        low_name = None
        if tag.startswith("low32"):
            low_name = tag + "_32.png"
            rgb = torch.from_numpy(np.array(original_image)).permute(2, 0, 1)[None].float()
            displayed = perturb(rgb, "low32")[0].permute(1, 2, 0).round().byte().numpy()
            Image.fromarray(displayed).save(directory / low_name)
        def item(x):
            prob = np.exp(x - x.max())
            idx = int(prob.argmax())
            return {"breed": CLASSES[idx], "probability": float(prob[idx]/prob.sum())}
        cases.append(dict(case=tag, labels=CLASSES[labels[i]], image_id=ids[i], index=i,
                          total=int(len(indices)), file=name, low_file=low_name,
                          predictions=[item(x[i]) for x in [*original, low]]))
    write_json(out / "extended_cases.json", cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "data/cache")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--examples-only", action="store_true")
    a = p.parse_args()
    out = a.out
    base = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
    raw_cpu = center(torch.from_numpy(np.load(a.cache / "test_images.npy")))
    with np.load(out / "test_labels.npz") as r:
        labels, species = (torch.from_numpy(r[x]) for x in ("labels", "species"))
    if a.examples_only:
        add_cases(out, raw_cpu.numpy(), labels.numpy(), base["dataset"]["test_ids"])
        return
    dev = torch.device(a.device)
    set_runtime(dev, 8)
    raw = raw_cpu.to(dev)
    species_by_breed = torch.tensor([base["dataset"]["class_to_species"][b][0] for b in CLASSES])
    all_runs, all_rows = {}, []
    for seed in SEEDS:
        for mode in MODES:
            key = f"long_{mode}_s{seed}"
            folder = out / "runs" / key
            config, fit = [json.loads((folder / f"{file}.json").read_text(encoding="utf-8"))
                           for file in ("config", "fit")]
            assert config["epochs"] == 56
            with (folder / "history.csv").open(encoding="utf-8") as file:
                history = list(csv.DictReader(file))
            assert len(history) == 56 and max(history,key=lambda x:float(x["val_acc"]))["epoch"] == str(fit["best_epoch"])
            weight = folder / "weights.pt"
            model = load_checkpoint("student", weight, dev)
            logits = {k: predictions(model, raw, 96, k) for k in SCENARIOS}
            metrics = {k: score(x, labels, species, species_by_breed) for k, x in logits.items()}
            np.savez_compressed(out / "predictions" / f"{key}.npz", **{k:x.numpy() for k,x in logits.items()})
            all_runs[key] = dict(config=config, fit=fit, metrics=metrics, sha256=sha256(weight))
            for scene, m in metrics.items():
                original = base["runs"][f"{mode}_s{seed}"]["metrics"][scene]
                all_rows.append(dict(seed=seed, mode=mode, scenario=scene, top1_28=original["top1"],
                                     top1_56=m["top1"], delta=m["top1"]-original["top1"],
                                     macro_f1_56=m["macro_f1"], best_epoch=fit["best_epoch"],
                                     seconds=fit["seconds"]))
            print(key, f"clean Top-1={metrics['clean']['top1']:.2f}%", flush=True)
    summary = {}
    for scene in SCENARIOS:
        groups = {m:[all_runs[f"long_{m}_s{s}"]["metrics"][scene]["top1"] for s in SEEDS] for m in MODES}
        summary[scene] = {m:spread(values) for m, values in groups.items()}
        for m in ("logit", "joint"):
            summary[scene][m + "_vs_ce"] = spread([right-left for left,right in zip(groups["ce"],groups[m])])
    rows(out / "budget_comparison.csv", all_rows)
    shutil.copyfile(a.cache / "labels.npz", out / "split_indices.npz")
    add_cases(out, raw_cpu.numpy(), labels.numpy(), base["dataset"]["test_ids"])
    write_json(out / "budget_evaluation.json", dict(runs=all_runs, summary=summary))


if __name__ == "__main__":
    main()
