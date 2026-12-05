"""Evaluate all saved Pet models, paired changes, errors and inference cost."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from pet_data import CLASSES, SIZE, write_json
from pet_models import load_checkpoint
from train import ROOT, SEEDS, center, matrix, norm, set_runtime

SCENARIOS = ("clean", "low64", "low32")
CORE = ("ce", "logit", "attention", "joint")


def processor_name():
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def rows(path, data):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def perturb(image, scenario):
    if scenario == "clean":
        return image
    side = int(scenario[3:])
    low = F.interpolate(image, (side, side), mode="area")
    return F.interpolate(low, (SIZE, SIZE), mode="bilinear", align_corners=False)


@torch.inference_mode()
def predictions(model, raw, batch, scenario):
    return torch.cat([model(perturb(norm(x), scenario)).float().cpu() for x in raw.split(batch)])


def score(logits, labels, species, species_by_breed):
    probability = logits.softmax(1)
    confidence, predicted = probability.max(1)
    correct = predicted == labels
    k = len(CLASSES)
    confusion = torch.bincount(labels * k + predicted, minlength=k * k).view(k, k)
    support = confusion.sum(1)
    tp = confusion.diagonal()
    f1 = 2 * tp / (support + confusion.sum(0)).clamp_min(1)
    groups = torch.clamp((confidence * 15).long(), max=14)
    ece = 100 * sum(
        float(((confidence - correct.float()) * (groups == i)).sum().abs()) / len(labels)
        for i in range(15))
    return dict(top1=100 * int(correct.sum()) / len(labels),
                top5=100 * int((logits.topk(5, dim=1).indices == labels[:, None]).any(1).sum()) / len(labels),
                macro_f1=100 * float(f1.mean()), ece=ece, correct=int(correct.sum()),
                cats=100 * float(correct[species == 0].float().mean()),
                dogs=100 * float(correct[species == 1].float().mean()),
                within_species_errors=int((~correct & (species_by_breed[predicted] == species)).sum()),
                cross_species_errors=int((species_by_breed[predicted] != species).sum()),
                recall=(100 * tp / support).tolist(), confusion=confusion.tolist())


def spread(values):
    return {"values": values, "mean": statistics.mean(values), "sd": statistics.stdev(values)}


def paired_examples(logits, labels, first, second):
    a = logits[first].argmax(1) == labels
    b = logits[second].argmax(1) == labels
    diff = b.numpy().astype(np.int8) - a.numpy().astype(np.int8)
    rng = np.random.default_rng(7826)
    samples = [100 * diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    return {"ce_wrong_joint_right": int((~a & b).sum()),
            "ce_right_joint_wrong": int((a & ~b).sum()),
            "bootstrap_95": np.percentile(samples, (2.5, 97.5)).tolist()}


@torch.inference_mode()
def measure(paths):
    x = torch.randn((1, 3, SIZE, SIZE), generator=torch.Generator().manual_seed(43))
    x = x.contiguous(memory_format=torch.channels_last)
    models = {name: load_checkpoint(role, path) for name, (role, path) in paths.items()}
    summary, traces = {}, {name: [] for name in models}
    for name, model in models.items():
        macs, hooks = [], []

        def conv(layer, args, out):
            macs.append(out.numel() * (layer.in_channels // layer.groups) * int(np.prod(layer.kernel_size)))

        def linear(layer, args, out):
            macs.append(out.numel() * layer.in_features)

        for layer in model.modules():
            if isinstance(layer, nn.Conv2d):
                hooks.append(layer.register_forward_hook(conv))
            if isinstance(layer, nn.Linear):
                hooks.append(layer.register_forward_hook(linear))
        model(x)
        for hook in hooks:
            hook.remove()
        for _ in range(50):
            model(x)
        summary[name] = dict(params=sum(v.numel() for v in model.parameters()),
                             macs=sum(macs), bytes=paths[name][1].stat().st_size)
    names = list(models)
    for i in range(5):
        order = names[i % len(names):] + names[:i % len(names)]
        for name in order:
            model = models[name]
            for _ in range(10):
                model(x)
            for _ in range(100):
                now = time.perf_counter_ns()
                model(x)
                traces[name].append((time.perf_counter_ns() - now) / 1e6)
    for name, trace in traces.items():
        summary[name].update(p50_ms=float(np.median(trace)), p95_ms=float(np.percentile(trace, 95)))
    return summary, traces


def select_cases(out, raw, labels, ids, logits):
    names = ("teacher_s71", "ce_s17", "joint_s17")
    guesses = [logits[n].argmax(1) for n in names]
    a, b, c = (g == labels for g in guesses)
    patterns = {"all_correct": a & b & c, "correction": a & ~b & c,
                "regression": b & ~c, "all_wrong": ~a & ~b & ~c}
    directory = out / "examples"
    directory.mkdir(exist_ok=True)
    results = []
    for name, mask in patterns.items():
        matching = mask.nonzero().flatten().tolist()
        if not matching:
            continue
        i = matching[0]
        file = f"{name}.png"
        Image.fromarray(raw[i]).save(directory / file)
        results.append({"case": name, "test_index": i, "image_id": ids[i], "file": file,
                        "matches": len(matching), "label": CLASSES[labels[i]],
                        "predictions": [{"run": m, "breed": CLASSES[g[i]],
                                         "confidence": float(logits[m][i].softmax(0)[g[i]])}
                                        for m, g in zip(names, guesses)]})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "data/cache")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--cpu-label", default=processor_name())
    args = p.parse_args()
    device = torch.device(args.device)
    set_runtime(device, 8)
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    with np.load(args.cache / "labels.npz") as meta:
        labels = torch.as_tensor(meta["test_labels"])
        species = torch.as_tensor(meta["test_species"])
    species_by_breed = torch.tensor([manifest["class_to_species"][breed][0] for breed in CLASSES])
    raw_val = np.load(args.cache / "test_images.npy")
    raw = center(torch.as_tensor(raw_val, device=device))
    out = args.out
    (out / "predictions").mkdir(exist_ok=True)
    selected = {}
    scores, score_rows = {}, []
    cpu = {}
    run_list = [("teacher_s71", "teacher")] + [(f"{mode}_s{seed}", "student") for mode, seed in matrix()]
    for name, role in run_list:
        folder = out / "runs" / name
        weight_path = folder / "weights.pt"
        fit = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        model = load_checkpoint(role, weight_path, device)
        outputs = {scenario: predictions(model, raw, args.batch, scenario) for scenario in SCENARIOS}
        np.savez_compressed(out / "predictions" / f"{name}.npz",
                            **{k: v.numpy() for k, v in outputs.items()})
        report = {scenario: score(logits, labels, species, species_by_breed)
                  for scenario, logits in outputs.items()}
        scores[name] = dict(config=config, fit=fit, metrics=report,
                            sha256=hashlib.sha256(weight_path.read_bytes()).hexdigest())
        for scenario, metrics in report.items():
            score_rows.append(dict(run=name, scenario=scenario, top1=metrics["top1"],
                                   top5=metrics["top5"], macro_f1=metrics["macro_f1"],
                                   ece=metrics["ece"], best_val=fit["best_val"], best_epoch=fit["best_epoch"]))
        if name in ("teacher_s71", "ce_s17", "joint_s17"):
            cpu[name] = (role, weight_path)
            selected[name] = outputs["clean"]
        print(name, f"clean Top-1={report['clean']['top1']:.2f}%", flush=True)
    torch.set_num_threads(1)
    efficiency, latency = measure(cpu)
    rows(out / "latency.csv", [dict(model=name, sample=i + 1, ms=ms)
                                for name, trace in latency.items() for i, ms in enumerate(trace)])
    rows(out / "scores.csv", score_rows)
    np.savez_compressed(out / "test_labels.npz", labels=labels.numpy(), species=species.numpy())
    paired = {}
    for scenario in SCENARIOS:
        paired[scenario] = {}
        for metric in ("top1", "top5", "macro_f1", "ece", "cats", "dogs"):
            group = {mode: [scores[f"{mode}_s{s}"]["metrics"][scenario][metric] for s in SEEDS]
                     for mode in CORE}
            paired[scenario][metric] = {mode: spread(values) for mode, values in group.items()}
            paired[scenario][metric]["delta_joint_ce"] = spread(
                [b - a for a, b in zip(group["ce"], group["joint"])])
    cases = select_cases(out, center(torch.from_numpy(raw_val)).numpy(), labels,
                         manifest["test_ids"], selected)
    write_json(out / "evaluation.json", dict(runs=scores, paired=paired, efficiency=efficiency,
               cpu=args.cpu_label, timing={"threads": 1, "batch": 1, "warmup": 50, "blocks": 5,
                                            "samples_per_block": 100, "precision": "float32"},
               paired_examples=paired_examples(selected, labels, "ce_s17", "joint_s17"),
               cases=cases, scenarios=SCENARIOS, classes=CLASSES, test_count=len(labels),
               test_device=str(device), dataset=manifest))


if __name__ == "__main__":
    main()
