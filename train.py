"""Fine-tune an Oxford-IIIT Pet teacher and run a paired distillation study."""
import argparse
import csv
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pet_data import CACHE_SIZE, CLASSES, SIZE, write_json
from pet_models import attention_map, load_checkpoint, model_for

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)
TEACHER_SEED = 71
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
VARIANTS = {
    "ce": (1.0, 0.0, 0.0),
    "logit": (4.0, 0.6, 0.0),
    "attention": (1.0, 0.0, 1.0),
    "joint": (4.0, 0.6, 1.0),
    "joint_t2": (2.0, 0.6, 1.0),
    "joint_t8": (8.0, 0.6, 1.0),
    "joint_a03": (4.0, 0.3, 1.0),
    "joint_a09": (4.0, 0.9, 1.0),
}


def norm(raw):
    image = raw.permute(0, 3, 1, 2).float() / 255
    mean = image.new_tensor(MEAN).view(1, 3, 1, 1)
    std = image.new_tensor(STD).view(1, 3, 1, 1)
    return ((image - mean) / std).contiguous(memory_format=torch.channels_last)


def center(raw):
    i = (CACHE_SIZE - SIZE) // 2
    return raw[:, i:i + SIZE, i:i + SIZE]


class Data:
    def __init__(self, cache, device):
        with np.load(cache / "labels.npz") as metadata:
            images = np.load(cache / "train_images.npy", mmap_mode="r")
            self.train = torch.as_tensor(images[metadata["train"]], device=device)
            self.val = torch.as_tensor(images[metadata["val"]], device=device)
            self.train_labels = torch.as_tensor(metadata["train_labels"][metadata["train"]], device=device)
            self.val_labels = torch.as_tensor(metadata["train_labels"][metadata["val"]], device=device)
        self.device = device
        self.val_normalized = norm(center(self.val))

    def batches(self, batch, rng):
        device = self.device
        order = torch.randperm(len(self.train), generator=rng, device=device)
        grid = torch.arange(SIZE, device=device)[None, :]
        for ids in order.split(batch):
            shift = torch.randint(0, CACHE_SIZE - SIZE + 1, (2, len(ids), 1),
                                  generator=rng, device=device)
            flip = torch.rand((len(ids), 1), generator=rng, device=device) < 0.5
            yy = grid + shift[0]
            xx = torch.where(flip, SIZE - 1 - grid, grid) + shift[1]
            image = self.train[ids[:, None, None], yy[:, :, None], xx[:, None, :]]
            gain = torch.rand((len(ids), 1, 1, 1), generator=rng, device=device) * .30 + .85
            image = (image.float() * gain).clamp_(0, 255)
            yield norm(image), self.train_labels[ids]


def set_runtime(device, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.inference_mode()
def evaluate_val(model, data, batch):
    model.eval()
    out = torch.cat([model(x).float() for x in data.val_normalized.split(batch)])
    acc = 100 * int((out.argmax(1) == data.val_labels).sum()) / len(out)
    return acc, float(F.cross_entropy(out, data.val_labels))


def run_model(args, data, run_name, mode, seed, epochs, teacher=None):
    run = args.out / "runs" / run_name
    run.mkdir(parents=True, exist_ok=True)
    config_path, complete = run / "config.json", run / "fit.json"
    role = "teacher" if mode == "teacher" else "student"
    temperature, alpha, beta = VARIANTS.get(mode, (1.0, 0.0, 0.0))
    cfg = dict(role=role, mode=mode, seed=seed, epochs=epochs, batch=args.batch,
               size=SIZE, pretrained="ImageNet-1K torchvision V1", optimizer="AdamW",
               weight_decay=0.01, backbone_lr=0.0003, head_lr=0.0015,
               min_lr_ratio=0.07, warmup_epochs=2, temperature=temperature,
               alpha=alpha, beta=beta, teacher_run="teacher_s71" if teacher is not None else None,
               amp=data.device.type == "cuda", validation_precision="float32",
               device=str(data.device))
    if complete.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != cfg:
            raise ValueError(f"Configuration changed for existing run {run}. Use another output directory.")
        return run / "weights.pt"
    write_json(config_path, cfg)
    torch.manual_seed(seed)
    rng = torch.Generator(device=data.device).manual_seed(seed + 12800)
    model = model_for(role, pretrained=True, weights_dir=args.weights).to(
        data.device, memory_format=torch.channels_last)
    head = list(model.head())
    head_ids = {id(p) for p in head}
    trunk = [p for p in model.parameters() if id(p) not in head_ids]
    init = (cfg["backbone_lr"], cfg["head_lr"])
    opt = torch.optim.AdamW([{"params": trunk, "lr": init[0]},
                             {"params": head, "lr": init[1]}], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
    best, best_epoch = -1.0, None
    timer = time.perf_counter()
    fields = "epoch,lr,train_loss,train_ce,train_kd,train_attention,train_acc,val_acc,val_ce,seconds".split(",")
    with (run / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            tick = time.perf_counter()
            if epoch <= cfg["warmup_epochs"]:
                factor = .25 + .75 * epoch / cfg["warmup_epochs"]
            else:
                progress = (epoch - cfg["warmup_epochs"]) / (epochs - cfg["warmup_epochs"])
                factor = cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2
            for group, lr in zip(opt.param_groups, init):
                group["lr"] = factor * lr
            model.train()
            sums = torch.zeros(5, device=data.device)
            for x, y in data.batches(args.batch, rng):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(data.device.type, dtype=torch.float16, enabled=cfg["amp"]):
                    student = model(x, features=bool(beta))
                    if teacher is not None:
                        with torch.no_grad():
                            target = teacher(x, features=bool(beta))
                logits, fmap = student if beta else (student, None)
                ce = F.cross_entropy(logits.float(), y)
                kd, at = torch.zeros_like(ce), torch.zeros_like(ce)
                if teacher is not None:
                    teacher_logits, teacher_map = target if beta else (target, None)
                    if alpha:
                        kd = F.kl_div(F.log_softmax(logits.float() / temperature, dim=1),
                                      F.softmax(teacher_logits.float() / temperature, dim=1),
                                      reduction="batchmean") * temperature ** 2
                    if beta:
                        at = (attention_map(fmap) - attention_map(teacher_map)).square().sum(1).mean()
                loss = (1 - alpha) * ce + alpha * kd + beta * at
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                with torch.no_grad():
                    correct = (logits.argmax(1) == y).sum()
                    sums += torch.stack([loss * len(y), ce * len(y), kd * len(y),
                                         at * len(y), correct])
            loss_v, ce_v, kd_v, at_v, train_acc = (sums / len(data.train)).tolist()
            val_acc, val_ce = evaluate_val(model, data, args.batch)
            if not all(math.isfinite(v) for v in (loss_v, val_acc, val_ce)):
                raise ValueError(f"Nonfinite result for {run_name}, epoch {epoch}")
            if val_acc > best:
                best, best_epoch = val_acc, epoch
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(state, run / "weights.pt")
            seconds = time.perf_counter() - tick
            writer.writerow(dict(epoch=epoch, lr=factor * init[0], train_loss=loss_v,
                                 train_ce=ce_v, train_kd=kd_v, train_attention=at_v,
                                 train_acc=100 * train_acc, val_acc=val_acc, val_ce=val_ce,
                                 seconds=seconds))
            file.flush()
            print(f"{run_name:15} {epoch:02}/{epochs} val={val_acc:5.2f}% "
                  f"train={100*train_acc:5.2f}% loss={loss_v:.4f} {seconds:.1f}s", flush=True)
    write_json(complete, dict(best_val=best, best_epoch=best_epoch, seconds=time.perf_counter() - timer))
    return run / "weights.pt"


def matrix():
    for seed in SEEDS:
        for mode in ("ce", "joint", "logit", "attention"):
            yield mode, seed
    for mode in ("joint_t2", "joint_t8", "joint_a03", "joint_a09"):
        yield mode, SEEDS[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "data/cache")
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--teacher-epochs", type=int, default=32)
    p.add_argument("--student-epochs", type=int, default=28)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--only-teacher", action="store_true")
    p.add_argument("--only-mode", choices=VARIANTS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--long-budget", action="store_true", help="Run the nine 56-epoch budget controls.")
    args = p.parse_args()
    if args.teacher_epochs < 3 or args.student_epochs < 3:
        p.error("Both training schedules require at least three epochs.")
    device = torch.device(args.device)
    set_runtime(device, args.threads)
    data = Data(args.cache, device)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "environment.json", {
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "train_size": len(data.train), "validation_size": len(data.val), "classes": len(CLASSES),
        "amp": device.type == "cuda", "tf32": False, "platform": platform.platform(),
    })
    path = run_model(args, data, "teacher_s71", "teacher", TEACHER_SEED, args.teacher_epochs)
    if args.only_teacher:
        return
    teacher = load_checkpoint("teacher", path, device)
    if args.long_budget:
        for seed in SEEDS:
            for mode in ("ce", "logit", "joint"):
                run_model(args, data, f"long_{mode}_s{seed}", mode, seed, 56,
                          None if mode == "ce" else teacher)
        return
    for mode, seed in matrix():
        if args.only_mode and args.only_mode != mode or args.seed is not None and args.seed != seed:
            continue
        run_model(args, data, f"{mode}_s{seed}", mode, seed, args.student_epochs,
                  None if mode == "ce" else teacher)


if __name__ == "__main__":
    main()
