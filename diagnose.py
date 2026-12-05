"""Analyze teacher-conditioned student corrections and fine-grained confusions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def prediction(results, name):
    with np.load(results / "predictions" / f"{name}.npz") as arrays:
        return arrays["clean"].argmax(1)


def csv_out(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    out = cli.parse_args().results
    report = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
    classes = report["classes"]
    with np.load(out / "test_labels.npz") as arrays:
        truth = arrays["labels"]
    teacher = prediction(out, "teacher_s71") == truth
    class_rows = []
    group_rows = []
    all_confusions = {name: np.zeros((len(classes), len(classes)), dtype=int)
                      for name in ("ce", "joint")}
    for seed in (17, 29, 43):
        before = prediction(out, f"ce_s{seed}")
        after = prediction(out, f"joint_s{seed}")
        good_before, good_after = before == truth, after == truth
        for tag, mask in (("teacher_correct", teacher), ("teacher_wrong", ~teacher)):
            n = int(mask.sum())
            correction = int((~good_before & good_after & mask).sum())
            regression = int((good_before & ~good_after & mask).sum())
            group_rows.append(dict(seed=seed, group=tag, images=n, corrections=correction,
                                   regressions=regression, net=correction-regression,
                                   change_points=100 * (correction-regression) / n))
        for i, name in enumerate(classes):
            cls = truth == i
            a = 100 * good_before[cls].mean()
            b = 100 * good_after[cls].mean()
            class_rows.append(dict(seed=seed, breed=name, support=int(cls.sum()),
                                   ce_recall=a, joint_recall=b, delta_points=b-a))
        for n, pred in (("ce", before), ("joint", after)):
            np.add.at(all_confusions[n], (truth, pred), 1)
    csv_out(out / "teacher_conditioned.csv", group_rows)
    csv_out(out / "class_recall.csv", class_rows)
    before, after = all_confusions["ce"].copy(), all_confusions["joint"].copy()
    np.fill_diagonal(before, 0)
    np.fill_diagonal(after, 0)
    confusions = [dict(actual=classes[i], predicted=classes[j], ce=int(before[i, j]),
                       joint=int(after[i, j]), delta=int(after[i, j] - before[i, j]))
                  for i, j in np.ndindex(before.shape) if before[i, j] or after[i, j]]
    confusions.sort(key=lambda row: (-row["joint"], -row["ce"], row["actual"], row["predicted"]))
    csv_out(out / "confusion_pairs.csv", confusions)
    output = dict(conditioned=group_rows, prominent_confusions=confusions[:8])
    (out / "diagnostics.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print("Computed teacher-conditioned corrections and regressions across three paired seeds.")


if __name__ == "__main__":
    main()
