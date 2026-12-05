"""Recompute the public experiment metrics from saved raw outputs with NumPy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np


def check(path):
    evaluation = json.loads((path / "evaluation.json").read_text(encoding="utf-8"))
    budget = json.loads((path / "budget_evaluation.json").read_text(encoding="utf-8"))
    with np.load(path / "test_labels.npz") as meta:
        labels, species = meta["labels"], meta["species"]
    assert len(labels) == evaluation["test_count"] == 3669
    assert len(evaluation["classes"]) == 37
    manifest = evaluation["dataset"]
    assert not set(manifest["train_ids"]) & set(manifest["test_ids"])
    assert len(manifest["train_ids"]) == 3680
    assert len(manifest["test_ids"]) == 3669
    assert sum(manifest["class_counts"]["val"].values()) == 555
    assert sum(manifest["class_counts"]["train"].values()) == 3125
    with np.load(path / "split_indices.npz") as split:
        train, val = split["train"], split["val"]
        assert np.array_equal(np.sort(np.concatenate([train, val])), np.arange(3680))
        assert np.array_equal(np.bincount(split["train_labels"][val], minlength=37), np.full(37, 15))
        assert np.array_equal(split["test_labels"], labels)
    species_lookup = np.asarray([manifest["class_to_species"][breed][0] for breed in evaluation["classes"]])
    assert np.array_equal(species_lookup[labels], species)
    counts = {"runs": 0, "epochs": 0, "prediction_arrays": 0, "latency_measurements": 0}
    runs = evaluation["runs"] | budget["runs"]
    for run_id, run in runs.items():
        directory = path / "runs" / run_id
        with (directory / "weights.pt").open("rb") as chk:
            assert hashlib.file_digest(chk, "sha256").hexdigest() == run["sha256"]
        with (directory / "history.csv").open(encoding="utf-8") as file:
            history = list(csv.DictReader(file))
        assert [int(r["epoch"]) for r in history] == list(range(1, run["config"]["epochs"] + 1))
        best = max(history, key=lambda row: float(row["val_acc"]))
        assert int(best["epoch"]) == run["fit"]["best_epoch"]
        assert np.isclose(float(best["val_acc"]), run["fit"]["best_val"])
        zfile = path / "predictions" / f"{run_id}.npz"
        with np.load(zfile) as arrays:
            for name, record in run["metrics"].items():
                logits = arrays[name]
                assert logits.shape == (3669, 37) and np.isfinite(logits).all()
                pred = logits.argmax(1)
                truth = pred == labels
                matrix = np.zeros((37, 37), dtype=int)
                np.add.at(matrix, (labels, pred), 1)
                tp = matrix.diagonal()
                f1 = 2 * tp / np.maximum(matrix.sum(0) + matrix.sum(1), 1)
                top5 = np.argpartition(logits, -5, axis=1)[:, -5:]
                numer = np.exp(logits - logits.max(1, keepdims=True))
                conf = (numer / numer.sum(1, keepdims=True)).max(1)
                bins = np.minimum((conf * 15).astype(int), 14)
                ece = 100 * sum(abs((conf - truth)[bins == i].sum()) for i in range(15)) / len(labels)
                recompute = {"top1": 100 * truth.mean(),
                             "top5": 100 * (top5 == labels[:, None]).any(1).mean(),
                             "macro_f1": 100 * f1.mean(), "ece": ece,
                             "cats": 100 * truth[species == 0].mean(),
                             "dogs": 100 * truth[species == 1].mean()}
                assert np.array_equal(matrix, record["confusion"])
                assert np.allclose(list(recompute.values()), [record[m] for m in recompute],
                                   atol=0.0001, rtol=0)
                counts["prediction_arrays"] += 1
        counts["runs"] += 1
        counts["epochs"] += len(history)
    for scenario, values in evaluation["paired"].items():
        for metric, groups in values.items():
            for group, group_data in groups.items():
                if group == "delta_joint_ce":
                    expected = [b - a for a, b in zip(groups["ce"]["values"], groups["joint"]["values"])]
                else:
                    expected = [evaluation["runs"][f"{group}_s{s}"]["metrics"][scenario][metric]
                                for s in (17, 29, 43)]
                assert np.allclose(expected, group_data["values"])
                assert np.isclose(statistics.mean(expected), group_data["mean"])
                assert np.isclose(statistics.stdev(expected), group_data["sd"])
    counts_by_size = {s: 0 for s in (28, 32, 56)}
    for run in runs.values():
        counts_by_size[run["config"]["epochs"]] += 1
    assert counts_by_size == {28: 16, 32: 1, 56: 9}
    for scene, group in budget["summary"].items():
        for tag, item in group.items():
            mode = tag.removesuffix("_vs_ce")
            expected = [runs[f"long_{mode}_s{s}"]["metrics"][scene]["top1"]
                        for s in (17, 29, 43)]
            if tag.endswith("_vs_ce"):
                expected = [x-runs[f"long_ce_s{s}"]["metrics"][scene]["top1"]
                            for x, s in zip(expected, (17, 29, 43))]
            assert np.allclose(expected, item["values"])
            assert np.isclose(statistics.mean(expected), item["mean"])
            assert np.isclose(statistics.stdev(expected), item["sd"])
    ce, joint = (np.load(path / "predictions" / f"{name}_s17.npz") for name in ("ce", "joint"))
    with ce, joint:
        before = ce["clean"].argmax(1) == labels
        after = joint["clean"].argmax(1) == labels
        assert int((~before & after).sum()) == evaluation["paired_examples"]["ce_wrong_joint_right"]
        assert int((before & ~after).sum()) == evaluation["paired_examples"]["ce_right_joint_wrong"]
    with (path / "latency.csv").open(encoding="utf-8") as file:
        latency = list(csv.DictReader(file))
    for name, record in evaluation["efficiency"].items():
        batch = [float(r["ms"]) for r in latency if r["model"] == name]
        assert len(batch) == 500 and min(batch) > 0
        assert np.isclose(np.median(batch), record["p50_ms"])
        assert np.isclose(np.percentile(batch, 95), record["p95_ms"])
        counts["latency_measurements"] += len(batch)
    with (path / "extended_cases.json").open(encoding="utf-8") as file:
        cases = json.load(file)
    assert len(cases) == 6 and len({x["index"] for x in cases}) == 6
    assert not {x["index"] for x in cases} & {x["test_index"] for x in evaluation["cases"]}
    series = [(k, "clean") for k in ("teacher_s71", "ce_s17", "logit_s17", "joint_s17")]
    series.append(("joint_s17", "low32"))
    for j, (name, scene) in enumerate(series):
        with np.load(path / "predictions" / f"{name}.npz") as raw:
            for case in cases:
                i = case["index"]
                vector = raw[scene][i]
                observed = case["predictions"][j]
                assert case["image_id"] == manifest["test_ids"][i]
                assert case["labels"] == evaluation["classes"][labels[i]]
                assert observed["breed"] == evaluation["classes"][vector.argmax()]
                assert np.isclose(observed["probability"], 1 / np.exp(vector - vector.max()).sum())
                assert (path / "examples" / case["file"]).is_file()
    counts["extended_examples"] = len(cases)
    print(json.dumps({"verified": True, **counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    check(cli.parse_args().results)
