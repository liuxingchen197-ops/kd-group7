"""Build a compact, auditable Oxford-IIIT Pet cache from published splits."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLASSES = ("abyssinian", "american_bulldog", "american_pit_bull_terrier", "basset_hound",
           "beagle", "bengal", "birman", "bombay", "boxer", "british_shorthair",
           "chihuahua", "egyptian_mau", "english_cocker_spaniel", "english_setter",
           "german_shorthaired", "great_pyrenees", "havanese", "japanese_chin", "keeshond",
           "leonberger", "maine_coon", "miniature_pinscher", "newfoundland", "persian",
           "pomeranian", "pug", "ragdoll", "russian_blue", "saint_bernard", "samoyed",
           "scottish_terrier", "shiba_inu", "siamese", "sphynx",
           "staffordshire_bull_terrier", "wheaten_terrier", "yorkshire_terrier")
SPLIT_SEED = 20261204
CACHE_SIZE = 144
SIZE = 128
TRAIN_TOTAL = 3680
TEST_TOTAL = 3669
VAL_PER_CLASS = 15


def write_json(path, document):
    staging = path.with_name(path.name + ".tmp")
    staging.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def resize(image):
    return ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"),
                        (CACHE_SIZE, CACHE_SIZE), method=Image.Resampling.BILINEAR)


def split(labels):
    rng = np.random.default_rng(SPLIT_SEED)
    groups = [rng.permutation(np.flatnonzero(labels == i)) for i in range(len(CLASSES))]
    return (np.sort(np.concatenate([g[VAL_PER_CLASS:] for g in groups])),
            np.sort(np.concatenate([g[:VAL_PER_CLASS] for g in groups])))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_parquet(source, expected_count, target):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(source)
    if parquet.metadata.num_rows != expected_count:
        raise ValueError(f"Unexpected count in {source}: {parquet.metadata.num_rows}")
    images = np.lib.format.open_memmap(target, mode="w+", dtype=np.uint8,
                                      shape=(expected_count, CACHE_SIZE, CACHE_SIZE, 3))
    labels, ids, species, fingerprints = [], [], [], []
    index = 0
    for batch in parquet.iter_batches(batch_size=24, columns=["image", "label", "image_id", "label_cat_dog"]):
        for row in batch.to_pylist():
            data = row["image"]["bytes"]
            with Image.open(io.BytesIO(data)) as image:
                images[index] = np.asarray(resize(image))
            labels.append(row["label"])
            ids.append(row["image_id"])
            species.append(row["label_cat_dog"])
            fingerprints.append(hashlib.sha256(data).hexdigest())
            index += 1
    images.flush()
    for image_id, label in zip(ids, labels):
        breed = Path(image_id).stem.rsplit("_", 1)[0].lower()
        if breed != CLASSES[label]:
            raise ValueError(f"Breed mismatch for {image_id}: {CLASSES[label]}")
    if len(set(ids)) != expected_count:
        raise ValueError(f"Duplicate sample ID in {source}")
    return np.asarray(labels, dtype=np.int64), ids, species, fingerprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/cache"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train_labels, train_ids, train_species, train_hashes = read_parquet(
        args.train, TRAIN_TOTAL, args.out / "train_images.npy")
    test_labels, test_ids, test_species, test_hashes = read_parquet(
        args.test, TEST_TOTAL, args.out / "test_images.npy")
    if set(train_ids) & set(test_ids):
        raise ValueError("Official train/test sample IDs overlap")
    if set(train_hashes) & set(test_hashes):
        raise ValueError("Official train/test raw bytes overlap")
    train, val = split(train_labels)
    overlap = set(train_hashes[i] for i in train) & set(train_hashes[i] for i in val)
    if overlap:
        raise ValueError("Train and validation raw bytes overlap")
    np.savez(args.out / "labels.npz", train_labels=train_labels, test_labels=test_labels,
             train=train, val=val, test_species=np.asarray(test_species, dtype=np.int64))
    write_json(args.out / "manifest.json", dict(
        split_seed=SPLIT_SEED, train_ids=train_ids, test_ids=test_ids, classes=CLASSES,
        class_to_species={breed: sorted({s for y, s in zip(train_labels, train_species)
                                         if y == label})
                          for label, breed in enumerate(CLASSES)},
        class_counts={name: dict(sorted(Counter(labels.tolist()).items()))
                      for name, labels in (("train", train_labels[train]), ("val", train_labels[val]),
                                           ("test", test_labels))},
        source_sha256={name: sha256(path)
                       for name, path in (("train", args.train), ("test", args.test))},
        duplicate_check="unique ids within each official split; disjoint byte hashes across training, validation, test",
        cache_size=CACHE_SIZE))
    print(f"Train {len(train)}, validation {len(val)}, official test {len(test_ids)}, "
          f"{len(CLASSES)} breeds", flush=True)


if __name__ == "__main__":
    main()
