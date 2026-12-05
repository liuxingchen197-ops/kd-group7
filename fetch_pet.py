"""Download the exact Oxford-IIIT Pet dataset mirror used by the study."""
import argparse
import hashlib
from pathlib import Path
import shutil
from urllib.request import Request, urlopen

REVISION = "089695c834a7deb60505b7cc506672db1c31a6aa"
HASHES = {
    "train": "b9ff432b33c77f4b50014684f25686a1cd523090686571743a6b7a257af27422",
    "test": "0997d4744ee6740e96f17f56b40b97c70076a4e4dad565bc63d0ffd03906f754",
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", choices=("hf", "hf-mirror"), default="hf")
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    host = {"hf": "huggingface.co", "hf-mirror": "hf-mirror.com"}[args.mirror]
    args.out.mkdir(parents=True, exist_ok=True)
    for split, sha in HASHES.items():
        target = args.out / f"pet-{split}.parquet"
        if target.is_file() and digest(target) == sha:
            print("Already verified", target, flush=True)
            continue
        stage = target.with_suffix(".partial")
        url = (f"https://{host}/datasets/timm/oxford-iiit-pet/resolve/{REVISION}/"
               f"data/{split}-00000-of-00001.parquet?download=true")
        request = Request(url, headers={"User-Agent": "Oxford-Pet-Course-Reproduction/1.0"})
        with urlopen(request, timeout=90) as response, stage.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=4 * 1024 ** 2)
        if digest(stage) != sha:
            raise ValueError(f"SHA-256 mismatch: {stage}")
        stage.replace(target)
        print("Verified", target, flush=True)


if __name__ == "__main__":
    main()
