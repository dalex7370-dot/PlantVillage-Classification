"""Select classes, detect duplicate images, and create a leak-free train/val/test split.

Run from the repository root:
    python src/prepare_data.py

Outputs (committed to the repo so the split is reproducible):
    splits/train.csv, splits/val.csv, splits/test.csv
    splits/class_counts.csv        - images per class in each split (report table)
    splits/duplicates_summary.json - what the duplicate check found

How leakage is prevented:
    Every image gets an MD5 hash (exact copies) and a 64-bit perceptual hash
    (near-identical versions: re-encoded, resized, slightly altered copies).
    Images that share an MD5, or whose perceptual hashes differ by at most
    `duplicate_hamming_threshold` bits, are joined into one group with union-find.
    The split is made over groups, so all versions of an image land in the same split.
"""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from utils import ensure_dir, is_image, load_config, save_json


def hash_image(path):
    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    with Image.open(path) as img:
        phash = imagehash.phash(img.convert("RGB"))  # 8x8 DCT hash = 64 bits
    bits = np.packbits(phash.hash.flatten().astype(np.uint8))
    return md5, int.from_bytes(bits.tobytes(), "big")


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def collect_images(root, classes):
    rows = []
    for idx, cls in enumerate(classes):
        cls_dir = root / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Class folder not found: {cls_dir}")
        files = sorted(p for p in cls_dir.iterdir() if p.is_file() and is_image(p))
        for p in files:
            rows.append({"path": p.relative_to(root).as_posix(), "label": cls, "label_idx": idx})
    return pd.DataFrame(rows)


def group_duplicates(df, md5s, phashes, threshold):
    n = len(df)
    uf = UnionFind(n)

    # 1) exact byte-identical copies
    first_seen = {}
    for i, h in enumerate(md5s):
        if h in first_seen:
            uf.union(first_seen[h], i)
        else:
            first_seen[h] = i

    # 2) near-duplicates: perceptual-hash Hamming distance <= threshold
    hashes = np.array(phashes, dtype=np.uint64)
    near_pairs = 0
    for i in tqdm(range(n - 1), desc="Comparing hashes", unit="img"):
        dist = np.bitwise_count(hashes[i + 1:] ^ hashes[i])
        for j in np.nonzero(dist <= threshold)[0]:
            uf.union(i, i + 1 + int(j))
            near_pairs += 1

    roots = [uf.find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [remap[r] for r in roots], near_pairs


def split_groups(df, val_frac, test_frac, seed):
    """Stratified split at the group level (group label = its most common class)."""
    groups = df.groupby("group_id")["label_idx"].agg(lambda s: Counter(s).most_common(1)[0][0])
    gids, glabels = groups.index.to_numpy(), groups.to_numpy()

    trainval, test = train_test_split(gids, test_size=test_frac, stratify=glabels, random_state=seed)
    tv_labels = groups.loc[trainval].to_numpy()
    train, val = train_test_split(
        trainval, test_size=val_frac / (1.0 - test_frac), stratify=tv_labels, random_state=seed
    )
    assignment = {**{g: "train" for g in train}, **{g: "val" for g in val}, **{g: "test" for g in test}}
    return df["group_id"].map(assignment)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    dcfg = cfg["data"]

    root = Path(dcfg["root"])
    if not root.is_dir():
        raise FileNotFoundError(f"'{root}' not found. Run: bash scripts/download_data.sh")

    df = collect_images(root, dcfg["classes"])
    print(f"Found {len(df)} images in {len(dcfg['classes'])} classes")

    paths = [str(root / p) for p in df["path"]]
    with ProcessPoolExecutor() as pool:
        results = list(tqdm(pool.map(hash_image, paths, chunksize=64), total=len(paths), desc="Hashing", unit="img"))
    md5s, phashes = zip(*results)

    df["group_id"], near_pairs = group_duplicates(df, md5s, phashes, dcfg["duplicate_hamming_threshold"])
    group_sizes = df["group_id"].value_counts()
    multi = group_sizes[group_sizes > 1]
    cross_class = int((df.groupby("group_id")["label"].nunique() > 1).sum())

    df["split"] = split_groups(df, dcfg["val_fraction"], dcfg["test_fraction"], cfg["seed"])

    # Sanity check: no group appears in more than one split
    assert (df.groupby("group_id")["split"].nunique() == 1).all(), "Group leaked across splits"

    out = ensure_dir(dcfg["splits_dir"])
    cols = ["path", "label", "label_idx", "group_id"]
    for split in ["train", "val", "test"]:
        part = df[df["split"] == split].sort_values("path")[cols]
        part.to_csv(out / f"{split}.csv", index=False)

    counts = pd.crosstab(df["label"], df["split"]).reindex(dcfg["classes"])[["train", "val", "test"]]
    counts["total"] = counts.sum(axis=1)
    counts.loc["TOTAL"] = counts.sum()
    counts.to_csv(out / "class_counts.csv")

    summary = {
        "total_images": int(len(df)),
        "exact_duplicate_images": int(len(md5s) - len(set(md5s))),
        "near_duplicate_pairs_found": int(near_pairs),
        "duplicate_groups": int(len(multi)),
        "images_in_duplicate_groups": int(multi.sum()),
        "largest_group_size": int(group_sizes.max()),
        "groups_spanning_multiple_classes": cross_class,
        "hamming_threshold": dcfg["duplicate_hamming_threshold"],
        "split_sizes": {s: int((df["split"] == s).sum()) for s in ["train", "val", "test"]},
    }
    save_json(summary, out / "duplicates_summary.json")

    print("\nImages per class and split:")
    print(counts.to_string())
    print("\nDuplicate check:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nSaved splits to '{out}/'")


if __name__ == "__main__":
    main()