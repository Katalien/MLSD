"""Prepare fixed positive/negative pairs from the exported crop manifest."""

import argparse
import hashlib
import itertools
import random
from collections import Counter, defaultdict
from pathlib import Path

from .common import read_jsonl, save_json, sha, write_jsonl


def priority(seed, text):
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def canonical(items, seed):
    return min(items, key=lambda candidate: priority(seed, candidate["crop_id"]))


def endpoint(row):
    obj = row["object"]
    return {
        "crop_id": row["sample_id"],
        "image_path": row["image_path"],
        "identity": obj["identity"]
        if obj["kind"] == "signature"
        else obj["seal_guard_group"],
        "source_id": obj["source_id"],
        "source_sha256": obj["source_sha256"],
        "document_type": row["page_id"].split("__")[1].split("_")[0],
        "template_id": row["page_id"].split("__")[1],
        "packet_id": row["packet_id"],
        "class_id": obj["class_id"],
    }


def build_pairs(rows, task, split, limit, seed):
    pool = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["split"] == split and row["object"]["kind"] == task:
            item = endpoint(row)
            pool[item["identity"]][item["source_id"]].append(item)
    identities = sorted(pool)
    if len(identities) < 2:
        raise ValueError(f"Need at least two identities in {task}/{split}")
    rng = random.Random(seed)
    positive = []
    for identity in identities:
        sources = pool[identity]
        if task == "signature":
            candidates = list(itertools.combinations(sorted(sources), 2))
        else:
            # Stamp positives necessarily include variants of a template.
            items = [item for key in sorted(sources) for item in sources[key]]
            candidates = list(itertools.combinations(range(len(items)), 2))
        rng.shuffle(candidates)
        if not candidates:
            raise ValueError(f"No positive pair for {identity}")
        for a, b in candidates[:limit]:
            if task == "signature":
                # Training sees different placements; evaluation uses one
                # deterministic representative per natural source.
                left, right = (
                    rng.choice(sources[sid])
                    if split == "train"
                    else canonical(sources[sid], seed)
                    for sid in (a, b)
                )
            else:
                left, right = items[a], items[b]
            positive.append((left, right))
    pairs, negative_keys = [], set()
    for index, (left, right) in enumerate(positive):
        for label in (1, -1):
            if label == 1:
                a, b = left, right
            else:
                a = left
                for _ in range(10000):
                    other = rng.choice(
                        [
                            identity
                            for identity in identities
                            if identity != a["identity"]
                        ]
                    )
                    sid = rng.choice(sorted(pool[other]))
                    b = (
                        rng.choice(pool[other][sid])
                        if split == "train" or task == "stamp"
                        else canonical(pool[other][sid], seed)
                    )
                    key = (
                        tuple(sorted((a["source_id"], b["source_id"])))
                        if task == "signature"
                        else tuple(sorted((a["crop_id"], b["crop_id"])))
                    )
                    if key not in negative_keys:
                        negative_keys.add(key)
                        break
                else:
                    raise ValueError("Could not sample unique negative pairs")
            pairs.append(
                {
                    "pair_id": f"{task}_{split}_{index:06d}_{'pos' if label == 1 else 'neg'}",
                    "split": split,
                    "task": task,
                    "label": label,
                    "left": a,
                    "right": b,
                    "positive_origin": (
                        "different_natural_scans"
                        if task == "signature"
                        else "synthetic_template_variants"
                    )
                    if label == 1
                    else None,
                }
            )
    rng.shuffle(pairs)
    return pairs


def validate_pairs(pairs_by_split):
    owners = defaultdict(set)
    for split, rows in pairs_by_split.items():
        seen = set()
        for row in rows:
            left, right = row["left"], row["right"]
            if row["split"] != split or row["label"] not in (1, -1):
                raise ValueError("Invalid split/label")
            equal = left["identity"] == right["identity"]
            if equal != (row["label"] == 1):
                raise ValueError("Identity/label mismatch")
            if (
                row["task"] == "signature"
                and row["label"] == 1
                and left["source_id"] == right["source_id"]
            ):
                raise ValueError("Same natural signature used as a positive pair")
            key = (
                tuple(sorted((left["source_id"], right["source_id"])))
                if row["task"] == "signature"
                else tuple(sorted((left["crop_id"], right["crop_id"])))
            )
            if key in seen:
                raise ValueError("Repeated source pair")
            seen.add(key)
            for item in (left, right):
                owners[("identity", item["identity"])].add(split)
                owners[("source", item["source_id"])].add(split)
                owners[("layer", item["source_sha256"])].add(split)
    if any(len(splits) > 1 for splits in owners.values()):
        raise ValueError("Pair sources cross partitions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("signature", "stamp"), default="signature")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--train-limit", type=int, default=30)
    parser.add_argument("--eval-limit", type=int, default=20)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new pair output directory")
    if min(args.train_limit, args.eval_limit) < 1:
        raise ValueError("Pair limits must be positive")
    manifest = args.data / "crop_manifest.jsonl"
    rows = read_jsonl(manifest)
    pairs = {
        split: build_pairs(
            rows,
            args.task,
            split,
            args.train_limit if split == "train" else args.eval_limit,
            args.seed + index,
        )
        for index, split in enumerate(("train", "val", "test"))
    }
    validate_pairs(pairs)
    args.output.mkdir(parents=True)
    hashes = {}
    summary = {}
    for split, items in pairs.items():
        path = args.output / f"{split}.jsonl"
        write_jsonl(path, items)
        hashes[split] = sha(path)
        summary[split] = {
            "pairs": len(items),
            "labels": dict(Counter(item["label"] for item in items)),
            "identities": len(
                {
                    point["identity"]
                    for row in items
                    for point in (row["left"], row["right"])
                }
            ),
        }
    files = {
        item["image_path"]
        for split in pairs.values()
        for row in split
        for item in (row["left"], row["right"])
    }
    image_hashes = {path: sha(args.data / path) for path in sorted(files)}
    save_json(
        args.output / "provenance.json",
        {
            "task": args.task,
            "seed": args.seed,
            "train_limit": args.train_limit,
            "eval_limit": args.eval_limit,
            "crop_manifest_sha256": sha(manifest),
            "pair_files_sha256": hashes,
            "image_files_sha256": image_hashes,
            "summary": summary,
            "negative_positive_ratio": 1,
            "interpretation": "controlled balanced comparison; not bank prevalence or dossier-level evaluation",
            "stamp_limitation": "positive stamp pairs are synthetic variants, not verified independent physical impressions",
        },
    )
    print(summary)


if __name__ == "__main__":
    main()
