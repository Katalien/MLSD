"""Train comparison models on train, select/checkpoint with validation only."""

import argparse
import copy
import json
import os
import platform
import random
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .common import read_json, read_jsonl, save_json, sha, write_jsonl
from .comparison import (
    ComparisonModel,
    ImageStore,
    PairDataset,
    extract_features,
    score_pairs,
)
from .metrics import report, select_threshold


def atomic_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def rng_state():
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument(
        "--random-weights-smoke",
        action="store_true",
        help="Technical checks only; never use for reported experiments",
    )
    args = parser.parse_args()
    config = read_json(args.config)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(config.get("cpu_threads", 4))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Enable a GPU runtime in Colab or explicitly choose --device cpu"
        )
    if args.resume and args.initialize_from:
        raise ValueError("Choose resume or initialization, not both")
    if args.resume and args.resume.parent.resolve() != args.output.resolve():
        raise ValueError(
            "Resume in the original run directory so its best checkpoint is retained"
        )
    if args.output.exists() and not args.resume:
        raise FileExistsError("Choose a new run directory; --resume is explicit")
    seed = config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    train_rows, val_rows = (
        read_jsonl(args.pairs / "train.jsonl"),
        read_jsonl(args.pairs / "val.jsonl"),
    )
    if {r["split"] for r in train_rows} != {"train"} or {
        r["split"] for r in val_rows
    } != {"val"}:
        raise ValueError("Train/validation files contain the wrong split")
    provenance = read_json(args.pairs / "provenance.json")
    if (
        config["task"] != provenance["task"]
        or sha(args.data / "crop_manifest.jsonl") != provenance["crop_manifest_sha256"]
    ):
        raise ValueError("Pair task/dataset fingerprint mismatch")
    for split in ("train", "val"):
        if sha(args.pairs / f"{split}.jsonl") != provenance["pair_files_sha256"][split]:
            raise ValueError("Pair file changed")
    used = {
        point["image_path"]
        for row in train_rows + val_rows
        for point in (row["left"], row["right"])
    }
    for path in used:
        if sha(args.data / path) != provenance["image_files_sha256"][path]:
            raise ValueError(f"Crop changed: {path}")
    fingerprint = {
        "dataset": provenance["crop_manifest_sha256"],
        "train_pairs": provenance["pair_files_sha256"]["train"],
        "val_pairs": provenance["pair_files_sha256"]["val"],
        "pair_provenance": sha(args.pairs / "provenance.json"),
    }
    checkpoint = (
        torch.load(args.resume, map_location="cpu", weights_only=False)
        if args.resume
        else None
    )
    initial = (
        torch.load(args.initialize_from, map_location="cpu", weights_only=False)
        if args.initialize_from
        else None
    )
    architecture_source = checkpoint or initial or {}
    initialization_sha = (
        sha(args.initialize_from)
        if args.initialize_from
        else architecture_source.get("initialization_checkpoint_sha256")
    )
    model = ComparisonModel(
        config,
        pretrained=not (args.random_weights_smoke or checkpoint or initial),
        encoder_config=architecture_source.get("encoder_config"),
    ).to(device)
    if args.initialize_from:
        if (
            initial["config"]["task"] != config["task"]
            or initial["config"]["backbone"] != config["backbone"]
        ):
            raise ValueError("Initial checkpoint has another task/encoder")
        if (
            initial["fingerprint"] != fingerprint
            or initial["random_weights_smoke"] != args.random_weights_smoke
        ):
            raise ValueError(
                "Initial checkpoint belongs to another dataset/pair protocol or smoke mode"
            )
        if initial["config"]["input_hw"] != config["input_hw"]:
            raise ValueError("Initialization uses a different preprocessing geometry")
        model.load_state_dict(initial["model"])
    optimizer = None
    if config["mode"] != "diagnostic":
        groups = [{"params": model.head.parameters(), "lr": config["learning_rate"]}]
        trainable = [p for p in model.encoder.parameters() if p.requires_grad]
        if trainable:
            groups.append({"params": trainable, "lr": config["backbone_lr"]})
        optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_epoch, best_key, stale, history = 0, None, 0, []
    if checkpoint:
        if config["epochs"] < checkpoint["config"]["epochs"]:
            raise ValueError("Resume may extend epochs, not decrease the planned total")
        previous = dict(checkpoint["config"])
        current = dict(config)
        previous.pop("epochs", None)
        current.pop("epochs", None)
        if previous != current or checkpoint["fingerprint"] != fingerprint:
            raise ValueError("Resume config or dataset/pairs differ")
        if bool(checkpoint["random_weights_smoke"]) != bool(args.random_weights_smoke):
            raise ValueError("Smoke and pretrained runs cannot be mixed")
        model.load_state_dict(checkpoint["model"])
        if optimizer:
            optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_key, stale, history = (
            checkpoint["best_key"],
            checkpoint["stale"],
            checkpoint["history"],
        )
        restore_rng(checkpoint["rng"])
    args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    save_json(
        args.output / "run.json",
        {
            "config": config,
            "fingerprint": fingerprint,
            "random_weights_smoke": args.random_weights_smoke,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if amp else None,
            "initialization_checkpoint_sha256": initialization_sha,
        },
    )
    store = ImageStore(args.data, config["input_hw"])
    features = None
    if config["mode"] in ("head", "diagnostic"):
        print("Extracting frozen encoder features once", flush=True)
        features = extract_features(
            model, train_rows + val_rows, store, device, config["batch_size"]
        )
    criterion = nn.CosineEmbeddingLoss(margin=config["margin"])
    epochs = 1 if config["mode"] == "diagnostic" else config["epochs"]
    for epoch in range(start_epoch, epochs):
        began = time.perf_counter()
        total_loss, total_samples = 0.0, 0
        if amp:
            torch.cuda.reset_peak_memory_stats(device)
        if optimizer:
            generator = torch.Generator().manual_seed(seed + epoch)
            counts = Counter(row["left"]["identity"] for row in train_rows)
            sampler = WeightedRandomSampler(
                [1 / counts[row["left"]["identity"]] for row in train_rows],
                num_samples=len(train_rows),
                replacement=True,
                generator=generator,
            )
            loader = DataLoader(
                PairDataset(train_rows, store, features),
                batch_size=config["batch_size"],
                sampler=sampler,
                generator=generator,
                num_workers=0 if features else config["num_workers"],
                pin_memory=amp,
            )
            model.train()
            for left, right, labels in loader:
                left, right, labels = (
                    left.to(device),
                    right.to(device),
                    labels.to(device),
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    a = model.project(left) if features is not None else model(left)
                    b = model.project(right) if features is not None else model(right)
                    loss = criterion(a, b, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.detach()) * len(labels)
                total_samples += len(labels)
        scores = score_pairs(
            model, val_rows, store, device, config["batch_size"], features
        )
        calibration = select_threshold(scores, config["risk_limit"])
        metric = calibration["validation_metrics"]
        # Reject-all is scored as zero utility, not as perfect precision.
        key = (
            bool(calibration["admissible_validation_operating_point"]),
            metric["TAR"],
            -(
                metric["false_accept_fraction"]
                if metric["false_accept_fraction"] is not None
                else 1
            ),
        )
        improved = best_key is None or tuple(key) > tuple(best_key)
        if improved:
            best_key, stale = key, 0
        else:
            stale += 1
        entry = {
            "epoch": epoch,
            "train_loss": total_loss / total_samples if total_samples else None,
            "val_loss": sum(
                1.0 - row["cosine"] if row["label"] == 1
                else max(0.0, row["cosine"] - config["margin"])
                for row in scores
            ) / len(scores),
            "validation": metric,
            "seconds": time.perf_counter() - began,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if amp
            else None,
        }
        history.append(entry)
        state = {
            "model": copy.deepcopy(model.state_dict()),
            "optimizer": optimizer.state_dict() if optimizer else None,
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_key": best_key,
            "stale": stale,
            "history": history,
            "config": config,
            "fingerprint": fingerprint,
            "rng": rng_state(),
            "random_weights_smoke": args.random_weights_smoke,
            "initialization_checkpoint_sha256": initialization_sha,
            "calibration": calibration,
            "encoder_config": model.encoder.config.to_dict()
            if config["backbone"] in ("dinov2", "dinov3")
            else None,
        }
        if improved:
            atomic_checkpoint(args.output / "best.pt", state)
            write_jsonl(args.output / "validation_scores.jsonl", scores)
            save_json(
                args.output / "calibration.json",
                dict(
                    calibration,
                    checkpoint_sha256=sha(args.output / "best.pt"),
                    **fingerprint,
                    random_weights_smoke=args.random_weights_smoke,
                ),
            )
            save_json(
                args.output / "validation_report.json",
                report(scores, calibration["threshold"]),
            )
        atomic_checkpoint(args.output / "last.pt", state)
        save_json(args.output / "history.json", history)
        print(json.dumps(entry), flush=True)
        if stale >= config["patience"]:
            break
    save_json(
        args.output / "training_complete.json",
        {
            "config": config,
            "fingerprint": fingerprint,
            "best_checkpoint_sha256": sha(args.output / "best.pt"),
            "random_weights_smoke": args.random_weights_smoke,
        },
    )


if __name__ == "__main__":
    main()
