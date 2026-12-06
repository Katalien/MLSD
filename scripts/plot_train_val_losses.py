"""Separate baseline/main loss plots; reconstruct sparse validation from saved scores.

No training or model inference. Intermediate comparison epochs cannot be recovered.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import MaxNLocator


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def loss_from_scores(rows, margin):
    return sum(
        1 - r["cosine"] if r["label"] == 1 else max(0, r["cosine"] - margin)
        for r in rows
    ) / len(rows)


def loss_from_curve(curve, margin):
    """The full threshold curve retains the score and label count of each tie group."""
    total, previous_tp, previous_fp = 0.0, 0, 0
    for point in curve:
        dp, dn = point["tp"] - previous_tp, point["fp"] - previous_fp
        if dp < 0 or dn < 0:
            raise ValueError("Curve counts must be cumulative")
        cosine = point["threshold"]
        total += dp * (1 - cosine) + dn * max(0, cosine - margin)
        previous_tp, previous_fp = point["tp"], point["fp"]
    count = previous_tp + previous_fp
    if not count:
        raise ValueError("Empty calibration curve")
    return total / count, count


def comparison_data(folder):
    settings = load_json(folder / "run.json")["config"]
    history = load_json(folder / "history.json")
    points = {}
    checks = {}
    for kind in ("best", "last"):
        path = folder / f"{kind}.pt"
        if not path.exists():
            continue
        state = torch.load(path, map_location="cpu", weights_only=True)
        epoch = state["epoch"] + 1
        calibration = state["calibration"]
        margin = state["config"]["margin"]
        val_loss, count = loss_from_curve(calibration["curve"], margin)
        if kind == "best":
            rows = [
                json.loads(line)
                for line in (folder / "validation_scores.jsonl")
                .read_text()
                .splitlines()
            ]
            from_rows = loss_from_scores(rows, margin)
            if not math.isclose(from_rows, val_loss, abs_tol=1e-12):
                raise ValueError(
                    "Score loss differs from reconstructed calibration loss"
                )
            checks["best_curve_matches_scores"] = True
        if epoch in points and not math.isclose(
            points[epoch]["loss"], val_loss, abs_tol=1e-12
        ):
            raise ValueError("Conflicting checkpoint loss for one epoch")
        points[epoch] = {
            "loss": val_loss,
            "pairs": count,
            "checkpoints": points.get(epoch, {}).get("checkpoints", []) + [kind],
        }
        del state
    return {
        "train": [{"epoch": h["epoch"] + 1, "loss": h["train_loss"]} for h in history],
        "validation": [{"epoch": k, **v} for k, v in sorted(points.items())],
        "margin": settings["margin"],
        "checks": checks,
        "note": "Val loss reconstructed from saved cosine scores at best/last only; missing epochs are not interpolated. Train uses weighted sampling and updates during the epoch; val uses all validation pairs after the epoch.",
    }


def comparison_figure(runs, out, family, title):
    result = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, layout="constrained")
    for ax, stage in zip(axes, ("baseline", "main")):
        name = f"{family}_{stage}"
        data = comparison_data(runs / name)
        result[name] = data
        train, validation = data["train"], data["validation"]
        ax.plot(
            [p["epoch"] for p in train],
            [p["loss"] for p in train],
            color="#2563b6",
            marker="o",
            ms=4,
            label="Train loss: every epoch",
        )
        ax.scatter(
            [p["epoch"] for p in validation],
            [p["loss"] for p in validation],
            color="#dc6825",
            marker="D",
            s=70,
            zorder=5,
            label="Val loss: saved checkpoints only",
        )
        for point in validation:
            annotation = "/".join(point["checkpoints"]) + f"\n{point['loss']:.4f}"
            at_start = point["epoch"] == 1
            ax.annotate(
                annotation,
                (point["epoch"], point["loss"]),
                xytext=(8 if at_start else -5, 10),
                textcoords="offset points",
                ha="left" if at_start else "right",
                fontsize=9,
            )
        ax.set(
            title=stage, xlabel="Epoch within this stage", ylabel="CosineEmbeddingLoss"
        )
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(0.5, max(p["epoch"] for p in train) + 0.8)
        ax.margins(y=0.25)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=9)
    fig.suptitle(
        title + " — baseline and main\nValidation loss: saved checkpoint epochs",
        fontsize=12,
    )
    fig.savefig(out / f"{family}_train_val_loss.png", dpi=160)
    plt.close(fig)
    return result


def yolo_figure(runs, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for row, stage in enumerate(("baseline", "main")):
        with (runs / f"detector_{stage}" / "results.csv").open(newline="") as handle:
            table = [
                {k.strip(): float(v) for k, v in entry.items()}
                for entry in csv.DictReader(handle)
            ]
        for col, loss in enumerate(("box", "cls", "dfl")):
            ax = axes[row, col]
            ax.plot(
                [e["epoch"] for e in table],
                [e[f"train/{loss}_loss"] for e in table],
                marker=".",
                label="Train loss",
                color="#2563b6",
            )
            ax.plot(
                [e["epoch"] for e in table],
                [e[f"val/{loss}_loss"] for e in table],
                marker=".",
                label="Val loss",
                color="#dc6825",
            )
            ax.set(
                title=f"{stage}: {loss} loss",
                xlabel="Epoch within this stage",
                ylabel="Loss",
            )
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.25)
            ax.legend()
    fig.suptitle(
        "YOLO — baseline (top) / main (bottom); train and val recorded every epoch"
    )
    fig.savefig(out / "yolo_train_val_loss.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = comparison_figure(args.runs, args.out, "signature", "Signatures")
    result.update(comparison_figure(args.runs, args.out, "stamp_dinov2", "Stamps"))
    yolo_figure(args.runs, args.out)
    (args.out / "loss_values.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print("Saved:", args.out)
    print(
        "YOLO: both full curves. Comparisons: full train curve, sparse val at best/last."
    )
    print("No training, inference, interpolation or changed thresholds.")


if __name__ == "__main__":
    main()
