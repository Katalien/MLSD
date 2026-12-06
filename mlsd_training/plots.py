"""Render experiment reports without changing models or decision thresholds."""

import argparse
from pathlib import Path

from .common import read_json, read_jsonl
from .metrics import classification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw

    rows = read_jsonl(args.evaluation / "scores.jsonl")
    report = read_json(args.evaluation / "report.json")
    threshold = report["threshold"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for label, name in [(1, "Match"), (-1, "Mismatch")]:
        axes[0].hist(
            [row["cosine"] for row in rows if row["label"] == label],
            bins=25,
            alpha=0.5,
            label=name,
        )
    axes[0].axvline(
        threshold, color="black", linestyle="--", label="Validation threshold"
    )
    axes[0].set(xlabel="Cosine similarity", ylabel="Pairs", title="Score distributions")
    axes[0].legend()
    # This is a descriptive test ROC, not threshold optimization.
    thresholds = sorted({row["cosine"] for row in rows}, reverse=True)
    if len(thresholds) > 200:
        thresholds = thresholds[:: max(1, len(thresholds) // 200)] + [thresholds[-1]]
    points = [classification(rows, value) for value in thresholds]
    axes[1].plot(
        [0.0] + [point["FAR"] for point in points],
        [0.0] + [point["TAR"] for point in points],
    )
    selected = report["overall"]
    axes[1].scatter([selected["FAR"]], [selected["TAR"]], label="Fixed operating point")
    axes[1].set(
        xlabel="FAR", ylabel="TAR", title="ROC (diagnostic)", xlim=(0, 1), ylim=(0, 1)
    )
    axes[1].legend()
    figure.savefig(args.evaluation / "scores_and_roc.png", dpi=160)
    plt.close(figure)
    history = read_json(args.run / "history.json")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].plot(
        [row["epoch"] for row in history],
        [row["train_loss"] for row in history],
        marker="o",
    )
    axes[0].set(xlabel="Epoch", ylabel="CosineEmbeddingLoss", title="Training")
    axes[1].plot(
        [row["epoch"] for row in history],
        [row["validation"]["TAR"] for row in history],
        marker="o",
    )
    axes[1].set(
        xlabel="Epoch",
        ylabel="Validation TAR",
        title="Validation-selected operating points",
    )
    figure.savefig(args.evaluation / "learning_curves.png", dpi=160)
    plt.close(figure)
    errors = read_json(args.evaluation / "errors.json")
    if errors:
        errors.sort(key=lambda row: -abs(row["cosine"] - threshold))
        panel = Image.new("RGB", (700, min(12, len(errors)) * 150), "#eeeeee")
        draw = ImageDraw.Draw(panel)
        for index, row in enumerate(errors[:12]):
            top = index * 150
            draw.text(
                (8, top + 5),
                f"{row['pair_id']} label={row['label']} cosine={row['cosine']:.4f}",
                fill="black",
            )
            for col, key in enumerate(("left", "right")):
                image = Image.open(args.data / row[key]["image_path"]).convert("RGB")
                image.thumbnail((330, 115))
                panel.paste(image, (col * 350 + (350 - image.width) // 2, top + 28))
        panel.save(args.evaluation / "error_examples.png")
    print(args.evaluation)


if __name__ == "__main__":
    main()
