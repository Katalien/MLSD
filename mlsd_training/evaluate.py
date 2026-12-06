"""Evaluate a frozen checkpoint with its validation-selected threshold."""

import argparse
from pathlib import Path

import torch

from .common import read_json, read_jsonl, save_json, sha, write_jsonl
from .comparison import ComparisonModel, ImageStore, extract_features, score_pairs
from .metrics import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Keep each final evaluation as a separate artifact")
    model_path = args.run / "best.pt"
    state = torch.load(model_path, map_location="cpu", weights_only=False)
    calibration = state["calibration"]
    fingerprint = state["fingerprint"]
    provenance = read_json(args.pairs / "provenance.json")
    if (
        sha(args.data / "crop_manifest.jsonl") != fingerprint["dataset"]
        or provenance["crop_manifest_sha256"] != fingerprint["dataset"]
    ):
        raise ValueError("Evaluation dataset differs from calibration")
    if sha(args.pairs / "provenance.json") != fingerprint["pair_provenance"]:
        raise ValueError(
            "Evaluation pair protocol differs from the precommitted protocol"
        )
    path = args.pairs / f"{args.split}.jsonl"
    if sha(path) != provenance["pair_files_sha256"][args.split]:
        raise ValueError("Evaluation pair file changed")
    rows = read_jsonl(path)
    if {row["split"] for row in rows} != {args.split}:
        raise ValueError("Wrong evaluation split")
    for point in {
        item["image_path"] for row in rows for item in (row["left"], row["right"])
    }:
        if sha(args.data / point) != provenance["image_files_sha256"][point]:
            raise ValueError("Evaluation crop changed")
    device = torch.device(args.device)
    config = state["config"]
    # ResNet checkpoint loading never re-downloads initial ImageNet weights.
    model = ComparisonModel(
        config, pretrained=False, encoder_config=state.get("encoder_config")
    ).to(device)
    model.load_state_dict(state["model"])
    store = ImageStore(args.data, config["input_hw"])
    features = extract_features(model, rows, store, device, config["batch_size"])
    scores = score_pairs(model, rows, store, device, config["batch_size"], features)
    result = report(scores, calibration["threshold"])
    result.update(
        {
            "split": args.split,
            "checkpoint_sha256": sha(model_path),
            "threshold_source": "validation calibration embedded in best.pt",
            "evaluation_pairs_sha256": sha(path),
            "risk_limit": calibration["risk_limit"],
            "risk_limit_met_on_this_pair_set": result["overall"][
                "false_accept_fraction"
            ]
            is not None
            and result["overall"]["false_accept_fraction"] <= calibration["risk_limit"],
            "random_weights_smoke": state["random_weights_smoke"],
        }
    )
    args.output.mkdir(parents=True)
    write_jsonl(args.output / "scores.jsonl", scores)
    save_json(args.output / "report.json", result)
    errors = [
        dict(row, predicted_match=row["cosine"] >= calibration["threshold"])
        for row in scores
        if (row["cosine"] >= calibration["threshold"]) != (row["label"] == 1)
    ]
    save_json(args.output / "errors.json", errors)
    print(result["overall"])


if __name__ == "__main__":
    main()
