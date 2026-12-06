"""YOLO11s training and validation-only confidence selection, then frozen test."""

import argparse
import json
import time
from pathlib import Path

from .common import read_json, read_jsonl, save_json, sha, write_jsonl
from .detection_metrics import detection_report, select_confidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    from ultralytics import YOLO

    config = read_json(args.config)
    if args.output.exists() and not args.resume:
        raise FileExistsError("Choose a new detector run directory")
    if args.stage == "train":
        if args.split != "val":
            raise ValueError("Training selection must use validation")
        if args.resume and args.resume.parent.parent.resolve() != args.output.resolve():
            raise ValueError("Resume in the original Ultralytics run directory")
        model = YOLO(str(args.resume or args.weights))
        experiment = {
            "config": config,
            "dataset_manifest_sha256": sha(args.data / "manifest.jsonl"),
            "initial_weights": args.weights,
            "test_used_for_training": False,
        }
        if args.resume:
            old = read_json(args.output / "experiment.json")
            if (
                old["dataset_manifest_sha256"] != experiment["dataset_manifest_sha256"]
                or old["config"] != config
            ):
                raise ValueError("Resume uses another dataset/config")
            model.train(resume=True, device=args.device)
        else:
            args.output.mkdir(parents=True)
            save_json(args.output / "experiment.json", experiment)
            model.train(
                data=str((args.data / "dataset.yaml").resolve()),
                project=str(args.output.parent.resolve()),
                name=args.output.name,
                exist_ok=True,
                device=args.device,
                **config["train"],
            )
        save_json(
            args.output / "training_complete.json",
            {
                "config": config,
                "dataset_manifest_sha256": experiment["dataset_manifest_sha256"],
                "best_checkpoint_sha256": sha(args.output / "weights/best.pt"),
            },
        )
    else:
        if args.weights == "yolo11s.pt":
            raise ValueError("Evaluation requires the trained best.pt path")
        model = YOLO(args.weights)
        expected_classes = read_json(args.data / "dataset_description.json")["classes"]
        if [
            model.names[index] for index in range(len(model.names))
        ] != expected_classes:
            raise ValueError(
                "Weights do not contain the four expected fine-tuned classes"
            )
        settings = config["evaluation"]
        binding = {
            "weights_sha256": sha(Path(args.weights)),
            "dataset_manifest_sha256": sha(args.data / "manifest.jsonl"),
            "prediction_settings": {"imgsz": settings["imgsz"], "nms_iou": 0.7},
        }
        if args.split == "test":
            if not args.calibration:
                raise ValueError("Test requires validation confidence.json")
            calibration = read_json(args.calibration)
            if calibration.get("source_split") != "val":
                raise ValueError("Detector confidence must originate from validation")
            if any(calibration[key] != value for key, value in binding.items()):
                raise ValueError("Confidence belongs to another model/dataset/geometry")
        result = model.val(
            data=str((args.data / "dataset.yaml").resolve()),
            split=args.split,
            project=str(args.output.parent.resolve()),
            name=args.output.name,
            device=args.device,
            **settings,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        pages = [
            row
            for row in read_jsonl(args.data / "manifest.jsonl")
            if row["dataset_split"] == args.split
        ]
        by_stem = {Path(row["image_path"]).stem: row for row in pages}
        began = time.perf_counter()

        def predictions_in_batches():
            # A list source may be eagerly decoded despite stream=True.
            # Keep each source list bounded by batch, not by the full split.
            for start in range(0, len(pages), settings["batch"]):
                group = pages[start : start + settings["batch"]]
                yield from model.predict(
                    source=[str(args.data / row["image_path"]) for row in group],
                    stream=True,
                    conf=0.001,
                    iou=0.7,
                    imgsz=settings["imgsz"],
                    batch=settings["batch"],
                    device=args.device,
                    verbose=False,
                )

        prediction_rows = []
        for item in predictions_in_batches():
            page = by_stem[Path(item.path).stem]
            boxes = item.boxes
            prediction_rows.append(
                {
                    "page_id": page["page_id"],
                    "split": args.split,
                    "document_type": page["family"],
                    "ground_truth": page["objects"],
                    "predictions": [
                        {
                            "bbox_xyxy": box,
                            "class_id": int(cls),
                            "confidence": float(score),
                        }
                        for box, cls, score in zip(
                            boxes.xyxy.cpu().tolist(),
                            boxes.cls.cpu().tolist(),
                            boxes.conf.cpu().tolist(),
                        )
                    ],
                }
            )
        if len(prediction_rows) != len(pages) or {
            row["page_id"] for row in prediction_rows
        } != {row["page_id"] for row in pages}:
            raise ValueError("Prediction skipped or duplicated an input page")
        if args.split == "val":
            confidence = select_confidence(
                prediction_rows, [index / 20 for index in range(1, 20)]
            )
            calibration = dict(
                binding,
                confidence=confidence,
                source_split="val",
                selection="maximum validation F1 at IoU 0.5",
            )
            save_json(args.output / "confidence.json", calibration)
        else:
            confidence = calibration["confidence"]
        operating = detection_report(prediction_rows, confidence)
        operating["prediction_seconds"] = time.perf_counter() - began
        write_jsonl(args.output / "predictions.jsonl", prediction_rows)
        save_json(args.output / "operating_point.json", operating)
        per_class_ap = {
            str(index): {"mAP50": 0.0, "mAP50_95": 0.0}
            for index in range(len(expected_classes))
        }
        per_class_ap.update(
            {
                str(cls): {
                    "mAP50": float(result.box.ap50[index]),
                    "mAP50_95": float(result.box.ap[index]),
                }
                for index, cls in enumerate(result.box.ap_class_index)
            }
        )
        save_json(
            args.output / "metrics.json",
            {
                "split": args.split,
                **binding,
                "settings": settings,
                "library_metrics": {
                    key: float(value) for key, value in result.results_dict.items()
                },
                "per_class_ap": per_class_ap,
                "metric_note": "Fixed validation-confidence P/R, document types, reference recall and errors: operating_point.json. Library P/R may use a different operating point.",
            },
        )
    print(json.dumps({"output": str(args.output), "stage": args.stage}))


if __name__ == "__main__":
    main()
