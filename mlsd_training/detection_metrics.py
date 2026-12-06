"""One-to-one, class-aware detection matching at a fixed confidence and IoU."""

from collections import Counter, defaultdict


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def matched_page(row, confidence, minimum_iou=0.5):
    used = set()
    counts = defaultdict(Counter)
    errors = []
    for prediction in sorted(row["predictions"], key=lambda item: -item["confidence"]):
        if prediction["confidence"] < confidence:
            continue
        cls = prediction["class_id"]
        candidates = [
            (iou(prediction["bbox_xyxy"], gt["bbox_xyxy"]), index)
            for index, gt in enumerate(row["ground_truth"])
            if index not in used and gt["class_id"] == cls
        ]
        best = max(candidates, default=(0.0, -1))
        if best[0] >= minimum_iou and best[1] >= 0:
            used.add(best[1])
            counts[cls]["tp"] += 1
        else:
            counts[cls]["fp"] += 1
            errors.append({"type": "false_positive", "prediction": prediction})
    for index, gt in enumerate(row["ground_truth"]):
        if index not in used:
            counts[gt["class_id"]]["fn"] += 1
            errors.append({"type": "miss", "ground_truth": gt})
        if gt.get("comparison_use") == "reference":
            counts[gt["class_id"]]["reference_total"] += 1
            counts[gt["class_id"]]["reference_found"] += index in used
    return counts, errors


def values(counts):
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return dict(
        counts,
        tp=tp,
        fp=fp,
        fn=fn,
        reference_found=counts["reference_found"],
        reference_total=counts["reference_total"],
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        reference_recall=counts["reference_found"] / counts["reference_total"]
        if counts["reference_total"]
        else None,
    )


def detection_report(rows, confidence, minimum_iou=0.5):
    total = Counter()
    classes, documents = defaultdict(Counter), defaultdict(Counter)
    negative_pages, negative_pages_with_fp, errors = 0, 0, []
    for row in rows:
        documents[row["document_type"]]["pages"] += 1
        total["pages"] += 1
        counts, page_errors = matched_page(row, confidence, minimum_iou)
        for cls, count in counts.items():
            total.update(count)
            classes[cls].update(count)
            documents[row["document_type"]].update(count)
        if not row["ground_truth"]:
            negative_pages += 1
            negative_pages_with_fp += any(
                error["type"] == "false_positive" for error in page_errors
            )
        errors.extend(dict(error, page_id=row["page_id"]) for error in page_errors)
    return {
        "confidence": confidence,
        "matching_iou": minimum_iou,
        "overall": values(total),
        "per_class": {
            str(cls): values(count) for cls, count in sorted(classes.items())
        },
        "per_document_type": {
            name: values(count) for name, count in sorted(documents.items())
        },
        "negative_pages": negative_pages,
        "negative_pages_with_false_positives": negative_pages_with_fp,
        "errors": errors,
        "reference_note": "Detection recall of annotated reference objects; not correctness of business reference selection",
    }


def select_confidence(rows, grid):
    if not rows or {row["split"] for row in rows} != {"val"}:
        raise ValueError("Detector confidence selection requires validation only")
    evaluated = [detection_report(rows, value) for value in grid]
    best = max(
        evaluated,
        key=lambda report: (
            report["overall"]["F1"] or 0,
            report["overall"]["recall"] or 0,
            report["confidence"],
        ),
    )
    return best["confidence"]
