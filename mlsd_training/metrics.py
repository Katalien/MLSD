"""Explicit metric denominators and validation-only threshold selection."""

import math
from collections import defaultdict


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def from_counts(tp, fp, tn, fn):
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accepted": tp + fp,
        "precision": ratio(tp, tp + fp),
        "false_accept_fraction": ratio(fp, tp + fp),
        "FAR": ratio(fp, fp + tn),
        "TAR": ratio(tp, tp + fn),
        "FRR": ratio(fn, tp + fn),
        "acceptance_rate": ratio(tp + fp, tp + fp + tn + fn),
    }


def classification(rows, threshold):
    if not math.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    tp = fp = tn = fn = 0
    for row in rows:
        score = float(row["cosine"])
        if not math.isfinite(score) or row["label"] not in (1, -1):
            raise ValueError("Invalid score/label")
        accepted = score >= threshold
        if row["label"] == 1:
            tp += accepted
            fn += not accepted
        else:
            fp += accepted
            tn += not accepted
    return from_counts(tp, fp, tn, fn)


def select_threshold(rows, limit=0.1):
    if not rows or not 0 <= limit < 1:
        raise ValueError("Need validation scores and a valid risk limit")
    if {row["split"] for row in rows} != {"val"}:
        raise ValueError("Threshold selection requires validation only")
    positives = sum(row["label"] == 1 for row in rows)
    negatives = len(rows) - positives
    if not positives or not negatives:
        raise ValueError("Both labels are required for calibration")
    classification(rows, 0)  # Validate all values, including NaN.
    groups = defaultdict(list)
    for row in rows:
        groups[float(row["cosine"])].append(row)
    tp = fp = 0
    best = None
    points = [
        {
            "threshold": math.nextafter(max(groups), math.inf),
            **from_counts(0, 0, negatives, positives),
        }
    ]
    for score in sorted(groups, reverse=True):
        tp += sum(row["label"] == 1 for row in groups[score])
        fp += sum(row["label"] == -1 for row in groups[score])
        metric = from_counts(tp, fp, negatives - fp, positives - tp)
        point = {"threshold": score, **metric}
        points.append(point)
        if metric["false_accept_fraction"] <= limit and tp:
            key = (tp, -fp, score)
            if best is None or key > best[0]:
                best = (key, point)
    selected = best[1] if best else points[0]
    return {
        "threshold": selected["threshold"],
        "risk_limit": limit,
        "admissible_validation_operating_point": best is not None,
        "selection_rule": "max TAR subject to FP/(TP+FP) <= limit; tie: fewer FP, higher threshold",
        "validation_metrics": selected,
        "curve": points,
    }


def report(rows, threshold):
    result = {"overall": classification(rows, threshold), "threshold": threshold}
    for name, key in [
        ("by_anchor_identity", "identity"),
        ("by_anchor_document", "document_type"),
    ]:
        groups = defaultdict(list)
        for row in rows:
            groups[row["left"][key]].append(row)
        result[name] = {
            group: classification(items, threshold)
            for group, items in sorted(groups.items())
        }
    result["identities"] = len(
        {item["identity"] for row in rows for item in (row["left"], row["right"])}
    )
    combinations = defaultdict(list)
    for row in rows:
        combinations[
            row["left"]["document_type"] + "/" + row["right"]["document_type"]
        ].append(row)
    result["by_document_pair"] = {
        key: classification(items, threshold)
        for key, items in sorted(combinations.items())
    }
    result["natural_sources"] = len(
        {item["source_id"] for row in rows for item in (row["left"], row["right"])}
    )
    result["uncertainty_note"] = (
        "Pairs share identities/sources. Per-identity results describe heterogeneity; "
        "pair count is not an independent sample size. No iid pair confidence interval is claimed. "
        "Risk on this balanced set does not establish risk under bank prevalence."
    )
    return result
