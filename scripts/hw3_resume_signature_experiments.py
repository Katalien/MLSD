"""Inspect an existing signature suite using its recorded ordinary source files.

Does not modify the experiment script, modules, suite, configs or checkpoints.
"""

import hashlib
import json
import runpy
from pathlib import Path


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore_modules(base, binding):
    """Compatibility entry point: verify recorded ordinary files without rewriting."""
    code = Path(binding["code"]).resolve()
    if not code.is_relative_to(Path("/content").resolve()):
        raise ValueError(f"Expected code below /content, got {code}")
    if code.is_relative_to(Path("/content/drive").resolve()):
        raise ValueError("Expected the recorded local source directory")
    for name, expected in binding["module_sha256"].items():
        if Path(name).name != name or not name.endswith(".py"):
            raise ValueError(f"Invalid module name: {name}")
        path = code / "mlsd_training" / name
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(
                f"Recorded module differs or is missing: {path}. "
                "Provide the exact source version recorded in suite.json; "
                "no code or results were changed."
            )
    print("Код совпадает с исходной серией.", flush=True)


def _validate_checkpoint(state, binding, experiment):
    config = binding["configs"][experiment]
    if state["config"] != config:
        raise ValueError("Checkpoint config differs from this experiment")
    if state.get("random_weights_smoke"):
        raise ValueError("This is a technical smoke checkpoint")
    code, data = Path(binding["code"]), Path(binding["data"])
    provenance = _read(code / "pairs/signature/provenance.json")
    expected = {
        "dataset": _sha(data / "crop_manifest.jsonl"),
        "train_pairs": _sha(code / "pairs/signature/train.jsonl"),
        "val_pairs": _sha(code / "pairs/signature/val.jsonl"),
        "pair_provenance": _sha(code / "pairs/signature/provenance.json"),
    }
    if (
        expected["dataset"] != provenance["crop_manifest_sha256"]
        or state["fingerprint"] != expected
    ):
        raise ValueError("Checkpoint dataset/pair fingerprint differs")
    if not state.get("history") or state["history"][-1]["epoch"] != state["epoch"]:
        raise ValueError("Checkpoint history/epoch mismatch")
    if state["optimizer"] is None or "rng" not in state or "scaler" not in state:
        raise ValueError("Checkpoint lacks optimizer/RNG/scaler needed for resume")
    if config["initialization"] == "checkpoint" and (
        state.get("initialization_checkpoint_sha256") != binding["source_sha256"]
    ):
        raise ValueError("Checkpoint initialization differs")


def restore_and_inspect(base, experiment="resnet18_combined"):
    base = Path(base).resolve()
    manifest = base / "runs_signature_main_experiments_v1/suite.json"
    binding = _read(manifest)
    if Path(binding["output"]).resolve() != manifest.parent:
        raise ValueError("Unexpected suite output path")
    script = base / "hw3_signature_experiments.py"
    if _sha(script) != binding["script_sha256"]:
        raise ValueError(
            "Original experiment script differs from suite.json; keep the original version"
        )
    if experiment not in binding["configs"]:
        raise ValueError(f"Unknown experiment: {experiment}")
    if _sha(binding["source_checkpoint"]) != binding["source_sha256"]:
        raise ValueError("Source checkpoint changed")
    if (
        _sha(Path(binding["code"]) / "pairs/signature/provenance.json")
        != binding["pair_provenance_sha256"]
    ):
        raise ValueError("Pair protocol changed")
    # Explicitly compare configs before calling the older, terse preparation check.
    api = runpy.run_path(str(script))
    original_config = _read(
        Path(binding["code"]) / "configs/training/signature_main.json"
    )
    configs = {}
    for name, changes in api["EXPERIMENTS"].items():
        config = dict(
            original_config,
            freeze_bn_stats=False,
            reset_head=False,
            augment=False,
            initialization="checkpoint",
        )
        config.update(changes)
        configs[name] = config
    if configs != binding["configs"]:
        raise ValueError(
            "signature_main.json settings differ from the original suite; no results changed"
        )
    restore_modules(base, binding)
    suite = api["prepare_suite"](
        code=binding["code"],
        data=binding["data"],
        source_checkpoint=binding["source_checkpoint"],
        output=binding["output"],
    )
    folder = manifest.parent / experiment
    completed = folder / "training_complete.json"
    if completed.exists():
        done = _read(completed)
        if (
            done["config"] != binding["configs"][experiment]
            or _sha(folder / "best.pt") != done["best_checkpoint_sha256"]
        ):
            raise ValueError(
                f"{experiment}: completion marker does not match best.pt; no results changed"
            )
        print(
            experiment, ": уже завершён; повторное обучение не требуется.", flush=True
        )
        return suite
    if not folder.exists():
        print(
            experiment,
            ": ещё не запускался; следующий вызов начнёт с первой эпохи.",
            flush=True,
        )
        return suite
    last = folder / "last.pt"
    if not last.is_file() or last.stat().st_size == 0:
        raise ValueError(
            f"{experiment}: last.pt missing or empty. No results changed; do not rename the folder yet."
        )
    import torch

    try:
        state = torch.load(last, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError(
            f"{experiment}: last.pt cannot be read ({error}). No results changed."
        ) from error
    _validate_checkpoint(state, binding, experiment)
    best = folder / "best.pt"
    if not best.is_file() or best.stat().st_size == 0:
        raise ValueError(
            f"{experiment}: last.pt is readable but best.pt is missing/empty; no results changed."
        )
    best_state = torch.load(best, map_location="cpu", weights_only=False)
    _validate_checkpoint(best_state, binding, experiment)
    if (
        best_state["epoch"] > state["epoch"]
        or best_state["best_key"] != state["best_key"]
    ):
        raise ValueError(
            f"{experiment}: best.pt and last.pt are inconsistent; no results changed."
        )
    for key in ("model", "optimizer", "scaler", "rng"):
        del best_state[key]
    if (
        state["stale"] >= state["config"]["patience"]
        or state["epoch"] + 1 >= state["config"]["epochs"]
    ):
        raise ValueError(
            f"{experiment}: checkpoint already meets a stop condition but completion marker is missing. "
            "No results changed; inspect before running another epoch."
        )
    print(
        f"{experiment}: last.pt проверен, завершено эпох: {state['epoch'] + 1}. "
        f"Следующий вызов продолжит с эпохи {state['epoch'] + 2}.",
        flush=True,
    )
    return suite
