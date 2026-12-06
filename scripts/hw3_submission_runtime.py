"""Runtime for the submission notebooks; importing does no work."""

import csv
import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Review:
    def __init__(
        self, base, assets, data, work, train=False, evaluate=False, code=None
    ):
        self.base, self.assets, self.data, self.work = map(
            Path, (base, assets, data, work)
        )
        self.train_enabled, self.evaluate_enabled = train, evaluate
        self.outputs = {}
        self.code = Path(code).resolve() if code is not None else self.work / "code"
        self.runs = self.base / "runs_v1"
        self.loss_runs = self.base / "runs_v2_loss"
        self.original_runs = self.base / "runs_v1"
        self.experiment_runs = self.base / "runs_signature_main_experiments_v1"
        self.suite = None

    def prepare_code(self, variant):
        """Use prepared source files without extracting or patching modules."""
        if variant not in ("detector", "comparison", "experiments"):
            raise ValueError(variant)
        required = [
            "mlsd_training/__init__.py",
            "mlsd_training/common.py",
            "mlsd_training/comparison.py",
            "mlsd_training/detection_metrics.py",
            "mlsd_training/detector.py",
            "mlsd_training/evaluate.py",
            "mlsd_training/metrics.py",
            "mlsd_training/pairs.py",
            "mlsd_training/plots.py",
            "mlsd_training/train.py",
            "scripts/prepare_colab_data.py",
        ]
        configs = ["detector_baseline", "detector_main"]
        if variant in ("comparison", "experiments"):
            configs += [
                "signature_diagnostic",
                "signature_baseline",
                "signature_main",
                "stamp_dinov2_baseline",
                "stamp_dinov2_main",
            ]
            required += [
                f"pairs/{task}/{filename}"
                for task in ("signature", "stamp")
                for filename in (
                    "train.jsonl",
                    "val.jsonl",
                    "test.jsonl",
                    "provenance.json",
                )
            ]
        required += [f"configs/training/{name}.json" for name in configs]
        missing = [name for name in required if not (self.code / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Prepare the ordinary project files under {self.code}: "
                + ", ".join(missing)
            )
        if str(self.code) not in sys.path:
            sys.path.insert(0, str(self.code))
        print("Code:", self.code, "| variant:", variant)

    def validate_pairs(self):
        from mlsd_training.pairs import validate_pairs

        for task in ("signature", "stamp"):
            folder = self.code / "pairs" / task
            provenance = read(folder / "provenance.json")
            if (
                sha(self.data / "crop_manifest.jsonl")
                != provenance["crop_manifest_sha256"]
            ):
                raise ValueError("Data differs from the fixed pair protocol")
            parts = {}
            for split in ("train", "val", "test"):
                path = folder / f"{split}.jsonl"
                if sha(path) != provenance["pair_files_sha256"][split]:
                    raise ValueError(f"Pair file changed: {path}")
                parts[split] = [
                    json.loads(line)
                    for line in path.read_text().splitlines()
                    if line.strip()
                ]
            validate_pairs(parts)
            print(task, provenance["summary"])

    def _invoke(self, module, *arguments):
        """All output on disk; comparison epochs or YOLO CSV epoch summaries on screen."""
        logs = self.base / "submission_review_logs"
        logs.mkdir(exist_ok=True)
        logpath = (
            logs / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}.log"
        )
        command = [sys.executable, "-u", "-m", module, *map(str, arguments)]
        print("Detailed log:", logpath, flush=True)
        epoch_seen = None
        target = None
        if "--output" in arguments:
            target = Path(arguments[arguments.index("--output") + 1]) / "results.csv"
        with logpath.open("w", encoding="utf-8") as log:
            log.write(json.dumps(command) + "\n")
            process = subprocess.Popen(
                command,
                cwd=self.code,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=dict(os.environ, PYTHONUNBUFFERED="1"),
            )
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        row = None
                    if isinstance(row, dict) and "epoch" in row and "train_loss" in row:
                        print(
                            json.dumps(
                                dict(row, epoch=row["epoch"] + 1), ensure_ascii=False
                            ),
                            flush=True,
                        )
                    if module.endswith(".detector") and target and target.is_file():
                        try:
                            with target.open(newline="") as stream:
                                rows = list(csv.DictReader(stream))
                            if rows:
                                last = {
                                    key.strip(): value.strip()
                                    for key, value in rows[-1].items()
                                }
                                if last.get("epoch") != epoch_seen:
                                    epoch_seen = last.get("epoch")
                                    print("Epoch:", json.dumps(last), flush=True)
                        except (OSError, AttributeError):
                            pass  # CSV can be between writes while the child is running.
                status = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
            finally:
                process.stdout.close()
        if status:
            print("\n".join(logpath.read_text(encoding="utf-8").splitlines()[-15:]))
            raise subprocess.CalledProcessError(status, command)
        print("Completed:", module, flush=True)

    def _completion(self, name, runs=None):
        runs = self.runs if runs is None else Path(runs)
        folder = runs / name
        detector = name.startswith("detector_")
        weights = folder / ("weights/best.pt" if detector else "best.pt")
        marker = folder / "training_complete.json"
        if not marker.is_file() or not weights.is_file():
            return None
        done = read(marker)
        if sha(weights) != done["best_checkpoint_sha256"]:
            raise ValueError(f"{name}: weights differ from completion marker")
        expected = read(self.code / "configs/training" / f"{name}.json")
        if done["config"] != expected:
            raise ValueError(f"{name}: configuration differs")
        if detector:
            if done["dataset_manifest_sha256"] != sha(self.data / "manifest.jsonl"):
                raise ValueError("Detector data differs")
        else:
            if done.get("random_weights_smoke") is not False:
                raise ValueError("Not a completed project training run")
            self._fingerprint(done["fingerprint"], expected["task"])
        return folder

    def _fingerprint(self, actual, task):
        folder = self.code / "pairs" / task
        expected = {
            "dataset": sha(self.data / "crop_manifest.jsonl"),
            "pair_provenance": sha(folder / "provenance.json"),
            "train_pairs": sha(folder / "train.jsonl"),
            "val_pairs": sha(folder / "val.jsonl"),
        }
        if actual != expected:
            raise ValueError("Dataset/pair fingerprint differs")

    def train_comparison(self, name, initial=None):
        target = self._completion(name)
        if target:
            print("Already complete:", name, "|", target)
            return
        if not self.train_enabled:
            print("Training disabled; missing or incomplete:", self.runs / name)
            return
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Select a Colab GPU runtime for training")
        target = self.runs / name
        config = self.code / "configs/training" / f"{name}.json"
        settings = read(config)
        args = [
            "--data",
            self.data,
            "--pairs",
            self.code / "pairs" / settings["task"],
            "--config",
            config,
            "--output",
            target,
            "--device",
            "cuda",
        ]
        if (target / "last.pt").is_file():
            # An interrupted rerun can continue; never rename/delete its files here.
            state = torch.load(
                target / "last.pt", map_location="cpu", weights_only=False
            )
            if state["config"] != settings:
                raise ValueError("Resume configuration differs")
            self._fingerprint(state["fingerprint"], settings["task"])
            if (
                state["stale"] >= settings["patience"]
                or state["epoch"] + 1 >= settings["epochs"]
            ):
                raise ValueError(
                    "Stop condition met without completion marker; inspect this run"
                )
            del state
            args += ["--resume", target / "last.pt"]
        elif target.exists():
            raise FileExistsError(f"Partial folder without last.pt: {target}")
        elif initial:
            if not self._completion(initial):
                raise FileNotFoundError(f"Complete {initial} first")
            args += ["--initialize-from", self.runs / initial / "best.pt"]
        self._invoke("mlsd_training.train", *args)

    def train_stamp_dinov2(self, stage):
        if stage not in ("baseline", "main"):
            raise ValueError(stage)
        self.train_comparison(
            f"stamp_dinov2_{stage}",
            "stamp_dinov2_baseline" if stage == "main" else None,
        )

    def train_detector(self, name, weights):
        if self._completion(name):
            print("Already complete:", name)
            return
        if not self.train_enabled:
            print("Training disabled; missing or incomplete:", self.runs / name)
            return
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Select a Colab GPU runtime for training")
        target = self.runs / name
        args = [
            "train",
            "--data",
            self.data,
            "--config",
            self.code / "configs/training" / f"{name}.json",
            "--output",
            target,
            "--weights",
            weights,
        ]
        if (target / "weights/last.pt").is_file():
            args += ["--resume", target / "weights/last.pt"]
        self._invoke("mlsd_training.detector", *args)

    def _evaluation_api(self):
        source = (self.assets / "hw3_final_evaluation.py").read_text(encoding="utf-8")
        anchor = "    if Path(RUNS) != Path('/content/drive/MyDrive/mlsd/runs_v1'):"
        if source.count(anchor) != 1:
            raise ValueError("Unexpected evaluation helper")
        source = source.replace(anchor, "    if not Path(RUNS).is_absolute():", 1)
        scope = {
            "__name__": "<submission_evaluation>",
            "CODE": self.code,
            "DATA": self.data,
            "RUNS": self.runs,
        }
        exec(compile(source, "embedded_final_evaluation.py", "exec"), scope)
        return scope

    def calibrate_detector(self, name):
        return self._evaluation(name, "validation")

    def test_detector(self, name):
        return self._evaluation(name, "test")

    def test_comparison(self, name):
        return self._evaluation(name, "test")

    def _evaluation(self, name, split):
        """Reuse a fully validated report without importing torch or executing inference."""
        if not self._completion(name):
            print("No completed training:", name)
            return None
        detector = name.startswith("detector_")
        api = self._evaluation_api()
        parent = self.runs / name
        if detector:
            # The original helper creates final_evaluation_config.json on lookup.
            # In read-only review construct the same binding directly.
            experiment = read(parent / "experiment.json")
            binding = {
                "weights_sha256": sha(parent / "weights/best.pt"),
                "dataset_manifest_sha256": sha(self.data / "manifest.jsonl"),
                "prediction_settings": {
                    "imgsz": experiment["config"]["evaluation"]["imgsz"],
                    "nms_iou": 0.7,
                },
            }
            if (
                experiment["dataset_manifest_sha256"]
                != binding["dataset_manifest_sha256"]
            ):
                raise ValueError("Detector experiment/data mismatch")
            required = ("metrics.json", "predictions.jsonl", "operating_point.json")
            calibration = None

            def validate_validation(folder):
                cal = read(folder / "confidence.json")
                if cal.get("source_split") != "val" or any(
                    cal.get(k) != v for k, v in binding.items()
                ):
                    raise ValueError("Confidence binding mismatch")
                api["_check_detector_result"](folder, "val", binding, cal)

            validation = api["_existing"](
                parent,
                "validation",
                (*required, "confidence.json"),
                validate_validation,
            )
            if validation:
                calibration = read(validation / "confidence.json")
            if split == "validation":
                target = validation
            elif calibration:
                target = api["_existing"](
                    parent,
                    "test",
                    required,
                    lambda folder: api["_check_detector_result"](
                        folder, "test", binding, calibration
                    ),
                )
            else:
                target = None
        else:
            task = read(parent / "run.json")["config"]["task"]
            calibration = read(parent / "calibration.json")
            if calibration["checkpoint_sha256"] != sha(parent / "best.pt"):
                raise ValueError("Calibration/weights mismatch")
            self._fingerprint(
                {
                    key: calibration[key]
                    for key in (
                        "dataset",
                        "pair_provenance",
                        "train_pairs",
                        "val_pairs",
                    )
                },
                task,
            )
            info = {"sha": calibration["checkpoint_sha256"], "calibration": calibration}
            target = api["_existing"](
                parent,
                "test",
                ("report.json", "scores.jsonl", "errors.json"),
                lambda folder: api["_check_comparison_result"](folder, info, task),
            )
        if target is None and self.evaluate_enabled:
            function = (
                "calibrate_detector"
                if split == "validation"
                else ("test_detector" if detector else "test_comparison")
            )
            target = api[function](name)
        if target is None:
            print("No completed report; evaluation disabled:", name, split)
            return None
        if split == "validation":
            print(
                "Validation confidence:",
                read(target / "confidence.json")["confidence"],
                "|",
                target,
            )
        else:
            self.outputs[name] = target
            file = "operating_point.json" if detector else "report.json"
            print(
                name,
                json.dumps(read(target / file)["overall"], ensure_ascii=False),
                "|",
                target,
            )
        return target

    def test_table(self, family):
        import pandas as pd
        from IPython.display import display

        names = [f"{family}_{stage}" for stage in ("baseline", "main")]
        rows = []
        for name in names:
            target = self.outputs.get(name)
            if not target:
                continue
            detector = family == "detector"
            row = {
                "name": name,
                **read(
                    target / ("operating_point.json" if detector else "report.json")
                )["overall"],
            }
            if detector:
                row.update(read(target / "metrics.json")["library_metrics"])
            rows.append(row)
        if not rows:
            print("No validated test reports:", family)
            return
        columns = {"tp": "TP", "fp": "FP", "fn": "FN", "precision": "Precision"}
        if family == "detector":
            columns.update(
                {
                    "recall": "Recall",
                    "F1": "F1",
                    "reference_recall": "Recall эталонов",
                    "metrics/mAP50(B)": "mAP50",
                    "metrics/mAP50-95(B)": "mAP50–95",
                }
            )
        else:
            columns = {
                "tp": "TP",
                "fp": "FP",
                "tn": "TN",
                "fn": "FN",
                "precision": "Precision",
                "TAR": "Recall",
                "FAR": "FAR",
                "FRR": "FRR",
                "false_accept_fraction": "Ошибки среди принятых",
            }
        table = pd.DataFrame(rows).set_index("name").reindex(columns=list(columns))
        for column in table:
            if column in ("tp", "fp", "tn", "fn"):
                table[column] = table[column].map(
                    lambda v: "—" if pd.isna(v) else str(int(v))
                )
            else:
                table[column] = table[column].map(
                    lambda v: "—" if pd.isna(v) else f"{v:.2%}"
                )
        table.index = [
            "Baseline" if name.endswith("_baseline") else "Основная модель"
            for name in table.index
        ]
        display(table.rename(columns=columns))

    def plot_losses(self, family):
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator

        if family == "detector":
            api = runpy.run_path(str(self.assets / "plot_train_val_losses.py"))
            self.work.mkdir(parents=True, exist_ok=True)
            if not all(
                (self.runs / f"detector_{stage}/results.csv").is_file()
                for stage in ("baseline", "main")
            ):
                print("YOLO history unavailable")
                return
            api["yolo_figure"](self.runs, self.work)
            from IPython.display import Image, display

            display(Image(filename=str(self.work / "yolo_train_val_loss.png")))
            return
        paths = {
            stage: self.runs / f"{family}_{stage}/history.json"
            for stage in ("baseline", "main")
        }
        if not all(path.is_file() for path in paths.values()):
            print("History unavailable:", family)
            return
        fig, axes = plt.subplots(
            1, 2, figsize=(13, 4.5), sharey=True, layout="constrained"
        )
        for ax, stage in zip(axes, ("baseline", "main")):
            history = sorted(read(paths[stage]), key=lambda h: h["epoch"])
            for key, label, color in [
                ("train_loss", "Train loss", "#2563b6"),
                ("val_loss", "Val loss", "#dc6825"),
            ]:
                points = [
                    (h["epoch"] + 1, h[key]) for h in history if h.get(key) is not None
                ]
                if points:
                    ax.plot(*zip(*points), marker="o", ms=4, color=color, label=label)
            ax.set(
                title="Бейзлайн" if stage == "baseline" else "Основной прогон",
                xlabel="Эпоха",
                ylabel="CosineEmbeddingLoss",
            )
            ax.set_ylim(bottom=0)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.25)
            ax.legend()
        fig.suptitle(
            "Подписи — train и validation loss"
            if family == "signature"
            else "Печати — train и validation loss",
            fontsize=14,
        )
        from IPython.display import Image, display

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        display(Image(data=buffer.getvalue()))

    def saved_figure(self, name):
        """Explicitly historical images from the source notebooks, embedded as PNG."""
        from IPython.display import Image, display

        display(Image(filename=str(self.assets / "figures" / name)))

    def prepare_experiments(self):
        """Viewing a suite never calls its mutation-capable prepare_suite."""
        manifest = self.experiment_runs / "suite.json"
        if manifest.is_file():
            binding = read(manifest)
            if Path(binding["output"]).resolve() != self.experiment_runs.resolve():
                raise ValueError("Unexpected experiment output path")
            if sha(binding["source_checkpoint"]) != binding["source_sha256"]:
                raise ValueError("Experiment source checkpoint changed")
            expected_source = self.original_runs / "signature_baseline/best.pt"
            if (
                Path(binding["source_checkpoint"]).resolve()
                != expected_source.resolve()
            ):
                raise ValueError("This suite was initialized from a different baseline")
            script = self.experiment_script(binding)
            if (
                sha(self.code / "pairs/signature/provenance.json")
                != binding["pair_provenance_sha256"]
            ):
                raise ValueError("Experiment pairs changed")
            if not self._completion("signature_baseline", self.original_runs):
                raise ValueError("Original source baseline is not completed")
            api = runpy.run_path(str(script))
            original_config = read(self.code / "configs/training/signature_main.json")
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
                raise ValueError("Experiment configs differ from the recorded protocol")
            print("Source baseline:", binding["source_checkpoint"])
        else:
            print("Suite not found:", manifest)
        self.suite = SuiteReview(self, manifest)
        return self.suite

    def experiment_script(self, binding=None):
        path = self.assets / "hw3_signature_experiments.py"
        if binding is None or sha(path) == binding["script_sha256"]:
            return path
        content = path.read_bytes()
        lf = content.replace(b"\r\n", b"\n")
        variants = (lf, lf.replace(b"\n", b"\r\n"))
        exact = next(
            (
                v
                for v in variants
                if hashlib.sha256(v).hexdigest() == binding["script_sha256"]
            ),
            None,
        )
        if exact is None:
            raise ValueError("Experiment script differs from recorded version")
        path = self.work / "recorded_signature_experiments.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(exact)
        return path


class SuiteReview:
    def __init__(self, review, manifest):
        self.review, self.manifest = review, Path(manifest)

    def run(self, name):
        review = self.review
        if not review.train_enabled:
            if not self.manifest.is_file():
                print("No saved suite; training disabled:", name)
                return
            binding = read(self.manifest)
            if name not in binding["configs"]:
                raise ValueError(name)
            folder = Path(binding["output"]) / name
            try:
                self._validated(name, binding)
            except (ValueError, KeyError, OSError, IndexError) as error:
                print("Incomplete/unconfirmed:", name, "|", error)
                return
            print("Already complete:", name, "|", folder)
            return
        # Original worker and configs remain unchanged, including their SHA binding.
        binding = read(self.manifest) if self.manifest.is_file() else None
        api = runpy.run_path(str(review.experiment_script(binding)))
        if self.manifest.is_file():
            if Path(binding["data"]).resolve() != review.data.resolve():
                raise ValueError("Prepare the data at the path recorded by suite.json")
            code = Path(binding["code"]).resolve()
            if not code.is_relative_to(
                Path("/content").resolve()
            ) or code.is_relative_to(Path("/content/drive").resolve()):
                raise ValueError("Expected disposable experiment code below /content")
            # Continue only with the recorded code; never rewrite source or suite hashes.
            for filename, expected in binding["module_sha256"].items():
                if Path(filename).name != filename:
                    raise ValueError("Invalid module path")
                path = code / "mlsd_training" / filename
                if not path.is_file() or sha(path) != expected:
                    raise ValueError(
                        f"Recorded module differs or is missing: {path}. "
                        "Provide the exact source version recorded in suite.json; "
                        "no code or results were changed."
                    )
            if name not in binding["configs"]:
                raise ValueError(name)
            folder = Path(binding["output"]) / name
            if (folder / "training_complete.json").is_file():
                self._validated(name, binding)
            elif (folder / "last.pt").is_file():
                import torch

                resume_api = runpy.run_path(
                    str(review.assets / "hw3_resume_signature_experiments.py")
                )
                state = torch.load(
                    folder / "last.pt", map_location="cpu", weights_only=False
                )
                resume_api["_validate_checkpoint"](state, binding, name)
                if (
                    state["stale"] >= state["config"]["patience"]
                    or state["epoch"] + 1 >= state["config"]["epochs"]
                ):
                    raise ValueError("Stop condition met without marker")
                best = torch.load(
                    folder / "best.pt", map_location="cpu", weights_only=False
                )
                resume_api["_validate_checkpoint"](best, binding, name)
                if (
                    best["epoch"] > state["epoch"]
                    or best["best_key"] != state["best_key"]
                ):
                    raise ValueError("Best/last checkpoint mismatch")
                del state, best
            suite = api["SignatureSuite"](self.manifest)
        else:
            suite = api["prepare_suite"](
                review.code,
                review.data,
                review.original_runs / "signature_baseline/best.pt",
                review.experiment_runs,
            )
        suite.run(name)

    def _validated(self, name, binding):
        review = self.review
        folder = Path(binding["output"]) / name
        expected = binding["configs"][name]
        done, run, calibration = (
            read(folder / f)
            for f in ("training_complete.json", "run.json", "calibration.json")
        )
        digest = sha(folder / "best.pt")
        if (
            done["best_checkpoint_sha256"] != digest
            or calibration["checkpoint_sha256"] != digest
        ):
            raise ValueError("best.pt/completion/calibration mismatch")
        if done["config"] != expected or run["config"] != expected:
            raise ValueError("Experiment configuration mismatch")
        review._fingerprint(run["fingerprint"], "signature")
        if run["fingerprint"] != done["fingerprint"] or any(
            calibration.get(k) != v for k, v in run["fingerprint"].items()
        ):
            raise ValueError("Experiment fingerprint mismatch")
        if (
            expected["initialization"] == "checkpoint"
            and run.get("initialization_checkpoint_sha256") != binding["source_sha256"]
        ):
            raise ValueError("Experiment initialization mismatch")
        history = read(folder / "history.json")
        best = [h for h in history if h.get("improved")][-1]
        if best["validation"] != calibration["validation_metrics"]:
            raise ValueError("History/calibration mismatch")
        return history, best

    def summarize(self):
        import pandas as pd
        from IPython.display import display

        if not self.manifest.is_file():
            print("No saved experiment manifest")
            return None
        binding = read(self.manifest)
        rows = []
        for name in binding["configs"]:
            row = {"experiment": name}
            try:
                history, best = self._validated(name, binding)
                row.update(
                    status="Проверен",
                    best_epoch=best["epoch"] + 1,
                    TAR=best["validation"]["TAR"],
                    FAR=best["validation"]["FAR"],
                    errors_among_accepted=best["validation"]["false_accept_fraction"],
                    val_loss_at_best=best["val_loss"],
                    train_eval_at_best=best["train_eval_loss"],
                    minimum_val_loss=min(h["val_loss"] for h in history),
                )
            except (OSError, ValueError, KeyError, IndexError) as error:
                row["status"] = f"НЕ ПОДТВЕРЖДЁН: {error}"
            rows.append(row)
        table = pd.DataFrame(rows).set_index("experiment")
        display(table)
        return table

    def plot(self, name):
        import matplotlib.pyplot as plt

        if not self.manifest.is_file():
            print("Suite unavailable")
            return
        binding = read(self.manifest)
        try:
            history, _ = self._validated(name, binding)
        except (OSError, ValueError, KeyError, IndexError) as error:
            print("Unconfirmed experiment:", name, error)
            return
        fig, ax = plt.subplots(figsize=(8, 4))
        for key, title in [
            ("train_loss", "Train"),
            ("train_eval_loss", "Train (eval)"),
            ("val_loss", "Validation"),
        ]:
            ax.plot(
                [h["epoch"] + 1 for h in history],
                [h[key] for h in history],
                marker=".",
                label=title,
            )
        ax.set(title=name, xlabel="Epoch", ylabel="CosineEmbeddingLoss")
        ax.grid(alpha=0.25)
        ax.legend()
        from IPython.display import Image, display

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        display(Image(data=buffer.getvalue()))
