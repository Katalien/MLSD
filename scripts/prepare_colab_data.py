"""Verify, copy and extract an exported MLSD bundle to local session storage.

Pure standard-library Python; works locally as well as in Colab. Does not
mount Google Drive, access a network, create a split or start training.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(name):
    parts = PurePosixPath(name)
    if (
        parts.is_absolute()
        or ".." in parts.parts
        or "\\" in name
        or any(":" in part for part in parts.parts)
        or not parts.parts
    ):
        raise ValueError(f"Unsafe archive member: {name}")
    return parts


def extract_verified(archive_path, destination, descriptor):
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive members")
        for info in archive.infolist():
            safe_name(info.filename)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Symbolic links are not allowed")
        index_name = descriptor["index_path"]
        index = json.loads(archive.read(index_name))
        if set(names) != set(index) | {index_name}:
            raise ValueError("Archive file index mismatch")
        if len(index) != descriptor["indexed_files"]:
            raise ValueError("Archive file count mismatch")
        targets = {name: destination.joinpath(*safe_name(name).parts) for name in names}
        if any(path.exists() for path in targets.values()):
            raise FileExistsError("Archive extraction would overwrite a file")
        for name, target in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, target.open("xb") as stream:
                shutil.copyfileobj(source, stream)
            if name in index:
                expected = index[name]
                if (
                    target.stat().st_size != expected["bytes"]
                    or sha(target) != expected["sha256"]
                ):
                    raise ValueError(f"Extracted file checksum mismatch: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.archives.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(
            f"Choose a new output directory; refusing to overwrite {output}"
        )
    bundle = json.loads((source / "SHA256SUMS.json").read_text(encoding="utf-8"))
    if bundle["format_version"] != 1 or set(bundle["archives"]) != {
        "train.zip",
        "val.zip",
        "test.zip",
        "metadata.zip",
    }:
        raise ValueError("Unsupported bundle format")
    required = sum(item["bytes"] for item in bundle["archives"].values())
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < required * 2.2:
        raise OSError("Insufficient space for local archives and extracted files")
    # Copy to local storage before extracting, avoiding many tiny Drive reads.
    with tempfile.TemporaryDirectory(
        prefix="mlsd_archives_", dir=output.parent
    ) as temp:
        local = Path(temp)
        for name, descriptor in bundle["archives"].items():
            target = local / name
            shutil.copyfile(source / name, target)
            if (
                target.stat().st_size != descriptor["bytes"]
                or sha(target) != descriptor["sha256"]
            ):
                raise ValueError(f"Archive checksum mismatch: {name}")
            print(f"Verified local copy: {name}", flush=True)
        output.mkdir()
        for name, descriptor in bundle["archives"].items():
            extract_verified(local / name, output, descriptor)
            print(f"Extracted and verified: {name}", flush=True)
    yaml_path = output / "dataset.yaml"
    yaml_path.write_text(
        "path: "
        + json.dumps(output.as_posix())
        + "\n"
        + yaml_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    report = {
        "status": "passed",
        "archives_sha256": {
            name: item["sha256"] for name, item in bundle["archives"].items()
        },
        "dataset": bundle["dataset"],
        "output": str(output),
        "dataset_yaml_rewritten_with_absolute_root": True,
    }
    (output / "bundle_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Ready: {yaml_path}", flush=True)


if __name__ == "__main__":
    main()
