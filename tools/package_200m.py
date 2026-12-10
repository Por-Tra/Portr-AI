"""Assemble the Windows 200M inference ZIP from local weights and an embedded runtime."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import torch


ROOT = Path(__file__).resolve().parents[1]
GITHUB_ASSET_LIMIT = 2**31
CODE = (
    "generer.py", "Lancer-Portr-AI.cmd", "LICENSE", "LICENCES-DONNEES.md",
    "inference/generate.py", "model/attention.py", "model/embedding.py",
    "model/gpt_model.py", "model/transformer_block.py",
    "tokenizer/normalization.py", "tokenizer/tokenizer.py",
)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def export_for_inference(source, destination):
    snapshot = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    keys = ("model_state_dict", "model_hparams", "tokenizer_fingerprint")
    export = {key: snapshot[key] for key in keys}
    selection = snapshot["selection"]
    export["selection"] = {key: selection[key] for key in ("criterion", "epoch", "step", "val_loss")}
    torch.save(export, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit-dir", type=Path, required=True, help="Kit directory containing runtime/python.exe.")
    args = parser.parse_args()
    inventory = json.loads((ROOT / "docs/model-200m.json").read_text(encoding="utf-8"))
    artifacts = ROOT / inventory["artifact_root"]
    kit = args.kit_dir.resolve()
    runtime = kit / "runtime"
    if not (runtime / "python.exe").is_file():
        parser.error("The kit directory must contain the embedded Windows runtime at runtime/python.exe.")

    for name in CODE:
        target = kit / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    shutil.copyfile(ROOT / "docs/kit-200m.md", kit / "README.md")

    weights = kit / "weights"
    weights.mkdir(exist_ok=True)
    for name in ("tokenizer", "base", "sft"):
        metadata = inventory[name]
        source = artifacts / (metadata.get("weights") or metadata["path"])
        if sha256(source) != metadata["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {source}")
        if name == "tokenizer":
            shutil.copyfile(source, weights / "bpe_model.json")
        else:
            export_for_inference(source, weights / f"{name}.pt")
        print(f"Prepared {name}", flush=True)

    name = f"Portr-AI-{inventory['version']}-Windows-x64.zip"
    archive = kit.parent / name
    partial = archive.with_suffix(".zip.part")
    ignored = {"Scripts", "bin", "__pycache__"}
    files = [*CODE, "README.md", "weights/base.pt", "weights/sft.pt", "weights/bpe_model.json"]
    files.extend(
        path.relative_to(kit).as_posix() for path in runtime.rglob("*")
        if path.is_file() and ignored.isdisjoint(path.relative_to(runtime).parts)
    )
    with ZipFile(partial, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
        for path in sorted(files):
            bundle.write(kit / path, f"{kit.name}/{path}")
    if partial.stat().st_size >= GITHUB_ASSET_LIMIT:
        raise ValueError(f"ZIP exceeds the GitHub asset limit: {partial.stat().st_size} bytes")
    partial.replace(archive)
    (kit.parent / "SHA256SUMS.txt").write_text(f"{sha256(archive)}  {name}\n", encoding="ascii")
    print(f"{archive}: {archive.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    main()
