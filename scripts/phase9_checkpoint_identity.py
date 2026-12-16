"""Verify the local study checkpoints directly against the publishers' pinned file digests."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def file_digest(path, kind, size):
    if kind == "git_blob_sha1":
        digest = hashlib.sha1(f"blob {size}\0".encode())
    elif kind == "lfs_sha256":
        digest = hashlib.sha256()
    else:
        raise ValueError(kind)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    record = json.loads((ROOT / "configs/phase9_checkpoint_files.json").read_text())
    instrument = json.loads((ROOT / "configs/phase4.json").read_text())["models"]
    checked = {}
    for key, published in record["models"].items():
        folder, revision = instrument[key]
        directory = ROOT / ".local/models" / folder
        assert revision == published["revision"], key
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        shards = set(index["weight_map"].values())
        assert shards == {name for name in published["files"] if name.endswith(".safetensors")}
        files = {}
        for name, entry in published["files"].items():
            path = directory / name
            metadata = (directory / ".cache/huggingface/download" / (name + ".metadata")).read_text().splitlines()
            size = path.stat().st_size
            assert metadata[:2] == [revision, entry["digest"]] and size == entry["bytes"], (key, name)
            assert file_digest(path, entry["kind"], size) == entry["digest"], (key, name)
            files[name] = entry["digest"]
        local_config = json.loads((directory / "config.json").read_text())
        checked[key] = {
            "publisher": published["publisher"], "revision": revision, "url": published["url"],
            "config_model_type": local_config["model_type"], "weight_shards": len(shards),
            "verified_file_count": len(files), "verified_bytes": sum(e["bytes"] for e in published["files"].values()),
            "verified_digests": files,
        }
        print("Verified", published["publisher"], revision, len(files), "files", flush=True)
    result = {"models": checked, "protocol_label_correction": "plan/Phase_9_Checkpoint_Corrigendum.md"}
    path = ROOT / "results/ada_associations_v9/checkpoint_identity.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
