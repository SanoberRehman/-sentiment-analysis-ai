"""Integrity-checked (de)serialization for model artifacts.

`pickle.load` executes arbitrary code while unpickling, so loading a model file
that an attacker has swapped or poisoned is remote code execution (CWE-502). To
defend against tampered artifacts we record a SHA-256 for every file we write in
`models/manifest.json` and refuse to unpickle anything whose hash does not match
the trusted manifest.

This does not make pickle itself safe against a fully attacker-controlled
manifest+file pair; it ensures the files loaded are byte-for-byte the ones this
project produced. Only regenerate the manifest from artifacts you trust.
"""
import hashlib
import json
import os
import pickle

MANIFEST_NAME = "manifest.json"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_path(models_dir):
    return os.path.join(models_dir, MANIFEST_NAME)


def _load_manifest(models_dir):
    try:
        with open(_manifest_path(models_dir), "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def record_hash(models_dir, filename):
    """Update the manifest with the current hash of one artifact."""
    manifest = _load_manifest(models_dir)
    manifest[filename] = sha256_file(os.path.join(models_dir, filename))
    with open(_manifest_path(models_dir), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


def safe_pickle_dump(obj, models_dir, filename):
    """Pickle `obj` to models_dir/filename and record its hash in the manifest."""
    os.makedirs(models_dir, exist_ok=True)
    with open(os.path.join(models_dir, filename), "wb") as f:
        pickle.dump(obj, f)
    record_hash(models_dir, filename)


def safe_pickle_load(models_dir, filename):
    """Verify the artifact against the trusted manifest, then unpickle it."""
    manifest = _load_manifest(models_dir)
    expected = manifest.get(filename)
    if expected is None:
        raise RuntimeError(
            f"Refusing to load '{filename}': no trusted hash in {MANIFEST_NAME}. "
            f"Regenerate the manifest from trusted artifacts before loading."
        )
    actual = sha256_file(os.path.join(models_dir, filename))
    if actual != expected:
        raise RuntimeError(
            f"Refusing to load '{filename}': SHA-256 mismatch (possible tampering).\n"
            f"  expected {expected}\n  actual   {actual}"
        )
    with open(os.path.join(models_dir, filename), "rb") as f:
        return pickle.load(f)
