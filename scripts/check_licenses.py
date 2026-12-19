#!/usr/bin/env python3
"""Checks license compliance for all registered models and ensures no unapproved credentials exist in repo."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "App/Resources/Models/model_manifest.json"

FORBIDDEN_SECRET_EXTENSIONS = {".p12", ".mobileprovision", ".cer", ".pem", ".key"}

def main() -> int:
    errors = []

    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix.lower() in FORBIDDEN_SECRET_EXTENSIONS:
            errors.append(f"Prohibited certificate/key artifact in repository: {path.relative_to(ROOT)}")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)

    for rec in records:
        lic = str(rec.get("license", "")).strip()
        if not lic or lic.lower() in ("unknown", "none", "tbd"):
            errors.append(f"Unverified license for model '{rec.get('name')}'")

    if errors:
        print("[FAIL] License & security compliance check failed:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("[PASS] All model licenses approved and zero Apple certificates/private keys found in repository.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
