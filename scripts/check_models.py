#!/usr/bin/env python3
"""Validates model_manifest.json metadata, SHA-256 fields, and license approval status."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "App/Resources/Models/model_manifest.json"

REQUIRED_FIELDS = [
    "id", "name", "developer", "license", "licenseApproved", "version",
    "inputShape", "outputShape", "inputNormalization", "precision",
    "supportedHardware", "memoryRequirementMB", "sha256", "fileName", "testSummary"
]


def main() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"[FAIL] Missing manifest: {MANIFEST_PATH}")
        return 1

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list) or not records:
        print("[FAIL] model_manifest.json must be a non-empty JSON array.")
        return 1

    errors = []
    for idx, rec in enumerate(records):
        for field in REQUIRED_FIELDS:
            if field not in rec or rec[field] in (None, ""):
                errors.append(f"Record #{idx} missing required field '{field}'")

        if not rec.get("licenseApproved", False):
            errors.append(f"Record #{idx} ({rec.get('name')}) is not licenseApproved")

    if errors:
        print("[FAIL] Model manifest check failed:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"[PASS] Verified {len(records)} model manifest entries.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
