# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check that rest-contact input verification fails closed."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments.lido.bench.rest_contact_inputs import verify_inventory, verify_origins


class TestRestContactInputs(unittest.TestCase):
    """Exercise anchored inventories with small synthetic files."""

    def setUp(self):
        """Create a separate synthetic inventory for each test."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.payload = self.root / "input.json"
        self.payload.write_text('{"value": 1}\n')
        self.entry = {
            "path": "input.json",
            "bytes": self.payload.stat().st_size,
            "sha256": hashlib.sha256(self.payload.read_bytes()).hexdigest(),
        }
        self.manifest = self.root / "MANIFEST.json"
        self.manifest.write_text(json.dumps({"files": [self.entry]}))
        self.anchor = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        (self.root / "SHA256SUMS").write_text(f"{self.anchor}  MANIFEST.json\n{self.entry['sha256']}  input.json\n")

    def test_intact_inventory(self):
        """Accept each exact file and its externally anchored manifest."""
        self.assertEqual(verify_inventory(self.root, expected_manifest_sha256=self.anchor), [])

    def test_changed_payload(self):
        """Reject changed bytes even when the filename remains unchanged."""
        self.payload.write_text('{"value": 2}\n')
        self.assertTrue(verify_inventory(self.root, expected_manifest_sha256=self.anchor))

    def test_replaced_manifest(self):
        """Reject a self-consistent replacement without the external anchor."""
        self.manifest.write_text('{"files": []}')
        replacement = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        (self.root / "SHA256SUMS").write_text(f"{replacement}  MANIFEST.json\n")
        errors = verify_inventory(self.root, expected_manifest_sha256=self.anchor)
        self.assertIn("manifest_sha256_mismatch", errors)

    def test_missing_input(self):
        """Keep a missing input visible as a verification error."""
        self.payload.unlink()
        self.assertTrue(verify_inventory(self.root, expected_manifest_sha256=self.anchor))

    def test_missing_checksum_row(self):
        """Require the checksum file to cover the full inventory."""
        (self.root / "SHA256SUMS").write_text(f"{self.anchor}  MANIFEST.json\n")
        self.assertTrue(verify_inventory(self.root, expected_manifest_sha256=self.anchor))

    def test_origins_distinguish_solver_from_inputs(self):
        """Allow solver work while rejecting changes to frozen source inputs."""
        entry = {"source": "input.json", "sha256": self.entry["sha256"]}
        self.payload.write_text("changed")
        origins = {"files": [{**entry, "role": "baseline_solver_source"}]}
        self.assertEqual(verify_origins(self.root, origins), [])
        origins["files"][0]["role"] = "frozen_input"
        self.assertTrue(verify_origins(self.root, origins))


if __name__ == "__main__":
    unittest.main()
