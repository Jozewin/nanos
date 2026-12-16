import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("install_model.py")
spec = importlib.util.spec_from_file_location("nanos_install_model", SCRIPT)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)

class InstallModelTests(unittest.TestCase):
    def test_import_verifies_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.gguf"
            source.write_bytes(b"GGUFsample-model")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with patch.object(installer, "VALID_SHA256", {digest}), patch.object(sys, "argv", ["install_model.py", "--from-file", str(source), "--model-dir", str(root / "models")]):
                self.assertEqual(installer.main(), 0)
                self.assertEqual(installer.main(), 0)
                self.assertEqual((root / "models" / installer.FILE_NAME).read_bytes(), source.read_bytes())
    def test_fast_profile_imports_and_verifies(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "fast.gguf"
            source.write_bytes(b"GGUFfast-model")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with patch.object(installer, "FAST_VALID_SHA256", {digest}), patch.object(sys, "argv", ["install_model.py", "--fast", "--from-file", str(source), "--model-dir", str(root / "models")]):
                self.assertEqual(installer.main(), 0)
                self.assertEqual((root / "models" / installer.FAST_FILE_NAME).read_bytes(), source.read_bytes())

    def test_invalid_copy_is_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "invalid.gguf"
            source.write_bytes(b"not a gguf")
            with patch.object(sys, "argv", ["install_model.py", "--from-file", str(source), "--model-dir", str(root / "models")]):
                with self.assertRaises(ValueError):
                    installer.main()
            self.assertEqual(list((root / "models").iterdir()), [])

if __name__ == "__main__":
    unittest.main()
