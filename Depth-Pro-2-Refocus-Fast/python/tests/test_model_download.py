"""Check checksum rejection and atomic caching without downloading weights."""

import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model_setup import download
from model_setup.prepare_model import prepare_for_opencv
from setup_model import write_manifest


class ModelDownloadTests(unittest.TestCase):
    def test_verified_cache_is_reused_without_network(self):
        payload = b"tiny immutable model fixture"
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "models" / download.MODEL_FILENAME
            destination.parent.mkdir()
            destination.write_bytes(payload)
            with patch.dict(os.environ, DEPTH_REFOCUS_CACHE=temporary), \
                    patch.object(download, "MODEL_SHA256", hashlib.sha256(payload).hexdigest()), \
                    patch.object(download.urllib.request, "urlopen") as request:
                self.assertEqual(download.ensure_model(), destination.resolve())
                request.assert_not_called()

    def test_corrupt_download_does_not_replace_existing_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "models" / download.MODEL_FILENAME
            destination.parent.mkdir()
            destination.write_bytes(b"old damaged cache")
            with patch.dict(os.environ, DEPTH_REFOCUS_CACHE=temporary), \
                    patch.object(download.urllib.request, "urlopen", return_value=io.BytesIO(b"bad download")):
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    download.ensure_model()
            self.assertEqual(destination.read_bytes(), b"old damaged cache")
            self.assertEqual(list(destination.parent.glob("*.part")), [])

    def test_unknown_source_is_rejected_before_onnx_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "unknown.onnx"
            source.write_bytes(b"not the pinned model")
            with self.assertRaisesRegex(ValueError, "pinned FP32 Large"):
                prepare_for_opencv(source)
            self.assertEqual(list(source.parent.iterdir()), [source])

    def test_manifest_write_failure_preserves_working_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "model.yml"
            previous = b"working model manifest\n"
            manifest.write_bytes(previous)
            # Fail after FileStorage has opened its destination for writing.
            with patch("setup_model.cv.FileStorage") as storage:
                storage.return_value.isOpened.return_value = True
                storage.return_value.write.side_effect = OSError("simulated disk write failure")
                with self.assertRaisesRegex(OSError, "disk write failure"):
                    write_manifest(Path("prepared.onnx"), manifest)
                storage.return_value.release.assert_called_once()
            self.assertEqual(manifest.read_bytes(), previous)
            self.assertEqual(list(manifest.parent.iterdir()), [manifest])


if __name__ == "__main__":
    unittest.main()
