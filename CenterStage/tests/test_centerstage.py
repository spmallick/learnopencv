"""Offline tests for the zoom logic, model verification and camera cleanup."""

import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

import main


def face(nose, spacing):
    # Integer pixel locations are exact fractions of the 512 by 256 test image.
    points = [None] * 6
    points[2] = SimpleNamespace(x=nose / 512, y=0.5)
    points[4] = SimpleNamespace(x=0.25)
    points[5] = SimpleNamespace(x=(128 + spacing) / 512)
    return SimpleNamespace(keypoints=points)


class CenterStageTests(unittest.TestCase):
    def setUp(self):
        main.gb_zoom = 1.4
        self.frame = np.zeros((256, 512, 3), dtype=np.uint8)

    def tearDown(self):
        main.gb_zoom = 1.4
        main.model_bytes.cache_clear()

    def test_zoom_boundary_and_recovery(self):
        detector = Mock()
        for detections, expected in (
            ([face(200, 119)], 1.5),
            ([face(200, 120)], 1.4),
            ([face(200, 119)], 1.5),
            ([], 1.4),
        ):
            detector.detect.return_value = SimpleNamespace(detections=detections)
            output = main.frame_manipulate(self.frame, detector)
            self.assertEqual(output.shape, self.frame.shape)
            self.assertAlmostEqual(main.gb_zoom, expected)

    def test_multiple_faces_keep_the_original_center_and_zoom_rule(self):
        detector = Mock()
        detector.detect.return_value = SimpleNamespace(detections=[face(115, 90), face(302, 150)])
        with patch.object(main, "zoom_at") as zoom:
            main.frame_manipulate(self.frame, detector)
        self.assertEqual(zoom.call_args.kwargs, {"coord": [302, 128], "zoom_type": "transition"})

    def test_corrupt_cached_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, MEDIAPIPE_MODEL_DIR=folder):
            (Path(folder) / main.MODEL_NAME).write_bytes(b"invalid")
            with patch.object(main, "urlopen") as download:
                with self.assertRaisesRegex(ValueError, "checksum"):
                    main.model_bytes()
                download.assert_not_called()

    def test_end_of_capture_closes_the_input_and_output(self):
        capture = Mock()
        capture.read.return_value = (False, None)
        virtual = MagicMock()
        with (
            patch.object(main, "create_detector", return_value=nullcontext(Mock())),
            patch.object(main.cv2, "VideoCapture", return_value=capture),
            patch.object(main.pyvirtualcam, "Camera", return_value=virtual),
            patch.object(main, "VidStab"),
        ):
            main.main()
        capture.release.assert_called_once_with()
        virtual.__exit__.assert_called_once()
        virtual.__enter__.return_value.send.assert_not_called()

    def test_failed_open_releases_the_camera(self):
        capture = Mock()
        capture.isOpened.return_value = False
        with (
            patch.object(main, "create_detector", return_value=nullcontext(Mock())),
            patch.object(main.cv2, "VideoCapture", return_value=capture),
            patch.object(main.pyvirtualcam, "Camera") as output,
            patch.object(main, "VidStab"),
        ):
            with self.assertRaisesRegex(RuntimeError, "camera 0"):
                main.main()
        capture.release.assert_called_once_with()
        output.assert_not_called()
