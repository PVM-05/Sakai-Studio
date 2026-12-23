"""Tự tải trọng số trên máy mới và phát hiện chữ khi không có PaddleOCR."""
import hashlib
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.core.tools import core_weights
from src.core.tools.core_weights import Weight, ensure_weight


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.delenv("SAKAI_TESTING", raising=False)
    data = b"trong so"*1000
    remote = tmp_path/"remote.bin"
    remote.write_bytes(data)
    weight = Weight(remote.as_uri(), len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(core_weights.WEIGHTS, "sttn-det/sttn.pth", weight)
    return data


def test_missing_weight_is_downloaded_once(source, tmp_path):
    target = tmp_path/"sttn-det"/"sttn.pth"
    assert ensure_weight(target) == str(target)
    assert target.read_bytes() == source
    with patch.object(core_weights, "_download", side_effect=AssertionError):
        ensure_weight(target)


def test_corrupt_download_leaves_no_file(source, tmp_path, monkeypatch):
    monkeypatch.setitem(core_weights.WEIGHTS, "sttn-det/sttn.pth",
                        core_weights.WEIGHTS["sttn-det/sttn.pth"]._replace(sha256="0"*64))
    target = tmp_path/"sttn-det"/"sttn.pth"
    with pytest.raises(RuntimeError, match="Không tải được mô hình sttn.pth"):
        ensure_weight(target)
    assert list(target.parent.iterdir()) == []


def test_unknown_file_is_left_alone(tmp_path):
    target = tmp_path/"rieng"/"model.pth"
    assert ensure_weight(target) == str(target)
    assert not target.parent.exists()


@pytest.mark.parametrize("mode", ["RAPID_OCR", "PP_OCRv5_SERVER"])
def test_text_is_found_without_paddle(mode, monkeypatch):
    pytest.importorskip("rapidocr_onnxruntime")
    from src.core.config import config
    from src.core.tools import subtitle_detect
    from src.core.tools.constant import SubtitleDetectMode
    monkeypatch.setattr(config.subtitleDetectMode, "value", SubtitleDetectMode(mode))
    monkeypatch.setattr(subtitle_detect.importlib.util, "find_spec", lambda name: None)
    frame = np.full((240, 640, 3), 90, np.uint8)
    cv2.putText(frame, "HELLO SUBTITLE", (120, 200), 0, 1.4, (255, 255, 255), 3)
    detector = subtitle_detect.SubtitleDetect.__new__(subtitle_detect.SubtitleDetect)
    polygons = detector._get_polygons_from_ocr(frame)
    assert len(polygons) == 1 and polygons[0][:, 1].min() > 140
    xmin, xmax, ymin, ymax = detector._get_coordinates_from_paddle(frame)[0]
    assert xmin < 140 and xmax > 450 and 140 < ymin < ymax < 230
