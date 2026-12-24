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
    pytest.importorskip("rapidocr")
    from src.core.config import config
    from src.core.tools import subtitle_detect
    from src.core.tools.constant import SubtitleDetectMode
    monkeypatch.setattr(config.subtitleDetectMode, "value", SubtitleDetectMode(mode))
    monkeypatch.setattr(subtitle_detect.importlib.util, "find_spec", lambda name: None)
    frame = np.full((240, 640, 3), 90, np.uint8)
    cv2.putText(frame, "HELLO SUBTITLE", (120, 200), 0, 1.4, (255, 255, 255), 3)
    detector = subtitle_detect.SubtitleDetect.__new__(subtitle_detect.SubtitleDetect)
    polygons = detector._get_polygons_from_ocr(frame)
    # Bản tìm vùng chữ lớn hơn tách hai từ thành hai khung, miễn là cả dòng được phủ.
    assert len(polygons) in (1, 2) and all(p[:, 1].min() > 140 for p in polygons)
    found = np.array(detector._get_coordinates_from_paddle(frame))
    xmin, xmax, ymin, ymax = found[:, 0].min(), found[:, 1].max(), found[:, 2].min(), found[:, 3].max()
    assert xmin < 140 and xmax > 450 and 140 < ymin < ymax < 230


def test_running_out_of_memory_reads_the_frame_with_the_spare_reader(monkeypatch):
    from src.ai_engines import text_reader
    from src.core.tools import subtitle_detect

    class Full:
        def predict(self, frame):
            raise MemoryError("Unable to allocate")

    class Spare:
        def __init__(self, recognize=True):
            pass

        def __call__(self, frame):
            return [[[[1, 1], [9, 1], [9, 5], [1, 5]]]], None

    monkeypatch.setattr(text_reader, "ListReader", Spare)
    detector = subtitle_detect.SubtitleDetect.__new__(subtitle_detect.SubtitleDetect)
    detector.__dict__["text_detector"] = Full()
    polygons = detector._get_polygons_from_ocr(np.zeros((20, 20, 3), np.uint8))
    assert [p.tolist() for p in polygons] == [[[1, 1], [9, 1], [9, 5], [1, 5]]]
