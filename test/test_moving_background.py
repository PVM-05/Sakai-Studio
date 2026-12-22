"""Phục hồi nền sau chữ chuyển động: lấy điểm ảnh thật, không mượn nhầm và giữ đúng thứ tự khung."""
import cv2
import numpy as np
import pytest

from src.core.tools.moving_background import FramePainter, MovingBackground, VideoPainter

H, W = 160, 320


def texture(width=W+120):
    rng = np.random.default_rng(3)
    small = rng.integers(40, 210, (H//8, width//8, 3), np.uint8)
    return cv2.resize(small, (width, H), interpolation=cv2.INTER_CUBIC)


def lettered(frame, x, y, text="CHU 88"):
    out, hole = frame.copy(), np.zeros(frame.shape[:2], np.uint8)
    cv2.putText(out, text, (x, y), 0, 1, (0, 0, 0), 6)
    cv2.putText(out, text, (x, y), 0, 1, (255, 255, 255), 2)
    cv2.rectangle(hole, (x-6, y-30), (x+125, y+12), 255, -1)
    return out, hole


def restore(items, painter):
    background = MovingBackground(painter)
    out = []
    for i, (frame, hole) in enumerate(items):
        out.extend(background.push(frame, hole, payload=i))
    out.extend(background.flush())
    assert [i for i, _ in out] == list(range(len(items)))
    return [frame for _, frame in out], background


def forbidden(*_):
    raise AssertionError("Không được vẽ bù khi nền thật đã lộ ra")


@pytest.mark.parametrize("pan", [0, 2])
def test_moving_text_is_replaced_by_real_pixels(pan):
    big = texture()
    truth = [big[:, i*pan:i*pan+W].copy() for i in range(32)]
    items = [lettered(f, 60, 40+3*i) for i, f in enumerate(truth)]
    result, background = restore(items, FramePainter(lambda image, hole: forbidden()))
    for clean, frame in zip(result, truth):
        assert np.abs(clean.astype(int)-frame).max() <= 10
    assert background.stats["real"] == background.stats["hidden"]


def test_missed_detection_is_not_used_as_background():
    frame, hole = lettered(texture(W), 60, 90)
    items = [(frame, np.zeros_like(hole))]*4 + [(frame, hole)]*4
    result, _ = restore(items, FramePainter(lambda image, mask: np.full_like(image, 7)))
    assert all((f[hole > 0] == 7).all() for f in result[4:])


def test_scene_cut_never_mixes_two_scenes():
    first, second = texture(W), 255-texture(W)[::-1]
    items = [(first, np.zeros((H, W), np.uint8))]*6 + [lettered(second, 60, 90)]*6
    result, _ = restore(items, FramePainter(lambda image, mask: np.full_like(image, 7)))
    hole = items[-1][1]
    assert all((f[hole > 0] == 7).all() for f in result[6:])


def test_video_painter_keeps_order_chunks_and_untouched_pixels():
    base = texture(W)
    items = [lettered(base, 60, 90) if 3 <= i < 80 else (base, np.zeros((H, W), np.uint8)) for i in range(90)]
    sizes = []

    def inpaint(images, masks):
        sizes.append(len(images))
        assert len(images) == len(masks) and any(m.any() for m in masks)
        assert images[0].shape[0] % 8 == 0 and images[0].shape[1] % 8 == 0
        return [np.full_like(image, 7) for image in images]

    background = MovingBackground(VideoPainter(inpaint, chunk=16, margin=4), lookahead=0)
    background.keys = type(background.keys)(maxlen=0)
    out = []
    for i, (frame, hole) in enumerate(items):
        background._limit = lambda *_: None
        out.extend(background.push(frame, hole, payload=i))
    out.extend(background.flush())
    assert [i for i, _ in out] == list(range(90))
    assert len(sizes) >= 5 and max(sizes) <= 24
    for (_, clean), (frame, hole) in zip(out, items):
        assert np.array_equal(clean[hole == 0], frame[hole == 0])
        assert (clean[hole > 0] == 7).all()


def test_video_painter_shrinks_after_running_out_of_memory():
    frame, hole = lettered(texture(W), 60, 90)
    areas = []

    def inpaint(images, masks):
        areas.append(images[0].shape[0]*images[0].shape[1])
        if len(areas) == 1:
            raise RuntimeError("CUDA out of memory")
        return images

    painter = VideoPainter(inpaint, area=60_000)
    painter.area = 60_000
    restore([(frame, hole)]*4, painter)
    assert len(areas) == 2 and areas[1] < areas[0]
