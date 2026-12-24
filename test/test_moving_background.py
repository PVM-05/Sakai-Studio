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
    restore([(frame, hole)]*4, painter)
    assert len(areas) == 3 and areas[2] == areas[1], "không thử lại cỡ vừa thiếu bộ nhớ"
    painter.fits = painter.fits[0], 0
    restore([(frame, hole)]*4, painter)
    assert areas[3] == areas[0], "thử lại cỡ đầy đủ sau một lúc"


def test_one_missed_line_next_to_an_erased_line_is_not_borrowed():
    """Hai dòng sát nhau: dòng trên đã rời đi, dòng dưới còn nguyên nhưng bị bỏ sót ở khung sau."""
    plain = texture(W)
    both, top = lettered(plain, 60, 70)
    both, bottom = lettered(both, 60, 108)
    only_bottom, _ = lettered(plain, 60, 108)
    hole, none = top | bottom, np.zeros((H, W), np.uint8)
    quads = [np.float32([[54, y-30], [185, y-30], [185, y+12], [54, y+12]]) for y in (70, 108)]
    background = MovingBackground(FramePainter(lambda image, mask: np.full_like(image, 130)))
    out = []
    for i in range(8):
        frame, mask, where = (both, hole, quads) if i < 4 else (only_bottom, none, [])
        out.extend(f for _, f in background.push(frame, mask, payload=i, quads=where))
    out.extend(f for _, f in background.flush())
    strokes = (np.abs(both.astype(int)-plain).max(axis=2) > 60) & (bottom > 0) & (top == 0)
    for clean in out[:4]:
        assert (np.abs(clean.astype(int)-both).max(axis=2)[strokes] > 25).mean() > .9


def test_video_painter_masks_lettering_that_is_only_blocked():
    """Khung bên cạnh còn chữ mờ thì mô hình không được dùng chữ đó làm mẫu."""
    seen = []

    def inpaint(images, masks):
        seen.extend(m.max() for m in masks)
        return images
    frame, hole = lettered(texture(W), 60, 90)
    background = MovingBackground(VideoPainter(inpaint))
    out = []
    for i in range(6):
        out.extend(background.push(frame, hole if i < 3 else np.zeros_like(hole), hole, i))
    out.extend(background.flush())
    assert seen == [255]*6
    assert all(np.array_equal(f, frame) for i, f in out if i >= 3)


def test_object_passing_over_the_text_is_hidden_from_the_video_model():
    """Con dấu đỏ đè lên chữ ở vài khung không được làm mẫu màu cho các khung còn lại."""
    page = np.full((H, W, 3), 190, np.uint8)
    text, hole = lettered(page, 60, 90)
    stamped, free = text.copy(), hole.copy()
    stamped[20:150, 40:130], free[20:150, 40:130] = (20, 20, 220), 0
    seen = []

    def inpaint(images, masks):
        seen.extend(zip(images, masks))
        return [np.full_like(image, 190) for image in images]

    items = [(text, hole)]*6 + [(stamped, free)]*3 + [(text, hole)]*6
    result, _ = restore(items, VideoPainter(inpaint, chunk=32, margin=4))
    assert len(seen) == 15
    for image, mask in seen[6:9]:
        red = image[..., 2].astype(int)-image[..., 0] > 100
        ys, xs = np.nonzero(red & (mask == 0))
        top, left = np.nonzero(seen[0][1])[0].min(), np.nonzero(seen[0][1])[1].min()
        bottom = np.nonzero(seen[0][1])[0].max()
        inner = (ys > top+4) & (ys < bottom-4) & (xs > left+4)
        assert red.any() and not inner.any()
    # Con dấu vẫn nguyên vẹn trong video xuất ra.
    assert all((frame[25:145, 45:125] == (20, 20, 220)).all() for frame in result[6:9])


def test_a_line_that_never_moves_is_given_to_the_painter_without_comparing_frames(monkeypatch):
    """Khung nào cũng bị chính dòng chữ đó che, nên so khớp chỉ tốn thời gian."""
    from src.core.tools import moving_background as mb
    looks = []
    monkeypatch.setattr(mb._View, "look", lambda self, other: looks.append(other.index))
    frame, hole = lettered(texture(W), 60, 90)
    restore([(frame, hole)]*8, FramePainter(lambda image, mask: image))
    assert not looks
    moved, other = lettered(texture(W), 60, 20)
    restore([(frame, hole)]*4+[(moved, other)]*4, FramePainter(lambda image, mask: image))
    assert looks, "dòng chữ rời đi thì phải thử lấy nền thật"


def test_strongest_channel_matches_numpy():
    from src.core.tools.moving_background import _peak
    image = np.random.default_rng(1).normal(size=(20, 30, 3)).astype(np.float32)
    assert np.array_equal(_peak(image), image.max(axis=2))
