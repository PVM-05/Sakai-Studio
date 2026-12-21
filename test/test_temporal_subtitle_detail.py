"""Đo độ trung thực trên khung có sẵn nền đối chứng."""
import torch  # noqa: F401
import cv2
import numpy as np
import pytest

from src.ai_engines.inpaint.temporal_bg_restore import expose_true_background, _estimate_global_shift
from src.core.tools.inpaint_tools import apply_temporal_smoothing


def panning_sample():
    rng = np.random.default_rng(413)
    canvas = rng.integers(15, 235, size=(160, 352, 3), dtype=np.uint8)
    canvas = cv2.GaussianBlur(canvas, (5, 5), 0)
    for x in range(0, 352, 23):
        cv2.line(canvas, (x, 0), (x + 35, 159), (80, 140, 180), 2)
    mask = np.zeros((160, 320), np.uint8)
    cv2.putText(mask, "SAKAI 2026", (68, 132), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2, cv2.LINE_AA)
    truth = [canvas[:, i:i+320].copy() for i in range(0, 28, 4)]
    frames = [f.copy() for f in truth]
    for f in frames:
        f[mask > 0] = 245
    return truth, frames, cv2.dilate((mask > 0).astype(np.float32), np.ones((3, 3), np.uint8))


@pytest.mark.parametrize("shared", [True, False])
def test_pan_exposes_background_behind_fixed_subtitle(shared):
    truth, frames, mask = panning_sample()
    restored, residual, ratio = expose_true_background(frames, mask if shared else [mask] * len(frames))
    assert ratio > 0.25
    recovered = (mask > 0) & (residual[3] == 0)
    assert recovered.any()
    assert cv2.absdiff(restored[3], truth[3])[recovered].mean() < 5
    assert np.array_equal(restored[3][mask == 0], frames[3][mask == 0])


def test_phase_correlation_does_not_mutate_cached_frames():
    a = np.random.default_rng(42).normal(size=(96, 160)).astype(np.float32)
    b = np.roll(a, 3, axis=1)
    before = a.copy(), b.copy()
    _estimate_global_shift(a, b)
    assert np.array_equal(a, before[0]) and np.array_equal(b, before[1])


def test_moving_object_behind_subtitle_not_averaged_into_ghost():
    frames = [np.full((60, 90, 3), 100, np.uint8) for _ in range(3)]
    mask = np.zeros((60, 90), np.float32)
    mask[20:40, 35:55] = 1
    for frame, value in zip(frames, (10, 255, 190)):
        frame[mask > 0] = value
    result, residual, ratio = expose_true_background(frames, [mask*0, mask, mask*0])
    assert ratio == 0
    assert np.array_equal(residual[1], mask)
    assert np.array_equal(result[1], frames[1])


def test_clean_donors_not_crowded_out_by_same_subtitle():
    bg = np.full((56, 96, 3), 110, np.uint8)
    mask = np.zeros(bg.shape[:2], np.float32)
    mask[30:40, 30:60] = 1
    sub = bg.copy()
    sub[mask > 0] = 255
    frames = [sub]*11 + [bg]*2
    restored, residual, _ = expose_true_background(frames, [mask]*11 + [mask*0]*2)
    assert np.array_equal(restored[0], bg)
    assert not residual[0].any()


def test_temporal_filter_preserves_clean_frame_and_true_motion():
    orig = [np.full((64, 96, 3), 105, np.uint8) for _ in range(3)]
    mask = np.zeros((64, 96), np.uint8)
    mask[20:40, 25:75] = 255
    output = [f.copy() for f in orig]
    output[1][mask > 0] = 125
    output[1][21:26, 31:40] = 245
    smooth = apply_temporal_smoothing(orig, output, [mask*0, mask, mask])
    assert np.array_equal(smooth[0], output[0])
    assert 105 < smooth[1][32, 45, 0] < 125
    assert smooth[1][22, 32, 0] == 245
    assert smooth[2][22, 32, 0] == 105


def test_static_mask_smoothing_does_not_ghost_moving_edges():
    orig = [np.full((64, 96, 3), 100, np.uint8) for _ in range(3)]
    output = [f.copy() for f in orig]
    output[1][21:26, 31:40] = 245
    mask = np.zeros((64, 96), np.float32)
    mask[20:40, 25:75] = 1
    smooth = apply_temporal_smoothing(orig, output, mask)
    assert all(np.array_equal(a, b) for a, b in zip(output, smooth))


@pytest.mark.parametrize("dilate", [1, 5, 9])
def test_poisson_never_reintroduces_text_over_exact_detail(dilate):
    from src.core.tools.inpaint_tools import blend_inpaint
    truth, frames, mask = panning_sample()
    mask = cv2.dilate(mask, np.ones((dilate, dilate), np.uint8))
    out = blend_inpaint(frames[3], truth[3], mask, method="poisson")
    error = cv2.absdiff(out, truth[3])
    assert error[mask > 0].mean() < 2
    assert error[mask == 0].max() == 0


def test_restore_rejects_color_cut_with_same_luminance():
    # Hai cảnh cùng độ sáng nhưng khác hẳn màu.
    bg = np.full((72, 120, 3), (0, 0, 200), np.uint8)
    other = np.full_like(bg, (0, 102, 0))
    mask = np.zeros(bg.shape[:2], np.float32)
    mask[40:50, 20:100] = 1
    bg[mask > 0] = 255
    _, residual, ratio = expose_true_background([other, bg, other], [mask*0, mask, mask*0])
    assert ratio == 0
    assert np.array_equal(residual[1], mask)


def test_postprocessing_keeps_pixels_already_recovered_by_motion():
    from src.ai_engines.inpaint.temporal_bg_restore import preserve_recovered_pixels
    original = np.zeros((40, 60, 1), np.float32)
    original[10:30, 10:50] = 1
    residual = original[..., 0].copy()
    residual[:, :30] = 0
    background = np.full((40, 60, 3), 125, np.uint8)
    output = np.full_like(background, 85)
    preserve_recovered_pixels(output, background, original, residual)
    assert np.all(output[10:30, 10:30] == 125)
    assert np.all(output[:, 30:] == 85)
    assert np.all(output[:, :10] == 85)


def test_low_contrast_moving_stroke_does_not_leave_a_trail():
    bg = np.full((64,96,3),100,np.uint8)
    mask = np.zeros(bg.shape[:2],np.uint8)
    mask[18:45,20:80] = 255
    clean = [bg.copy() for _ in range(3)]
    for i,frame in enumerate(clean):
        frame[21:38,32+i*8:37+i*8] = 117
    result = apply_temporal_smoothing([bg]*3,clean,mask)
    for expected,actual in zip(clean,result):
        np.testing.assert_array_equal(actual,expected)
