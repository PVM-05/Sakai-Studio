# EN: Hides the differences between PaddleOCR versions 2 and 3.
# VI: Che đi khác biệt giữa PaddleOCR phiên bản 2 và 3.
"""PaddleOCR 2.x/3.x compatibility helpers.

PaddleOCR 3.0 removed ``use_gpu``/``show_log``/``use_angle_cls`` from the
constructor (device selection moved to ``device=``, angle classification
to ``use_textline_orientation=``) and replaced the 2.x
``.ocr(img, cls=...)`` nested-list result with ``.predict(img)``
returning dict-like result objects keyed by ``rec_polys``/``rec_scores``.
PaddleOCR 3.7 defaults to PP-OCRv6, which keeps that result contract and
adds documented ``rec_boxes`` rectangular boxes. requirements.txt caps
PaddleOCR to the tested 3.x major range, but a pre-existing 2.x install
must keep working, so every PaddleOCR call site goes through these two
helpers instead of touching the API directly.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

Box = Tuple[int, int, int, int]


def _repair_closed_logging_streams() -> None:
    """Khôi phục hoặc gỡ các StreamHandler đang trỏ vào luồng đã đóng sau redirect stdout/stderr."""
    import sys

    fallback_stream = sys.__stderr__ if (sys.__stderr__ and not getattr(sys.__stderr__, "closed", False)) else None
    all_loggers = [logging.getLogger()]
    manager = getattr(logging.Logger, "manager", None)
    if manager is not None and isinstance(getattr(manager, "loggerDict", None), dict):
        for lg in list(manager.loggerDict.values()):
            if isinstance(lg, logging.Logger):
                all_loggers.append(lg)

    for lg in all_loggers:
        for handler in list(getattr(lg, "handlers", [])):
            stream = getattr(handler, "stream", None)
            if stream is not None and getattr(stream, "closed", False):
                if fallback_stream is not None and hasattr(handler, "setStream"):
                    try:
                        handler.setStream(fallback_stream)
                        continue
                    except Exception:
                        pass
                try:
                    lg.removeHandler(handler)
                except Exception:
                    pass


def build_paddleocr(lang: str, device: str, **extra):
    """Construct a PaddleOCR instance on either major version.

    Tries the 3.x constructor first (matching the requirements pin),
    falls back to the 2.x keyword set on TypeError. Unknown ``extra``
    kwargs raise TypeError from both attempts so callers can detect
    unsupported variants (e.g. the VL model selector).
    """
    from paddleocr import PaddleOCR

    paddle_version = "unknown"
    try:
        import paddleocr as _poc
        paddle_version = getattr(_poc, "__version__", "unknown")
    except Exception:
        pass

    use_cuda = "cuda" in device or "gpu" in device
    
    import os
    from contextlib import redirect_stdout, redirect_stderr
    import warnings

    try:
        with open(os.devnull, 'w') as devnull:
            with redirect_stdout(devnull), redirect_stderr(devnull), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    model = PaddleOCR(
                        lang=lang,
                        device="gpu" if use_cuda else "cpu",
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False,
                        use_textline_orientation=False,
                        **extra,
                    )
                    is_v3 = True
                except (TypeError, ValueError):
                    model = PaddleOCR(
                        lang=lang,
                        use_angle_cls=False,
                        use_gpu=use_cuda,
                        **extra,
                    )
                    is_v3 = False
    finally:
        _repair_closed_logging_streams()

    if is_v3:
        logger.info(f"PaddleOCR {paddle_version} loaded (3.x API, lang={lang})")
    else:
        logger.info(f"PaddleOCR {paddle_version} loaded (2.x API, lang={lang})")
        
    return model


def build_paddle_text_detector(
    device: str,
    model_dir: str | None = None,
    model_name: str | None = None,
):
    """Khởi tạo bộ phát hiện vị trí chữ nhẹ (chỉ det, không nạp mô hình nhận diện ký tự)."""
    use_cuda = "cuda" in device or "gpu" in device
    target_device = "gpu" if use_cuda else "cpu"

    import os
    from contextlib import redirect_stdout, redirect_stderr
    import warnings

    try:
        from paddleocr import TextDetection
        with open(os.devnull, 'w') as devnull:
            with redirect_stdout(devnull), redirect_stderr(devnull), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kwargs = {"device": target_device}
                if model_dir:
                    kwargs["model_dir"] = model_dir
                if model_name:
                    kwargs["model_name"] = model_name
                try:
                    return TextDetection(**kwargs)
                except (TypeError, ValueError):
                    kwargs.pop("model_name", None)
                    return TextDetection(**kwargs)
    except Exception as exc:
        logger.warning(f"Không thể khởi tạo TextDetection, chuyển về build_paddleocr dự phòng: {exc}")
    finally:
        _repair_closed_logging_streams()

    extra = {}
    if model_dir:
        extra["text_detection_model_dir"] = model_dir
    return build_paddleocr(lang="ch", device=target_device, **extra)


def extract_paddle_det_polygons(
    model,
    frame: np.ndarray,
    threshold: float = 0.3,
) -> List[np.ndarray]:
    """Chạy phát hiện vị trí chữ và trả về danh sách đa giác int32 dạng (N, 2)."""
    if hasattr(model, "predict"):
        polys_out: List[np.ndarray] = []
        results = model.predict(frame)
        has_det_payload = False
        for res in results or []:
            data = _result_payload(res)
            if not isinstance(data, dict):
                continue
            data = data.get("res", data)
            polys = data.get("dt_polys")
            if polys is None:
                polys = data.get("rec_polys")
            if polys is None:
                continue
            has_det_payload = True
            scores = data.get("dt_scores")
            if scores is None:
                scores = data.get("rec_scores")
            if scores is None:
                scores = []
            for idx, poly in enumerate(polys):
                try:
                    score = float(scores[idx]) if idx < len(scores) else 1.0
                except (TypeError, ValueError):
                    score = 1.0
                if score < threshold:
                    continue
                try:
                    pts = np.asarray(poly, dtype=np.float32)
                except (TypeError, ValueError):
                    continue
                if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] >= 2:
                    polys_out.append(pts[:, :2].round().astype(np.int32))
        if has_det_payload:
            return polys_out

    boxes = extract_paddle_boxes(model, frame, threshold=threshold)
    return [
        np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
        for (x1, y1, x2, y2) in boxes
    ]


def extract_paddle_det_polygons_batch(
    model,
    frames: List[np.ndarray],
    threshold: float = 0.3,
    batch_size: int = 16,
) -> List[List[np.ndarray]]:
    """Phát hiện đa giác chữ theo lô khung hình để tận dụng GPU, tự động dự phòng tuần tự nếu không hỗ trợ."""
    if not frames:
        return []
    if len(frames) == 1 or not hasattr(model, "predict"):
        return [extract_paddle_det_polygons(model, f, threshold=threshold) for f in frames]
    out: List[List[np.ndarray]] = []
    for start in range(0, len(frames), max(1, int(batch_size))):
        chunk = frames[start:start + max(1, int(batch_size))]
        try:
            results = list(model.predict(chunk, batch_size=len(chunk)) or [])
        except TypeError:
            results = None
        if results is None or len(results) != len(chunk):
            for f in chunk:
                out.append(extract_paddle_det_polygons(model, f, threshold=threshold))
            continue
        for res in results:
            polys_out: List[np.ndarray] = []
            data = _result_payload(res)
            if isinstance(data, dict):
                data = data.get("res", data)
                polys = data.get("dt_polys")
                if polys is None:
                    polys = data.get("rec_polys")
                scores = data.get("dt_scores")
                if scores is None:
                    scores = data.get("rec_scores")
                scores = scores or []
                for idx, poly in enumerate(polys or []):
                    try:
                        score = float(scores[idx]) if idx < len(scores) else 1.0
                    except (TypeError, ValueError):
                        score = 1.0
                    if score < threshold:
                        continue
                    try:
                        pts = np.asarray(poly, dtype=np.float32)
                    except (TypeError, ValueError):
                        continue
                    if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] >= 2:
                        polys_out.append(pts[:, :2].round().astype(np.int32))
            out.append(polys_out)
    return out


def extract_paddle_boxes(model, frame: np.ndarray,
                         threshold: float) -> List[Box]:
    """Run det+rec on ``frame`` and return axis-aligned boxes for lines
    scoring at or above ``threshold``, on either major version."""
    if hasattr(model, "predict"):
        return _extract_v3(model, frame, threshold)
    return _extract_v2(model, frame, threshold)


def extract_paddle_text(model, frame: np.ndarray, threshold: float = 0.0) -> List[Tuple[list, str, float]]:
    """Run det+rec on ``frame`` and return (poly, text, score) on either major version."""
    if hasattr(model, "predict"):
        return _extract_text_v3(model, frame, threshold)
    return _extract_text_v2(model, frame, threshold)


def _extract_v3(model, frame: np.ndarray, threshold: float) -> List[Box]:
    boxes: List[Box] = []
    results = model.predict(frame)
    for res in results or []:
        data = _result_payload(res)
        if not isinstance(data, dict):
            continue
        # Some PaddleX releases nest the payload under a "res" key.
        data = data.get("res", data)
        polys = data.get("rec_polys")
        if polys is None:
            polys = data.get("dt_polys")
        scores = data.get("rec_scores")
        if scores is None:
            scores = []
        if polys is None:
            rec_boxes = data.get("rec_boxes")
            if rec_boxes is not None:
                boxes.extend(_rects_to_boxes(rec_boxes, scores, threshold))
            continue
        for idx, poly in enumerate(polys):
            try:
                score = float(scores[idx]) if idx < len(scores) else 1.0
            except (TypeError, ValueError):
                score = 1.0
            if score < threshold:
                continue
            try:
                pts = np.array(poly, dtype=np.float32)
            except (TypeError, ValueError):
                continue
            if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 2:
                continue
            x1, y1 = pts[:, 0].min(), pts[:, 1].min()
            x2, y2 = pts[:, 0].max(), pts[:, 1].max()
            if x2 > x1 and y2 > y1:
                boxes.append((int(x1), int(y1), int(x2), int(y2)))
    return boxes


def _result_payload(result):
    if isinstance(result, dict):
        return result
    data = getattr(result, "json", None)
    if callable(data):
        try:
            data = data()
        except TypeError:
            return None
    return data


def _rects_to_boxes(rects, scores, threshold: float) -> List[Box]:
    boxes: List[Box] = []
    for idx, rect in enumerate(rects):
        try:
            score = float(scores[idx]) if idx < len(scores) else 1.0
        except (TypeError, ValueError):
            score = 1.0
        if score < threshold:
            continue
        try:
            vals = np.array(rect, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            continue
        if vals.size < 4:
            continue
        x1, y1, x2, y2 = vals[:4]
        if x2 > x1 and y2 > y1:
            boxes.append((int(x1), int(y1), int(x2), int(y2)))
    return boxes


def _extract_v2(model, frame: np.ndarray, threshold: float) -> List[Box]:
    boxes: List[Box] = []
    try:
        results = model.ocr(frame, cls=False)
    except TypeError:
        results = model.ocr(frame)
    if results and results[0]:
        for line in results[0]:
            if line[1][1] >= threshold:
                pts = np.array(line[0], dtype=np.int32)
                x1, y1 = pts.min(axis=0)
                x2, y2 = pts.max(axis=0)
                boxes.append((int(x1), int(y1), int(x2), int(y2)))
    return boxes


def _extract_text_v3(model, frame: np.ndarray, threshold: float) -> List[Tuple[list, str, float]]:
    results: List[Tuple[list, str, float]] = []
    preds = model.predict(frame)
    for res in preds or []:
        data = _result_payload(res)
        if not isinstance(data, dict):
            continue
        data = data.get("res", data)
        polys = data.get("rec_polys")
        if polys is None or len(polys) == 0:
            polys = data.get("dt_polys")
        if polys is None:
            continue
        scores = data.get("rec_scores")
        scores = [] if scores is None else scores
        texts = data.get("rec_texts")
        if texts is None:
            texts = data.get("rec_text")
        if isinstance(texts, str):
            texts = [texts]
        elif texts is None:
            texts = []
        
        for idx, poly in enumerate(polys):
            try:
                score = float(scores[idx]) if idx < len(scores) else 1.0
            except (TypeError, ValueError):
                score = 1.0
            if score < threshold:
                continue
            txt = str(texts[idx]) if idx < len(texts) else ""
            results.append((poly, txt, score))
    return results


def _extract_text_v2(model, frame: np.ndarray, threshold: float) -> List[Tuple[list, str, float]]:
    results: List[Tuple[list, str, float]] = []
    try:
        preds = model.ocr(frame, cls=False)
    except TypeError:
        preds = model.ocr(frame)
    if preds and preds[0]:
        for line in preds[0]:
            if len(line) == 2:
                poly = line[0]
                txt = line[1][0] if isinstance(line[1], (list, tuple)) and len(line[1]) > 0 else ""
                score = float(line[1][1]) if isinstance(line[1], (list, tuple)) and len(line[1]) > 1 else 1.0
                if score >= threshold:
                    results.append((poly, txt, score))
    return results
