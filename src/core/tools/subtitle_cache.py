# EN: Stores detection results on disk, so running the same video again skips the slow OCR
# step.
# VI: Lưu kết quả tìm chữ xuống đĩa, để chạy lại cùng video thì bỏ qua bước OCR chậm.
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

_DEFAULT_CACHE_DIR = os.path.join(tempfile.gettempdir(), "sakai_studio_sub_cache")


def _normalize_sub_areas(sub_areas) -> list:
    if not sub_areas:
        return []
    norm = []
    for area in sub_areas:
        if area is None:
            continue
        if isinstance(area, (tuple, list)) and len(area) >= 4:
            norm.append([round(float(v), 5) for v in area[:4]])
    return sorted(norm)


def build_subtitle_cache_key(
    video_path: str,
    sub_areas,
    detect_mode: str,
    mask_type: str,
    ocr_mode: str,
    ab_sections=None,
    tolerance=(),
    language="auto",
    filtering="balanced",
) -> Optional[str]:
    """Tạo khóa băm duy nhất theo tệp video, vùng chọn, phân đoạn A-B và cấu hình quét chữ."""
    if not video_path or not os.path.exists(video_path):
        return None
    try:
        st = os.stat(video_path)
    except OSError:
        return None

    norm_ab = []
    if ab_sections:
        for sec in ab_sections:
            if isinstance(sec, range):
                norm_ab.append([int(sec.start), int(sec.stop)])
            elif isinstance(sec, (tuple, list)) and len(sec) >= 2:
                norm_ab.append([int(sec[0]), int(sec[1])])

    payload = {
        "path": os.path.abspath(video_path),
        "size": int(st.st_size),
        "mtime_ns": int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))),
        "areas": _normalize_sub_areas(sub_areas),
        "ab_sections": norm_ab,
        "detect_mode": str(detect_mode),
        "mask_type": str(mask_type),
        "ocr_mode": str(ocr_mode),
        "language": language,
        "filtering": filtering,
        "tolerance": [int(v) for v in tolerance],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def _serialize_region(region: Any) -> Any:
    if isinstance(region, np.ndarray):
        return {"__poly__": region.astype(np.int32).tolist()}
    if isinstance(region, (tuple, list)):
        return [int(v) if isinstance(v, (int, np.integer)) else float(v) for v in region[:4]]
    return None


def _deserialize_region(item: Any) -> Any:
    if isinstance(item, dict) and "__poly__" in item:
        return np.asarray(item["__poly__"], dtype=np.int32)
    if isinstance(item, list) and len(item) >= 4:
        return tuple(int(round(float(v))) for v in item[:4])
    return None


def save_cached_subtitle_map(
    cache_key: str,
    sub_map: Dict[int, list],
    cache_dir: Optional[str] = None,
    max_files: int = 30,
) -> Optional[str]:
    """Lưu bản đồ phụ đề xuống đĩa an toàn bằng ghi đè nguyên tử và tự dọn tệp cũ."""
    if not cache_key or not sub_map:
        return None
    target_dir = cache_dir or _DEFAULT_CACHE_DIR
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, f"{cache_key}.json")

    serialized: Dict[str, list] = {}
    for k, regions in sub_map.items():
        if not regions:
            continue
        ser_list = []
        for r in regions:
            sr = _serialize_region(r)
            if sr is not None:
                ser_list.append(sr)
        if ser_list:
            serialized[str(int(k))] = ser_list

    if not serialized:
        return None

    tmp_fd, tmp_path = tempfile.mkstemp(prefix=f"{cache_key}_", suffix=".tmp", dir=target_dir)
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as fp:
            json.dump(serialized, fp, separators=(",", ":"))
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        return None

    # Dọn các tệp đệm cũ nhất nếu vượt quá giới hạn max_files
    if max_files > 0:
        try:
            json_files = sorted(
                Path(target_dir).glob("*.json"),
                key=lambda p: p.stat().st_mtime,
            )
            excess = len(json_files) - int(max_files)
            for old_p in json_files[:max(0, excess)]:
                if str(old_p) != target_path:
                    try:
                        old_p.unlink()
                    except OSError:
                        pass
        except Exception:
            pass
    return target_path


def load_cached_subtitle_map(
    cache_key: str,
    cache_dir: Optional[str] = None,
) -> Optional[Dict[int, list]]:
    """Nạp bản đồ phụ đề đã lưu trước đó từ đĩa, trả về None nếu chưa có hoặc lỗi."""
    if not cache_key:
        return None
    target_dir = cache_dir or _DEFAULT_CACHE_DIR
    target_path = os.path.join(target_dir, f"{cache_key}.json")
    if not os.path.isfile(target_path):
        return None
    try:
        with open(target_path, "r", encoding="utf-8") as fp:
            raw = json.load(fp)
        if not isinstance(raw, dict):
            return None
        restored: Dict[int, list] = {}
        for k_str, regions in raw.items():
            f_no = int(k_str)
            r_out = []
            for item in regions or []:
                dr = _deserialize_region(item)
                if dr is not None:
                    r_out.append(dr)
            if r_out:
                restored[f_no] = r_out
        return restored if restored else None
    except Exception:
        return None
