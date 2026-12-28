# -*- coding: utf-8 -*-
# EN: Uses the picture to check the speaker: mouth movement for real people, portraits for
# cartoons.
# VI: Dùng hình ảnh để kiểm chứng người nói: chuyển động miệng với người thật, ảnh chân dung
# với hoạt hình.
"""
Mô-đun kiểm chứng người nói qua thị giác cho Sakai Studio.
Phiên bản này hiện thực hóa nhánh hoạt họa nhận diện chân dung tĩnh thích ứng,
gom cụm ảnh đại diện theo sai khác mức xám và ánh xạ danh tính bằng đa số phiếu.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VisualVerificationStatus(Enum):
    """Bốn trạng thái quyết định của bộ kiểm chứng thị giác."""

    CONFIRMED = "confirmed"
    CORRECTED = "corrected"
    VISUAL_ABSENT = "visual_absent"
    INDISTINGUISHABLE = "indistinguishable"


@dataclass
class VisualVerificationResult:
    """Kết quả kiểm chứng thị giác cho một câu phụ đề."""

    cue_index: int
    status: VisualVerificationStatus
    visual_speaker: str = ""
    confidence: float = 0.0
    cluster_id: int = -1
    reason: str = ""


def _parse_time_to_seconds(time_val: Any) -> float:
    """Chuyển đổi mốc thời gian phụ đề sang giây."""
    if isinstance(time_val, (int, float)):
        return max(0.0, float(time_val))
    if isinstance(time_val, str):
        cleaned = time_val.strip().replace(",", ".")
        parts = cleaned.split(":")
        try:
            if len(parts) == 3:
                return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
            elif len(parts) == 2:
                return float(parts[0]) * 60.0 + float(parts[1])
            elif len(parts) == 1:
                return float(parts[0])
        except Exception:
            return 0.0
    return 0.0


def _open_video_capture_no_hwaccel(video_path: str) -> Optional[cv2.VideoCapture]:
    """Mở luồng đọc video và tắt tăng tốc phần cứng nhằm tránh lỗi giải mã khi nhảy khung hình."""
    if not video_path or not os.path.isfile(video_path):
        return None

    cap: Optional[cv2.VideoCapture] = None
    has_hw_flags = hasattr(cv2, "CAP_PROP_HW_ACCELERATION") and hasattr(cv2, "VIDEO_ACCELERATION_NONE")

    if has_hw_flags:
        try:
            cap = cv2.VideoCapture(
                video_path,
                cv2.CAP_ANY,
                [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE],
            )
        except Exception:
            cap = None

    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        cap = cv2.VideoCapture(video_path)
        if has_hw_flags and cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE)
            except Exception:
                pass

    if not cap.isOpened():
        cap.release()
        return None
    return cap


class CartoonAvatarVerifier:
    """Bộ kiểm chứng nhánh hoạt họa qua định vị chân dung tĩnh ở nửa dưới khung hình."""

    def __init__(
        self,
        cluster_threshold: float = 15.0,
        majority_threshold: float = 0.60,
        min_margin: float = 0.20,
        temporal_diff_threshold: float = 14.0,
        spatial_std_threshold: float = 12.0,
        edge_density_threshold: float = 0.02,
        patch_size: Tuple[int, int] = (64, 64),
    ) -> None:
        """Khởi tạo các ngưỡng phát hiện vùng chân dung, gom cụm và bỏ phiếu đa số."""
        self.cluster_threshold = float(cluster_threshold)
        self.majority_threshold = float(majority_threshold)
        self.min_margin = float(min_margin)
        self.temporal_diff_threshold = float(temporal_diff_threshold)
        self.spatial_std_threshold = float(spatial_std_threshold)
        self.edge_density_threshold = float(edge_density_threshold)
        self.patch_size = (int(patch_size[0]), int(patch_size[1]))

    def extract_cue_portrait_patch(
        self,
        video_path: str,
        start_s: float,
        end_s: float,
        num_samples: int = 3,
    ) -> Optional[np.ndarray]:
        """Trích xuất vùng chân dung tĩnh ở nửa dưới khung hình trong khoảng thời gian câu thoại."""
        if not video_path or not os.path.isfile(video_path):
            logger.warning("Không tìm thấy tệp video để trích xuất chân dung: %s", video_path)
            return None

        start_val = max(0.0, float(start_s))
        end_val = float(end_s)
        if num_samples < 2 or end_val <= 0.0 or end_val <= start_val:
            return None

        cap: Optional[cv2.VideoCapture] = None
        try:
            cap = _open_video_capture_no_hwaccel(video_path)
            if cap is None:
                logger.warning("Không thể mở tệp video để kiểm chứng thị giác: %s", video_path)
                return None

            gray_frames = self._sample_gray_frames(cap, start_val, end_val, int(num_samples))
            if len(gray_frames) < 2:
                return None
            return self._select_best_portrait_patch(gray_frames)
        except Exception as exc:
            logger.warning("Lỗi khi trích xuất chân dung hoạt họa từ video %s: %s", video_path, exc)
            return None
        finally:
            if cap is not None:
                cap.release()

    def _sample_gray_frames(
        self,
        cap: cv2.VideoCapture,
        start_s: float,
        end_s: float,
        num_samples: int,
    ) -> List[np.ndarray]:
        """Lấy các khung hình mức xám phân bố đều bên trong khoảng thời gian câu thoại."""
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 25.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames > 0 and start_s * fps >= total_frames:
            return []

        if num_samples < 2:
            return []

        dur = max(0.0, end_s - start_s)
        timestamps = list(np.linspace(start_s + 0.1 * dur, end_s - 0.1 * dur, num_samples))

        indices: List[int] = []
        for ts in timestamps:
            idx = max(0, int(round(float(ts) * fps)))
            if total_frames > 0:
                idx = min(idx, total_frames - 1)
            if idx not in indices:
                indices.append(idx)

        # Nếu khoảng thời gian quá ngắn khiến các mốc trùng một khung, thử lấy hai đầu câu thoại
        if len(indices) < 2 and num_samples >= 2 and total_frames >= 2:
            for ts in (start_s, end_s):
                idx = max(0, min(total_frames - 1, int(round(ts * fps))))
                if idx not in indices:
                    indices.append(idx)
            indices.sort()

        frames: List[np.ndarray] = []
        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
                frames.append(gray)
        return frames

    def _select_best_portrait_patch(self, gray_frames: List[np.ndarray]) -> Optional[np.ndarray]:
        """Định vị ứng viên chân dung tĩnh tốt nhất ở nửa dưới khung hình và chuẩn hóa kích thước."""
        if len(gray_frames) < 2:
            return None

        h, w = gray_frames[0].shape
        if h < 32 or w < 32:
            return None

        y_start = int(0.45 * h)
        roi_frames = [frame[y_start:h, :] for frame in gray_frames]
        roi_h, roi_w = roi_frames[0].shape
        if roi_h < 16 or roi_w < 16:
            return None

        # Dùng trung vị để triệt tiêu nhiễu nén tức thời nhưng vẫn giữ nguyên lớp đồ họa tĩnh
        rep_gray = np.median(np.stack(roi_frames, axis=0), axis=0).astype(np.float32)
        diffs = [
            np.abs(roi_frames[i + 1] - roi_frames[i])
            for i in range(len(roi_frames) - 1)
        ]
        temporal_map = np.mean(np.stack(diffs, axis=0), axis=0).astype(np.float32)

        rep_u8 = np.clip(rep_gray, 0, 255).astype(np.uint8)
        edges_full = cv2.Canny(rep_u8, 45, 135)
        static_mask = (temporal_map <= self.temporal_diff_threshold).astype(np.uint8)
        static_edges = edges_full * static_mask

        contour_boxes, window_boxes = self._propose_portrait_candidates(static_edges, h, w, roi_h, roi_w)

        valid_contours: List[Tuple[Tuple[int, int, int, int], float]] = []
        best_score = -1.0
        best_box: Optional[Tuple[int, int, int, int]] = None

        for box in contour_boxes:
            score = self._score_candidate_box(box, rep_gray, temporal_map, edges_full, static_edges)
            if score is not None:
                valid_contours.append((box, score))
                if score > best_score:
                    best_score = score
                    best_box = box

        # Loại bỏ các cửa sổ trượt chồng lấp lên đường bao hợp lệ để tránh cắt vụn chân dung
        for box in window_boxes:
            if any(self._boxes_overlap_significantly(box, c_box) for c_box, _ in valid_contours):
                continue
            score = self._score_candidate_box(box, rep_gray, temporal_map, edges_full, static_edges)
            if score is not None and score > best_score:
                best_score = score
                best_box = box

        if best_box is None:
            return None

        x1, y1, x2, y2 = best_box
        return self._resize_to_patch(rep_gray[y1:y2, x1:x2])

    @staticmethod
    def _boxes_overlap_significantly(
        box_a: Tuple[int, int, int, int],
        box_b: Tuple[int, int, int, int],
        min_overlap_ratio: float = 0.30,
    ) -> bool:
        """Kiểm tra hai khung chữ nhật có chồng lấp đáng kể lên nhau hay không."""
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return False
        inter = float((ix2 - ix1) * (iy2 - iy1))
        min_area = float(min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)))
        return min_area > 0.0 and (inter / min_area) >= min_overlap_ratio

    def _propose_portrait_candidates(
        self,
        static_edges: np.ndarray,
        frame_h: int,
        frame_w: int,
        roi_h: int,
        roi_w: int,
    ) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
        """Đề xuất riêng các khung ứng viên từ đường bao tĩnh và lưới trượt thích ứng ở nửa dưới."""
        min_bw = max(16, int(0.08 * frame_w))
        min_bh = max(16, int(0.12 * frame_h))
        max_bw = int(0.65 * frame_w)

        contour_boxes: List[Tuple[int, int, int, int]] = []
        window_boxes: List[Tuple[int, int, int, int]] = []
        seen = set()

        def _append_valid(target: List[Tuple[int, int, int, int]], x1: int, y1: int, x2: int, y2: int) -> None:
            bw = x2 - x1
            bh = y2 - y1
            if bw < min_bw or bh < min_bh or bw > max_bw:
                return
            # Loại bỏ các dải ngang quá dẹt thường là phụ đề gắn cứng trong khung hình
            if bw / float(max(1, bh)) > 3.5:
                return
            key = (x1, y1, x2, y2)
            if key not in seen:
                seen.add(key)
                target.append(key)

        # Kết hợp giãn nở biên để gom các chi tiết rời rạc trong cùng một chân dung
        k_size = min(15, max(5, int(round(0.025 * frame_h)) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
        merged = cv2.morphologyEx(static_edges, cv2.MORPH_CLOSE, kernel)
        merged = cv2.dilate(merged, kernel, iterations=1)
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            tight = self._tighten_box_to_edges(static_edges, bx, by, bx + bw, by + bh, min_bw, min_bh)
            _append_valid(contour_boxes, *tight)

        # Quét thêm các cửa sổ trượt chồng lấp phòng trường hợp đường biên chân dung bị đứt đoạn
        win_w = max(min_bw, int(round(0.28 * roi_w)))
        step_x = max(12, int(round(0.14 * roi_w)))
        x_positions = list(range(0, max(1, roi_w - win_w + 1), step_x))
        if roi_w > win_w and (not x_positions or x_positions[-1] != roi_w - win_w):
            x_positions.append(roi_w - win_w)

        y_slices = [(0, roi_h)]
        sub_y = int(0.08 * roi_h)
        if roi_h - sub_y >= min_bh:
            y_slices.append((sub_y, roi_h))

        for y1, y2 in y_slices:
            for x1 in x_positions:
                x2 = min(roi_w, x1 + win_w)
                tight = self._tighten_box_to_edges(static_edges, x1, y1, x2, y2, min_bw, min_bh)
                _append_valid(window_boxes, *tight)

        return contour_boxes, window_boxes

    @staticmethod
    def _tighten_box_to_edges(
        static_edges: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        min_bw: int,
        min_bh: int,
    ) -> Tuple[int, int, int, int]:
        """Thu gọn khung ứng viên sát theo vùng đường biên tĩnh để căn chỉnh chân dung đồng nhất."""
        sub = static_edges[y1:y2, x1:x2]
        ys, xs = np.nonzero(sub)
        if xs.size == 0:
            return (x1, y1, x2, y2)

        tx1 = x1 + int(xs.min())
        ty1 = y1 + int(ys.min())
        tx2 = x1 + int(xs.max()) + 1
        ty2 = y1 + int(ys.max()) + 1
        if (tx2 - tx1) >= min_bw and (ty2 - ty1) >= min_bh:
            return (tx1, ty1, tx2, ty2)
        return (x1, y1, x2, y2)

    def _score_candidate_box(
        self,
        box: Tuple[int, int, int, int],
        rep_gray: np.ndarray,
        temporal_map: np.ndarray,
        edges_full: np.ndarray,
        static_edges: np.ndarray,
    ) -> Optional[float]:
        """Chấm điểm ứng viên chân dung dựa trên độ tĩnh thời gian, độ tương phản và mật độ biên."""
        x1, y1, x2, y2 = box
        area = float((x2 - x1) * (y2 - y1))
        if area <= 0.0:
            return None

        temporal_diff = float(np.mean(temporal_map[y1:y2, x1:x2]))
        if temporal_diff > self.temporal_diff_threshold:
            return None

        spatial_std = float(np.std(rep_gray[y1:y2, x1:x2]))
        if spatial_std < self.spatial_std_threshold:
            return None

        edge_density = float(np.count_nonzero(edges_full[y1:y2, x1:x2])) / area
        static_edge_count = float(np.count_nonzero(static_edges[y1:y2, x1:x2]))
        static_edge_density = static_edge_count / area
        if edge_density < self.edge_density_threshold or static_edge_density < self.edge_density_threshold * 0.75:
            return None

        # Cân bằng giữa độ tập trung biên tĩnh và quy mô vùng chứa để tránh thiên vị mảnh cắt cục bộ
        return (
            (static_edge_count ** 0.35)
            * static_edge_density
            * float(np.sqrt(min(spatial_std, 80.0)))
            / (1.0 + temporal_diff)
        )

    def _resize_to_patch(self, gray: np.ndarray) -> np.ndarray:
        """Đưa vùng ảnh mức xám về đúng kích thước chuẩn hóa của bộ gom cụm."""
        if gray is None:
            raise ValueError("Ảnh chân dung đầu vào không được rỗng")
        arr = np.asarray(gray)
        if arr.size == 0 or arr.ndim < 2:
            raise ValueError("Ảnh chân dung đầu vào có kích thước không hợp lệ")
        arr = arr.astype(np.float32)
        target_w, target_h = self.patch_size
        if arr.shape[:2] != (target_h, target_w):
            interp = cv2.INTER_AREA if (arr.shape[0] >= target_h and arr.shape[1] >= target_w) else cv2.INTER_LINEAR
            arr = cv2.resize(arr, self.patch_size, interpolation=interp)
        return np.clip(arr, 0.0, 255.0).astype(np.float32)

    def _normalize_patch(self, patch: np.ndarray) -> np.ndarray:
        """Chuẩn hóa ảnh chân dung về mảng mức xám float32 đúng kích thước cấu hình."""
        arr = np.asarray(patch)
        if arr.ndim == 3:
            if arr.shape[2] == 1:
                arr = arr[:, :, 0]
            elif arr.shape[2] == 4:
                arr = cv2.cvtColor(np.clip(arr, 0.0, 255.0).astype(np.uint8), cv2.COLOR_BGRA2GRAY)
            else:
                arr = cv2.cvtColor(np.clip(arr, 0.0, 255.0).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        return self._resize_to_patch(arr)

    def cluster_portrait_patches(
        self,
        patches: Dict[int, np.ndarray],
        distance_threshold: Optional[float] = None,
    ) -> Tuple[Dict[int, int], Dict[int, np.ndarray]]:
        """Gom cụm trực tiếp các ảnh chân dung theo sai số tuyệt đối trung bình mức xám."""
        if not patches:
            return {}, {}

        thresh = self.cluster_threshold if distance_threshold is None else float(distance_threshold)
        cue_to_cluster: Dict[int, int] = {}
        centroids: Dict[int, np.ndarray] = {}
        cluster_sums: Dict[int, np.ndarray] = {}
        cluster_counts: Dict[int, int] = {}

        for cue_idx in sorted(patches.keys()):
            raw_patch = patches[cue_idx]
            if raw_patch is None:
                continue
            patch = self._normalize_patch(raw_patch)

            best_cid: Optional[int] = None
            best_dist = float("inf")
            for cid, centroid in centroids.items():
                dist = float(np.mean(np.abs(patch - centroid)))
                if dist < best_dist:
                    best_dist = dist
                    best_cid = cid

            if best_cid is not None and best_dist <= thresh:
                cue_to_cluster[cue_idx] = best_cid
                cluster_sums[best_cid] = cluster_sums[best_cid] + patch
                cluster_counts[best_cid] += 1
                centroids[best_cid] = cluster_sums[best_cid] / float(cluster_counts[best_cid])
            else:
                new_cid = len(centroids)
                cue_to_cluster[cue_idx] = new_cid
                cluster_sums[new_cid] = patch.copy()
                cluster_counts[new_cid] = 1
                centroids[new_cid] = patch.copy()

        return cue_to_cluster, centroids

    @staticmethod
    def _get_cue_identifier(cue: Any) -> Optional[int]:
        """Trích xuất mã định danh số nguyên của câu thoại từ từ điển hoặc đối tượng."""
        if isinstance(cue, dict):
            raw_id = cue.get("id")
            if raw_id is None:
                raw_id = cue.get("cue_index")
        else:
            raw_id = getattr(cue, "id", None)
            if raw_id is None:
                raw_id = getattr(cue, "cue_index", None)
        if raw_id is None:
            return None
        try:
            return int(raw_id)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _build_cue_lookup(cues: List[Any]) -> Dict[int, Any]:
        """Lập bảng tra cứu câu thoại nhất quán cho từng mục theo mã định danh hoặc vị trí."""
        lookup: Dict[int, Any] = {}
        positional_items: List[Tuple[int, Any]] = []
        for pos, cue in enumerate(cues):
            cue_id = CartoonAvatarVerifier._get_cue_identifier(cue)
            if cue_id is not None:
                lookup[cue_id] = cue
            else:
                positional_items.append((pos, cue))

        for pos, cue in positional_items:
            lookup.setdefault(pos, cue)
        return lookup

    @staticmethod
    def _extract_cue_vote(cue: Any) -> Tuple[str, float]:
        """Trích xuất nhãn người nói và trọng số phiếu từ một mục câu thoại."""
        if isinstance(cue, dict):
            speaker = str(cue.get("speaker") or "").strip()
            conf_level = str(cue.get("confidence_level") or "high").strip().lower()
            review_needed = bool(cue.get("review_needed", False))
        else:
            speaker = str(getattr(cue, "speaker", "") or "").strip()
            conf_level = str(getattr(cue, "confidence_level", "high") or "high").strip().lower()
            review_needed = bool(getattr(cue, "review_needed", False))

        if not speaker or speaker == "Chưa xác định" or conf_level == "unassigned":
            return "", 0.0
        if review_needed or conf_level == "review_needed":
            return speaker, 0.35
        return speaker, 1.0

    def map_clusters_to_speakers(
        self,
        cue_to_cluster: Dict[int, int],
        cues: List[Dict[str, Any]],
        majority_threshold: Optional[float] = None,
        min_margin: Optional[float] = None,
    ) -> Tuple[Dict[int, Optional[str]], Dict[int, str]]:
        """Ánh xạ cụm chân dung sang danh tính người nói qua bỏ phiếu đa số có trọng số."""
        if not cue_to_cluster:
            return {}, {}

        maj_thresh = self.majority_threshold if majority_threshold is None else float(majority_threshold)
        margin_thresh = self.min_margin if min_margin is None else float(min_margin)

        cue_lookup = self._build_cue_lookup(cues)
        cluster_votes: Dict[int, Dict[str, float]] = {}
        all_cluster_ids = sorted(set(cue_to_cluster.values()))
        for cid in all_cluster_ids:
            cluster_votes[cid] = {}

        for cue_idx, cid in cue_to_cluster.items():
            cue_item = cue_lookup.get(cue_idx)
            if cue_item is None:
                continue

            speaker, weight = self._extract_cue_vote(cue_item)
            if weight <= 0.0 or not speaker:
                continue
            votes = cluster_votes[cid]
            votes[speaker] = votes.get(speaker, 0.0) + weight

        cluster_map: Dict[int, Optional[str]] = {}
        cluster_reasons: Dict[int, str] = {}

        for cid in all_cluster_ids:
            votes = cluster_votes[cid]
            total_weight = sum(votes.values())
            if total_weight <= 0.0:
                cluster_map[cid] = None
                cluster_reasons[cid] = f"Cụm {cid} chưa có phiếu nhãn âm thanh hợp lệ để ánh xạ"
                continue

            ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
            top_speaker, top_weight = ranked[0]
            top_ratio = top_weight / total_weight
            second_speaker, second_weight = ranked[1] if len(ranked) > 1 else ("", 0.0)
            second_ratio = second_weight / total_weight
            margin = top_ratio - second_ratio

            if (top_ratio + 1e-6) >= maj_thresh and (margin + 1e-6) >= margin_thresh:
                cluster_map[cid] = top_speaker
                cluster_reasons[cid] = (
                    f"Cụm {cid} ánh xạ về {top_speaker} với tỷ lệ phiếu {top_ratio:.0%} "
                    f"và chênh lệch {margin:.0%}"
                )
            else:
                cluster_map[cid] = None
                if second_speaker:
                    cluster_reasons[cid] = (
                        f"Cụm {cid} không thể phân biệt do nghi ngờ trùng ngoại hình giữa "
                        f"{top_speaker} đạt {top_ratio:.0%} và {second_speaker} đạt {second_ratio:.0%}"
                    )
                else:
                    cluster_reasons[cid] = f"Cụm {cid} không thể phân biệt do chưa đạt ngưỡng đa số phiếu"

        return cluster_map, cluster_reasons


@dataclass
class FaceDetectionSample:
    """Mẫu nhận diện khuôn mặt và vùng miệng tại một khung hình."""

    bbox: Tuple[int, int, int, int]
    landmarks_5: Optional[np.ndarray] = None
    face_crop: Optional[np.ndarray] = None
    mouth_crop: Optional[np.ndarray] = None
    mouth_width_norm: float = 0.0


class FaceDetectorBackend:
    """Bộ nạp và xử lý phát hiện khuôn mặt tự thích ứng với YuNet hoặc Haar Cascade."""

    def __init__(
        self,
        yunet_model_path: str = "",
        custom_detector: Optional[Any] = None,
    ):
        self.custom_detector = custom_detector
        self.yunet_model_path = yunet_model_path
        self._yunet = None
        self._cascade = None

        if custom_detector is None:
            if yunet_model_path and os.path.isfile(yunet_model_path) and hasattr(cv2, "FaceDetectorYN"):
                try:
                    self._yunet = cv2.FaceDetectorYN.create(yunet_model_path, "", (320, 320))
                except Exception as exc:
                    logger.warning("Không thể nạp mô hình YuNet: %s. Chuyển sang Haar Cascade.", exc)
                    self._yunet = None

            if self._yunet is None:
                cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
                if os.path.isfile(cascade_path):
                    self._cascade = cv2.CascadeClassifier(cascade_path)
                else:
                    logger.warning("Không tìm thấy tệp haarcascade_frontalface_default.xml tại %s.", cascade_path)

    def detect_faces(
        self, frame_bgr: np.ndarray
    ) -> List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray]]]:
        """
        Nhận diện các khuôn mặt trong khung hình.
        Trả về danh sách các cặp ((x, y, w, h), landmarks_5).
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        if self.custom_detector is not None:
            return self.custom_detector(frame_bgr)

        h, w = frame_bgr.shape[:2]
        results: List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray]]] = []

        if self._yunet is not None:
            try:
                self._yunet.setInputSize((w, h))
                _, faces = self._yunet.detect(frame_bgr)
                if faces is not None:
                    for f in faces:
                        box = (int(f[0]), int(f[1]), int(f[2]), int(f[3]))
                        lm = np.array(f[4:14], dtype=np.float32).reshape((5, 2))
                        results.append((box, lm))
                    return results
            except Exception as exc:
                logger.warning("Lỗi khi chạy nhận diện khuôn mặt YuNet: %s. Chuyển sang cascade.", exc)

        if self._cascade is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
            faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
            if len(faces) > 0:
                for (fx, fy, fw, fh) in faces:
                    results.append(((int(fx), int(fy), int(fw), int(fh)), None))

        return results


class RealPersonVisualVerifier:
    """Nhánh kiểm chứng người thật dựa trên biến thiên độ rộng khóe miệng và năng lượng vùng miệng."""

    def __init__(
        self,
        detector_backend: Optional[FaceDetectorBackend] = None,
        activity_threshold: float = 0.05,
        ambiguity_ratio: float = 0.80,
    ):
        self.detector = detector_backend or FaceDetectorBackend()
        self.activity_threshold = float(activity_threshold)
        self.ambiguity_ratio = float(ambiguity_ratio)

    @staticmethod
    def compute_normalized_mouth_width(landmarks_5: Optional[np.ndarray]) -> float:
        """Tính tỷ lệ khoảng cách khóe miệng chuẩn hóa theo khoảng cách hai mắt."""
        if landmarks_5 is None:
            return 0.0
        arr = np.asarray(landmarks_5, dtype=np.float32)
        if arr.shape[0] < 5:
            return 0.0
        eye_dist = float(np.linalg.norm(arr[0] - arr[1]))
        mouth_dist = float(np.linalg.norm(arr[3] - arr[4]))
        return float(mouth_dist / max(1e-5, eye_dist))

    @staticmethod
    def extract_mouth_roi(
        frame_gray: np.ndarray,
        bbox: Tuple[int, int, int, int],
        landmarks_5: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Trích xuất vùng ảnh miệng chuẩn hóa kích thước 48x24."""
        fh, fw = frame_gray.shape[:2]
        x, y, w, h = bbox
        if landmarks_5 is not None and len(landmarks_5) >= 5:
            lm = np.asarray(landmarks_5, dtype=np.float32)
            y_nose = float(lm[2, 1])
            y_mouth = float((lm[3, 1] + lm[4, 1]) / 2.0)
            dy = max(4.0, y_mouth - y_nose)
            y_top = int(max(0, y_nose + 0.12 * dy))
            y_bottom = int(min(fh, y_nose + 1.8 * dy))

            x_m1 = float(lm[3, 0])
            x_m2 = float(lm[4, 0])
            dx = max(8.0, abs(x_m2 - x_m1))
            x_left = int(max(0, min(x_m1, x_m2) - 0.25 * dx))
            x_right = int(min(fw, max(x_m1, x_m2) + 0.25 * dx))
        else:
            y_top = int(max(0, y + 0.62 * h))
            y_bottom = int(min(fh, y + 0.90 * h))
            x_left = int(max(0, x + 0.25 * w))
            x_right = int(min(fw, x + 0.75 * w))

        if y_bottom <= y_top or x_right <= x_left:
            return np.zeros((24, 48), dtype=np.uint8)

        crop = frame_gray[y_top:y_bottom, x_left:x_right]
        if crop.size == 0:
            return np.zeros((24, 48), dtype=np.uint8)
        return cv2.resize(crop, (48, 24), interpolation=cv2.INTER_AREA)

    @staticmethod
    def compute_mouth_metrics(
        face_sequence: List[FaceDetectionSample],
    ) -> Tuple[float, float, float]:
        """
        Tính toán bộ 3 chỉ số hoạt động phát âm:
        (độ lệch chuẩn độ rộng khóe miệng chuẩn hóa, năng lượng chuyển động vùng miệng, điểm tổng hợp).
        """
        if len(face_sequence) < 2:
            return 0.0, 0.0, 0.0

        has_landmarks = any(s.landmarks_5 is not None for s in face_sequence)
        if has_landmarks:
            widths = [float(s.mouth_width_norm) for s in face_sequence]
            width_std = float(np.std(widths))
        else:
            width_std = 0.0

        diffs = []
        for i in range(len(face_sequence) - 1):
            m1 = face_sequence[i].mouth_crop
            m2 = face_sequence[i + 1].mouth_crop
            if m1 is not None and m2 is not None and m1.shape == m2.shape:
                diffs.append(float(np.mean(np.abs(m2.astype(np.float32) - m1.astype(np.float32))) / 255.0))

        motion_energy = float(np.mean(diffs)) if diffs else 0.0

        if has_landmarks:
            score = 0.4 * width_std + 0.6 * motion_energy
        else:
            score = motion_energy

        return float(width_std), float(motion_energy), float(score)

    def select_active_face_in_cue(
        self, candidate_tracks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Chọn khuôn mặt phát âm tích cực nhất hoặc xác định trạng thái vắng mặt / không thể phân biệt."""
        if not candidate_tracks:
            return {"status": "absent"}

        qualifying = [t for t in candidate_tracks if float(t.get("score", 0.0)) >= self.activity_threshold]
        if not qualifying:
            return {"status": "absent"}

        qualifying.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        top_track = qualifying[0]
        top_score = float(top_track.get("score", 0.0))

        if len(qualifying) > 1:
            second_score = float(qualifying[1].get("score", 0.0))
            if second_score >= (self.ambiguity_ratio * top_score):
                return {"status": "ambiguous"}

        return {
            "status": "single_active",
            "track_id": top_track.get("track_id", 0),
            "score": top_score,
            "face_crop": top_track.get("face_crop"),
        }

    def analyze_cue_faces(
        self,
        video_path: str,
        start_s: float,
        end_s: float,
        num_samples: int = 6,
    ) -> Dict[str, Any]:
        """
        Phân tích các khuôn mặt trong khoảng thời gian của câu phụ đề.
        Theo dõi chuỗi khuôn mặt, đo đạc chuyển động miệng và chọn người nói tích cực.
        """
        start_val = max(0.0, float(start_s))
        end_val = float(end_s)
        if num_samples < 2 or end_val <= 0.0 or end_val <= start_val:
            return {"status": "absent"}

        cap = _open_video_capture_no_hwaccel(video_path)
        if cap is None:
            return {"status": "absent"}

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            dur = end_val - start_val
            timestamps = [start_val + dur * (k + 0.5) / float(num_samples) for k in range(num_samples)]

            frame_samples: List[Tuple[float, np.ndarray, np.ndarray]] = []
            for t_sec in timestamps:
                frame_idx = int(round(t_sec * fps))
                if total_frames > 0 and frame_idx >= total_frames:
                    frame_idx = max(0, total_frames - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret and frame is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    frame_samples.append((t_sec, frame, gray))

            if len(frame_samples) < 2:
                return {"status": "absent"}

            tracks: Dict[int, List[FaceDetectionSample]] = {}
            track_bboxes: Dict[int, Tuple[int, int, int, int]] = {}
            next_track_id = 0

            for _, frame_bgr, frame_gray in frame_samples:
                faces = self.detector.detect_faces(frame_bgr)
                assigned_tracks = set()

                for bbox, lm in faces:
                    bx, by, bw, bh = bbox
                    cx, cy = bx + bw / 2.0, by + bh / 2.0

                    best_track_id = None
                    best_dist = float("inf")
                    for tid, prev_bbox in track_bboxes.items():
                        if tid in assigned_tracks:
                            continue
                        px, py, pw, ph = prev_bbox
                        pcx, pcy = px + pw / 2.0, py + ph / 2.0
                        dist = np.hypot(cx - pcx, cy - pcy)
                        max_dist = max(bw, pw) * 0.8
                        if dist < max_dist and dist < best_dist:
                            best_dist = dist
                            best_track_id = tid

                    if best_track_id is None:
                        best_track_id = next_track_id
                        next_track_id += 1
                        tracks[best_track_id] = []

                    assigned_tracks.add(best_track_id)
                    track_bboxes[best_track_id] = bbox

                    fc = frame_gray[
                        max(0, by):min(frame_gray.shape[0], by + bh),
                        max(0, bx):min(frame_gray.shape[1], bx + bw),
                    ]
                    if fc.size > 0:
                        face_crop = cv2.resize(fc, (64, 64), interpolation=cv2.INTER_AREA)
                    else:
                        face_crop = np.zeros((64, 64), dtype=np.uint8)

                    mouth_crop = self.extract_mouth_roi(frame_gray, bbox, lm)
                    width_norm = self.compute_normalized_mouth_width(lm)

                    tracks[best_track_id].append(
                        FaceDetectionSample(
                            bbox=bbox,
                            landmarks_5=lm,
                            face_crop=face_crop,
                            mouth_crop=mouth_crop,
                            mouth_width_norm=width_norm,
                        )
                    )

            candidate_tracks = []
            for tid, seq in tracks.items():
                if len(seq) >= 2:
                    _, _, score = self.compute_mouth_metrics(seq)
                    mid_crop = seq[len(seq) // 2].face_crop
                    candidate_tracks.append({
                        "track_id": tid,
                        "score": score,
                        "face_crop": mid_crop,
                    })

            return self.select_active_face_in_cue(candidate_tracks)
        finally:
            cap.release()


class VisualSpeakerVerifier:
    """Bộ điều phối toàn diện cho quá trình kiểm chứng người nói qua thị giác hai nhánh."""

    @classmethod
    def should_verify_cue(cls, blk: Any, verify_all: bool = False) -> bool:
        """Kiểm tra điều kiện kích hoạt kiểm chứng thưa cho một câu phụ đề."""
        if getattr(blk, "is_speaker_locked", False):
            return False
        if verify_all:
            return True
        if getattr(blk, "review_needed", False):
            return True
        if float(getattr(blk, "coverage_ratio", 1.0)) < 0.5:
            return True
        conf = getattr(blk, "confidence_level", "high")
        if conf in ("review_needed", "unassigned", ""):
            return True
        speaker = getattr(blk, "speaker", "")
        if not speaker or speaker in ("Chưa xác định", "unassigned"):
            return True
        return False

    @classmethod
    def apply_decision_matrix(cls, blk: Any, visual_res: VisualVerificationResult) -> bool:
        """
        Áp dụng ma trận quyết định hợp nhất tín hiệu âm thanh và thị giác:
        - CONFIRMED: nếu âm thanh cần rà soát -> nâng lên high, gỡ review_needed.
        - CORRECTED: nếu âm thanh cần rà soát -> đổi sang nhãn thị giác, nâng lên high, gỡ review_needed.
                     nếu âm thanh tin cậy cao -> giữ nguyên nhãn âm thanh gốc.
        - VISUAL_ABSENT / INDISTINGUISHABLE: giữ nguyên nhãn và trạng thái âm thanh.
        """
        if getattr(blk, "is_speaker_locked", False):
            return False

        if hasattr(blk, "visual_status"):
            blk.visual_status = visual_res.status.value
        if hasattr(blk, "visual_reason"):
            blk.visual_reason = visual_res.reason

        status = visual_res.status
        cur_conf = getattr(blk, "confidence_level", "high")
        is_review_needed = (
            getattr(blk, "review_needed", False)
            or cur_conf in ("review_needed", "unassigned", "")
            or getattr(blk, "speaker", "") in ("Chưa xác định", "unassigned", "")
        )

        if status == VisualVerificationStatus.CONFIRMED:
            if is_review_needed:
                blk.confidence_level = "high"
                blk.review_needed = False
                return True
            return False

        elif status == VisualVerificationStatus.CORRECTED:
            if is_review_needed and visual_res.visual_speaker:
                blk.speaker = visual_res.visual_speaker
                blk.confidence_level = "high"
                blk.review_needed = False
                return True
            # Nếu âm thanh vốn có độ tin cậy cao, ưu tiên giữ nguyên âm thanh gốc
            return False

        elif status in (VisualVerificationStatus.VISUAL_ABSENT, VisualVerificationStatus.INDISTINGUISHABLE):
            return False

        return False

    @classmethod
    def verify_video_speakers(
        cls,
        video_path: str,
        subtitle_blocks: List[Any],
        profiles: Optional[Dict[str, Any]] = None,
        mode: str = "cartoon",
        verify_all: bool = False,
    ) -> Dict[int, VisualVerificationResult]:
        """
        Xác thực và điều chỉnh nhãn người nói qua hình ảnh video cho toàn bộ câu phụ đề.
        """
        if not video_path or not os.path.isfile(video_path) or not subtitle_blocks:
            return {}

        results: Dict[int, VisualVerificationResult] = {}
        try:
            cues_data = []
            target_indices = []
            speaker_anchor_counts: Dict[str, int] = {}

            for idx, blk in enumerate(subtitle_blocks):
                start_s = _parse_time_to_seconds(getattr(blk, "start_time", 0.0))
                end_s = _parse_time_to_seconds(getattr(blk, "end_time", 0.0))
                speaker = getattr(blk, "speaker", "")
                conf = getattr(blk, "confidence_level", "high")
                review_needed = getattr(blk, "review_needed", False)
                coverage = float(getattr(blk, "coverage_ratio", 1.0))
                is_locked = getattr(blk, "is_speaker_locked", False)

                cue_info = {
                    "id": idx,
                    "index": getattr(blk, "index", idx + 1),
                    "start_s": start_s,
                    "end_s": end_s,
                    "speaker": speaker,
                    "confidence_level": conf,
                    "review_needed": review_needed,
                    "coverage_ratio": coverage,
                    "is_speaker_locked": is_locked,
                }
                cues_data.append(cue_info)

                if cls.should_verify_cue(blk, verify_all=verify_all):
                    target_indices.append(idx)

            if not target_indices:
                return {}

            # Chọn tối đa 5 câu mỏ neo tin cậy cao cho mỗi nhân vật âm thanh
            anchor_indices = set()
            for idx, c in enumerate(cues_data):
                spk = c["speaker"]
                if (
                    spk
                    and spk not in ("Chưa xác định", "unassigned")
                    and c["confidence_level"] == "high"
                    and not c["review_needed"]
                    and c["coverage_ratio"] >= 0.5
                ):
                    cnt = speaker_anchor_counts.get(spk, 0)
                    if cnt < 5 and len(anchor_indices) < 30:
                        anchor_indices.add(idx)
                        speaker_anchor_counts[spk] = cnt + 1

            all_sample_indices = sorted(set(target_indices).union(anchor_indices))

            effective_mode = mode
            if effective_mode == "auto":
                test_cues = all_sample_indices[:3]
                real_person_hits = 0
                cartoon_hits = 0
                real_verifier = RealPersonVisualVerifier()
                cartoon_verifier = CartoonAvatarVerifier()
                for c_idx in test_cues:
                    c = cues_data[c_idx]
                    face_res = real_verifier.analyze_cue_faces(video_path, c["start_s"], c["end_s"], num_samples=3)
                    if face_res.get("status") in ("single_active", "ambiguous"):
                        real_person_hits += 1
                    patch = cartoon_verifier.extract_cue_portrait_patch(video_path, c["start_s"], c["end_s"], num_samples=2)
                    if patch is not None:
                        cartoon_hits += 1
                if real_person_hits > cartoon_hits:
                    effective_mode = "real_person"
                else:
                    effective_mode = "cartoon"

            if effective_mode == "cartoon":
                cartoon_verifier = CartoonAvatarVerifier()
                patches: Dict[int, np.ndarray] = {}
                for c_idx in all_sample_indices:
                    c = cues_data[c_idx]
                    p = cartoon_verifier.extract_cue_portrait_patch(video_path, c["start_s"], c["end_s"], num_samples=3)
                    if p is not None:
                        patches[c_idx] = p

                if not patches:
                    for t_idx in target_indices:
                        res = VisualVerificationResult(
                            cue_index=t_idx,
                            status=VisualVerificationStatus.VISUAL_ABSENT,
                            reason="Không phát hiện ảnh chân dung tĩnh trong khung hình",
                        )
                        results[t_idx] = res
                        cls.apply_decision_matrix(subtitle_blocks[t_idx], res)
                    return results

                cue_to_cluster, _ = cartoon_verifier.cluster_portrait_patches(patches)
                cluster_map, cluster_reasons = cartoon_verifier.map_clusters_to_speakers(cue_to_cluster, cues_data)

                for t_idx in target_indices:
                    blk = subtitle_blocks[t_idx]
                    cur_speaker = getattr(blk, "speaker", "")
                    if t_idx not in cue_to_cluster:
                        res = VisualVerificationResult(
                            cue_index=t_idx,
                            status=VisualVerificationStatus.VISUAL_ABSENT,
                            reason="Không tìm thấy chân dung tĩnh trong khoảng thời gian câu thoại",
                        )
                    else:
                        cid = cue_to_cluster[t_idx]
                        mapped_speaker = cluster_map.get(cid)
                        reason_str = cluster_reasons.get(cid, "")
                        if mapped_speaker is None:
                            res = VisualVerificationResult(
                                cue_index=t_idx,
                                status=VisualVerificationStatus.INDISTINGUISHABLE,
                                cluster_id=cid,
                                reason=reason_str or f"Cụm {cid} không thể phân biệt danh tính rõ ràng",
                            )
                        elif mapped_speaker == cur_speaker:
                            res = VisualVerificationResult(
                                cue_index=t_idx,
                                status=VisualVerificationStatus.CONFIRMED,
                                visual_speaker=mapped_speaker,
                                cluster_id=cid,
                                confidence=0.90,
                                reason=f"Thị giác xác nhận nhân vật {mapped_speaker} từ cụm {cid}",
                            )
                        else:
                            res = VisualVerificationResult(
                                cue_index=t_idx,
                                status=VisualVerificationStatus.CORRECTED,
                                visual_speaker=mapped_speaker,
                                cluster_id=cid,
                                confidence=0.88,
                                reason=f"Thị giác điều chỉnh từ {cur_speaker} sang {mapped_speaker} theo cụm {cid}",
                            )
                    results[t_idx] = res
                    cls.apply_decision_matrix(blk, res)

            else:  # "real_person"
                real_verifier = RealPersonVisualVerifier()
                face_crops: Dict[int, np.ndarray] = {}
                cue_face_status: Dict[int, str] = {}

                for c_idx in all_sample_indices:
                    c = cues_data[c_idx]
                    face_res = real_verifier.analyze_cue_faces(video_path, c["start_s"], c["end_s"], num_samples=6)
                    st = face_res.get("status", "absent")
                    cue_face_status[c_idx] = st
                    if st == "single_active" and face_res.get("face_crop") is not None:
                        face_crops[c_idx] = face_res["face_crop"]

                cartoon_verifier = CartoonAvatarVerifier()
                cue_to_cluster: Dict[int, int] = {}
                cluster_map: Dict[int, Optional[str]] = {}
                cluster_reasons: Dict[int, str] = {}
                if face_crops:
                    cue_to_cluster, _ = cartoon_verifier.cluster_portrait_patches(face_crops)
                    cluster_map, cluster_reasons = cartoon_verifier.map_clusters_to_speakers(cue_to_cluster, cues_data)

                for t_idx in target_indices:
                    blk = subtitle_blocks[t_idx]
                    cur_speaker = getattr(blk, "speaker", "")
                    st = cue_face_status.get(t_idx, "absent")

                    if st == "absent":
                        res = VisualVerificationResult(
                            cue_index=t_idx,
                            status=VisualVerificationStatus.VISUAL_ABSENT,
                            reason="Không phát hiện khuôn mặt nào đang nói trong khung hình",
                        )
                    elif st == "ambiguous":
                        res = VisualVerificationResult(
                            cue_index=t_idx,
                            status=VisualVerificationStatus.INDISTINGUISHABLE,
                            reason="Nhiều khuôn mặt cùng cử động phát âm tương đương nhau",
                        )
                    elif t_idx in cue_to_cluster:
                        cid = cue_to_cluster[t_idx]
                        mapped_speaker = cluster_map.get(cid)
                        reason_str = cluster_reasons.get(cid, "")
                        if mapped_speaker is None:
                            res = VisualVerificationResult(
                                cue_index=t_idx,
                                status=VisualVerificationStatus.INDISTINGUISHABLE,
                                cluster_id=cid,
                                reason=reason_str or f"Cụm khuôn mặt {cid} không thể phân biệt rõ ràng",
                            )
                        elif mapped_speaker == cur_speaker:
                            res = VisualVerificationResult(
                                cue_index=t_idx,
                                status=VisualVerificationStatus.CONFIRMED,
                                visual_speaker=mapped_speaker,
                                cluster_id=cid,
                                confidence=0.90,
                                reason=f"Thị giác xác nhận khuôn mặt người nói {mapped_speaker}",
                            )
                        else:
                            res = VisualVerificationResult(
                                cue_index=t_idx,
                                status=VisualVerificationStatus.CORRECTED,
                                visual_speaker=mapped_speaker,
                                cluster_id=cid,
                                confidence=0.88,
                                reason=f"Thị giác điều chỉnh từ {cur_speaker} sang {mapped_speaker} theo khuôn mặt cụm {cid}",
                            )
                    else:
                        res = VisualVerificationResult(
                            cue_index=t_idx,
                            status=VisualVerificationStatus.VISUAL_ABSENT,
                            reason="Không trích xuất được khuôn mặt hợp lệ",
                        )

                    results[t_idx] = res
                    cls.apply_decision_matrix(blk, res)

            return results
        except Exception as exc:
            logger.warning("Lỗi trong quá trình kiểm chứng thị giác: %s. Giữ nguyên kết quả âm thanh.", exc)
            return results


