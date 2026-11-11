# -*- coding: utf-8 -*-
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
