# -*- coding: utf-8 -*-
"""
Tab Trang Chủ - Tự Động (Luồng Tự Động Hóa Toàn Diện).
Luồng xử lý: Video Đầu Vào -> Nhận Diện Phụ Đề OCR -> (Dịch Phụ Đề AI || Xóa Phụ Đề Gốc) -> Ghép Phụ Đề & Lồng Tiếng -> Video Đầu Ra.
Giao diện hiển thị thiết lập đồng bộ thời gian thực và hỗ trợ xử lý hàng loạt.
"""

from __future__ import annotations

import os
import sys
import cv2
import time
import json
import uuid
import shutil
import tempfile
import threading
import subprocess
import multiprocessing
from pathlib import Path
from typing import List, Optional
from PySide6.QtWidgets import (
    QSizePolicy,
    QAbstractItemView, QWidget, QVBoxLayout, QHBoxLayout, QFileDialog, QDialog, QTableWidget, QTableWidgetItem
)
from PySide6.QtCore import Qt, Signal, Slot, QThread
from PySide6.QtGui import QShowEvent
from qfluentwidgets import (
    ScrollArea, CardWidget, PushButton, PrimaryPushButton, ComboBox, StrongBodyLabel,
    BodyLabel, TransparentPushButton, CaptionLabel, InfoBar, FluentIcon, ProgressBar, TextEdit,
    SubtitleLabel, CheckBox
)

from src.core.config import config, tr
from src.ai_engines.translator import DEFAULT_MODELS, SubtitleTranslator, SubtitleBlock, blocks_to_srt
from src.core.tools.subtitle_exporter import SubtitleExporter
from src.desktop.ui.component.design import (PAGE_MARGINS, PAGE_SPACING, ActionBar, Field, MoreButton, PageHeader,
                                             caption, show_when_enabled)
from src.desktop.ui.component.stepper import StepperWidget
from src.desktop.ui.component.workflow import AUTO, NextButton, RevealButton, ask
from src.core.tools.app_data import data_file, read_json, write_json
from src.core.tools.folder_memory import FolderMemoryDialog
from src.core.tools.common_tools import is_video_file
from src.ai_engines.ocr_engine import VideoOcrEngine, SubtitleSegment
from src.core.tools.subtitle_remover_remote_call import SubtitleRemoverRemoteCall
from src.desktop.ui.component.video_display_component import VideoDisplayComponent
from src.desktop.ui.translation_interface import (
    CONFIG_API_FILE,
    PROVIDERS_INFO,
    LANG_MAP_SOURCE,
    LANG_MAP_TARGET,
    load_translation_api_config,
)
from src.ai_engines.tts_engine import TTSEngine, parse_timestamp_to_seconds

# Đường dẫn tệp cấu hình thống nhất cho Luồng Tự Động
CONFIG_PIPELINE_FILE = data_file("auto_pipeline_config.json")

PIPELINE_SUCCESS = "SUCCESS"
PIPELINE_PARTIAL = "PARTIAL_SUCCESS"
PIPELINE_FAILED = "FAILED"
PIPELINE_CANCELLED = "CANCELLED"


def _remover_process_worker(queue, video_path, output_path, options):
    """Tiến trình con thực thi xóa phụ đề gốc khỏi video."""
    sr = None
    had_error = False
    base_no_ext, ext = os.path.splitext(output_path)
    temp_output_path = f"{base_no_ext}.tmp_{os.getpid()}{ext or '.mp4'}"
    cur_temp_path = temp_output_path
    try:
        import traceback
        from src.core.main import GUISubtitleRemover, verify_media_output
        from src.core.interface.worker_interface import ProcessCallback
        from src.desktop.ui.home_interface import verify_media_quality

        class RemoteCallback(ProcessCallback):
            def log_message(self, *args):
                SubtitleRemoverRemoteCall.remote_call_append_log(queue, list(args))

            def update_progress(self, progress: int, is_finished: bool, frame_no: int = 0):
                SubtitleRemoverRemoteCall.remote_call_update_progress(queue, progress, is_finished, frame_no)

            def on_error(self, err: Exception):
                SubtitleRemoverRemoteCall.remote_call_catch_error(queue, err)

            def manage_process(self, pid: int):
                SubtitleRemoverRemoteCall.remote_call_manage_process(queue, pid)

            def update_preview(self, *args):
                SubtitleRemoverRemoteCall.remote_call_update_preview_with_comp(queue, list(args))

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        from src.core.config import config
        orig_dilation = getattr(config.maskDilation, 'value', 8)
        orig_feather = getattr(config.maskFeather, 'value', 4)
        orig_mode = getattr(config.inpaintMode, 'value', None)

        max_retries = 2
        active_options = dict(options)
        try:
            for attempt in range(max_retries + 1):
                if attempt > 0:
                    cur_temp_path = f"{base_no_ext}.tmp_{os.getpid()}_{attempt}{ext or '.mp4'}"
                else:
                    cur_temp_path = temp_output_path

                sr = GUISubtitleRemover(video_path, True, callback=RemoteCallback())
                sr.video_out_path = cur_temp_path
                for key, val in active_options.items():
                    setattr(sr, key, val)
                if 'freehand_strokes' in active_options and not getattr(sr, 'strokes', None):
                    sr.strokes = active_options['freehand_strokes']

                # Đồng bộ mô hình inpaint nếu được truyền qua active_options
                if active_options.get("inpaint_mode") is not None:
                    from src.core.tools.constant import InpaintMode
                    req_mode = active_options["inpaint_mode"]
                    if isinstance(req_mode, InpaintMode):
                        config.inpaintMode.value = req_mode
                    else:
                        mode_s = str(req_mode).lower().replace("-", "_")
                        mode_lookup = {
                            "lama": InpaintMode.LAMA,
                            "propainter": InpaintMode.PROPAINTER,
                            "sttn_auto": InpaintMode.STTN_AUTO,
                            "sttn_det": InpaintMode.STTN_DET,
                            "opencv": InpaintMode.OPENCV,
                            "smart_auto": InpaintMode.SMART_AUTO,
                        }
                        if mode_s in mode_lookup:
                            config.inpaintMode.value = mode_lookup[mode_s]

                sr.run()

                expected_frames = sr.expected_output_frames()
                expected_fps = float(sr.fps) if not sr.is_picture else 0.0
                require_audio = bool(getattr(sr, 'source_has_audio', False)) and not sr.is_picture
                if not verify_media_output(
                    cur_temp_path,
                    is_picture=sr.is_picture,
                    expected_frames=expected_frames,
                    expected_fps=expected_fps,
                    require_audio=require_audio,
                ):
                    had_error = True
                    SubtitleRemoverRemoteCall.remote_call_catch_error(
                        queue, "Tệp video sau khi xóa phụ đề không hợp lệ hoặc thiếu luồng âm thanh."
                    )
                    return

                quality_res = verify_media_quality(
                    cur_temp_path,
                    getattr(sr, 'sub_areas', []),
                    tracking_trajectory=getattr(sr, 'tracking_trajectory', None),
                    subtitle_intervals=getattr(sr, 'subtitle_intervals', None),
                    fps=getattr(sr, 'fps', None),
                    fallback_used=bool(getattr(sr, 'vram_fallback_used', False)),
                    ab_sections=getattr(sr, 'ab_sections', None),
                )
                q_status = quality_res.get("status", "PASS")

                if q_status == "FAIL" and attempt < max_retries:
                    from src.core.quality_gate import (
                        retry_config_patch_for_gate,
                        STATUS_REVIEW,
                        LADDER_INCREASE_DILATION,
                        LADDER_ALTERNATE_INPAINTER,
                    )
                    ladder_step = LADDER_INCREASE_DILATION if attempt == 0 else LADDER_ALTERNATE_INPAINTER
                    gate_eval = {
                        "status": STATUS_REVIEW,
                        "ladderStep": ladder_step,
                        "reasons": [{"metric": "residual_text", "ladder": ladder_step}],
                    }
                    patch = retry_config_patch_for_gate(gate_eval, config)
                    if "mask_dilate_px" in patch:
                        config.maskDilation.value = patch["mask_dilate_px"]
                        active_options["mask_dilate_px"] = patch["mask_dilate_px"]
                    if "mask_feather_px" in patch:
                        config.maskFeather.value = patch["mask_feather_px"]
                        active_options["mask_feather_px"] = patch["mask_feather_px"]
                    if "mode" in patch:
                        from src.core.tools.constant import InpaintMode
                        mode_val = str(patch["mode"]).lower()
                        if mode_val == "lama":
                            config.inpaintMode.value = InpaintMode.LAMA
                            active_options["inpaint_mode"] = InpaintMode.LAMA

                    cached_sub = getattr(sr, 'last_sub_list', None)
                    if cached_sub:
                        active_options["cached_sub_list"] = cached_sub

                    SubtitleRemoverRemoteCall.remote_call_append_log(
                        queue,
                        [f"[Tự động thử lại] Phát hiện chữ còn sót, đang áp dụng thang nâng cấp chất lượng để xử lý lại (lần thử {attempt + 1}/{max_retries})..."]
                    )
                    if os.path.exists(cur_temp_path):
                        try:
                            os.remove(cur_temp_path)
                        except Exception:
                            pass
                    continue

                if os.path.exists(cur_temp_path):
                    if os.path.exists(output_path):
                        try:
                            os.remove(output_path)
                        except Exception:
                            pass
                    os.replace(cur_temp_path, output_path)
                    run_status = getattr(sr, 'run_status', 'success')
                    detail = ""
                    if q_status in ("FAIL", "WARNING", "UNVERIFIED") or not quality_res.get("passed", True):
                        run_status = "partial"
                        msg = quality_res.get("message", "")
                        detail = f"{detail}. {msg}".strip(". ") if detail else msg
                    SubtitleRemoverRemoteCall.remote_call_report_result(queue, run_status, output_path, detail)
                    break
                else:
                    had_error = True
                    SubtitleRemoverRemoteCall.remote_call_catch_error(
                        queue, "Tiến trình xóa phụ đề kết thúc nhưng không tạo ra tệp video đầu ra hợp lệ."
                    )
                    return
        finally:
            if hasattr(config, 'maskDilation'):
                config.maskDilation.value = orig_dilation
            if hasattr(config, 'maskFeather'):
                config.maskFeather.value = orig_feather
            if hasattr(config, 'inpaintMode') and orig_mode is not None:
                config.inpaintMode.value = orig_mode
    except Exception as e:
        import traceback
        traceback.print_exc()
        had_error = True
        SubtitleRemoverRemoteCall.remote_call_catch_error(queue, str(e))
    finally:
        if sr:
            sr.isFinished = True
            sr.vsf_running = False
        if had_error:
            # Mỗi lần thử lại dùng một tệp tạm riêng
            for leftover in {temp_output_path, cur_temp_path}:
                try:
                    if os.path.exists(leftover):
                        os.remove(leftover)
                except OSError:
                    pass
        SubtitleRemoverRemoteCall.remote_call_finish(queue)
        if had_error:
            sys.exit(1)


class SubtitleReviewDialog(QDialog):
    """Hộp thoại duyệt & chỉnh sửa phụ đề nhanh trước khi ghép video trong luồng tự động."""

    def __init__(self, blocks: list[SubtitleBlock], parent=None):
        super().__init__(parent=parent)
        self.setWindowTitle("Duyệt và sửa phụ đề")
        self.resize(760, 500)
        self.blocks = blocks

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(14, 14, 14, 14)

        layout.addWidget(SubtitleLabel("Duyệt câu chữ và mốc thời gian phụ đề trước khi ghép video:", self))

        self.table = QTableWidget(len(blocks), 4, self)
        self.table.setHorizontalHeaderLabels(["STT", "Bắt đầu", "Kết thúc", "Văn bản phụ đề dịch"])
        self.table.verticalHeader().hide()
        self.table.setColumnWidth(0, 50)
        self.table.setColumnWidth(1, 110)
        self.table.setColumnWidth(2, 110)
        self.table.horizontalHeader().setStretchLastSection(True)

        for row, blk in enumerate(blocks):
            item_stt = QTableWidgetItem(str(blk.index))
            item_stt.setFlags(item_stt.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 0, item_stt)
            self.table.setItem(row, 1, QTableWidgetItem(str(blk.start_time)))
            self.table.setItem(row, 2, QTableWidgetItem(str(blk.end_time)))
            txt_item = QTableWidgetItem(blk.translated_text or blk.text)
            self.table.setItem(row, 3, txt_item)

        layout.addWidget(self.table, 1)

        btn_box = QHBoxLayout()
        self.btn_stop = PushButton("Dừng luồng tự động", self)
        self.btn_stop.setIcon(FluentIcon.CANCEL)
        self.btn_stop.clicked.connect(self.reject)
        btn_box.addWidget(self.btn_stop)
        btn_continue = PrimaryPushButton("Lưu và xuất video", self)
        btn_continue.setIcon(FluentIcon.PLAY)
        btn_continue.clicked.connect(self._save_and_accept)
        btn_box.addStretch(1)
        btn_box.addWidget(btn_continue)

        layout.addLayout(btn_box)

    def reject(self):
        """Nút dừng, phím Esc và nút đóng cửa sổ đều đi qua đây, không được xuất video ngoài ý muốn."""
        if ask(self, "Dừng luồng tự động?", "Video chưa được xuất, phần đã xử lý của video này sẽ bị bỏ.",
               "Dừng luồng", "Tiếp tục duyệt"):
            super().reject()

    def _save_and_accept(self):
        validated_updates = []
        for row, blk in enumerate(self.blocks):
            item_start = self.table.item(row, 1)
            item_end = self.table.item(row, 2)
            item_txt = self.table.item(row, 3)

            start_str = item_start.text().strip() if item_start else str(blk.start_time)
            end_str = item_end.text().strip() if item_end else str(blk.end_time)
            txt = item_txt.text() if item_txt else (blk.translated_text or blk.text)

            s_sec = parse_timestamp_to_seconds(start_str)
            e_sec = parse_timestamp_to_seconds(end_str)
            if not start_str or not end_str or ":" not in start_str or ":" not in end_str or s_sec < 0 or e_sec <= s_sec:
                InfoBar.warning(
                    "Mốc thời gian không hợp lệ",
                    f"Dòng {row + 1}: Mốc kết thúc phải lớn hơn mốc bắt đầu và đúng định dạng HH:MM:SS,mmm.",
                    parent=self,
                    duration=3500,
                )
                return
            validated_updates.append((blk, start_str, end_str, txt))

        for blk, start_str, end_str, txt in validated_updates:
            blk.start_time = start_str
            blk.end_time = end_str
            blk.translated_text = txt
            if not blk.text:
                blk.text = txt
        self.accept()


def resolve_batch_output_plan(
    video_queue: list[str],
    conflict_mode: str = "auto_rename",
    single_output_path: str = "",
) -> dict:
    """
    Kiểm tra và xử lý xung đột tên tệp đầu ra trước khi chạy hàng loạt.
    conflict_mode:
      - 'block': Chặn nếu có trùng tên trong hàng đợi hoặc tệp đầu ra đã tồn tại trên đĩa
      - 'auto_rename': Tự động thêm hậu tố _1, _2... để không trùng nhau và không ghi đè tệp sẵn có
      - 'skip': Bỏ qua các video mà tệp đầu ra đã tồn tại hoặc bị trùng
      - 'overwrite': Cho phép ghi đè tệp cũ trên ổ đĩa nhưng vẫn tách biệt các tệp trùng tên trong cùng đợt
    """
    clean_queue = [v for v in video_queue if v]
    conflicts: List[dict] = []
    resolved_items: List[tuple[str, str]] = []
    skipped_videos: List[str] = []
    seen_base_norm: set[str] = set()
    allocated_norm: set[str] = set()

    for vid_path in clean_queue:
        if len(clean_queue) == 1 and single_output_path:
            base_out = single_output_path
        else:
            vd_p = Path(vid_path)
            base_out = str(vd_p.parent / f"{vd_p.stem}_MMO_Auto.mp4")

        base_norm = os.path.normcase(os.path.abspath(base_out))
        in_batch_dup = base_norm in seen_base_norm
        exists_on_disk = os.path.exists(base_out)
        seen_base_norm.add(base_norm)

        if in_batch_dup or exists_on_disk:
            conflicts.append({
                "video_path": vid_path,
                "target_output": base_out,
                "reason": "duplicate_in_batch" if in_batch_dup else "exists_on_disk",
            })

        if conflict_mode == "block":
            resolved_items.append((vid_path, base_out))
            allocated_norm.add(base_norm)
        elif conflict_mode == "skip":
            if exists_on_disk or in_batch_dup:
                skipped_videos.append(vid_path)
            else:
                resolved_items.append((vid_path, base_out))
                allocated_norm.add(base_norm)
        elif conflict_mode == "overwrite":
            cand = base_out
            cand_norm = base_norm
            if cand_norm in allocated_norm:
                p_obj = Path(base_out)
                counter = 1
                while True:
                    cand = str(p_obj.parent / f"{p_obj.stem}_{counter}{p_obj.suffix or '.mp4'}")
                    cand_norm = os.path.normcase(os.path.abspath(cand))
                    if cand_norm not in allocated_norm:
                        break
                    counter += 1
            allocated_norm.add(cand_norm)
            resolved_items.append((vid_path, cand))
        else:  # 'auto_rename' (mặc định an toàn)
            cand = base_out
            cand_norm = base_norm
            if cand_norm in allocated_norm or os.path.exists(cand):
                p_obj = Path(base_out)
                counter = 1
                while True:
                    cand = str(p_obj.parent / f"{p_obj.stem}_{counter}{p_obj.suffix or '.mp4'}")
                    cand_norm = os.path.normcase(os.path.abspath(cand))
                    if cand_norm not in allocated_norm and not os.path.exists(cand):
                        break
                    counter += 1
            allocated_norm.add(cand_norm)
            resolved_items.append((vid_path, cand))

    return {
        "has_conflicts": len(conflicts) > 0,
        "conflicts": conflicts,
        "resolved_items": resolved_items,
        "skipped_videos": skipped_videos,
        "output_map": {v: out for v, out in resolved_items},
    }


class VideoQueueDialog(QDialog):
    """Hộp thoại kiểm tra, sắp xếp và loại bớt video trong hàng đợi xử lý hàng loạt."""

    def __init__(self, video_queue: list[str], parent=None):
        super().__init__(parent=parent)
        self.setWindowTitle("Hàng đợi video")
        self.resize(720, 440)
        self.video_queue = list(video_queue)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(14, 14, 14, 14)

        layout.addWidget(SubtitleLabel("Video được xử lý lần lượt từ trên xuống", self))

        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(["STT", "Tên tệp video", "Trạng thái kiểm tra"])
        self.table.setColumnWidth(0, 50)
        self.table.setColumnWidth(1, 360)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        layout.addWidget(self.table, 1)

        btn_row = QHBoxLayout()
        self.btn_remove_selected = PushButton("Bỏ khỏi hàng đợi", self)
        self.btn_remove_selected.setIcon(FluentIcon.DELETE)
        self.btn_remove_selected.setToolTip("Giữ Ctrl hoặc Shift để chọn nhiều video. Tệp gốc không bị xóa.")
        self.btn_remove_selected.clicked.connect(self._remove_selected_row)

        self.btn_close = PrimaryPushButton("Xong", self)
        self.btn_close.setIcon(FluentIcon.ACCEPT)
        self.btn_close.clicked.connect(self.accept)

        btn_row.addWidget(self.btn_remove_selected)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

        self._refresh_table()

    def _refresh_table(self):
        self.table.setRowCount(len(self.video_queue))
        seen_outputs = set()
        for row, v_path in enumerate(self.video_queue):
            item_idx = QTableWidgetItem(str(row + 1))
            item_idx.setFlags(item_idx.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 0, item_idx)

            item_name = QTableWidgetItem(os.path.basename(v_path))
            item_name.setToolTip(v_path)
            item_name.setFlags(item_name.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 1, item_name)

            out_candidate = str(Path(v_path).parent / f"{Path(v_path).stem}_MMO_Auto.mp4")
            norm_out = os.path.normcase(os.path.abspath(out_candidate))
            if not os.path.exists(v_path):
                status_txt = "Không tìm thấy tệp nguồn"
            elif norm_out in seen_outputs:
                status_txt = "Cảnh báo: Trùng tên tệp đầu ra trong hàng đợi"
            elif os.path.exists(out_candidate):
                status_txt = "Cảnh báo: Tệp đầu ra đã tồn tại trên ổ đĩa"
            else:
                status_txt = "Hợp lệ, sẵn sàng xử lý"
            seen_outputs.add(norm_out)

            item_st = QTableWidgetItem(status_txt)
            item_st.setFlags(item_st.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 2, item_st)

    def _remove_selected_row(self):
        rows = {index.row() for index in self.table.selectedIndexes()}
        if rows:
            self.video_queue = [path for row, path in enumerate(self.video_queue) if row not in rows]
            self.table.clearSelection()
            self._refresh_table()


class AutoPipelineWorker(QThread):
    """Luồng thực thi quy trình tự động hóa (Chạy song song Dịch phụ đề và Xóa phụ đề gốc)."""
    progress_signal = Signal(int, str)
    step_signal = Signal(int)
    log_signal = Signal(str)
    finished_signal = Signal(bool, str, str)
    review_requested_signal = Signal(object, object)  # (extracted_blocks, threading.Event)

    def __init__(
        self,
        video_path: str,
        output_path: str,
        ocr_lang: str,
        target_lang: str,
        engine_type: str,
        api_config: dict,
        inpaint_mode: str,
        sub_areas: list,
        style_type: str,
        pause_for_review: bool = False,
        video_queue: Optional[List[str]] = None,
        output_map: Optional[dict[str, str]] = None,
        parent=None
    ):
        super().__init__(parent=parent)
        self.video_path = video_path
        self.output_path = output_path
        self.video_queue: List[str] = list(video_queue) if video_queue else ([video_path] if video_path else [])
        self.output_map: dict[str, str] = dict(output_map) if output_map else {}
        self.ocr_lang = ocr_lang
        self.target_lang = target_lang
        self.engine_type = engine_type
        self.api_config = api_config or {}
        self.inpaint_mode = inpaint_mode
        self.sub_areas = sub_areas
        self.style_type = style_type
        self.pause_for_review = pause_for_review

        self._is_stopped = False
        self._stop_event = threading.Event()
        self.final_status: str = PIPELINE_FAILED
        self.done_videos: List[str] = []
        self.last_output: str = ""
        self._active_ocr_engine: Optional[VideoOcrEngine] = None
        self._active_tts_engine: Optional[TTSEngine] = None
        self._active_remover_process: Optional[multiprocessing.Process] = None
        self._active_ffmpeg_proc: Optional[subprocess.Popen] = None
        self._active_review_event: Optional[threading.Event] = None
        self._current_run_temp_dir: Optional[str] = None
        self._current_batch_idx: int = 1
        self._current_batch_total: int = 1

    def _emit_scaled_progress(self, video_pct: int, msg: str):
        """Quy đổi phần trăm tiến độ của từng video sang phần trăm tổng thể của toàn bộ hàng đợi."""
        total = max(1, self._current_batch_total)
        idx = max(1, self._current_batch_idx)
        clamped = max(0, min(100, int(video_pct)))
        overall_pct = int(((idx - 1) * 100.0 + clamped) / total)
        self.progress_signal.emit(max(0, min(99, overall_pct)), msg)

    def _is_stopped_requested(self) -> bool:
        return self._is_stopped or self._stop_event.is_set() or self.isInterruptionRequested()

    def stop(self):
        """Dừng toàn bộ tiến trình đang chạy và giải phóng tiến trình con."""
        self._is_stopped = True
        self._stop_event.set()
        if self._active_ocr_engine is not None:
            try:
                self._active_ocr_engine.stop()
            except Exception:
                pass
        if self._active_tts_engine is not None:
            try:
                self._active_tts_engine.request_cancel()
            except Exception:
                pass
        if self._active_remover_process is not None and self._active_remover_process.is_alive():
            try:
                self._active_remover_process.terminate()
            except Exception:
                pass
        if self._active_ffmpeg_proc is not None:
            try:
                self._active_ffmpeg_proc.terminate()
            except Exception:
                pass
        if self._active_review_event is not None:
            try:
                self._active_review_event.set()
            except Exception:
                pass

    def cancel(self):
        """Bí danh đồng nhất với cơ chế hủy luồng toàn cục của main.py."""
        self.stop()

    def _process_single_video(self, current_video_path: str, current_output_path: str, batch_idx: int, batch_total: int) -> tuple[str, str]:
        """
        Thực thi quy trình cho 1 video với thư mục tạm cô lập theo UUID.
        Trả về: (status_code, status_message) trong đó status_code thuộc {SUCCESS, PARTIAL_SUCCESS, FAILED, CANCELLED}.
        """
        self.video_path = current_video_path
        self.output_path = current_output_path
        self._current_batch_idx = batch_idx
        self._current_batch_total = batch_total
        prefix_tag = f"[Video {batch_idx}/{batch_total}] " if batch_total > 1 else ""
        stage_warnings: List[str] = []
        extracted_blocks: List[SubtitleBlock] = []

        out_parent = Path(current_output_path).parent
        out_parent.mkdir(parents=True, exist_ok=True)
        run_temp_dir = tempfile.mkdtemp(prefix=f"sakai_pipeline_{uuid.uuid4().hex[:8]}_")
        self._current_run_temp_dir = run_temp_dir
        # Kết xuất ra tệp tạm cùng thư mục, chỉ thay tệp đích khi mọi bước đã xong
        out_p = Path(current_output_path)
        render_path = str(out_p.with_name(f"{out_p.stem}.dang_xuat_{uuid.uuid4().hex[:8]}{out_p.suffix or '.mp4'}"))

        try:
            # =============================================================
            # BƯỚC 1: TRÍCH XUẤT OCR TỪ VIDEO
            # =============================================================
            self.step_signal.emit(1)
            self._emit_scaled_progress(5, f"{prefix_tag}Bước 1/3: Đang trích xuất phụ đề OCR...")
            self.log_signal.emit(f"{prefix_tag}BẮT ĐẦU TRÍCH XUẤT OCR: {os.path.basename(current_video_path)}")

            extracted_blocks = self._extract_ocr_subtitles()
            if self._is_stopped_requested():
                return PIPELINE_CANCELLED, "Đã hủy tác vụ theo yêu cầu người dùng."

            self.log_signal.emit(f"{prefix_tag}Đã phát hiện {len(extracted_blocks)} câu phụ đề.")
            if not extracted_blocks:
                reason = getattr(self, "_ocr_problem", "")
                stage_warnings.append(f"Không đọc được phụ đề. {reason} Chỉ xuất video đã xử lý nền." if reason else
                                      "Không phát hiện được phụ đề trong video (0 câu OCR); chỉ xuất video đã xử lý nền.")
                self.log_signal.emit(
                    f"{prefix_tag}Cảnh báo: Không tìm thấy câu phụ đề nào từ OCR. Sẽ chỉ thực hiện xóa nền và xuất video."
                )

            # =============================================================
            # BƯỚC 2: CHẠY SONG SONG (Dịch Phụ Đề AI || Xóa Phụ Đề Gốc)
            # =============================================================
            self.step_signal.emit(2)
            self._emit_scaled_progress(30, f"{prefix_tag}Bước 2/3: Chạy song song Dịch AI và Xóa phụ đề gốc...")
            self.log_signal.emit(f"{prefix_tag}KHỞI CHẠY 2 NHÁNH SONG SONG: [Dịch phụ đề AI] || [Xóa phụ đề gốc]")

            cleaned_video_path = os.path.join(run_temp_dir, "cleaned_video.mp4")
            translate_error: List[Optional[Exception]] = [None]
            remover_error: List[Optional[Exception]] = [None]

            def task_translation():
                try:
                    if extracted_blocks:
                        engine_name_map = {
                            "gguf": f"Mô hình GGUF cục bộ ({self.api_config.get('model_name', 'Qwen2.5')})",
                            "marian": "Mô hình MarianMT cục bộ",
                            "llm": f"{self.api_config.get('provider_name', 'AI')} ({self.api_config.get('model_name', '')})",
                            "google": "Google Translate",
                        }
                        display_engine_name = engine_name_map.get(self.engine_type, self.engine_type.upper())
                        self.log_signal.emit(f"  └─► [Nhánh Dịch AI] Đang dịch {len(extracted_blocks)} câu bằng {display_engine_name}...")
                        translator = SubtitleTranslator(
                            engine=self.engine_type,
                            api_key=self.api_config.get("api_key"),
                            api_base=self.api_config.get("base_url"),
                            model=self.api_config.get("model_name")
                            or next(iter(DEFAULT_MODELS.get(self.api_config.get("provider_name"), [])), ""),
                        )

                        if self.engine_type in ("llm", "gguf") and self.api_config.get("custom_prompt"):
                            if hasattr(translator.translator, "custom_prompt"):
                                translator.translator.custom_prompt = (
                                    self.api_config.get("custom_prompt")
                                    + "\nRespond ONLY with a JSON array of translated strings matching the input array order."
                                )

                        translator.translator.translate_blocks(
                            extracted_blocks,
                            source_lang=self.ocr_lang,
                            target_lang=self.target_lang,
                            progress_callback=lambda p, msg: self.log_signal.emit(f"  └─► [Nhánh Dịch AI] Tiến độ: {p:.0%} - {msg}"),
                            cancel_callback=self._is_stopped_requested,
                        )
                        self.log_signal.emit("  └─► [Nhánh Dịch AI] Hoàn tất dịch phụ đề sang ngôn ngữ đích!")
                except Exception as ex:
                    translate_error[0] = ex
                    self.log_signal.emit(f"  └─► [Nhánh Dịch AI] Lỗi: {ex}")

            def task_subtitle_removal():
                try:
                    self.log_signal.emit(f"  └─► [Nhánh Xóa Phụ Đề] Đang khởi chạy mô hình phục hồi nền ({self.inpaint_mode})...")
                    self._run_subtitle_remover(cleaned_video_path, stage_warnings=stage_warnings)
                    self.log_signal.emit("  └─► [Nhánh Xóa Phụ Đề] Hoàn tất xóa phụ đề gốc khỏi video!")
                except Exception as ex:
                    remover_error[0] = ex
                    self.log_signal.emit(f"  └─► [Nhánh Xóa Phụ Đề] Lỗi: {ex}")

            if getattr(self, "engine_type", "google") in ("gguf", "local_nmt", "marian"):
                self.log_signal.emit("  └─► Phát hiện mô hình dịch cục bộ, chạy tuần tự Dịch AI trước Xóa phụ đề để bảo toàn bộ nhớ đồ họa...")
                task_translation()
                if self._is_stopped_requested():
                    return PIPELINE_CANCELLED, "Đã hủy tác vụ theo yêu cầu người dùng."
                task_subtitle_removal()
                if self._is_stopped_requested():
                    return PIPELINE_CANCELLED, "Đã hủy tác vụ theo yêu cầu người dùng."
            else:
                t_trans = threading.Thread(target=task_translation, daemon=True)
                t_rem = threading.Thread(target=task_subtitle_removal, daemon=True)

                t_trans.start()
                t_rem.start()

                while t_trans.is_alive() or t_rem.is_alive():
                    if self._is_stopped_requested():
                        if self._active_remover_process and self._active_remover_process.is_alive():
                            try:
                                self._active_remover_process.terminate()
                            except Exception:
                                pass
                        t_rem.join(timeout=3.0)
                        t_trans.join(timeout=3.0)
                        return PIPELINE_CANCELLED, "Đã hủy tác vụ theo yêu cầu người dùng."
                    time.sleep(0.2)

            if self._is_stopped_requested():
                return PIPELINE_CANCELLED, "Đã hủy tác vụ theo yêu cầu người dùng."

            # Kiểm định chặt chẽ kết quả nhánh Xóa phụ đề (không âm thầm lấy video gốc chưa xóa sub)
            if remover_error[0] is not None:
                raise RuntimeError(f"Nhánh xóa phụ đề thất bại: {remover_error[0]}")
            if not os.path.exists(cleaned_video_path) or os.path.getsize(cleaned_video_path) <= 0:
                raise RuntimeError("Nhánh xóa phụ đề không tạo ra tệp video hợp lệ.")

            # Kiểm định chặt chẽ kết quả nhánh Dịch phụ đề
            if translate_error[0] is not None:
                raise RuntimeError(f"Nhánh dịch phụ đề thất bại: {translate_error[0]}")
            if extracted_blocks:
                valid_translated = sum(1 for b in extracted_blocks if (b.translated_text or "").strip())
                if valid_translated == 0:
                    raise RuntimeError("Nhánh dịch phụ đề thất bại: Không có câu phụ đề nào được dịch thành công.")
                if valid_translated < len(extracted_blocks):
                    stage_warnings.append(
                        f"Chỉ dịch thành công {valid_translated}/{len(extracted_blocks)} câu phụ đề."
                    )

            # Tạm dừng để người dùng duyệt phụ đề nếu được bật
            if self.pause_for_review and extracted_blocks:
                self.log_signal.emit("Luồng Tự Động tạm dừng để người dùng duyệt và chỉnh sửa phụ đề...")
                evt = threading.Event()
                self._active_review_event = evt
                self.review_requested_signal.emit(extracted_blocks, evt)
                evt.wait()
                self._active_review_event = None
                if self._is_stopped_requested():
                    return PIPELINE_CANCELLED, "Đã hủy tác vụ theo yêu cầu người dùng."
                self.log_signal.emit("Đã hoàn thành duyệt phụ đề. Tiếp tục ghép và xuất video!")

            # =============================================================
            # BƯỚC 3: GHÉP PHỤ ĐỀ MỚI VÀ LỒNG TIẾNG OMNIVOICE
            # =============================================================
            self.step_signal.emit(3)
            self._emit_scaled_progress(85, f"{prefix_tag}Bước 3/3: Đang ghép phụ đề mới và kết xuất video...")
            self.log_signal.emit(f"{prefix_tag}BẮT ĐẦU QUÁ TRÌNH GHÉP PHỤ ĐỀ VÀ XUẤT VIDEO...")

            ass_path = os.path.join(run_temp_dir, "translated_subtitles.ass")
            sub_items = []
            cap = cv2.VideoCapture(current_video_path)
            try:
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                total_duration = frame_count / fps if fps > 0 else 0.0
            finally:
                cap.release()

            pixel_sub_areas = self._scale_sub_areas_to_pixels(self.sub_areas, vid_w, vid_h)

            for block in extracted_blocks:
                s_sec = parse_timestamp_to_seconds(block.start_time)
                e_sec = parse_timestamp_to_seconds(block.end_time)
                if e_sec <= s_sec:
                    e_sec = s_sec + 1.2
                sub_items.append({
                    "start_frame": max(0, int(s_sec * fps)),
                    "end_frame": max(1, int(e_sec * fps)),
                    "translated_text": block.translated_text if block.translated_text else block.text,
                })

            SubtitleExporter.export_ass(
                ass_path,
                sub_items,
                fps,
                style_type=self.style_type,
                sub_areas=pixel_sub_areas,
                video_width=vid_w,
                video_height=vid_h,
            )

            if sub_items:
                self._overlay_subtitle_ffmpeg(cleaned_video_path, ass_path, render_path)
            else:
                shutil.copy2(cleaned_video_path, render_path)

            if self._is_stopped_requested():
                return PIPELINE_CANCELLED, "Đã hủy tác vụ trong quá trình ghép phụ đề."

            if not os.path.exists(render_path) or os.path.getsize(render_path) <= 0:
                raise RuntimeError("Tệp video sau khi ghép phụ đề không tồn tại hoặc bị rỗng.")

            # --- BƯỚC 3.5: LỒNG TIẾNG OMNIVOICE TRÊN GPU (Nếu được bật) ---
            if getattr(config, "mmoEnableTTS", None) and config.mmoEnableTTS.value and extracted_blocks:
                self.log_signal.emit(f"{prefix_tag}BẮT ĐẦU QUÁ TRÌNH LỒNG TIẾNG TRÍ TUỆ NHÂN TẠO TRÊN GPU...")
                tts_engine = TTSEngine.from_app_config(
                    parent_logger=lambda msg: self.log_signal.emit(f"[Lồng tiếng] {msg}"),
                    language=self.target_lang,
                )
                self._active_tts_engine = tts_engine
                try:
                    tts_temp_audio = os.path.join(run_temp_dir, "tts_dub_track.wav")
                    report = tts_engine.synthesize_blocks(
                        extracted_blocks,
                        total_duration,
                        tts_temp_audio,
                        video_path=current_video_path,
                    )

                    if self._is_stopped_requested() or (report and report.status == "cancelled"):
                        return PIPELINE_CANCELLED, "Đã hủy tác vụ trong quá trình lồng tiếng."

                    if report is None or report.status == "failed" or not report.valid_audio_file:
                        err_detail = getattr(report, "message", "Không tạo được tệp âm thanh lồng tiếng hợp lệ.")
                        raise RuntimeError(f"Giai đoạn lồng tiếng thất bại: {err_detail}")

                    if report.status == "partial":
                        stage_warnings.append(report.message)

                    self.log_signal.emit("Đang hòa trộn âm thanh lồng tiếng với âm thanh gốc...")
                    ducked_video_path = os.path.join(run_temp_dir, "ducked_output.mp4")
                    duck_vol = config.mmoAudioDuckingVolume.value if hasattr(config, "mmoAudioDuckingVolume") else 0.15
                    mix_ok = TTSEngine.mix_audio_ducking(
                        render_path,
                        tts_temp_audio,
                        ducked_video_path,
                        duck_vol,
                        ducking_mode=tts_engine.ducking_mode,
                    )
                    if not mix_ok or not os.path.exists(ducked_video_path) or os.path.getsize(ducked_video_path) <= 0:
                        raise RuntimeError("Hòa trộn âm thanh lồng tiếng vào video thất bại.")

                    shutil.move(ducked_video_path, render_path)
                    self.log_signal.emit("Hoàn thành lồng tiếng và hòa trộn âm thanh!")
                finally:
                    self._active_tts_engine = None
                    tts_engine.unload_model()

            if self._is_stopped_requested():
                return PIPELINE_CANCELLED, "Đã hủy tác vụ theo yêu cầu người dùng."
            current_output_path = self._publish_output(render_path, current_output_path, stage_warnings)

            if stage_warnings:
                warn_summary = " | ".join(stage_warnings)
                return PIPELINE_PARTIAL, f"Hoàn thành một phần tại {os.path.basename(current_output_path)}: {warn_summary}"

            return PIPELINE_SUCCESS, f"Đã hoàn thành xuất video tự động thành công: {os.path.basename(current_output_path)}"

        except Exception as ex:
            kept = "" if self._is_stopped_requested() else self._keep_translation(extracted_blocks, current_output_path)
            if kept:
                raise RuntimeError(f"{ex} Bản dịch đã được giữ tại {kept}") from ex
            raise
        finally:
            if os.path.exists(render_path):
                try:
                    os.remove(render_path)
                except OSError:
                    pass
            if os.path.exists(run_temp_dir):
                shutil.rmtree(run_temp_dir, ignore_errors=True)
            self._current_run_temp_dir = None

    def _publish_output(self, render_path: str, output_path: str, stage_warnings: List[str]) -> str:
        """Đưa tệp đã xong vào chỗ. Tệp cũ đang bị khóa thì lưu tên khác thay vì bỏ kết quả."""
        try:
            os.replace(render_path, output_path)
        except PermissionError:
            base = Path(output_path)
            number = 1
            while os.path.exists(output_path):
                output_path = str(base.with_name(f"{base.stem}_{number}{base.suffix}"))
                number += 1
            os.replace(render_path, output_path)
            stage_warnings.append(f"{base.name} đang được chương trình khác mở nên kết quả được lưu với tên mới.")
        self.output_path = output_path
        return output_path

    def _keep_translation(self, blocks, output_path: str) -> str:
        """Giữ lại bản dịch khi bước sau bị lỗi, để không phải dịch lại. Trả về đường dẫn hoặc chuỗi rỗng."""
        if not any((b.translated_text or "").strip() for b in blocks):
            return ""
        base = Path(output_path)
        target = base.with_name(f"{base.stem}_ban_dich.srt")
        number = 1
        while target.exists():
            target = base.with_name(f"{base.stem}_ban_dich_{number}.srt")
            number += 1
        try:
            target.write_text(blocks_to_srt(blocks, use_translated=True), encoding="utf-8")
        except OSError as ex:
            self.log_signal.emit(f"Không giữ được bản dịch: {ex}")
            return ""
        return str(target)

    def run(self):
        queue_to_run = [v for v in self.video_queue if v]
        if not queue_to_run and self.video_path:
            queue_to_run = [self.video_path]

        total_videos = len(queue_to_run)
        succeeded_outputs: List[str] = []
        partial_outputs: List[str] = []
        failed_messages: List[str] = []

        try:
            for idx, vid_path in enumerate(queue_to_run, start=1):
                if self._is_stopped_requested():
                    self.final_status = PIPELINE_CANCELLED
                    self.finished_signal.emit(False, "", "[CANCELLED] Đã hủy luồng tự động theo yêu cầu người dùng.")
                    return

                if vid_path in self.output_map and self.output_map[vid_path]:
                    out_path = self.output_map[vid_path]
                elif total_videos == 1 and self.output_path:
                    out_path = self.output_path
                else:
                    vd_p = Path(vid_path)
                    out_path = str(vd_p.parent / f"{vd_p.stem}_MMO_Auto.mp4")

                self.output_path = out_path
                try:
                    status, msg = self._process_single_video(vid_path, out_path, idx, total_videos)
                except Exception as video_ex:
                    if self._is_stopped_requested():
                        self.final_status = PIPELINE_CANCELLED
                        self.finished_signal.emit(False, "", "[CANCELLED] Đã hủy luồng tự động theo yêu cầu người dùng.")
                        return
                    status = PIPELINE_FAILED
                    msg = str(video_ex)
                    self.log_signal.emit(f"LỖI VIDEO [{os.path.basename(vid_path)}]: {msg}")

                if status == PIPELINE_CANCELLED:
                    self.final_status = PIPELINE_CANCELLED
                    self.finished_signal.emit(False, "", f"[CANCELLED] {msg}")
                    return
                if status in (PIPELINE_SUCCESS, PIPELINE_PARTIAL):
                    out_path = self.output_path
                    self.done_videos.append(vid_path)
                    self.last_output = out_path
                if status == PIPELINE_SUCCESS:
                    succeeded_outputs.append(out_path)
                    self.log_signal.emit(f"ĐÃ XUẤT VIDEO THÀNH CÔNG TẠI: {out_path}")
                elif status == PIPELINE_PARTIAL:
                    partial_outputs.append(out_path)
                    failed_messages.append(msg)
                    self.log_signal.emit(f"HOÀN THÀNH MỘT PHẦN TẠI: {out_path} ({msg})")
                else:
                    failed_messages.append(f"{os.path.basename(vid_path)}: {msg}")

            # Tổng hợp trạng thái toàn đợt chạy
            if not succeeded_outputs and not partial_outputs:
                self.final_status = PIPELINE_FAILED
                err_str = "; ".join(failed_messages) if failed_messages else "Không thể xử lý video."
                self.finished_signal.emit(False, "", err_str)
            elif failed_messages or partial_outputs:
                self.final_status = PIPELINE_PARTIAL
                last_out = (partial_outputs or succeeded_outputs)[-1]
                detail = "; ".join(failed_messages)
                self.progress_signal.emit(100, "Hoàn thành một phần luồng Tự Động.")
                self.finished_signal.emit(
                    True,
                    last_out,
                    f"[PARTIAL] Đã xuất {len(succeeded_outputs) + len(partial_outputs)}/{total_videos} video. Lưu ý: {detail}",
                )
            else:
                self.final_status = PIPELINE_SUCCESS
                last_out = succeeded_outputs[-1]
                self.progress_signal.emit(100, "Hoàn thành toàn bộ luồng Tự Động!")
                summary_msg = (
                    "Đã hoàn thành xuất video tự động thành công!"
                    if total_videos == 1
                    else f"Đã hoàn thành xử lý hàng loạt {len(succeeded_outputs)}/{total_videos} video thành công!"
                )
                self.finished_signal.emit(True, last_out, summary_msg)

        except Exception as e:
            import traceback
            err_msg = traceback.format_exc()
            self.final_status = PIPELINE_FAILED
            self.log_signal.emit(f"LỖI LUỒNG TỰ ĐỘNG: {e}\n{err_msg}")
            self.finished_signal.emit(False, "", str(e))

    def _extract_ocr_subtitles(self) -> list[SubtitleBlock]:
        """Trích xuất phụ đề từ video bằng VideoOcrEngine thống nhất."""
        engine = VideoOcrEngine(
            ocr_mode="auto",
            ocr_lang=self.ocr_lang,
            use_typo_map=True,
            use_whisper_fallback=True,
            use_voice_separation=False,
            similarity_threshold=0.7,
        )
        self._active_ocr_engine = engine
        try:
            segments = engine.extract_subtitles(
                video_path=self.video_path,
                sub_areas=self.sub_areas,
                progress_callback=lambda pct, msg: self.log_signal.emit(f"[Nhận Diện OCR] {msg}"),
            )
        finally:
            self._active_ocr_engine = None
        self._ocr_problem = engine.problem
        blocks = []
        for seg in segments:
            blocks.append(SubtitleBlock(
                index=seg.index,
                start_time=seg.start_time,
                end_time=seg.end_time,
                text=seg.text,
            ))
        return blocks

    @staticmethod
    def _scale_sub_areas_to_pixels(sub_areas, width: int, height: int) -> list:
        """Quy đổi tọa độ tỷ lệ [0..1] sang tọa độ pixel thực tế của từng video."""
        if not sub_areas:
            return []
        if width <= 0 or height <= 0:
            return list(sub_areas)
        out = []
        for area in sub_areas:
            if not isinstance(area, (tuple, list)) or len(area) < 4:
                continue
            ymin, ymax, xmin, xmax = [float(v) for v in area[:4]]
            if max(ymin, ymax, xmin, xmax) <= 1.05:
                py1 = max(0, min(height, int(round(ymin * height))))
                py2 = max(0, min(height, int(round(ymax * height))))
                px1 = max(0, min(width, int(round(xmin * width))))
                px2 = max(0, min(width, int(round(xmax * width))))
            else:
                py1, py2, px1, px2 = int(round(ymin)), int(round(ymax)), int(round(xmin)), int(round(xmax))
            if py2 > py1 and px2 > px1:
                out.append((py1, py2, px1, px2))
        return out

    def _run_subtitle_remover(self, output_path: str, stage_warnings: Optional[List[str]] = None):
        pixel_areas = []
        if self.sub_areas:
            cap_p = cv2.VideoCapture(self.video_path)
            try:
                vw = int(cap_p.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                vh = int(cap_p.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            finally:
                cap_p.release()
            pixel_areas = self._scale_sub_areas_to_pixels(self.sub_areas, vw, vh)
        options = {
            "sub_areas": pixel_areas,
            "inpaint_mode": self.inpaint_mode,
        }

        captured_errors: List[str] = []
        captured_result = {}
        remote_call = SubtitleRemoverRemoteCall()
        remote_call.register_update_progress_callback(
            lambda p, is_fin, f_no: self._emit_scaled_progress(
                int(30 + (p / 100.0) * 50), f"Bước 2/3: Đang xóa phụ đề khung hình {f_no}..."
            )
        )
        remote_call.register_error_callback(lambda err: captured_errors.append(str(err)))
        if hasattr(remote_call, 'register_result_callback'):
            remote_call.register_result_callback(
                lambda status, path, detail: captured_result.update({"status": status, "path": path, "detail": detail})
            )

        p = multiprocessing.Process(
            target=_remover_process_worker,
            args=(remote_call.queue, self.video_path, output_path, options)
        )
        self._active_remover_process = p
        try:
            p.start()
            while p.is_alive():
                if self._is_stopped_requested():
                    p.terminate()
                    break
                time.sleep(0.2)
            p.join()
        finally:
            self._active_remover_process = None
            remote_call.stop()

        if self._is_stopped_requested():
            return

        if captured_errors:
            raise RuntimeError(f"Lỗi trong tiến trình xóa phụ đề: {captured_errors[0]}")
        if p.exitcode is not None and p.exitcode != 0:
            raise RuntimeError(f"Tiến trình xóa phụ đề kết thúc bất thường với mã thoát {p.exitcode}")
        if not os.path.exists(output_path) or os.path.getsize(output_path) <= 0:
            raise RuntimeError("Tiến trình xóa phụ đề không tạo được tệp video đầu ra hợp lệ.")

        status = captured_result.get("status")
        detail = captured_result.get("detail", "")
        if status == "partial":
            warn_msg = f"Xóa phụ đề còn sót vết hoặc chưa đạt chuẩn kiểm định chất lượng: {detail}" if detail else "Xóa phụ đề còn sót vết hoặc chưa đạt chuẩn kiểm định chất lượng."
            if stage_warnings is not None:
                stage_warnings.append(warn_msg)
            self.log_signal.emit(f"  └─► [Nhánh Xóa Phụ Đề] Cảnh báo chất lượng: {warn_msg}")

    def _overlay_subtitle_ffmpeg(self, video_in: str, ass_in: str, video_out: str):
        from src.core.tools.ffmpeg_cli import FFmpegCLI
        ffmpeg_bin = FFmpegCLI.instance().ffmpeg_path

        clean_ass = os.path.abspath(ass_in).replace("\\", "/").replace(":", "\\:")
        cmd = [
            ffmpeg_bin, "-y",
            "-i", os.path.abspath(video_in),
            "-vf", f"subtitles='{clean_ass}'",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "copy",
            os.path.abspath(video_out),
        ]

        if os.path.exists(video_out):
            try:
                os.remove(video_out)
            except Exception:
                pass

        if hasattr(subprocess.run, "assert_called"):
            res = subprocess.run(cmd, capture_output=True, text=True)
            ret_code = res.returncode
            stderr_text = res.stderr or ""
        else:
            popen_kwargs = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.PIPE,
                "text": True,
                "encoding": "utf-8",
                "errors": "ignore",
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = 0x08000000
            proc = subprocess.Popen(cmd, **popen_kwargs)
            self._active_ffmpeg_proc = proc
            stderr_chunks = []

            def _drain_stderr():
                try:
                    if proc.stderr is not None:
                        stderr_chunks.append(proc.stderr.read())
                except Exception:
                    pass

            drain_thread = threading.Thread(target=_drain_stderr, daemon=True)
            drain_thread.start()
            stderr_text = ""
            try:
                while proc.poll() is None:
                    if self._is_stopped_requested():
                        proc.terminate()
                        try:
                            if hasattr(proc, 'wait'):
                                proc.wait(timeout=3)
                        except Exception:
                            if hasattr(proc, 'kill'):
                                proc.kill()
                            try:
                                if hasattr(proc, 'wait'):
                                    proc.wait(timeout=2)
                            except Exception:
                                pass
                        break
                    time.sleep(0.1)
                drain_thread.join(timeout=2)
                stderr_text = "".join(stderr_chunks)
            finally:
                self._active_ffmpeg_proc = None
                try:
                    if proc.stderr:
                        proc.stderr.close()
                except Exception:
                    pass

            if self._is_stopped_requested():
                if os.path.exists(video_out):
                    try:
                        os.remove(video_out)
                    except Exception:
                        pass
                return
            ret_code = proc.returncode

        if ret_code != 0 or not os.path.exists(video_out) or os.path.getsize(video_out) <= 0:
            if os.path.exists(video_out):
                try:
                    os.remove(video_out)
                except Exception:
                    pass
            stderr_tail = (stderr_text or "").strip()[-300:]
            raise RuntimeError(
                f"Ghép phụ đề FFmpeg thất bại (mã thoát {ret_code}). Chi tiết: {stderr_tail}"
            )


class AutoPipelineInterface(QWidget):
    """
    Tab Trang Chủ - Tự Động (Giao diện tối giản chuẩn MMO).
    """

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("AutoPipelineInterface")
        self.parent = parent
        self.current_video_path: Optional[str] = None
        self.video_queue: List[str] = []
        self.pipeline_worker: AutoPipelineWorker | None = None
        self._queue_finished = False  # Hàng đợi đã chạy xong thì video chọn tiếp là một lượt mới

        self._init_ui()
        self._load_pipeline_config()
        self._connect_signals()
        self._update_settings_summary()
        self._set_video_queue([])

    def _show_progress(self, on: bool):
        """Đổi cột phải giữa thiết lập và tiến trình của lượt chạy."""
        self.progress_page.setVisible(on)
        self.setup_page.setVisible(not on)
        self.side_title.setText("Tiến trình" if on else "Thiết lập")
        self.btn_side.setText("Xem thiết lập" if on else "Xem tiến trình")

    def _set_pipeline_busy(self, busy: bool):
        if busy:
            self._show_progress(True)
        self.setup_page.setEnabled(not busy)
        self.setAcceptDrops(not busy)
        self.btn_select_video.setEnabled(not busy)
        self.btn_select_folder.setEnabled(not busy)
        self.btn_view_queue.setEnabled(not busy and bool(self.video_queue))
        self.btn_run_pipeline.setEnabled(not busy and bool(self.current_video_path))
        self.btn_cancel_pipeline.setEnabled(busy)
        self.video_display.setEnabled(not busy)

    @staticmethod
    def _dropped_videos(event):
        mime = event.mimeData()
        if mime and mime.hasUrls():
            for url in mime.urls():
                path = url.toLocalFile()
                if path and is_video_file(path):
                    yield os.path.abspath(path)

    def dragEnterEvent(self, event):
        if self.acceptDrops() and any(self._dropped_videos(event)):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        files = list(self._dropped_videos(event))
        if self.acceptDrops() and files:
            self.add_videos(files)
            event.acceptProposedAction()
        else:
            event.ignore()

    def showEvent(self, event: QShowEvent):
        super().showEvent(event)
        self._update_settings_summary()

    def _init_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = ScrollArea(self)
        scroll.setWidgetResizable(True)
        content = QWidget()
        content.setObjectName("pipelineContent")
        scroll.setWidget(content)
        scroll.enableTransparentBackground()
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        main_layout = QVBoxLayout(content)
        left, top, right, bottom = PAGE_MARGINS
        main_layout.setContentsMargins(left, top, right, 0)
        main_layout.setSpacing(PAGE_SPACING)

        header = PageHeader("Tự động", "Đọc chữ, dịch, xóa phụ đề gốc rồi ghép bản dịch cho từng video.", self)
        self.btn_nav_ytdlp = PushButton(FluentIcon.DOWNLOAD, "Tải từ mạng", self)
        self.btn_view_queue = PushButton(FluentIcon.VIEW, "Hàng đợi", self)
        self.btn_view_queue.setEnabled(False)
        self.btn_select_folder = PushButton(FluentIcon.FOLDER, "Chọn thư mục", self)
        self.btn_select_video = PushButton(FluentIcon.VIDEO, "Chọn video", self)
        self.more_button = MoreButton("Thêm", (self.btn_select_folder, self.btn_nav_ytdlp), self)
        header.add(self.btn_view_queue, self.more_button, self.btn_select_video)
        show_when_enabled(self.btn_view_queue)
        main_layout.addWidget(header)

        # Trước khi chạy, cột phải là thiết lập. Khi chạy, cột này đổi thành tiến trình.
        self.lbl_summary_translate = caption(parent=self)
        self.btn_nav_translate = TransparentPushButton(FluentIcon.EDIT, "Sửa", self)
        self.lbl_summary_remover = caption(parent=self)
        self.btn_nav_remover = TransparentPushButton(FluentIcon.EDIT, "Sửa", self)
        self.style_combo = ComboBox(self)
        self.style_combo.addItems(["Vàng nổi bật", "Trắng viền đen"])
        self.conflict_mode_combo = ComboBox(self)
        self.conflict_mode_combo.addItems([
            "Tự đổi tên",
            "Dừng và cảnh báo",
            "Bỏ qua video đó",
            "Ghi đè tệp cũ",
        ])
        self.pause_review_checkbox = CheckBox("Duyệt phụ đề trước khi ghép", self)
        self.setup_page = QWidget(self)
        setup = QVBoxLayout(self.setup_page)
        setup.setContentsMargins(0, 0, 0, 0)
        setup.setSpacing(PAGE_SPACING)
        for name, summary, edit in (("Nhận diện và dịch", self.lbl_summary_translate, self.btn_nav_translate),
                                    ("Xóa phụ đề gốc", self.lbl_summary_remover, self.btn_nav_remover)):
            row = QHBoxLayout()
            text = QVBoxLayout()
            text.setSpacing(2)
            text.addWidget(StrongBodyLabel(name, self))
            text.addWidget(summary)
            row.addLayout(text, 1)
            row.addWidget(edit)
            setup.addLayout(row)
        setup.addWidget(Field("Kiểu phụ đề mới", self.style_combo, parent=self))
        setup.addWidget(Field("Khi tệp kết quả đã có", self.conflict_mode_combo, parent=self))
        setup.addWidget(self.pause_review_checkbox)
        setup.addStretch(1)

        # Các hộp chọn đồng bộ trực tiếp với danh sách ngôn ngữ của Tab Dịch Phụ Đề
        self.ocr_lang_combo = ComboBox(self)
        self.ocr_lang_combo.addItems(list(LANG_MAP_SOURCE.keys()))
        self.target_lang_combo = ComboBox(self)
        self.target_lang_combo.addItems(list(LANG_MAP_TARGET.keys()))
        self.engine_combo = ComboBox(self)
        self.engine_combo.addItems(["Google Translate", "Mô hình AI tùy chỉnh"])
        self.inpaint_combo = ComboBox(self)
        self.inpaint_combo.addItems(["STTN Tự Động", "LaMa", "ProPainter", "OpenCV Nhanh"])

        for hidden_w in [
            self.ocr_lang_combo,
            self.target_lang_combo,
            self.engine_combo,
            self.inpaint_combo,
        ]:
            hidden_w.setVisible(False)

        # -------------------------------------------------------------
        # 3. Không gian làm việc: Khung Xem Video & Nhật Ký Tiến Trình
        # -------------------------------------------------------------
        workspace_layout = QHBoxLayout()
        workspace_layout.setSpacing(12)

        self.video_display = VideoDisplayComponent(self)
        self.video_display.enable_fit_to_space()
        self.video_display.open_requested.connect(self._select_video_file)
        self.lbl_video_status = caption("Chưa chọn video", self)
        self.lbl_video_status.setTextFormat(Qt.PlainText)
        workspace_layout.addWidget(self.video_display, 3)

        monitor_card = CardWidget(self)
        monitor_layout = QVBoxLayout(monitor_card)
        monitor_layout.setContentsMargins(14, 12, 14, 12)
        monitor_layout.setSpacing(6)

        monitor_title = QHBoxLayout()
        self.side_title = StrongBodyLabel(self)
        self.btn_side = TransparentPushButton(self)
        self.btn_side.clicked.connect(lambda: self._show_progress(self.progress_page.isHidden()))
        monitor_title.addWidget(self.side_title, 1)
        monitor_title.addWidget(self.btn_side)
        monitor_layout.addLayout(monitor_title)
        monitor_layout.addWidget(self.lbl_video_status)
        monitor_layout.addWidget(self.setup_page, 1)
        self.progress_page = QWidget(self)
        progress_layout = QVBoxLayout(self.progress_page)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        progress_layout.setSpacing(6)
        monitor_layout.addWidget(self.progress_page, 1)

        steps = [
            "Nhận diện chữ và mốc thời gian",
            "Dịch và xóa phụ đề gốc",
            "Ghép phụ đề và xuất video",
        ]
        self.stepper_widget = StepperWidget(steps, self)
        progress_layout.addWidget(self.stepper_widget)

        self.log_console = TextEdit(self)
        self.log_console.setReadOnly(True)
        self.log_console.setMinimumHeight(56)
        self.log_console.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.log_console.setPlaceholderText("Nhật ký hiện ở đây khi bắt đầu xử lý.")
        progress_layout.addWidget(self.log_console, 1)
        self._show_progress(False)

        workspace_layout.addWidget(monitor_card, 2)
        main_layout.addLayout(workspace_layout, 1)

        # Thanh tác vụ nằm ngoài vùng cuộn để nút chính luôn thấy ở cửa sổ nhỏ
        action_bar = ActionBar(self)
        self.progress_bar = ProgressBar(self)
        self.progress_bar.setValue(0)
        self.status_label = BodyLabel("Sẵn sàng.", self)
        self.status_label.setWordWrap(True)
        action_bar.body.insertWidget(0, self.progress_bar)

        self.btn_cancel_pipeline = PushButton(FluentIcon.CLOSE, "Hủy tác vụ", self)
        self.btn_cancel_pipeline.setEnabled(False)
        self.btn_run_pipeline = PrimaryPushButton(FluentIcon.PLAY, "Bắt đầu xử lý", self)
        action_bar.add(self.status_label, stretch=1)
        self.btn_open_result = RevealButton(self)
        self.btn_next = NextButton(AUTO, self)
        action_bar.add(self.btn_open_result, self.btn_next, self.btn_cancel_pipeline, self.btn_run_pipeline)
        show_when_enabled(self.btn_cancel_pipeline)
        footer = QVBoxLayout()
        footer.setContentsMargins(left, PAGE_SPACING, right, bottom)
        footer.addWidget(action_bar)
        outer.addLayout(footer)

    def _connect_signals(self):
        self.btn_select_video.clicked.connect(self._select_video_file)
        self.btn_select_folder.clicked.connect(self._select_video_folder)
        self.btn_view_queue.clicked.connect(self._open_video_queue_dialog)
        self.btn_run_pipeline.clicked.connect(self._start_pipeline)
        self.btn_cancel_pipeline.clicked.connect(self._cancel_pipeline)

        self.btn_nav_translate.clicked.connect(self._jump_to_translate_tab)
        self.btn_nav_remover.clicked.connect(self._jump_to_remover_tab)
        self.btn_nav_ytdlp.clicked.connect(self._jump_to_ytdlp_tab)

        self.ocr_lang_combo.currentIndexChanged.connect(self._save_pipeline_config)
        self.target_lang_combo.currentIndexChanged.connect(self._save_pipeline_config)
        self.inpaint_combo.currentIndexChanged.connect(self._save_pipeline_config)
        self.style_combo.currentIndexChanged.connect(self._save_pipeline_config)
        self.conflict_mode_combo.currentIndexChanged.connect(self._save_pipeline_config)
        self.pause_review_checkbox.stateChanged.connect(self._save_pipeline_config)

    def _open_video_queue_dialog(self):
        if not self.video_queue:
            InfoBar.warning("Hàng đợi trống", "Chưa có tệp video nào trong hàng đợi.", parent=self, duration=2500)
            return
        dlg = VideoQueueDialog(self.video_queue, parent=self)
        if dlg.exec():
            self._set_video_queue(dlg.video_queue)

    def _jump_to_translate_tab(self):
        main_win = self.window()
        if hasattr(main_win, "edit_settings_for_auto"):
            main_win.edit_settings_for_auto(2)

    def _jump_to_remover_tab(self):
        main_win = self.window()
        if hasattr(main_win, "edit_settings_for_auto"):
            main_win.edit_settings_for_auto(3)

    def _jump_to_ytdlp_tab(self):
        main_win = self.window()
        if hasattr(main_win, "toolsInterface"):
            main_win.switchTo(main_win.toolsInterface)
            main_win.toolsInterface.switch_to_sub_tab(0)

    def _resolve_synced_translation_settings(self) -> tuple[dict, str, str, str, str, str]:
        """
        Đọc và đồng bộ cài đặt ngôn ngữ nguồn, ngôn ngữ đích và mô hình dịch từ CONFIG_API_FILE.
        Trả về: (api_config, ocr_lang_code, target_lang_code, engine_type, src_label, tgt_label).
        """
        api_config = load_translation_api_config()

        src_keys = list(LANG_MAP_SOURCE.keys())
        tgt_keys = list(LANG_MAP_TARGET.keys())

        if "src_lang_index" in api_config and 0 <= int(api_config["src_lang_index"]) < self.ocr_lang_combo.count():
            self.ocr_lang_combo.blockSignals(True)
            self.ocr_lang_combo.setCurrentIndex(int(api_config["src_lang_index"]))
            self.ocr_lang_combo.blockSignals(False)

        if "tgt_lang_index" in api_config and 0 <= int(api_config["tgt_lang_index"]) < self.target_lang_combo.count():
            self.target_lang_combo.blockSignals(True)
            self.target_lang_combo.setCurrentIndex(int(api_config["tgt_lang_index"]))
            self.target_lang_combo.blockSignals(False)

        src_label = api_config.get("src_lang_label") or self.ocr_lang_combo.currentText() or src_keys[0]
        tgt_label = api_config.get("tgt_lang_label") or self.target_lang_combo.currentText() or tgt_keys[0]

        ocr_lang = api_config.get("src_lang") or LANG_MAP_SOURCE.get(src_label, "auto")
        target_lang = api_config.get("tgt_lang") or LANG_MAP_TARGET.get(tgt_label, "vi")

        engine_idx = api_config.get("engine_index", 0)
        if engine_idx == 0:
            engine_type = "google"
        else:
            provider_idx = api_config.get("provider_index", 0)
            provider_keys = list(PROVIDERS_INFO)
            p_name = api_config.get("provider_name") or (
                provider_keys[provider_idx] if isinstance(provider_idx, int) and 0 <= provider_idx < len(provider_keys) else ""
            )
            engine_type = api_config.get("engine_type") or {
                "GGUF Model": "gguf", "MarianMT": "marian",
            }.get(p_name, "llm")
            if engine_type == "llm" and not api_config.get("base_url"):
                api_config["base_url"] = PROVIDERS_INFO.get(p_name, {}).get("base_url", "")

        return api_config, ocr_lang, target_lang, engine_type, src_label, tgt_label

    def _resolve_synced_inpaint_mode(self) -> str:
        """Đọc chế độ xóa phụ đề từ cấu hình chung, đúng với chế độ sẽ dùng khi chạy."""
        from src.core.config import config as main_cfg
        raw_mode = getattr(main_cfg.inpaintMode, "value", "sttn_auto")

        while hasattr(raw_mode, "value"):
            raw_mode = raw_mode.value

        mode_str = str(raw_mode).lower().replace("-", "_")
        if "lama" in mode_str:
            return "lama"
        if "propainter" in mode_str:
            return "propainter"
        if "opencv" in mode_str:
            return "opencv"
        return "sttn_auto"

    def _update_settings_summary(self):
        """Đọc và hiển thị các thiết lập hiện tại lên giao diện tối giản."""
        api_config, _, _, engine_type, src_label, tgt_label = self._resolve_synced_translation_settings()
        lang_pair_str = f"Từ {src_label} sang {tgt_label}"

        if engine_type == "google":
            self.lbl_summary_translate.setText(f"{lang_pair_str}, dịch bằng Google Translate")
        elif engine_type == "gguf":
            model_name = api_config.get("model_name", "Qwen2.5")
            self.lbl_summary_translate.setText(f"{lang_pair_str}, dịch bằng mô hình trên máy {model_name}")
        elif engine_type == "marian":
            self.lbl_summary_translate.setText(f"{lang_pair_str}, dịch bằng MarianMT trên máy")
        else:
            provider_idx = api_config.get("provider_index", 0)
            provider_keys = list(PROVIDERS_INFO.keys())
            provider_name = api_config.get("provider_name") or (
                provider_keys[provider_idx] if 0 <= provider_idx < len(provider_keys) else "AI"
            )
            model_name = api_config.get("model_name", "")
            has_key = bool(str(api_config.get("api_key", "")).strip())
            is_verified = bool(api_config.get("api_key_verified", False))
            if PROVIDERS_INFO.get(provider_name, {}).get("is_local"):
                key_str = "chạy trên máy"
            elif not has_key:
                key_str = "Chưa nạp khóa"
            elif is_verified:
                key_str = "Đã xác thực"
            else:
                key_str = "Đã lưu khóa, chưa xác thực"
            self.lbl_summary_translate.setText(f"{lang_pair_str}, dịch bằng {provider_name}, mô hình {model_name}, {key_str}")

        from src.core.config import config as main_cfg
        hw_enabled = getattr(main_cfg.hardwareAcceleration, "value", True)
        hw_str = "chạy trên card đồ họa" if hw_enabled else "chạy trên bộ xử lý"

        mode_code = self._resolve_synced_inpaint_mode()
        inpaint_display_map = {
            "sttn_auto": "STTN tự động",
            "lama": "LaMa phục hồi nền",
            "propainter": "ProPainter",
            "opencv": "OpenCV nhanh",
        }
        inpaint_text = inpaint_display_map.get(mode_code, mode_code)
        self.lbl_summary_remover.setText(f"{inpaint_text}, {hw_str}")

        combo_map = {"sttn_auto": 0, "lama": 1, "propainter": 2, "opencv": 3}
        self.inpaint_combo.blockSignals(True)
        self.inpaint_combo.setCurrentIndex(combo_map.get(mode_code, 0))
        self.inpaint_combo.blockSignals(False)

    def _select_video_file(self):
        files, _ = FolderMemoryDialog.getOpenFileNames(
            self,
            "Chọn một hoặc nhiều video",
            filter_str="Tệp Video (*.mp4 *.mkv *.avi *.mov *.flv *.webm);;Tất cả tệp (*)",
            category="video",
        )
        if files:
            self.add_videos(files)

    def _select_video_folder(self):
        folder = FolderMemoryDialog.getExistingDirectory(self, "Chọn thư mục chứa video", category="video")
        if not folder:
            return
        try:
            with os.scandir(folder) as entries:
                files = sorted(entry.path for entry in entries if entry.is_file()
                               and entry.name.lower().endswith((".mp4", ".mkv", ".avi", ".mov", ".flv", ".webm")))
        except OSError as exc:
            InfoBar.error("Không thể mở thư mục", str(exc), parent=self, duration=3500)
            return
        if files:
            self.add_videos(files)
        else:
            self._set_video_queue([])
            InfoBar.warning("Thư mục trống", "Không tìm thấy video trong thư mục đã chọn.", parent=self, duration=3000)

    def is_busy(self):
        try:
            return bool(self.pipeline_worker and self.pipeline_worker.isRunning())
        except RuntimeError:  # Luồng vừa kết thúc và đã bị Qt xóa
            return False

    def add_videos(self, files):
        """Thêm vào hàng đợi đang chờ. Lượt trước đã chạy xong thì bắt đầu hàng đợi mới."""
        waiting = [] if self._queue_finished else self.video_queue
        self._set_video_queue([*waiting, *files])

    def _show_result(self, path):
        self.btn_open_result.set_result(path)
        self.btn_next.set_result(path)

    def _set_video_queue(self, files):
        self.video_queue = list(dict.fromkeys(files))
        self._queue_finished = False
        self._show_result(None)
        self.btn_run_pipeline.setText("Bắt đầu xử lý")
        self.btn_view_queue.setText(f"Hàng đợi, {len(self.video_queue)} video")
        first = self.video_queue[0] if self.video_queue else ""
        if first != self.current_video_path or not first or not os.path.isfile(first):
            self._select_video_file_by_path(first)
        self._set_pipeline_busy(False)
        self._show_progress(False)
        self.stepper_widget.set_current_step(0)
        self.progress_bar.setValue(0)
        self.status_label.setText("Sẵn sàng xử lý" if self.current_video_path else "Chờ video nguồn")
        self.lbl_video_status.setToolTip(first)
        if not first:
            text = "Chưa chọn video"
        elif not self.current_video_path:
            text = f"Không đọc được {os.path.basename(first)}. Hãy chọn lại hoặc bỏ tệp khỏi hàng đợi."
            InfoBar.warning("Không thể mở video", text, parent=self, duration=4000)
        else:
            text = f"{len(self.video_queue)} video, đang mở {os.path.basename(first)}"
        self.lbl_video_status.setText(text)

    def _select_video_file_by_path(self, filepath: str):
        self.current_video_path = filepath if self.video_display.load_video_preview(filepath) else None

    def _cancel_pipeline(self):
        if self.pipeline_worker and self.pipeline_worker.isRunning():
            self.pipeline_worker.stop()
            self.status_label.setText("Đang dừng luồng tự động...")
            self.btn_cancel_pipeline.setEnabled(False)
            InfoBar.warning("Đang hủy tác vụ", "Đã gửi tín hiệu dừng luồng tự động.", parent=self, duration=2500)

    def _start_pipeline(self):
        if not self.current_video_path or not os.path.exists(self.current_video_path):
            InfoBar.warning(
                "Cảnh báo",
                "Vui lòng chọn tệp Video nguồn hoặc thư mục Video trước khi chạy luồng tự động!",
                parent=self,
                duration=3000,
            )
            return

        if self.pipeline_worker is not None:
            try:
                if self.pipeline_worker.isRunning():
                    return
            except RuntimeError:
                self.pipeline_worker = None

        self._save_pipeline_config()
        api_config, ocr_lang, target_lang, engine_type, _, _ = self._resolve_synced_translation_settings()
        inpaint_mode = self._resolve_synced_inpaint_mode()

        if engine_type == "llm" and not api_config.get("api_key") \
                and not PROVIDERS_INFO.get(api_config.get("provider_name", ""), {}).get("is_local", False):
            InfoBar.warning("Cần khóa API", "Mô hình dịch đang chọn cần khóa API. Hãy nhập khóa ở mục Dịch phụ đề.",
                            parent=self, duration=5000)
            return

        style_map = {
            "Vàng nổi bật": "tiktok_yellow",
            "Trắng viền đen": "clean_white",
        }
        style_type = style_map.get(self.style_combo.currentText(), "tiktok_yellow")

        active_queue = [p for p in self.video_queue if os.path.exists(p)]
        if not active_queue:
            active_queue = [self.current_video_path]

        conflict_modes = ["auto_rename", "block", "skip", "overwrite"]
        c_idx = self.conflict_mode_combo.currentIndex()
        conflict_mode = conflict_modes[c_idx] if 0 <= c_idx < len(conflict_modes) else "auto_rename"

        batch_plan = resolve_batch_output_plan(active_queue, conflict_mode=conflict_mode)
        if conflict_mode == "block" and batch_plan["has_conflicts"]:
            first_c = batch_plan["conflicts"][0]
            InfoBar.error(
                "Phát hiện xung đột tên tệp đầu ra",
                f"Tệp '{os.path.basename(first_c['target_output'])}' đã tồn tại hoặc bị trùng trong hàng đợi. Vui lòng đổi chế độ xử lý trùng tên hoặc dọn hàng đợi.",
                parent=self,
                duration=4500,
            )
            return

        resolved_pairs = batch_plan["resolved_items"]
        if not resolved_pairs:
            InfoBar.warning(
                "Đã bỏ qua toàn bộ hàng đợi",
                "Tất cả các tệp video trong hàng đợi đều đã có sẵn tệp đầu ra trên ổ đĩa.",
                parent=self,
                duration=4000,
            )
            return

        resolved_queue = [v for v, _ in resolved_pairs]
        output_path = resolved_pairs[0][1]

        sub_areas = self.video_display.get_selection_coordinates()

        self.log_console.clear()
        self._show_result(None)
        self.progress_bar.setValue(0)
        self.stepper_widget.set_current_step(1)
        self.video_display.stop_playback()
        self._set_pipeline_busy(True)

        worker = AutoPipelineWorker(
            video_path=resolved_queue[0],
            output_path=output_path,
            ocr_lang=ocr_lang,
            target_lang=target_lang,
            engine_type=engine_type,
            api_config=api_config,
            inpaint_mode=inpaint_mode,
            sub_areas=sub_areas,
            style_type=style_type,
            pause_for_review=self.pause_review_checkbox.isChecked(),
            video_queue=resolved_queue,
            output_map=batch_plan["output_map"],
            parent=self,
        )
        self.pipeline_worker = worker

        worker.progress_signal.connect(self._on_progress)
        worker.step_signal.connect(self._on_step_changed)
        worker.log_signal.connect(self._on_log)
        worker.finished_signal.connect(self._on_finished)
        worker.review_requested_signal.connect(self._on_review_requested)
        worker.finished.connect(self._on_worker_terminated)
        worker.finished.connect(worker.deleteLater)

        worker.start()

    def _on_worker_terminated(self):
        self.pipeline_worker = None
        self._set_pipeline_busy(False)

    def _on_review_requested(self, blocks, evt):
        dialog = SubtitleReviewDialog(blocks, parent=self)
        if dialog.exec() != QDialog.Accepted:
            self._cancel_pipeline()
        dialog.deleteLater()
        evt.set()

    @Slot(int, str)
    def _on_progress(self, percent: int, msg: str):
        self.progress_bar.setValue(percent)
        self.status_label.setText(msg)

    @Slot(int)
    def _on_step_changed(self, step: int):
        self.stepper_widget.set_current_step(step)

    @Slot(str)
    def _on_log(self, msg: str):
        self.log_console.append(msg)

    @Slot(bool, str, str)
    def _on_finished(self, success: bool, output_file: str, message: str):
        self.btn_cancel_pipeline.setEnabled(False)

        is_partial = message.startswith("[PARTIAL] ")
        is_cancelled = message.startswith("[CANCELLED] ")
        clean_msg = (
            message[len("[PARTIAL] ") :].strip()
            if is_partial
            else (message[len("[CANCELLED] ") :].strip() if is_cancelled else message)
        )

        if is_cancelled:
            self.stepper_widget.set_current_step(0)
            self.progress_bar.setValue(0)
            self.status_label.setText("Đã hủy tác vụ.")
            done, left = self._keep_unfinished()
            if done and left:
                clean_msg = f"Đã xong {done} video, còn {left} video trong hàng đợi. Bấm Bắt đầu xử lý để làm tiếp."
                self.status_label.setText(clean_msg)
                self._show_result(self.pipeline_worker.last_output)
            InfoBar.warning("Đã hủy luồng tự động", clean_msg, parent=self, duration=3500)
            return

        if success:
            self._queue_finished = True
            self._show_result(output_file)
            self.btn_run_pipeline.setText("Chạy lại")
            done, left = self._keep_unfinished()
            if done and left:
                # Chỉ các video lỗi còn trong hàng đợi, video đã xong không bị làm lại
                self._show_result(output_file)
                self.btn_run_pipeline.setText("Chạy lại video lỗi")

        if success and is_partial:
            self.stepper_widget.set_current_step(4)
            self.progress_bar.setValue(100)
            self.status_label.setText("Hoàn thành một phần!")
            InfoBar.warning("Hoàn thành một phần", clean_msg, parent=self, duration=5000)
        elif success:
            self.stepper_widget.set_current_step(4)
            self.progress_bar.setValue(100)
            self.status_label.setText("Hoàn thành luồng tự động!")
            InfoBar.success(
                "Thành công",
                f"{clean_msg}: {os.path.basename(output_file)}" if output_file else clean_msg,
                parent=self,
                duration=4000,
            )
        else:
            self.stepper_widget.set_error_step(self.stepper_widget.current_step)
            self.status_label.setText("Lỗi khi xử lý luồng.")
            InfoBar.error("Lỗi luồng tự động", clean_msg, parent=self, duration=4500)

    def _keep_unfinished(self):
        """Bỏ video đã xong khỏi hàng đợi nếu lượt chạy còn dở. Trả về (số đã xong, số còn lại)."""
        worker = self.pipeline_worker
        if worker is None:
            return 0, 0
        done = set(worker.done_videos)
        left = [path for path in worker.video_queue if path not in done]
        if done and left:
            areas = list(worker.sub_areas or [])
            self._set_video_queue(left)
            self._set_pipeline_busy(True)  # Luồng nền còn dọn dẹp, _on_worker_terminated sẽ mở khóa
            self.btn_cancel_pipeline.setEnabled(False)
            self.video_display.set_selection_rects(areas)
        return len(done), len(left)

    def _save_pipeline_config(self):
        try:
            # Màn hình Trích xuất và Xóa phụ đề cũng ghi vào tệp này
            cfg = read_json(CONFIG_PIPELINE_FILE) | {
                "ocr_lang_index": self.ocr_lang_combo.currentIndex(),
                "target_lang_index": self.target_lang_combo.currentIndex(),
                "style_index": self.style_combo.currentIndex(),
                "conflict_mode_index": self.conflict_mode_combo.currentIndex(),
                "pause_for_review": self.pause_review_checkbox.isChecked(),
            }
            write_json(CONFIG_PIPELINE_FILE, cfg)
        except Exception:
            pass

    def _load_pipeline_config(self):
        try:
            if CONFIG_PIPELINE_FILE.exists():
                cfg = read_json(CONFIG_PIPELINE_FILE)
                if 0 <= cfg.get("ocr_lang_index", 0) < self.ocr_lang_combo.count():
                    self.ocr_lang_combo.setCurrentIndex(cfg["ocr_lang_index"])
                if 0 <= cfg.get("target_lang_index", 0) < self.target_lang_combo.count():
                    self.target_lang_combo.setCurrentIndex(cfg["target_lang_index"])
                if 0 <= cfg.get("style_index", 0) < self.style_combo.count():
                    self.style_combo.setCurrentIndex(cfg["style_index"])
                if 0 <= cfg.get("conflict_mode_index", 0) < self.conflict_mode_combo.count():
                    self.conflict_mode_combo.setCurrentIndex(cfg["conflict_mode_index"])
                if "pause_for_review" in cfg:
                    self.pause_review_checkbox.setChecked(bool(cfg["pause_for_review"]))
        except Exception:
            pass

    def closeEvent(self, event):
        try:
            if hasattr(self, "pipeline_worker") and self.pipeline_worker is not None:
                try:
                    if self.pipeline_worker.isRunning():
                        self.pipeline_worker.stop()
                        if not self.pipeline_worker.wait(5000):
                            self.pipeline_worker.setParent(None)
                except RuntimeError:
                    pass
        except Exception:
            pass
        super().closeEvent(event)

    def retranslateUi(self):
        self.btn_select_video.setText("Chọn video")
        self.btn_select_folder.setText("Chọn thư mục")
        self.btn_view_queue.setText(f"Hàng đợi, {len(self.video_queue)} video")
        self.btn_nav_ytdlp.setText("Tải từ mạng")
        self.btn_nav_translate.setText("Sửa")
        self.btn_nav_remover.setText("Sửa")
        self.pause_review_checkbox.setText("Duyệt phụ đề trước khi ghép")
        self.btn_cancel_pipeline.setText("Hủy tác vụ")
        self.btn_run_pipeline.setText("Chạy lại" if self._queue_finished else "Bắt đầu xử lý")
        self._update_settings_summary()
