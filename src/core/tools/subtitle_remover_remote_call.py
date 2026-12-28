# EN: Carries messages from the removal process back to the window through a queue, because
# two processes do not share memory.
# VI: Chuyển thông báo từ tiến trình xóa phụ đề về cửa sổ qua hàng đợi, vì hai tiến trình
# không dùng chung bộ nhớ.
import multiprocessing
import queue as queue_mod
import threading
from enum import Enum

class Command(Enum):
    FINISH = 0,
    PROGRESS = 1,
    LOG = 2,
    MANAGE_PROCESS = 3,
    ERROR = 4,
    UPDATE_PREVIEW_WITH_COMP = 5,
    RESULT = 6,

class SubtitleRemoverRemoteCall:
    """
    Lớp điều phối tín hiệu giữa tiến trình giao diện chính và tiến trình con xử lý video.
    """
    def __init__(self, maxsize: int = 128):
        self.queue = multiprocessing.Queue(maxsize=maxsize)
        self.callbacks = {}
        self.running = True
        threading.Thread(target=self.run, daemon=True).start()
    
    def run(self):
        try:
            while self.running:
                try:
                    cmd, args = self.queue.get(block=True, timeout=0.5)
                except queue_mod.Empty:
                    continue
                except (EOFError, OSError, ValueError):
                    break
                if cmd == Command.FINISH:
                    break
                callback = self.callbacks.get(cmd)
                if callback:
                    callback(*args)
        finally:
            self.running = False

    def stop(self):
        self.running = False
        try:
            self.queue.put_nowait((Command.FINISH, (None,)))
        except Exception:
            pass

    def register_update_progress_callback(self, callback):
        self.callbacks[Command.PROGRESS] = callback

    def register_log_callback(self, callback):
        self.callbacks[Command.LOG] = callback
    
    def register_manage_process_callback(self, callback):
        self.callbacks[Command.MANAGE_PROCESS] = callback

    def register_update_preview_with_comp_callback(self, callback):
        self.callbacks[Command.UPDATE_PREVIEW_WITH_COMP] = callback

    def register_error_callback(self, callback):
        self.callbacks[Command.ERROR] = callback

    def register_result_callback(self, callback):
        self.callbacks[Command.RESULT] = callback

    @staticmethod
    def _safe_put_nonblocking(queue, item):
        try:
            queue.put_nowait(item)
        except Exception:
            pass

    @staticmethod
    def _safe_put_with_timeout(queue, item, timeout: float = 2.0):
        try:
            queue.put(item, timeout=timeout)
        except Exception:
            pass

    @staticmethod
    def remote_call_update_progress(queue, progress, isFinished, frame_no=0):
        item = (Command.PROGRESS, (progress, isFinished, frame_no))
        if isFinished or int(progress) >= 100:
            SubtitleRemoverRemoteCall._safe_put_with_timeout(queue, item, timeout=1.0)
        else:
            SubtitleRemoverRemoteCall._safe_put_nonblocking(queue, item)

    @staticmethod
    def remote_call_append_log(queue, *args):
        SubtitleRemoverRemoteCall._safe_put_with_timeout(queue, (Command.LOG, (*args,)), timeout=2.0)

    @staticmethod
    def remote_call_finish(queue, *args):
        SubtitleRemoverRemoteCall._safe_put_with_timeout(queue, (Command.FINISH, (None,)), timeout=2.0)

    @staticmethod
    def remote_call_catch_error(queue, e):
        SubtitleRemoverRemoteCall._safe_put_with_timeout(queue, (Command.ERROR, (e,)), timeout=2.0)

    @staticmethod
    def remote_call_manage_process(queue, pid):
        SubtitleRemoverRemoteCall._safe_put_with_timeout(queue, (Command.MANAGE_PROCESS, (pid,)), timeout=2.0)

    @staticmethod
    def remote_call_update_preview_with_comp(queue, *args):
        SubtitleRemoverRemoteCall._safe_put_nonblocking(queue, (Command.UPDATE_PREVIEW_WITH_COMP, (*args,)))

    @staticmethod
    def remote_call_report_result(queue, status, output_path="", detail=""):
        SubtitleRemoverRemoteCall._safe_put_with_timeout(queue, (Command.RESULT, (status, output_path, detail)), timeout=2.0)