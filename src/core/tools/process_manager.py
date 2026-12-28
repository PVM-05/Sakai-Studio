# -*- coding: utf-8 -*-
# EN: Remembers the child processes, so they can all be stopped when the user cancels or
# closes the application.
# VI: Ghi nhớ các tiến trình con để dừng tất cả khi người dùng hủy hoặc đóng ứng dụng.
"""
EN: Manages and stops child processes.
VI: Quản lý và dừng các tiến trình con.
"""
import weakref
import signal
import os
import platform
import logging
import atexit
import subprocess
import concurrent.futures

class ProcessManager:
    """
    EN: Controls the life of child processes. Weak references avoid memory leaks.
    VI: Quản lý vòng đời tiến trình con. Dùng tham chiếu yếu để tránh rò rỉ bộ nhớ.
    """
    _instance = None
    
    @classmethod
    def instance(cls):
        """
        EN: Return the single shared instance (Singleton pattern).
        VI: Trả về đối tượng dùng chung duy nhất (mẫu Singleton).
        """
        if cls._instance is None:
            cls._instance = ProcessManager()
        return cls._instance
    
    def __init__(self):
        """Khởi tạo trình quản lý tiến trình con và gắn Job Object trên Windows."""
        self.processes = {}
        self.logger = logging.getLogger(__name__)
        self._job_handle = self._create_kill_on_close_job() if os.name == 'nt' else None

        # Đăng ký hàm dọn dẹp khi thoát bình thường
        atexit.register(self.terminate_all)

    @staticmethod
    def _create_kill_on_close_job():
        """Tạo Windows Job Object tự động hủy mọi tiến trình con nếu tiến trình cha sập đột ngột."""
        try:
            import ctypes
            from ctypes import wintypes

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            kernel32.SetInformationJobObject.restype = wintypes.BOOL
            kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]

            job_handle = kernel32.CreateJobObjectW(None, None)
            if not job_handle:
                return None
            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(
                job_handle,
                9,  # JobObjectExtendedLimitInformation
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                kernel32.CloseHandle(job_handle)
                return None
            return job_handle
        except Exception:
            return None

    def _assign_to_job(self, pid) -> bool:
        """Gắn tiến trình con theo PID vào Job Object để hệ điều hành tự dọn khi tiến trình cha đóng."""
        if os.name != 'nt' or not getattr(self, '_job_handle', None) or not pid:
            return False
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.windll.kernel32
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
            kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

            PROCESS_SET_QUOTA = 0x0100
            PROCESS_TERMINATE = 0x0001
            h_proc = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
            if not h_proc:
                return False
            try:
                return bool(kernel32.AssignProcessToJobObject(self._job_handle, h_proc))
            finally:
                kernel32.CloseHandle(h_proc)
        except Exception:
            return False
    
    def add_process(self, process, name=None):
        """
        EN: Register a process. Without a name, its process id is used.
        VI: Đăng ký tiến trình. Nếu không có tên thì dùng mã tiến trình.
        """
        if process is None:
            return
            
        process_id = name or f"Process:{id(process)}"
        self.processes[process_id] = process
        pid = getattr(process, 'pid', None)
        if pid:
            self._assign_to_job(pid)
        print(f"Added process: {process_id}, PID: {pid if pid is not None else 'unknown'}")
        return process_id

    def add_pid(self, pid, name=None):
        process_id = name or f"Pid:{pid}"
        self.processes[process_id] = pid
        self._assign_to_job(pid)
        print(f"Added process: {process_id}, PID: {pid}")
        return process_id
    
    def remove_process(self, process_id):
        """
        EN: Remove a process by id or name.
        VI: Gỡ tiến trình theo mã hoặc tên.
        """
        if process_id in self.processes:
            del self.processes[process_id]
            print(f"Removed process: {process_id}")
            return True
        return False
    
    def terminate_all(self):
        """
        EN: Stop all registered processes at the same time.
        VI: Dừng đồng thời mọi tiến trình đã đăng ký.
        """
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            for process_id, process in list(self.processes.items()):
                if isinstance(process, int):
                    futures.append(executor.submit(self.terminate_by_pid, process))
                else:
                    futures.append(executor.submit(self.terminate_by_process, process))
            
            # EN: Wait until every process has ended
            # VI: Chờ mọi tiến trình kết thúc
            concurrent.futures.wait(futures)
        
        self.processes.clear()
    
    def terminate_by_process(self, process):
        if process is None:
            return
        try:
            print(f"Terminating process: pid: {process.pid}")
            if hasattr(process, 'poll') and process.poll() is not None:
                return
                
            process.terminate()
            if hasattr(process, 'join'):
                try:
                    process.join(timeout=3)
                except:
                    pass
            if hasattr(process, 'wait'):
                try:
                    process.wait(timeout=3)
                except:
                    pass
            # EN: The process did not end normally, so force it
            # VI: Tiến trình không tự kết thúc nên buộc dừng
            still_running = False
            if hasattr(process, 'is_alive'):
                still_running = process.is_alive()
            elif hasattr(process, 'poll'):
                still_running = process.poll() is None

            if still_running and hasattr(process, 'kill'):
                process.kill()
                if hasattr(process, 'wait'):
                    try:
                        process.wait(timeout=2)
                    except Exception:
                        pass
            if hasattr(process, 'is_alive'):
                still_running = process.is_alive()
            elif hasattr(process, 'poll'):
                still_running = process.poll() is None
            if still_running and getattr(process, 'pid', None):
                self.terminate_by_pid(process.pid)
        except Exception:
            pass

    def terminate_by_pid(self, pid):
        try:
            # EN: Force the process to end with a system command
            # VI: Buộc dừng tiến trình bằng lệnh hệ thống
            if platform.system() == 'Windows':
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(pid)], 
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3,
                    creationflags=0x08000000)
            else:
                subprocess.run(['pkill', '-9', '-P', str(pid)], 
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2)
                subprocess.run(['kill', '-9', str(pid)], 
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3)
        except Exception as e:
            print(f"Error forcibly terminating process with PID {pid}: {str(e)}")