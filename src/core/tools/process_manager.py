# -*- coding: utf-8 -*-
"""
@desc: 进程管理器，用于管理和终止子进程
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
    进程管理器类，用于管理子进程的生命周期
    使用弱引用避免内存泄漏
    """
    _instance = None
    
    @classmethod
    def instance(cls):
        """单例模式获取实例"""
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
        添加进程到管理器
        
        Args:
            process: 要添加的进程对象 (subprocess.Popen实例)
            name: 进程名称，如果不提供则使用进程ID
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
        从管理器中移除进程
        
        Args:
            process_id: 进程ID或名称
        """
        if process_id in self.processes:
            del self.processes[process_id]
            print(f"Removed process: {process_id}")
            return True
        return False
    
    def terminate_all(self):
        """并发终止所有管理的进程"""
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            for process_id, process in list(self.processes.items()):
                if isinstance(process, int):
                    futures.append(executor.submit(self.terminate_by_pid, process))
                else:
                    futures.append(executor.submit(self.terminate_by_process, process))
            
            # 等待所有终止操作完成
            concurrent.futures.wait(futures)
        
        # 清空进程字典
        self.processes.clear()
    
    def terminate_by_process(self, process):
        if process is None:
            return
        try:
            print(f"Terminating process: pid: {process.pid}")
            if hasattr(process, 'poll') and process.poll() is not None:
                # 进程已经结束，直接返回
                return
                
            # 进程还在运行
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
            # 进程未能正常终止，尝试强制终止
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
            # 使用系统命令强制终止进程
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