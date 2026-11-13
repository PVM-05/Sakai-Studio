import os
import sys
import json
import tempfile
import pytest
from PySide6.QtWidgets import QApplication
from src.desktop.ui.component.task_list_component import TaskListComponent, TaskStatus, Task


@pytest.fixture(autouse=True)
def qapp():
    app = QApplication.instance()
    if not app:
        app = QApplication(["pytest_test"])
    yield app


def test_is_test_or_temp_file_detects_dummy_videos():
    """Kiểm tra bộ lọc nhận diện chính xác các video kiểm thử và tệp tạm."""
    assert TaskListComponent._is_test_or_temp_file("test_video.mp4") is True
    assert TaskListComponent._is_test_or_temp_file("C:/Videos/dummy.mp4") is True
    assert TaskListComponent._is_test_or_temp_file("C:/Videos/sample.mp4") is True
    assert TaskListComponent._is_test_or_temp_file("") is True

    temp_dir = tempfile.gettempdir()
    sakai_test_path = os.path.join(temp_dir, "sakai_home_test_abc123", "my_video.mp4")
    assert TaskListComponent._is_test_or_temp_file(sakai_test_path) is True

    real_user_video = "C:/Users/ADMIN/Videos/Minecraft/my_episode_01.mp4"
    assert TaskListComponent._is_test_or_temp_file(real_user_video) is False


def test_session_file_isolated_in_test_environment(monkeypatch):
    """Kiểm tra khi chạy kiểm thử thì file session không ghi vào thư mục cấu hình sản phẩm."""
    monkeypatch.setenv("SAKAI_TESTING", "1")
    comp = TaskListComponent()
    session_file = comp.get_session_file()
    assert "tasks_session_test.json" in session_file
    assert tempfile.gettempdir().lower() in session_file.lower()
    assert "src" not in session_file.lower()


def test_load_session_purges_test_and_temp_videos(tmp_path, monkeypatch):
    """Kiểm tra load_session tự động loại bỏ video test_video và chỉ giữ lại video thật của người dùng."""
    fake_session_file = tmp_path / "tasks_session_test.json"
    monkeypatch.setattr(TaskListComponent, "get_session_file", lambda self: str(fake_session_file))

    # Tạo 1 video thật giả lập trên đĩa (ngoài thư mục tạm pytest-)
    user_sample_dir = os.path.join(tempfile.gettempdir(), "sakai_user_sample_data")
    os.makedirs(user_sample_dir, exist_ok=True)
    real_video_path = os.path.join(user_sample_dir, "my_holiday_vlog.mp4")
    with open(real_video_path, "wb") as f:
        f.write(b"dummy real video")

    # Tạo 1 video test trong temp
    temp_dir = tempfile.gettempdir()
    test_video_path = os.path.join(temp_dir, "sakai_home_test_fake", "test_video.mp4")
    os.makedirs(os.path.dirname(test_video_path), exist_ok=True)
    with open(test_video_path, "wb") as f:
        f.write(b"dummy test video")

    try:
        session_data = [
            {
                "path": test_video_path,
                "name": "test_video.mp4",
                "progress": 0,
                "status": "PENDING",
                "options": {},
                "output_path": None,
            },
            {
                "path": str(real_video_path),
                "name": "my_holiday_vlog.mp4",
                "progress": 0,
                "status": "PENDING",
                "options": {},
                "output_path": None,
            },
        ]
        with open(fake_session_file, "w", encoding="utf-8") as f:
            json.dump(session_data, f)

        comp = TaskListComponent()
        has_session = comp.has_saved_session()
        assert has_session is True

        loaded = comp.load_session()
        assert loaded is True
        # Chỉ nạp đúng 1 video thật, loại bỏ hoàn toàn video test_video.mp4
        assert len(comp.tasks) == 1
        assert comp.tasks[0].path == str(real_video_path)
        assert comp.tasks[0].name == "my_holiday_vlog.mp4"
    finally:
        if os.path.exists(test_video_path):
            try:
                os.remove(test_video_path)
                os.rmdir(os.path.dirname(test_video_path))
            except Exception:
                pass
        if os.path.exists(real_video_path):
            try:
                os.remove(real_video_path)
                os.rmdir(user_sample_dir)
            except Exception:
                pass
