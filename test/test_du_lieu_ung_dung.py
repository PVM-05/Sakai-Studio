"""Kiểm thử dữ liệu do ứng dụng tự giữ: cookies mã hóa, giọng mẫu, thiết lập, không phụ thuộc tệp gốc của người dùng."""
import http.server
import json
import os
import subprocess
import threading

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from src.core.tools import app_data, cookie_store, secret_store
from src.core.tools.ffmpeg_cli import FFmpegCLI
from src.desktop.ui import ytdlp_interface as dl

SECRET = "gia-tri-bi-mat-123"


def cookies(*sites, value=SECRET, expires="4102444800"):
    lines = [f"{site}\tTRUE\t/\tFALSE\t{expires}\tphien\t{value}" for site in sites]
    return cookie_store.HEADER + "\n".join(lines) + "\n"


@pytest.fixture(autouse=True)
def data(monkeypatch, tmp_path):
    folder = tmp_path / "data"
    monkeypatch.setenv("SAKAI_CONFIG_DIR", str(folder))
    monkeypatch.setattr(dl, "SETTINGS_FILE", str(folder / "ytdlp_settings.json"))
    return folder


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "cookies.txt"
    path.write_text(cookies(".youtube.com", "#HttpOnly_.www.youtube.com"), encoding="utf-8")
    return path


def test_secret_round_trip_uses_windows_encryption():
    text = "khóa bí mật " * 5000
    stored = secret_store.protect(text, require_encryption=True)
    assert stored.startswith("dpapi:" if os.name == "nt" else "obf:")
    assert "bí mật" not in stored and secret_store.unprotect(stored) == text
    assert secret_store.unprotect("dpapi:AAAA") is None and secret_store.unprotect("không phải") is None


def test_cookies_survive_deleting_the_source_and_are_not_plain_text(source, data):
    assert cookie_store.import_file(source) == ["youtube.com"]
    source.unlink()
    assert SECRET in cookie_store.load()
    for path in data.rglob("*"):
        assert SECRET.encode() not in path.read_bytes()


def test_new_file_replaces_only_its_own_sites(source, tmp_path):
    cookie_store.import_file(source)
    other = tmp_path / "douyin.txt"
    other.write_text(cookies(".douyin.com"), encoding="utf-16")
    cookie_store.import_file(other)
    source.write_text(cookies(".youtube.com", value="moi"), encoding="utf-8")
    cookie_store.import_file(source)
    text = cookie_store.load()
    assert cookie_store.sites() == ["douyin.com", "youtube.com"]
    assert text.count(SECRET) == 1 and text.count("moi") == 1


@pytest.mark.parametrize("content", [b"", b"xin chao", b'[{"domain": ".a.com"}]', b"\x89PNG\xff\x00"])
def test_bad_file_is_refused_and_keeps_saved_cookies(source, tmp_path, content):
    cookie_store.import_file(source)
    bad = tmp_path / "bad.txt"
    bad.write_bytes(content)
    with pytest.raises(cookie_store.CookieError):
        cookie_store.import_file(bad)
    assert cookie_store.sites() == ["youtube.com"]


def test_refreshed_cookies_are_kept_unless_removed_or_failed(source):
    cookie_store.import_file(source)
    fresh = cookies(".youtube.com", value="gia-han")
    with pytest.raises(RuntimeError), cookie_store.session() as stream:
        stream.truncate(0)
        stream.write(fresh)
        raise RuntimeError("tải lỗi")
    assert SECRET in cookie_store.load()
    with cookie_store.session() as stream:
        stream.truncate(0)
        stream.write(fresh)
    assert "gia-han" in cookie_store.load() and SECRET not in cookie_store.load()
    with cookie_store.session() as stream:
        stream.truncate(0)
        stream.write(cookies(".youtube.com"))
        cookie_store.clear()
    assert cookie_store.load() == ""


def test_store_from_another_computer_gives_a_clear_message(data):
    data.mkdir()
    (data / "cookies.dat").write_text("dpapi:AAAA", encoding="ascii")
    with pytest.raises(cookie_store.CookieError) as error, dl.open_ydl({}, dl.COOKIES_FILE_MODE):
        pass
    assert dl.translate_ytdlp_error(str(error.value)) == str(error.value)


def test_real_download_sends_saved_cookies(tmp_path, data):
    """Máy chủ thật trên máy này chỉ trả video khi có cookies, và gia hạn cookies sau mỗi lượt."""
    clip = tmp_path / "clip.mp4"
    subprocess.run([FFmpegCLI.instance().ffmpeg_path, "-y", "-v", "error", "-f", "lavfi", "-i",
                    "color=red:s=64x64:r=10:d=1", "-pix_fmt", "yuv420p", str(clip)], check=True)
    body = clip.read_bytes()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            allowed = "phien=" in (self.headers.get("Cookie") or "")
            self.send_response(200 if allowed else 403)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(body) if allowed else 0))
            self.send_header("Set-Cookie", "phien=da-gia-han; Max-Age=9999999; Path=/")
            self.end_headers()
            if allowed and self.command == "GET":
                self.wfile.write(body)

        do_HEAD = do_GET

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/clip.mp4"
    source = tmp_path / "cookies.txt"
    source.write_text(cookies("127.0.0.1").replace("\tTRUE\t", "\tFALSE\t"), encoding="utf-8")
    cookie_store.import_file(source)
    source.unlink()

    def download(mode):
        worker = dl.YtdlpWorker(url, str(tmp_path / "out"), "best", browser_cookies=mode)
        results = []
        worker.finished_sig.connect(lambda path: results.append(("xong", path)))
        worker.error_sig.connect(lambda text: results.append(("lỗi", text)))
        worker.run()
        return results[0]

    try:
        assert download("Không dùng")[0] == "lỗi"
        state, path = download(dl.COOKIES_FILE_MODE)
    finally:
        server.shutdown()
        server.server_close()
    assert state == "xong", path
    assert open(path, "rb").read() == body
    assert "da-gia-han" in cookie_store.load()


def test_screen_adopts_old_path_shows_sites_and_clears(source, data):
    QApplication.instance() or QApplication([])
    data.mkdir()
    (data / "ytdlp_settings.json").write_text(json.dumps({"cookies_file": str(source)}), encoding="utf-8")
    panel = dl.YtdlpInterface()
    source.unlink()
    assert panel.cookies_status.text() == "Đã mã hóa và lưu cookies của youtube.com."
    assert SECRET not in panel.cookies_status.toolTip()
    assert "cookies_file" not in dl.load_settings()
    assert not panel.clear_cookies_btn.isHidden()
    panel.clear_cookies_file()
    assert cookie_store.load() == "" and "youtube.com" not in panel.cookies_status.text() and panel.clear_cookies_btn.isHidden()
    panel.browser_cookies_combo.setCurrentText("Không dùng")
    assert panel.choose_cookies_btn.isHidden()


def test_voice_sample_is_copied_once_and_survives(tmp_path, data):
    original = tmp_path / "giọng chị Lan.wav"
    original.write_bytes(b"RIFF" + bytes(100))
    kept = app_data.keep_voice_sample(str(original))
    assert app_data.keep_voice_sample(str(original)) == kept == app_data.keep_voice_sample(kept)
    original.unlink()
    assert os.path.basename(kept) == "giọng chị Lan.wav" and os.path.getsize(kept) == 104
    assert app_data.keep_voice_sample("") == "" and app_data.keep_voice_sample(str(original)) == str(original)


def test_voice_copies_are_limited(tmp_path, data, monkeypatch):
    monkeypatch.setattr(app_data, "KEEP_VOICE_SAMPLES", 2)
    for number in range(4):
        path = tmp_path / f"{number}.wav"
        path.write_bytes(bytes([number]))
        kept = app_data.keep_voice_sample(str(path))
        os.utime(os.path.dirname(kept), (number, number))
        last = kept
    assert os.path.isfile(last) and len(list((data / "giong_mau").iterdir())) == 2


def test_broken_settings_are_set_aside_and_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    path.write_text('{"a": 1', encoding="utf-8")
    assert app_data.read_json(path) == {}
    assert (tmp_path / "a.json.hong").read_text(encoding="utf-8") == '{"a": 1'
    app_data.write_json(path, {"a": 1})
    monkeypatch.setattr(app_data.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("đầy đĩa")))
    with pytest.raises(OSError):
        app_data.write_json(path, {"a": 2})
    assert app_data.read_json(path) == {"a": 1} and not list(tmp_path.glob("*.tmp"))


def test_scattered_files_of_old_versions_are_moved_once(tmp_path, monkeypatch):
    monkeypatch.delenv("SAKAI_CONFIG_DIR")
    monkeypatch.setattr(app_data, "_SRC", tmp_path / "src")
    monkeypatch.setattr(app_data, "APP_ROOT", tmp_path)
    old = tmp_path / "src" / "desktop" / "config" / "khoa.json"
    old.parent.mkdir(parents=True)
    old.write_text('{"a": 1}', encoding="utf-8")
    target = app_data.data_file("khoa.json")
    assert target == tmp_path / "config" / "khoa.json" and app_data.read_json(target) == {"a": 1}
    old.write_text('{"a": 2}', encoding="utf-8")
    assert app_data.read_json(app_data.data_file("khoa.json")) == {"a": 1}


def test_unplugged_drive_falls_back(tmp_path):
    assert app_data.reachable_dir(str(tmp_path / "chưa có"), "x") == str(tmp_path / "chưa có")
    assert app_data.reachable_dir("", "x") == "x"
    if os.name == "nt":
        assert app_data.reachable_dir("B:\\không có ổ này", "x") == "x"


def test_typo_rules_apply_right_after_editing(data):
    from src.ai_engines.ocr_engine import apply_typo_map
    app_data.write_text(data / "typoMap.json", '{"sai": "đúng"}')
    assert apply_typo_map("câu sai") == "câu đúng"
    app_data.write_text(data / "typoMap.json", '{"sai": "chuẩn rồi"}')
    os.utime(data / "typoMap.json", (1, 1))
    assert apply_typo_map("câu sai") == "câu chuẩn rồi"
