"""Kiểm thử màn Dịch: giữ bản nháp, giữ mô hình đã chọn, báo đúng lý do lỗi, đọc đúng bảng mã phụ đề."""
import io
import json
import os
import urllib.error

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import torch  # noqa: F401  phải nạp trước PySide6
except ImportError:
    pass
import pytest
from PySide6.QtWidgets import QApplication

from src.ai_engines import translator as tr
from src.desktop.ui import translation_interface as ti

SRT = "".join(f"{i}\n00:00:0{i},000 --> 00:00:0{i},900\nline {i}\n\n" for i in range(1, 6))


@pytest.fixture(autouse=True)
def data(monkeypatch, tmp_path):
    folder = tmp_path / "data"
    monkeypatch.setenv("SAKAI_CONFIG_DIR", str(folder))
    monkeypatch.setattr(ti, "CONFIG_API_FILE", folder / "translation_api_config.json")
    monkeypatch.setattr(tr.time, "sleep", lambda _: None)
    return folder


@pytest.fixture
def srt(tmp_path):
    path = tmp_path / "phim.srt"
    path.write_text(SRT, encoding="utf-8")
    return str(path)


def make_page():
    QApplication.instance() or QApplication([])
    return ti.TranslationInterface()


@pytest.fixture
def page():
    return make_page()


class Reply:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return json.dumps(self.data).encode()


def server(monkeypatch, answer):
    """answer(url, body) trả dữ liệu JSON hoặc ném lỗi. Trả về danh sách yêu cầu đã nhận."""
    seen = []

    def urlopen(req, timeout=None):
        body = json.loads(req.data) if req.data else None
        seen.append((req.full_url, body))
        return Reply(answer(req.full_url, body))
    monkeypatch.setattr(tr.urllib.request, "urlopen", urlopen)
    return seen


def http_error(code, message="chi tiết"):
    return urllib.error.HTTPError("http://x", code, "loi", {}, io.BytesIO(json.dumps({"error": {"message": message}}).encode()))


def chat(texts):
    return {"choices": [{"message": {"content": json.dumps(texts)}}]}


def blocks(count=8):
    return [tr.SubtitleBlock(index=i, text=f"line {i}") for i in range(count)]


def llm(**kwargs):
    options = {"api_key": "k", "api_base": "http://127.0.0.1:1/v1", "model": "m", **kwargs}
    return tr.LLMTranslator(**options)


def test_draft_survives_a_crash_and_is_dropped_after_saving(page, srt, data, tmp_path, monkeypatch):
    page.load_subtitle_file(srt)
    page.table.item(1, 3).setText("câu hai")
    page.save_draft()
    again = make_page()
    again.load_subtitle_file(srt)
    assert again.subtitle_blocks[1].translated_text == "câu hai" and again.has_unsaved_changes()
    out = tmp_path / "ra.srt"
    monkeypatch.setattr(ti.FolderMemoryDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    again._export_srt()
    assert "câu hai" in out.read_text(encoding="utf-8") and not list(data.glob("ban_nhap_dich/*"))


def test_progress_is_saved_while_translating(page, srt, data):
    page.load_subtitle_file(srt)
    page._is_translating = True
    page.subtitle_blocks[0].translated_text = "một"
    page._update_progress(0.2, "đang dịch")
    assert page._draft_timer.isActive()
    page._on_translation_finished(False, "mất mạng")
    assert len(list(data.glob("ban_nhap_dich/*.json"))) == 1 and "1/5" in page.status_label.text()


def test_one_bad_line_does_not_waste_the_others(monkeypatch):
    def answer(_url, body):
        texts = json.loads(body["messages"][1]["content"])
        return chat(["x"]) if len(texts) > 1 and "line 3" in texts else chat([f"vi {t}" for t in texts])
    server(monkeypatch, answer)
    items = blocks()
    llm().translate_blocks(items)
    assert [b.translated_text for b in items] == [f"vi line {i}" for i in range(8)]


def test_hopeless_model_stops_after_a_bounded_number_of_calls(monkeypatch):
    seen = server(monkeypatch, lambda *_: chat([]))
    with pytest.raises(tr.IncompleteReply):
        llm().translate_blocks(blocks(20))
    assert len(seen) <= 15


@pytest.mark.parametrize("code, words, calls", [(401, "Khóa API", 1), (404, "chọn mô hình khác", 1), (429, "hết lượt", 4)])
def test_error_says_what_to_fix(monkeypatch, code, words, calls):
    def answer(*_):
        raise http_error(code)
    seen = server(monkeypatch, answer)
    with pytest.raises(RuntimeError, match=words) as caught:
        llm().translate_blocks(blocks())
    assert "chi tiết" in str(caught.value) and len(seen) == calls


def test_stop_interrupts_the_wait_between_retries(monkeypatch):
    naps = []
    monkeypatch.setattr(tr.time, "sleep", naps.append)
    tr._wait(8, lambda: len(naps) >= 2)
    assert len(naps) == 2


def test_model_name_keeps_its_letter_case(monkeypatch):
    seen = server(monkeypatch, lambda *_: chat(["a"]))
    llm(model="Qwen/Qwen2.5-7B-Instruct").translate_blocks(blocks(1))
    assert seen[0][1]["model"] == "Qwen/Qwen2.5-7B-Instruct"


def test_reasoning_blocks_before_the_answer_are_skipped(monkeypatch):
    seen = server(monkeypatch, lambda *_: {"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": '["chào"]'}]})
    items = blocks(1)
    llm(api_base="https://api.anthropic.com/v1", model="claude-sonnet-5-6").translate_blocks(items)
    assert items[0].translated_text == "chào" and "temperature" not in seen[0][1]
    server(monkeypatch, lambda *_: {"candidates": [{"content": {"parts": [{"text": "nghĩ", "thought": True}, {"text": '["hi"]'}]}}]})
    llm(api_base=ti.PROVIDERS_INFO["Google Gemini"]["base_url"], model="gemini-3.8-flash").translate_blocks(items)
    assert items[0].translated_text == "hi"


def test_offline_is_not_reported_as_a_valid_key(monkeypatch):
    def answer(*_):
        raise OSError("offline")
    server(monkeypatch, answer)
    for provider in ("Google Gemini", "OpenAI", "Anthropic Claude", "DeepSeek AI", "Ollama"):
        ok, models, message = tr.fetch_accessible_models(provider, "k")
        assert not ok and not models and message


def test_model_lists_come_from_the_provider(monkeypatch):
    seen = server(monkeypatch, lambda url, _: {"models": [{"name": "Qwen3:8b"}]} if "11434" in url else {
        "data": [{"id": "gpt-6-image"}, {"id": "gpt-9"}, {"id": "gpt-6-luna"}]})
    assert tr.fetch_accessible_models("Ollama", "")[1] == ["Qwen3:8b"]
    assert tr.fetch_accessible_models("OpenAI", "k")[1] == ["gpt-6-luna", "gpt-9"]
    tr.fetch_accessible_models("Custom Endpoint", "k", "https://ai.example/v1/")
    assert seen[-1][0] == "https://ai.example/v1/models"


def choose(page, monkeypatch, provider, models):
    monkeypatch.setattr(ti.TranslationInterface, "_detect_provider_from_key", lambda *_: provider)
    monkeypatch.setattr(ti.threading, "Thread", lambda **_: type("T", (), {"start": lambda self: None})())
    page._is_loading_config = True
    page.api_key_edit.setText("k" * 20)
    page._is_loading_config = False
    page.provider_combo.setCurrentIndex(list(ti.PROVIDERS_INFO).index(provider))
    page._start_async_fetch_models(provider, "k" * 20)
    page._on_fetch_models_done(page._model_fetch_req_id, provider, True, models, "")


def test_opening_settings_or_losing_network_keeps_the_chosen_model(page, monkeypatch):
    choose(page, monkeypatch, "OpenAI", ["a", "b"])
    page.model_combo.setCurrentText("b")
    page._on_provider_changed(page.provider_combo.currentIndex())
    page._on_fetch_models_done(page._model_fetch_req_id, "OpenAI", True, ["a", "b"], "")
    assert page.model_combo.currentText() == "b"
    page._start_async_fetch_models("OpenAI", "k")
    page._on_fetch_models_done(page._model_fetch_req_id, "OpenAI", False, [], "mất mạng")
    assert page.model_combo.currentText() == "b" and page.model_combo.isEnabled()
    assert json.loads(ti.CONFIG_API_FILE.read_text(encoding="utf-8"))["model_name"] == "b"


def test_removed_model_is_announced(page, monkeypatch):
    warned = []
    monkeypatch.setattr(ti.InfoBar, "warning", lambda title, text, **k: warned.append(text))
    choose(page, monkeypatch, "OpenAI", ["cu", "moi"])
    page.model_combo.setCurrentText("cu")
    page._start_async_fetch_models("OpenAI", "k")
    page._on_fetch_models_done(page._model_fetch_req_id, "OpenAI", True, ["moi"], "")
    assert page.model_combo.currentText() == "moi" and "cu" in warned[0]


def test_half_translated_subtitle_asks_before_dubbing(page, srt, monkeypatch):
    page.load_subtitle_file(srt)
    page.table.item(0, 3).setText("một")
    asked, sent = [], []
    monkeypatch.setattr(ti.workflow, "ask", lambda *a, **k: asked.append(a) or False)
    monkeypatch.setattr(ti.TranslationInterface, "window", lambda self: type("W", (), {
        "open_in_omnivoice": lambda self, **k: sent.append(k)})())
    page._send_to_omnivoice()
    assert len(asked) == 1 and not sent


@pytest.mark.parametrize("encoding, text", [
    ("gb18030", "你好，我是老师。今天我们一起学习"), ("gb18030", "走吧"), ("cp932", "こんにちは、先生です。行きましょう"),
    ("cp949", "안녕하세요 저는 선생님입니다"), ("utf-16", "Xin chào"), ("utf-8-sig", "Đường đi"),
])
def test_legacy_encodings_are_recognised(tmp_path, encoding, text):
    path = tmp_path / "a.srt"
    path.write_bytes(f"1\n00:00:01,000 --> 00:00:02,000\n{text}\n".encode(encoding))
    assert text in tr.SubtitleTranslator._read_text_with_fallback(path)


def test_old_vietnamese_encoding_still_works(tmp_path):
    import unicodedata
    text = "Hôm nay trời đẹp quá, chúng ta đi chơi nhé. Được không?"
    raw = bytearray()
    for ch in text:
        try:
            raw += ch.encode("cp1258")
        except UnicodeEncodeError:
            # cp1258 ghi dấu thanh thành ký tự rời đứng sau chữ cái
            base = unicodedata.normalize("NFD", ch)
            tone = next(c for c in base[1:] if c in "\u0300\u0301\u0303\u0309\u0323")
            raw += unicodedata.normalize("NFC", base.replace(tone, "")).encode("cp1258") + tone.encode("cp1258")
    path = tmp_path / "vn.srt"
    path.write_bytes(bytes(raw))
    assert unicodedata.normalize("NFC", tr.SubtitleTranslator._read_text_with_fallback(path)) == text
