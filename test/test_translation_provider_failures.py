"""Công cụ dịch đã chọn phải báo lỗi thay vì gửi phụ đề sang dịch vụ khác."""
from unittest.mock import Mock

import pytest

from src.ai_engines import translator as tr


@pytest.mark.parametrize("engine", ["gguf", "marian", "llm", "gguf_invalid"])
def test_engine_error_never_sends_text_to_google(engine, monkeypatch):
    google = Mock()
    monkeypatch.setattr(tr, "FreeGoogleTranslator", google)
    monkeypatch.setattr(tr.time, "sleep", lambda _: None)
    monkeypatch.setattr(tr.urllib.request, "urlopen", Mock(side_effect=OSError("offline")))
    selected = "gguf" if engine == "gguf_invalid" else engine
    backend = tr.SubtitleTranslator(engine=selected, api_key="test", api_base="http://127.0.0.1:1234/v1").translator
    if engine == "gguf_invalid":
        backend.llm = Mock()
        backend.llm.create_chat_completion.return_value = {"choices": [{"message": {"content": "invalid"}}]}
    elif engine != "llm":
        monkeypatch.setattr(backend, "_load_model", Mock(side_effect=OSError("missing model")))
        monkeypatch.setattr(backend, "unload", lambda: None)
    blocks = [tr.SubtitleBlock(text="Hello", translated_text="Bản đã sửa")]
    with pytest.raises(RuntimeError):
        backend.translate_blocks(blocks, source_lang="en")
    google.assert_not_called()
    assert blocks[0].translated_text == "Bản đã sửa"


def test_google_network_error_does_not_mark_original_as_translated(monkeypatch):
    monkeypatch.setattr(tr.time, "sleep", lambda _: None)
    monkeypatch.setattr(tr.urllib.request, "urlopen", Mock(side_effect=OSError("offline")))
    block = tr.SubtitleBlock(text="Hello")
    with pytest.raises(RuntimeError):
        tr.FreeGoogleTranslator().translate_blocks([block])
    assert not block.translated_text


def test_unknown_translation_engine_cannot_send_data():
    with pytest.raises(ValueError):
        tr.SubtitleTranslator(engine="missing-engine")


@pytest.mark.parametrize("engine_type", ["", "llm"])
def test_auto_pipeline_restores_ollama_without_api_key(monkeypatch, engine_type):
    from src.desktop.ui import auto_pipeline_interface as auto
    config = {"engine_index": 1, "engine_type": engine_type, "provider_name": "Ollama"}
    monkeypatch.setattr(auto, "load_translation_api_config", lambda: config)
    settings, _, _, engine, *_ = auto.AutoPipelineInterface._resolve_synced_translation_settings(Mock())
    assert engine == "llm"
    assert settings["base_url"] == "http://localhost:11434/v1"


def test_local_provider_does_not_inherit_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    assert not tr.LLMTranslator(api_base="http://localhost:11434/v1").api_key


def test_llm_rejects_non_string_translations():
    assert tr.LLMTranslator._extract_json_array("[null]", 1) is None


def test_google_rejects_null_segment(monkeypatch):
    from unittest.mock import MagicMock
    response = MagicMock()
    response.__enter__.return_value.read.return_value = b"[[[null]]]"
    monkeypatch.setattr(tr.time, "sleep", lambda _: None)
    monkeypatch.setattr(tr.urllib.request, "urlopen", Mock(return_value=response))
    block = tr.SubtitleBlock(text="Hello")
    with pytest.raises(RuntimeError):
        tr.FreeGoogleTranslator().translate_blocks([block])
    assert not block.translated_text
