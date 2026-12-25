"""Kiểm thử màn Lồng tiếng: giữ phân vai và giọng riêng của nhân vật, không báo thành công giả khi ghép video."""
import os
import subprocess
from pathlib import Path

os.environ.setdefault("SAKAI_TESTING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import torch  # noqa: F401  phải nạp trước PySide6
except ImportError:
    pass
import pytest
from PySide6.QtWidgets import QApplication

from src.ai_engines.translator import SubtitleBlock
from src.ai_engines.tts_engine import TTSEngine, VIETNAMESE_VOICE_CATALOG
from src.core.tools import app_data, casting_store
from src.core.tools.ffmpeg_cli import FFmpegCLI
from src.desktop.ui import omnivoice_interface as ov

SRT = "1\n00:00:00,000 --> 00:00:02,000\nXin chào\n\n2\n00:00:02,000 --> 00:00:04,000\nChào anh\n"


@pytest.fixture(autouse=True)
def data(monkeypatch, tmp_path):
    folder = tmp_path / "data"
    monkeypatch.setenv("SAKAI_CONFIG_DIR", str(folder))
    return folder


@pytest.fixture
def srt(tmp_path):
    path = tmp_path / "phim.srt"
    path.write_text(SRT, encoding="utf-8")
    return str(path)


def make_ui():
    QApplication.instance() or QApplication([])
    ui = ov.OmniVoiceInterface()
    ui.combo_multi_speaker_mode.setCurrentIndex(4)
    return ui


@pytest.fixture
def ui():
    return make_ui()


def voice(tmp_path, name="giong locked_nam.wav"):
    path = tmp_path / name
    subprocess.run([FFmpegCLI.instance().ffmpeg_path, "-y", "-f", "lavfi", "-i", "sine=440:d=1", str(path)],
                   check=True, capture_output=True)
    return path


def pick(monkeypatch, ui, path, speaker="Nam"):
    monkeypatch.setattr(ov.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    ui._choose_custom_reference_audio(speaker)


def cast(ui, *names):
    for row, name in enumerate(names):
        ui._on_row_speaker_changed(row, name)


def test_casting_and_edits_come_back_after_restart(ui, srt, tmp_path, monkeypatch):
    ui._load_subtitle_file_internal(srt)
    cast(ui, "Nam", "Lan")
    sample = voice(tmp_path)
    pick(monkeypatch, ui, sample)
    ui.sub_table.item(1, 6).setText("Chào anh Nam")
    ui.close()
    sample.unlink()

    again = make_ui()
    again.combo_multi_speaker_mode.setCurrentIndex(0)
    again._load_subtitle_file_internal(srt)
    first, second = again.subtitle_blocks
    assert (first.speaker, second.speaker) == ("Nam", "Lan")
    assert second.translated_text == "Chào anh Nam"
    assert os.path.isfile(first.voice_ref_path)
    assert again.speaker_profiles["Nam"].method == "clone"
    assert again.combo_multi_speaker_mode.currentIndex() == 4


def test_switching_subtitles_keeps_each_casting(ui, srt, tmp_path):
    other = tmp_path / "khac.srt"
    other.write_text(SRT.replace("Xin chào", "Tạm biệt"), encoding="utf-8")
    ui._load_subtitle_file_internal(srt)
    cast(ui, "Nam", "Lan")
    ui._load_subtitle_file_internal(str(other))
    assert [b.speaker for b in ui.subtitle_blocks] == ["", ""]
    ui._load_subtitle_file_internal(srt)
    assert [b.speaker for b in ui.subtitle_blocks] == ["Nam", "Lan"]


def test_new_translation_wins_but_casting_stays(ui):
    def blocks(text):
        return [SubtitleBlock(1, "00:00:00,000", "00:00:02,000", "hello", text)]
    ui.load_subtitle_and_video(blocks=blocks("chào cũ"))
    cast(ui, "Nam")
    ui.load_subtitle_and_video(blocks=blocks("chào mới"))
    assert ui.subtitle_blocks[0].translated_text == "chào mới" and ui.subtitle_blocks[0].speaker == "Nam"


def test_untouched_subtitle_leaves_no_file(ui, srt, data):
    ui._load_subtitle_file_internal(srt)
    ui._save_casting()
    assert not list(data.glob("phan_vai/*.json"))


def test_lost_voice_is_reported_and_replaced(ui, srt, tmp_path, monkeypatch, data):
    ui._load_subtitle_file_internal(srt)
    cast(ui, "Nam", "Lan")
    pick(monkeypatch, ui, voice(tmp_path))
    ui._save_casting()
    for copy in data.glob("giong_mau/*/*"):
        copy.unlink()
    warned = []
    monkeypatch.setattr(ov.InfoBar, "warning", lambda title, text, **k: warned.append(text))
    ui._load_subtitle_file_internal(srt)
    assert ui.subtitle_blocks[0].voice_ref_path == "" and ui.speaker_profiles["Nam"].status == "review_needed"
    assert any("Nam" in text for text in warned)


def test_damaged_casting_file_does_not_block_loading(ui, srt, data):
    ui._load_subtitle_file_internal(srt)
    cast(ui, "Nam", "Lan")
    ui._save_casting()
    saved = next(data.glob("phan_vai/*.json"))
    ui._casting_key = ""
    saved.write_text('{"blocks": [1, 2], "loaded_translation": ["", ""], "profiles": {}}', encoding="utf-8")
    ui._load_subtitle_file_internal(srt)
    assert len(ui.subtitle_blocks) == 2


def test_pruning_keeps_voices_still_in_use(ui, srt, tmp_path, monkeypatch, data):
    ui._load_subtitle_file_internal(srt)
    cast(ui, "Nam", "Lan")
    pick(monkeypatch, ui, voice(tmp_path))
    ui._save_casting()
    monkeypatch.setattr(app_data, "KEEP_VOICE_SAMPLES", 1)
    for i in range(4):
        path = tmp_path / f"{i}.wav"
        path.write_bytes(bytes([i]) * 10)
        app_data.keep_voice_sample(str(path))
    assert os.path.isfile(ui.subtitle_blocks[0].voice_ref_path)
    assert len(list(data.glob("giong_mau/*"))) == 2


def test_reset_never_deletes_a_voice_the_user_chose(ui, srt, tmp_path):
    ui._load_subtitle_file_internal(srt)
    sample = tmp_path / "locked_cua_toi.wav"
    sample.write_bytes(b"x")
    ui.speaker_profiles["Nam"] = {"speaker_id": "Nam", "ref_audio_path": str(sample)}
    ui.combo_target_speaker.addItem("Nam")
    ui.combo_target_speaker.setCurrentText("Nam")
    ui._reset_target_speaker_locked_voice()
    assert sample.exists() and ui.speaker_profiles["Nam"]["ref_audio_path"] == str(sample)


def test_chosen_preset_survives_detecting_again(ui, srt):
    ui._load_subtitle_file_internal(srt)
    ui._on_speakers_detected({"Nam": {"speaker_id": "a", "gender": "male"}, "Lan": {"speaker_id": "b", "gender": "female"}})
    chosen = next(n for n in reversed(list(VIETNAMESE_VOICE_CATALOG)) if n != ui.speaker_profiles["Nam"].preset_name)
    ui._on_character_preset_changed("Nam", chosen)
    ui._on_speakers_detected(dict(ui.speaker_profiles))
    assert ui.speaker_profiles["Nam"].preset_name == chosen


def test_finding_nobody_keeps_existing_casting(ui, srt):
    ui._load_subtitle_file_internal(srt)
    ui._on_speakers_detected({"Nam": {"speaker_id": "a"}})
    ui._on_speakers_detected({})
    assert "Nam" in ui.speaker_profiles


def test_renaming_to_an_existing_name_merges(ui, srt):
    ui._load_subtitle_file_internal(srt)
    ui.subtitle_blocks[0].speaker, ui.subtitle_blocks[1].speaker = "Nam", "Người nói 2"
    ui._on_speakers_detected({"Nam": {"speaker_id": "a"}, "Người nói 2": {"speaker_id": "b"}})
    keep = ui.speaker_profiles["Nam"]
    row = next(r for r in range(ui.casting_table.rowCount()) if ui.casting_table.item(r, 1).text() == "Người nói 2")
    ui.casting_table.item(row, 1).setText("Nam")
    QApplication.processEvents()
    assert list(ui.speaker_profiles) == ["Nam"] and ui.speaker_profiles["Nam"].preset_name == keep.preset_name
    assert {b.voice_instruct for b in ui.subtitle_blocks} == {keep.voice_instruct}
    assert ui.casting_table.rowCount() == 1


def test_single_voice_export_does_not_ask_who_is_speaking(ui, srt):
    ui._load_subtitle_file_internal(srt)
    ui.combo_multi_speaker_mode.setCurrentIndex(0)
    assert ui._run_pre_export_quality_check() == []
    ui.combo_multi_speaker_mode.setCurrentIndex(4)
    assert len(ui._run_pre_export_quality_check()) == 2


def test_subtitles_saved_as_utf16_are_read(ui, tmp_path):
    path = tmp_path / "u16.srt"
    path.write_text(SRT, encoding="utf-16")
    ui._load_subtitle_file_internal(str(path))
    assert [b.text for b in ui.subtitle_blocks] == ["Xin chào", "Chào anh"]


def test_output_must_not_replace_the_source(ui, tmp_path):
    source = tmp_path / "goc.mp4"
    source.write_bytes(b"video")
    ui.current_video_path = str(source)
    assert not ui._can_write_output(str(source)) and source.read_bytes() == b"video"
    assert not ui._can_write_output(str(tmp_path / "khong-co" / "a.mp4"))
    assert ui._can_write_output(str(tmp_path / "moi.mp4")) and not (tmp_path / "moi.mp4").exists()


@pytest.mark.parametrize("mode", ["dynamic", "fixed"])
def test_failed_mix_is_not_reported_as_success(tmp_path, mode):
    old, broken = tmp_path / "ket_qua.mp4", tmp_path / "hong.mp4"
    old.write_bytes(b"ban cu")
    broken.write_bytes(b"khong phai video")
    assert not TTSEngine.mix_audio_ducking(str(broken), str(voice(tmp_path)), str(old), ducking_mode=mode)
    assert old.read_bytes() == b"ban cu"
    assert not list(Path(tmp_path).glob("*dang_ghep*"))


@pytest.mark.parametrize("mode", ["dynamic", "fixed"])
def test_mix_replaces_the_old_result(tmp_path, mode):
    source, out = tmp_path / "goc.mp4", tmp_path / "ket_qua.mp4"
    subprocess.run([FFmpegCLI.instance().ffmpeg_path, "-y", "-f", "lavfi", "-i", "testsrc=d=1:s=64x64", "-f", "lavfi",
                    "-i", "sine=200:d=1", str(source)], check=True, capture_output=True)
    out.write_bytes(b"ban cu")
    assert TTSEngine.mix_audio_ducking(str(source), str(voice(tmp_path)), str(out), ducking_mode=mode)
    assert TTSEngine._has_audio_stream(str(out))


def test_key_ignores_translation_but_not_timing():
    a = SubtitleBlock(1, "00:00:00,000", "00:00:02,000", "hello", "chào")
    b = SubtitleBlock(9, "00:00:00,000", "00:00:02,000", "hello", "xin chào")
    c = SubtitleBlock(1, "00:00:00,000", "00:00:03,000", "hello", "chào")
    assert casting_store.key_of([a]) == casting_store.key_of([b]) != casting_store.key_of([c])
    assert casting_store.key_of([]) == ""


def test_every_row_shows_the_voice_it_will_use(ui, srt):
    ui._load_subtitle_file_internal(srt)
    cast(ui, "Nam", "Nam")
    preset = ui.speaker_profiles["Nam"].preset_name
    assert [ui.sub_table.item(row, 4).text() for row in range(2)] == [preset, preset]
    assert {b.voice_instruct for b in ui.subtitle_blocks} == {VIETNAMESE_VOICE_CATALOG[preset]["instruct"]}
