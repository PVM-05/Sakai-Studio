"""Phân vai và nội dung đã sửa ở màn Lồng tiếng, nhớ theo từng phụ đề để mở lại là dùng tiếp."""
import hashlib
import json
import logging
import os

from src.core.tools import app_data

logger = logging.getLogger(__name__)

KEEP = 30
FIELDS = ("start_time", "end_time", "text", "translated_text", "speaker", "voice_ref_path", "voice_instruct",
          "confidence_level", "is_speaker_locked")
AUDIO_FIELDS = ("source_audio_path", "custom_audio_path", "voice_clone_prompt_path", "_backup_source_audio")
# Vectơ đặc trưng rất nặng và chỉ dùng trong lần nhận diện; các tên còn lại là bí danh của source_audio_path
SKIP = {"prototypes", "acoustic_features", "ref_audio", "ref_audio_path", "source_audio_sample"}


def snapshot(blocks) -> list:
    return [{name: getattr(b, name, "") for name in FIELDS} for b in blocks]


def key_of(blocks) -> str:
    """Nhận ra phụ đề qua mốc thời gian và lời gốc, nên đổi tên tệp hoặc dịch lại vẫn còn phân vai."""
    lines = [[str(b.start_time), str(b.end_time), b.text] for b in blocks]
    return hashlib.sha256(json.dumps(lines, ensure_ascii=False).encode("utf-8")).hexdigest()[:16] if lines else ""


def _path(key):
    return app_data.data_dir() / "phan_vai" / f"{key}.json"


def _plain(profile) -> dict:
    data = dict(profile) if isinstance(profile, dict) else profile.to_dict()
    data.setdefault("source_audio_path", data.get("ref_audio_path") or "")
    if not isinstance(profile, dict):
        data["_backup_source_audio"] = getattr(profile, "_backup_source_audio", "")
    kept = {}
    for name, value in data.items():
        if name in SKIP:
            continue
        if name in AUDIO_FIELDS:
            value = app_data.keep_voice_sample(value, prune=False) if value else ""
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        kept[name] = value
    return kept


def save(key, loaded, blocks, profiles, mode):
    """Ghi phân vai. loaded là snapshot() lúc vừa nạp; chưa thay đổi gì thì không giữ tệp."""
    if not key:
        return
    path = _path(key)
    current = snapshot(blocks)
    try:
        if not profiles and current == loaded:
            path.unlink(missing_ok=True)
            return
        app_data.write_json(path, {
            "blocks": current,
            "loaded_translation": [b["translated_text"] for b in loaded],
            "profiles": {name: _plain(p) for name, p in profiles.items()},
            "mode": mode,
        })
        files = sorted(path.parent.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[KEEP:]:
            old.unlink(missing_ok=True)
        app_data.prune_voice_samples()
    except OSError as exc:
        logger.warning("Không lưu được phân vai: %s", exc)


def restore(key, blocks):
    """Áp phân vai đã lưu vào blocks. Trả về (hồ sơ, chế độ, tên nhân vật mất tệp giọng) hoặc None."""
    data = app_data.read_json(_path(key)) if key else {}
    saved, before = data.get("blocks"), data.get("loaded_translation")
    profiles = data.get("profiles")
    if not (isinstance(saved, list) and isinstance(before, list) and isinstance(profiles, dict)
            and len(saved) == len(before) == len(blocks) and all(isinstance(s, dict) for s in saved)):
        return None
    for block, old, translation in zip(blocks, saved, before):
        for name in FIELDS:
            # Bản dịch mới gửi sang được ưu tiên hơn bản dịch lần trước
            if name in old and not (name == "translated_text" and block.translated_text != translation):
                setattr(block, name, old[name])
    lost = []
    for name, profile in profiles.items():
        gone = [f for f in AUDIO_FIELDS if profile.get(f) and not os.path.isfile(profile[f])]
        for field in gone:
            profile[field] = ""
        if "source_audio_path" in gone and profile.get("method") == "clone":
            profile["method"], profile["status"] = "preset", "review_needed"
            lost.append(name)
    for block in blocks:
        if block.voice_ref_path and not os.path.isfile(block.voice_ref_path):
            # Tệp tạm đã bị dọn, nhưng bản sao của nhân vật có thể vẫn còn
            profile = profiles.get(block.speaker, {})
            block.voice_ref_path = profile.get("source_audio_path", "") if profile.get("method") == "clone" else ""
            if not block.voice_ref_path:
                block.voice_instruct = profile.get("voice_instruct", "")
    return profiles, data.get("mode"), lost
