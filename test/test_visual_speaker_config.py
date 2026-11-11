"""Kiểm thử các khóa cấu hình và trường dữ liệu thị giác trên SubtitleBlock."""

from src.core.config import app_config
from src.ai_engines.translator import SubtitleBlock


def test_visual_verification_config_defaults():
    """Kiểm tra giá trị mặc định của các trường cấu hình kiểm chứng thị giác."""
    assert hasattr(app_config, "mmoTTSVisualVerification")
    assert hasattr(app_config, "mmoTTSVisualMode")
    assert hasattr(app_config, "mmoTTSVisualVerifyAll")

    assert app_config.mmoTTSVisualVerification.value is False
    assert app_config.mmoTTSVisualMode.value == "cartoon"
    assert app_config.mmoTTSVisualVerifyAll.value is False


def test_visual_verification_config_options():
    """Kiểm tra chuyển đổi qua lại các chế độ kiểm chứng thị giác hợp lệ."""
    orig_enable = app_config.mmoTTSVisualVerification.value
    orig_mode = app_config.mmoTTSVisualMode.value
    orig_all = app_config.mmoTTSVisualVerifyAll.value
    try:
        app_config.mmoTTSVisualVerification.value = True
        assert app_config.mmoTTSVisualVerification.value is True

        for mode in ("cartoon", "real_person", "auto"):
            app_config.mmoTTSVisualMode.value = mode
            assert app_config.mmoTTSVisualMode.value == mode

        app_config.mmoTTSVisualVerifyAll.value = True
        assert app_config.mmoTTSVisualVerifyAll.value is True
    finally:
        app_config.mmoTTSVisualVerification.value = orig_enable
        app_config.mmoTTSVisualMode.value = orig_mode
        app_config.mmoTTSVisualVerifyAll.value = orig_all


def test_subtitle_block_visual_fields_backward_compatible():
    """Kiểm tra các trường thị giác mới trên SubtitleBlock không phá vỡ khởi tạo cũ."""
    blk_old = SubtitleBlock(1, "00:00:00,000", "00:00:02,000", "Xin chào")
    assert blk_old.visual_status == ""
    assert blk_old.visual_reason == ""
    assert blk_old.review_needed is False
    assert blk_old.coverage_ratio == 1.0
