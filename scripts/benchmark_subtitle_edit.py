import os
import platform
from statistics import median
from time import perf_counter_ns
from tempfile import TemporaryDirectory

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["SAKAI_TESTING"] = "1"
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ["WINDIR"], "Fonts"))

import torch  # Qt must load after torch on Windows
import PySide6
from PySide6.QtWidgets import QApplication


def measure(page, count):
    page.subtitle_blocks = [SubtitleBlock(index=i+1, text=f"Câu {i}") for i in range(count)]
    page._populate_table(page.subtitle_blocks)
    QApplication.processEvents()
    values = []
    for i in range(110):
        item = page.table.item(i, 3)
        start = perf_counter_ns()
        item.setText("Bản dịch")
        values.append((perf_counter_ns() - start) / 1e6)
    assert sum(bool(b.translated_text) for b in page.subtitle_blocks) == 110
    sample = sorted(values[10:])
    print(count, f"median={median(sample):.4f} ms, p95={sample[94]:.4f} ms", page.result_count.text())


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        os.environ["SAKAI_CONFIG_DIR"] = folder
        from src.desktop.ui.translation_interface import SubtitleBlock, TranslationInterface

        print(platform.python_version(), PySide6.__version__, platform.machine())
        app = QApplication([])
        page = TranslationInterface()
        page.resize(960, 600)
        page.show()
        for size in (500, 2000, 5000):
            measure(page, size)
        page.close()
