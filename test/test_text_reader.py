import types

import numpy as np
import pytest

from src.ai_engines import text_reader as tr


FRAME = np.zeros((40,80,3),np.uint8)


@pytest.fixture
def built(monkeypatch):
    """Readers whose engine only says where it runs."""
    made = []
    state = types.SimpleNamespace(free=4000,fail=None,made=made)

    def build(self,gpu):
        made.append(gpu)

        def engine(frame):
            if gpu and state.fail:
                raise state.fail
            return "GPU" if gpu else "CPU"
        return engine
    monkeypatch.setattr(tr.TextReader,"_build",build)
    monkeypatch.setattr(tr,"free_mb",lambda:state.free)
    return state


def test_reads_on_the_graphics_card_when_there_is_room(built):
    reader = tr.TextReader()
    assert [reader(FRAME),reader(FRAME)] == ["GPU","GPU"]
    assert built.made == [True]


def test_goes_to_the_processor_only_while_the_graphics_memory_is_full(built,monkeypatch):
    now = [100.]
    monkeypatch.setattr(tr.time,"monotonic",lambda:now[0])
    reader = tr.TextReader()
    built.fail = RuntimeError("Failed to allocate memory for requested buffer of size 1")
    assert reader(FRAME) == "CPU"
    built.fail = None
    assert reader(FRAME) == "CPU"
    now[0] += tr.RETRY_SECONDS+1
    assert reader(FRAME) == "GPU"


def test_too_little_free_memory_is_not_filled_up(built):
    built.free = 300
    assert tr.TextReader()(FRAME) == "CPU"
    assert built.made == [False]


def test_other_errors_are_not_hidden(built):
    built.fail = RuntimeError("Invalid input")
    with pytest.raises(RuntimeError,match="Invalid"):
        tr.TextReader()(FRAME)


def test_the_painter_gets_the_memory_and_the_reader_comes_back(built):
    reader = tr.TextReader()
    reader(FRAME)
    tr.rest_all()
    assert reader.engine is None
    assert reader(FRAME) == "GPU"
    assert built.made == [True,True]


def test_painting_goes_on_frame_by_frame_when_nothing_fits():
    from src.core.tools.moving_background import VideoPainter
    calls = []

    def full(images,masks):
        calls.append(images[0].shape)
        raise RuntimeError("CUDA out of memory")
    painter = VideoPainter(full,rescue=lambda image,hole:np.full_like(image,7))
    hole = np.zeros((300,400),np.uint8)
    hole[100:150,100:200] = 1
    item = types.SimpleNamespace(scene=0,hole=hole,blocked=hole,payload=0)
    list(painter.add(item,np.zeros((300,400,3),np.uint8),hole > 0))
    [(_,clean)] = list(painter.flush())
    assert calls and (clean[110:140,110:190] == 7).all()


def test_speech_moves_to_the_processor_for_one_line():
    import torch
    from src.ai_engines import tts_engine as tts
    Engine = next(c for c in vars(tts).values() if isinstance(c,type) and hasattr(c,"_generate"))

    class Voice(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w,self.tries = torch.nn.Parameter(torch.ones(2,dtype=torch.float16)),0

        def generate(self,**kwargs):
            self.tries += 1
            if self.tries < 3:
                raise RuntimeError("CUDA out of memory")
            return self.w.dtype
    engine = Engine.__new__(Engine)
    engine.model,engine.log = Voice(),lambda text:None
    assert engine._generate(text="a") == torch.float32
    assert engine.model.w.dtype == torch.float16


def test_the_main_scan_finds_lines_with_the_small_detector(monkeypatch,tmp_path):
    import rapidocr
    seen = []
    session = types.SimpleNamespace(get_providers=lambda:["CUDAExecutionProvider"])
    engine = types.SimpleNamespace(text_det=types.SimpleNamespace(session=types.SimpleNamespace(session=session)))
    monkeypatch.setattr(rapidocr,"RapidOCR",lambda params:seen.append(params) or engine)
    monkeypatch.setattr(tr,"MODELS",tmp_path)
    tr.TextReader()._build(True)
    for name in ("det_medium.onnx","rec_medium.onnx"):
        (tmp_path/name).touch()
    tr.TextReader()._build(True)
    tr.TextReader(limit=448)._build(True)
    assert [("Det.model_path" in p,"Rec.model_path" in p) for p in seen] == [(False,False),(True,True),(False,True)]


def test_memory_held_by_other_programs_is_not_free(monkeypatch):
    import torch
    from src.core.config import config
    caps = []
    monkeypatch.setattr(config.hardwareAcceleration,"value",True)
    monkeypatch.setattr(torch.cuda,"is_available",lambda:True)
    monkeypatch.setattr(torch.cuda,"device_count",lambda:1)
    monkeypatch.setattr(torch.cuda,"empty_cache",lambda:None)
    monkeypatch.setattr(torch.cuda,"memory_reserved",lambda:1000*2**20)
    monkeypatch.setattr(torch.cuda,"mem_get_info",lambda:(4800*2**20,6000*2**20))
    monkeypatch.setattr(torch.cuda,"set_per_process_memory_fraction",caps.append)
    monkeypatch.setattr(tr,"card_free_mb",lambda:500)
    assert tr.free_mb() == 500
    with pytest.raises(ValueError), tr.within_free_memory():
        raise ValueError
    assert caps == [pytest.approx(.25),1.]
    monkeypatch.setattr(tr,"card_free_mb",lambda:None)
    assert tr.free_mb() == 4800
