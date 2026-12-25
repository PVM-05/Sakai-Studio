"""Mục Làm nét bằng AI: vẽ lại khung bằng Real-ESRGAN nhưng giữ kích thước và màu của video."""
import io
import zipfile
from contextlib import contextmanager
from threading import Event

import torch
import cv2
import numpy as np
import pytest

from src.ai_engines import sharpen
from src.core import dynamic_text as dt, dynamic_text_video as jobs


def _small_net(monkeypatch):
    monkeypatch.setattr(sharpen,"WIDTH",8)
    monkeypatch.setattr(sharpen,"LAYERS",3)
    monkeypatch.setattr(sharpen,"REACH",5)
    torch.manual_seed(4)
    net = sharpen.network().eval()
    for weight in net.parameters():
        weight.data *= .3
    return net


def _frame(h=90, w=121):
    rng = np.random.default_rng(2)
    return cv2.resize(rng.integers(30,220,(9,12,3),np.uint8),(w,h),interpolation=cv2.INTER_CUBIC)


def test_strips_give_the_same_picture_as_one_pass(monkeypatch):
    job = sharpen.Sharpener(_small_net(monkeypatch),"cpu")
    frame = _frame()
    whole = job(frame)
    assert whole.shape == frame.shape and whole.dtype == np.uint8
    job.strips = 5
    assert np.abs(job(frame).astype(int)-whole).max() <= 1


def test_colours_follow_the_source_while_edges_change():
    frame = _frame(240,320)
    drawn = cv2.GaussianBlur(frame,(0,0),1).astype(np.float32)+np.float32([6,-5,9])
    drawn[100:110,150:153] += 60
    done = sharpen.keep_colours(drawn,frame).astype(float)
    assert np.abs((done-frame).mean((0,1))).max() < 1
    assert (done-frame)[100:110,150:153].mean() > 30


def test_full_card_splits_the_frame_then_moves_to_the_processor(monkeypatch):
    net = _small_net(monkeypatch)
    job = sharpen.Sharpener(net,"cuda")
    tried = []
    real = sharpen.Sharpener._draw

    def draw(self,image,size):
        tried.append((self.device,self.strips))
        if self.device == "cuda":
            raise RuntimeError("CUDA out of memory")
        return real(self,image,size)
    monkeypatch.setattr(sharpen.Sharpener,"_draw",draw)
    assert job(_frame()).shape == (90,121,3)
    assert tried == [("cuda",1),("cuda",2),("cuda",4),("cuda",8),("cuda",16),("cpu",1)]


def test_converter_reads_the_original_layout(monkeypatch):
    from scripts import tao_mo_hinh_lam_net as tool
    net = _small_net(monkeypatch)
    raw = io.BytesIO()
    for weight in net.state_dict().values():
        if weight.ndim == 4:
            data = weight.numpy().astype("<f2").tobytes()
            raw.write(tool.HALF.to_bytes(4,"little")+data+b"\0"*(-len(data)%4))
        else:
            raw.write(weight.numpy().astype("<f4").tobytes())
    state = tool.read_weights(raw.getvalue())
    assert all(torch.allclose(state[k].float(),v,atol=1e-3) for k,v in net.state_dict().items())
    with pytest.raises(ValueError):
        tool.read_weights(raw.getvalue()+b"\0"*4)


def test_wrong_download_is_refused(tmp_path):
    from scripts import tao_mo_hinh_lam_net as tool
    with zipfile.ZipFile(tmp_path/"a.zip","w") as file:
        file.writestr(tool.MEMBER,b"khac")
    with pytest.raises(ValueError):
        tool.build(tmp_path/"a.zip",tmp_path/"out.safetensors")
    assert not (tmp_path/"out.safetensors").exists()


def test_export_sharpens_every_frame_before_the_translation(tmp_path,monkeypatch):
    seen = []

    @contextmanager
    def fake(wanted):
        def redraw(frame):
            seen.append(frame.copy())
            return np.full_like(frame,40)
        yield redraw if wanted else None
    monkeypatch.setattr(jobs,"sharpener",fake)
    from src.core.config import config
    monkeypatch.setattr(config.hardwareAcceleration,"value",False)
    source = tmp_path/"in.avi"
    out = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"FFV1"),25,(320,180))
    for _ in range(8):
        out.write(np.full((180,320,3),90,np.uint8))
    out.release()
    quad = np.float32([[60,60],[260,60],[260,110],[60,110]])
    track = dt.Track("字",{i:quad for i in range(2,6)},action="replace",vi="Xin chào")
    jobs.export(source,tmp_path/"out.mp4",[track],False,Event(),lambda *_:None,sharp=True)
    assert len(seen) == 8
    cap = cv2.VideoCapture(str(tmp_path/"out.mp4"))
    done = [cap.read()[1] for _ in range(8)]
    cap.release()
    assert np.abs(done[0].astype(int)-40).max() < 8
    # The translation is drawn on the sharpened picture, so it keeps its own bright colour.
    assert done[4][60:110,60:260].max() > 150
    jobs.export(source,tmp_path/"plain.mp4",[track],False,Event(),lambda *_:None)
    assert len(seen) == 8


@pytest.mark.skipif(bool(sharpen.problem()),reason="Thiếu GPU hoặc tệp mô hình")
def test_real_model_cleans_a_compressed_edge():
    clean = np.full((160,240,3),(60,90,120),np.uint8)
    cv2.circle(clean,(120,80),50,(20,20,20),4,cv2.LINE_AA)
    spoilt = cv2.imdecode(cv2.imencode(".jpg",clean,[cv2.IMWRITE_JPEG_QUALITY,12])[1],1)
    with sharpen.sharpener(True) as redraw:
        done = redraw(spoilt)
    error = lambda image: np.abs(image.astype(int)-clean).mean()
    assert error(done) < error(spoilt)
