"""Stereo voice edits. The accompaniment always reads absolute source time."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import os
import subprocess
import tempfile
import wave

import numpy as np

from src.core.dynamic_text import check_stop

RATE = 44100


@dataclass(frozen=True)
class StemMix:
    voice: str
    bed: str
    parts: list
    mute_voice: bool = False
    mute_bed: bool = False

    def render(self, target, fps, total, stop):
        """Read the two WAVs in bounded blocks, applying cuts only to speech."""
        with wave.open(self.voice) as voice, wave.open(self.bed) as bed, wave.open(str(target),"wb") as out:
            out.setparams(bed.getparams())
            end = round(total*RATE/fps)
            index = 0
            spans = [(round(c.start*RATE/fps),round(c.stop*RATE/fps),round(c.source*RATE/fps))
                     for c in self.parts]
            for pos in range(0,end,RATE):
                check_stop(stop)
                size = min(RATE,end-pos)
                block = np.zeros((size,2),np.int32)
                if not self.mute_bed:
                    base = np.frombuffer(bed.readframes(size),"<i2").reshape(-1,2)
                    block[:len(base)] = base
                while not self.mute_voice and index < len(spans):
                    a,b,src = spans[index]
                    if a >= pos+size:
                        break
                    left,right = max(pos,a), min(pos+size,b)
                    voice.setpos(min(voice.getnframes(),src+left-a))
                    data = np.frombuffer(voice.readframes(right-left),"<i2").reshape(-1,2)
                    block[left-pos:left-pos+len(data)] += data
                    if b > pos+size:
                        break
                    index += 1
                out.writeframesraw(np.clip(block,-32768,32767).astype("<i2").tobytes())
        return str(target)


def key_for(source):
    p = Path(source)
    identity = f"hdemucs-v1:{p.resolve()}:{p.stat().st_size}:{p.stat().st_mtime_ns}"
    return hashlib.sha256(identity.encode()).hexdigest()[:24]


def paths(source):
    from PySide6.QtCore import QStandardPaths
    root = Path(QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation))/"SakaiStudio"/"stems"/key_for(source)
    return root/"voice.wav",root/"background.wav"


def available(files, frames):
    try:
        for file in files:
            with wave.open(str(file)) as stream:
                if (stream.getnchannels(),stream.getframerate(),stream.getsampwidth(),stream.getnframes()) != (2,RATE,2,frames):
                    return False
                if file.stat().st_size < frames*4+44:
                    return False
        return True
    except (OSError,EOFError,wave.Error):
        return False


def stereo_peaks(path):
    with wave.open(str(path)) as stream:
        step = max(441, (stream.getnframes()+16383)//16384)
        peaks = []
        while data := stream.readframes(step):
            peaks.append(float(np.abs(np.frombuffer(data,"<i2").astype(np.int32)).max()))
        scale = max(1,max(peaks,default=0))
        return [(v/scale)**.5 for v in peaks]


def separate(source, total, fps, stop, progress):
    """Overlap-add chunked HDemucs with an exact-length stereo residual bed."""
    from src.core.tools.ffmpeg_cli import FFmpegCLI
    files = paths(source)
    length = round(total*RATE/fps)
    check_stop(stop)
    if not available(files,length):
        import torch
        from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS
        root = files[0].parent
        root.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            mix = Path(folder)/"source.raw"
            progress(0,"Đang đọc âm thanh stereo…")
            cmd = [FFmpegCLI.instance().ffmpeg_path,"-nostdin","-loglevel","error","-i",str(source),
                   "-map","0:a:0","-ac","2","-ar",str(RATE),"-af",f"apad,atrim=end_sample={length}",
                   "-f","s16le",str(mix)]
            proc = subprocess.Popen(cmd,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            try:
                while proc.poll() is None:
                    check_stop(stop)
                    stop.wait(.1)
                if proc.returncode or mix.stat().st_size != length*4:
                    raise ValueError("Không đọc được âm thanh gốc.")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            progress(0,"Đang nạp HDemucs · lần đầu tải khoảng 319 MB")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = HDEMUCS_HIGH_MUSDB_PLUS.get_model().eval().to(device)
            check_stop(stop)
            voice_idx = model.sources.index("vocals")
            temp = [Path(folder)/p.name for p in files]
            with mix.open("rb") as raw, wave.open(str(temp[0]),"wb") as voices, wave.open(str(temp[1]),"wb") as bed:
                for stream in (voices,bed):
                    stream.setparams((2,2,RATE,0,"NONE","not compressed"))
                step, overlap = RATE*6,RATE
                tail = None
                for pos in range(0,length,step):
                    check_stop(stop)
                    raw.seek(pos*4)
                    pcm = np.frombuffer(raw.read(4*(step+overlap)),"<i2").reshape(-1,2).astype(np.int32)
                    audio = torch.from_numpy(pcm.T.copy()).float()/32768
                    mean = audio.mean()
                    std = audio.mean(0).std(unbiased=False).clamp_min(.0001)
                    batch = torch.nn.functional.pad((audio-mean)/std,(0,step+overlap-len(pcm)))
                    with torch.inference_mode():
                        prediction = model(batch[None].to(device))[0,voice_idx,:,:len(pcm)]
                        vocal = prediction.cpu().numpy().T * (float(std)*32768)
                        del prediction
                    if tail is not None:
                        n = min(len(tail),len(pcm))
                        weight = np.linspace(0,1,n,dtype=np.float32)[:,None]
                        vocal[:n] = tail[:n]*(1-weight)+vocal[:n]*weight
                    tail = vocal[step:].copy()
                    original = pcm[:step]
                    # Keep both stems representable and their sum identical to the decoded PCM.
                    part = np.clip(np.rint(vocal[:step]),np.maximum(-32768,original-32767),
                                   np.minimum(32767,original+32768)).astype("<i2")
                    voices.writeframesraw(part.tobytes())
                    bed.writeframesraw((original-part).astype("<i2").tobytes())
                    progress(min(total,round((pos+len(part))*fps/RATE)),"Đang tách thoại và nền…")
            check_stop(stop)
            for src,dst in zip(temp,files):
                os.replace(src,dst)
    return tuple(map(str,files)),stereo_peaks(files[0]),stereo_peaks(files[1])
