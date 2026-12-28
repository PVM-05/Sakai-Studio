"""Offline smoke benchmarks. Run python -m scripts.evaluate_studio [ocr|asr|translation|video]."""
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

DATA = Path("docs/do-an")
PAIRS = [
    ("Good morning.", "Chào buổi sáng."),
    ("Where is the train station?", "Nhà ga ở đâu?"),
    ("Please close the door.", "Vui lòng đóng cửa."),
    ("Thank you for your help.", "Cảm ơn bạn đã giúp đỡ."),
    ("The weather is nice today.", "Hôm nay thời tiết đẹp."),
    ("See you tomorrow.", "Hẹn gặp bạn ngày mai."),
]


def words(s):
    return re.findall(r"\w+", s.casefold())


def distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j]+1, row[-1]+1, prev[j-1]+(x != y)))
    return row[-1]


def metrics(rows, chars=False):
    units = lambda text: "".join(words(text)) if chars else words(text)
    errors = sum(distance(units(a), units(b)) for a,b in rows)
    n = sum(len(units(a)) for a,b in rows)
    return dict(errors=errors, units=n, error_rate=errors/n, pairs=rows)


def translation():
    from src.ai_engines.translator import LlamaCppTranslator, SubtitleBlock
    model = next(Path("src/ai_engines/models").glob("qwen2.5-1.5b*.gguf"))
    translator = LlamaCppTranslator(str(model))
    rows = translator.translate_blocks([SubtitleBlock(index=i, text=a) for i,(a,_) in enumerate(PAIRS,1)], "en", "vi")
    return metrics([(b, row.translated_text) for (_,b),row in zip(PAIRS, rows, strict=True)])


def asr():
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    folder = next((Path.home()/".cache/huggingface/hub/models--openai--whisper-tiny.en/snapshots").glob("*/model.safetensors")).parent
    model = WhisperForConditionalGeneration.from_pretrained(folder).eval().to("cuda")
    proc = WhisperProcessor.from_pretrained(folder)
    pairs = []
    with tempfile.TemporaryDirectory() as tmp:
        for voice in ("David", "Zira"):
            for text,_ in PAIRS:
                command = f"""$v=New-Object -ComObject SAPI.SpVoice
$v.Voice=($v.GetVoices() | Where-Object {{$_.GetDescription() -match '{voice}'}})
$f=New-Object -ComObject SAPI.SpFileStream
$f.Open('source.wav',3)
$v.AudioOutputStream=$f
[void]$v.Speak('{text}')
$f.Close()"""
                subprocess.run(["powershell.exe", "-NoProfile", "-Command", command], cwd=tmp, check=True)
                subprocess.run(["ffmpeg","-loglevel","error","-y","-i","source.wav","-ar","16000","-ac","1","clip.wav"],cwd=tmp,check=True)
                x, rate = sf.read(Path(tmp)/"clip.wav")
                features = proc(x,sampling_rate=rate,return_tensors="pt",return_attention_mask=True)
                with torch.inference_mode():
                    tokens = model.generate(features.input_features.cuda(), attention_mask=features.attention_mask.cuda(), max_new_tokens=48)
                pairs.append((text, proc.batch_decode(tokens,skip_special_tokens=True)[0].strip()))
    return metrics(pairs)


def ocr():
    from rapidocr_onnxruntime import RapidOCR
    from scripts import cham_diem_xoa_chu as bench
    from src.core.dynamic_text import fill_region
    import random
    engine = RapidOCR()
    rng = random.Random(912)
    rows, errors = [], []
    for size in (24, 40, 64):
        for line in bench.LINES:
            bg, (image, q) = bench.outlined(bench._backdrop(rng, []), line, size, rng)
            result,_ = engine(image)
            rows.append((line, "".join(item[1] for item in result or [])))
            mask = bench.strokes(image, q)
            restored = fill_region(image,mask)
            roi = np.max(cv2.absdiff(image,bg),axis=2)>24
            errors.append([float(cv2.absdiff(pic,bg)[roi].mean()) for pic in (image,restored)])
    return dict(**metrics(rows,True), text_pixel_mae_before_after=np.mean(errors,axis=0).tolist())


def video():
    import psutil
    from src.core.dynamic_text import fill_region
    stream = cv2.VideoCapture("output/tap-10-mau-6-giay.mp4")
    process = psutil.Process()
    start = time.perf_counter()
    count = peak = 0
    try:
        while True:
            ok, frame = stream.read()
            if not ok:
                break
            mask = np.zeros(frame.shape[:2],np.uint8)
            cv2.putText(mask,"SAKAI STUDIO",(500,900),cv2.FONT_HERSHEY_SIMPLEX,2,255,5)
            frame[mask>0] = 255
            filled = fill_region(frame, cv2.dilate(mask,np.ones((3,3),np.uint8)))
            assert filled.shape == frame.shape
            peak = max(peak,process.memory_info().rss)
            count += 1
    finally:
        stream.release()
    assert count
    duration = time.perf_counter()-start
    return dict(frames=count,seconds=duration,fps=count/duration,peak_sampled_rss_mib=peak/2**20)


if __name__ == "__main__":
    name = sys.argv[1]
    stats = {"ocr":ocr, "asr":asr, "translation":translation, "video":video}[name]()
    if name=="asr":
        import torch
        stats["torch_peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
    data = json.dumps(stats,ensure_ascii=False,indent=2)
    (DATA/f"eval-{name}.json").write_text(data+"\n",encoding="utf8")
    print(data)
