"""Regression tests for edits in half-open frame ranges."""
import numpy as np
import pytest

from src.core.timeline_edit import Clip,edit,edit_audio,expand_captions,remap_peaks
from src.core import dynamic_text as dt


def test_trim_move_split_keep_original_audio_time():
    speech = [Clip(10,30,10,"A"),Clip(40,60,40,"B")]
    split,plan = edit_audio(speech,None,0,"split",20,80)
    assert plan is None and split[1].source==20
    moved,plan = edit_audio(split,plan,1,"move",43,80)
    assert [(c.start,c.stop,c.source) for c in moved]==[(10,20,10),(40,43,40),(43,53,20),(53,60,53)]
    peaks = remap_peaks(list(range(80)),plan,80)
    assert peaks[20:30]==[0.]*10 and peaks[43:53]==list(range(20,30))
    trimmed,plan = edit_audio(moved,plan,2,"left",48,80)
    assert trimmed[2].source==25
    assert remap_peaks(list(range(80)),plan,80)[43:53]==[0.]*5+list(range(25,30))


def test_cannot_cut_outside_clip():
    with pytest.raises(ValueError):
        edit([Clip(5,9,5,"A")],0,"split",9,12)


def test_moved_translation_does_not_erase_new_background():
    q = np.float32([[20,20],[100,20],[100,50],[20,50]])
    t = dt.Track("ABC",{2:q,6:q+2},"Xin chào","replace")
    t.windows=[(10,15,2)]
    tracks=expand_captions([t])
    frame=np.full((80,160,3),110,np.uint8)
    assert dt.removal_mask(frame.shape,tracks,3,frame)[0].any()
    assert not dt.removal_mask(frame.shape,tracks,12,frame)[0].any()
    assert np.any(dt.render(frame,tracks,12)!=frame)
    assert t.start==2 and t.end==6


def test_separated_voice_trim_keeps_bed_sample_exact(tmp_path):
    import wave
    from threading import Event
    from dataclasses import replace
    from src.core.audio_stems import RATE, StemMix

    def write(name,samples):
        path = str(tmp_path/name)
        with wave.open(path,"wb") as f:
            f.setparams((2,2,RATE,0,"NONE","not compressed"))
            f.writeframes(samples.astype("<i2").tobytes())
        return path

    def mix(plan):
        dst = tmp_path/"mix.wav"
        plan.render(dst,10,20,Event())
        with wave.open(str(dst)) as f:
            return np.frombuffer(f.readframes(f.getnframes()),"<i2").reshape(-1,2)

    rng = np.random.default_rng(5)
    bed = rng.integers(-8000,8000,(2*RATE,2))
    speech = rng.integers(-4000,4000,bed.shape)
    paths = write("giọng.wav",speech),write("nền.wav",bed)
    _,parts = edit_audio([Clip(4,8,4,"A")],None,0,"move",9,20)
    plan = StemMix(*paths,parts)
    expected = speech.copy()
    unit = RATE//10
    expected[4*unit:8*unit] = 0
    expected[9*unit:13*unit] = speech[4*unit:8*unit]
    assert np.array_equal(mix(plan),bed+expected)
    assert np.array_equal(mix(replace(plan,mute_voice=True)),bed)
    assert np.array_equal(mix(replace(plan,mute_bed=True)),expected)
