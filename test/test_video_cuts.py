from dataclasses import asdict

import pytest

from src.core.video_cuts import Shot, edit, load_shots


def test_trim_keeps_at_least_one_frame_and_can_expand_back_to_neighbor():
    parts = [Shot(0, 10), Shot(15, 20), Shot(25, 40)]
    assert edit(parts, 1, "left", 0, 40)[1] == Shot(10, 20)
    assert edit(parts, 1, "right", 40, 40)[1] == Shot(15, 25)
    assert edit(parts, 1, "left", 99, 40)[1] == Shot(19, 20)
    assert edit(parts, 1, "right", 0, 40)[1] == Shot(15, 16)
    assert edit(parts, 0, "join", 0, 40) == parts


def test_split_keeps_style_and_join_never_discards_independent_edits():
    source = [Shot(0, 40, zoom=115, angle=-30)]
    parts = edit(source, 0, "split", 12, 40)
    assert parts[1].style() == source[0].style()
    assert edit(parts, 0, "join", 0, 40) == source
    parts[1] = Shot(12, 40)
    assert edit(parts, 0, "join", 0, 40) == parts
    assert load_shots([asdict(s) for s in parts], 40) == parts
    assert load_shots(None, 40) == [Shot(0, 40)]
    with pytest.raises(ValueError):
        load_shots([asdict(parts[0]), asdict(Shot(10, 15))], 40)
    with pytest.raises(ValueError):
        load_shots([asdict(Shot(0, 10, angle=200))], 40)


def test_sequence_can_reorder_repeated_sources_without_retiming():
    from src.core.video_cuts import piece, splice
    a = piece("a.mp4", 100, 25)
    b = piece("b.mp4", 90, 30)
    pieces = splice([a,b],0,"split",25)
    result = splice(pieces,1,"move",2)
    assert [p.duration for p in result] == [1,3,3]
    assert result[2].start == 25
    assert splice(result,0,"join") == result
    assert splice(result,2,"left",3)[2].start == 3
    assert splice(result,1,"right",99)[1].stop == 90
    assert splice(splice(result,1,"delete"),0,"join") == [a]


def test_export_normalizes_sources_and_reuses_selected_ranges(tmp_path, monkeypatch):
    import threading
    import cv2
    import numpy as np
    from src.core.video_cuts import piece, export_sequence

    def source(filename, shape, fps, level):
        path = tmp_path / filename
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, shape)
        try:
            for index in range(fps):
                frame = np.full((shape[1],shape[0],3), level+index*3, np.uint8)
                out.write(frame)
        finally:
            out.release()
        return piece(path, fps, fps)

    a = source("first.avi", (160,96), 10, 30)
    b = source("second.avi", (96,96), 20, 140)
    from dataclasses import replace
    order = [replace(a,start=5),replace(b,stop=10),replace(a,stop=5)]
    settings = {s.source:(s.source,[],False,None,None,{}) for s in order}
    from src.core import dynamic_text_auto
    scanned = []
    def no_text(source, *args, **kwargs):
        scanned.append(source)
        raise dynamic_text_auto.NoTextToErase()
    monkeypatch.setattr(dynamic_text_auto,"run",no_text)
    settings[a.source] = (a.source,[],False,None,{"scope":"chinese"},{})
    dest = tmp_path/"mixed.mp4"
    export_sequence(order,settings,dest,threading.Event(),lambda *_:None)
    assert scanned == [a.source]
    video = cv2.VideoCapture(str(dest))
    try:
        frames = []
        while True:
            ok,frame = video.read()
            if not ok:
                break
            assert frame.shape[:2] == (96,160)
            frames.append(frame[48,80].mean())
        assert len(frames)==15
        assert frames[5] > 120 and frames[0] > frames[10]+8
    finally:
        video.release()
    with pytest.raises(ValueError):
        export_sequence(order,settings,dest,threading.Event(),lambda *_:None)
