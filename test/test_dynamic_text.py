import torch  # noqa: F401
import cv2
import numpy as np
import pytest
from threading import Event

from src.core import dynamic_text as dt


def box(x=20, y=24):
    return np.float32([[x,y],[x+104,y],[x+104,y+35],[x,y+35]])


def scene(x=20):
    img = np.full((112, 270, 3), 65, np.uint8)
    cv2.putText(img, "CHINA", (x+2, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255,)*3, 2)
    return img


def test_scan_follows_duplicate_text_and_splits_changed_caption():
    frames = [scene(20+i*3) for i in range(6)]
    for f in frames:
        f[:, 150:260] = scene()[:, 20:130]
    frames[-1][:, :145] = 65
    cv2.putText(frames[-1], "PRICE", (35, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255,)*3, 2)
    detections = iter([[("中国", box(20)), ("中国", box(150))],
                       [("中国", box(150)), ("中国", box(29))],
                       [("价格", box(35)), ("中国", box(150))]])
    tracks = dt.track_frames(frames, lambda f: next(detections), 3)
    assert [t.text for t in tracks] == ["中国", "中国", "价格"]
    assert abs(tracks[0].quad(2)[0,0]-26) < 2
    assert tracks[0].end < 5 and tracks[1].end == 5
    assert tracks[1].quad(3)[0,0] == 150


def test_manual_keyframes_interpolate_without_moving_endpoints():
    t = dt.Track("价格", {0: box(), 10: box(40)})
    assert np.allclose(t.quad(5), box(30))
    t.adjust(5, box(35))
    assert np.allclose(t.quad(5), box(35))
    assert np.allclose(t.quad(3), box(29))
    assert t.quad(11) is None
    assert np.allclose(t.quad(10), box(40))


def test_erase_replace_keep_and_bounds():
    f = scene()
    t = dt.Track("中国", {1: box()})
    assert np.array_equal(dt.render(f, [t], 1), f)
    t.action = "erase"
    clean = dt.render(f, [t], 1)
    assert clean[24:59,20:124].max() < 85
    assert np.array_equal(clean[:,140:], f[:,140:])
    assert np.array_equal(dt.render(f, [t], 2), f)
    t.action = "replace"
    with pytest.raises(ValueError):
        dt.render(f, [t], 1)
    t.vi = "Việt Nam"
    out = dt.render(f, [t], 1)
    assert out.max() > 220 and not np.array_equal(out, f)
    assert np.array_equal(out[:,140:], f[:,140:])


def test_cancel_before_ocr():
    stop = Event()
    stop.set()
    with pytest.raises(dt.Cancelled):
        dt.track_frames([scene()], lambda f: pytest.fail(), 1, stop)


def test_export_preserves_destination_on_stop_and_rejects_source(tmp_path):
    from src.core import dynamic_text_video as jobs
    source = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (270,112))
    for _ in range(6):
        writer.write(scene())
    writer.release()
    t = dt.Track("中国", {0:box(), 5:box()}, vi="Việt Nam", action="replace")
    dest = tmp_path / "output.mp4"
    dest.write_bytes(b"keep")
    stop = Event()
    with pytest.raises(ValueError):
        jobs.export(source,source,[t],False,stop,lambda *_: None)
    with pytest.raises(dt.Cancelled):
        jobs.export(source,dest,[t],False,stop,lambda *_: stop.set())
    assert dest.read_bytes() == b"keep"
    stop.clear()
    jobs.export(source,dest,[t],False,stop,lambda *_: None)
    f, fps, n = jobs.read_frame(dest,3)
    assert n == 6 and fps == pytest.approx(10) and f.max() > 200


def test_translate_uses_saved_engine_only_and_deduplicates(monkeypatch):
    from src.core import dynamic_text_video as jobs
    from src.ai_engines import translator
    from types import SimpleNamespace
    calls = []

    def run(blocks, source_lang, target_lang, **kw):
        calls.append((source_lang,target_lang,len(blocks)))
        blocks[0].translated_text = "Xin chào"

    def create(engine, api_base, **kw):
        assert engine == "llm" and api_base == "http://localhost:11434/v1"
        return SimpleNamespace(translator=SimpleNamespace(translate_blocks=run))

    monkeypatch.setattr(translator, "SubtitleTranslator", create)
    settings = {"engine_type":"llm","base_url":"http://localhost:11434/v1","model_name":"qwen"}
    result = jobs.translate(["你好","你好"],settings,Event(),lambda *_: None)
    assert result == {"你好":"Xin chào"} and calls == [("zh","vi",1)]
    with pytest.raises(ValueError):
        jobs.translate(["你好"],{},Event(),lambda *_: None)


def test_scene_cut_does_not_extend_identical_caption():
    frames = [scene(), scene(), 255-scene()]
    tracks = dt.track_frames(frames,lambda f: [("中国",box())],1)
    assert [(t.start,t.end) for t in tracks] == [(0,1),(2,2)]


def test_ui_actions_trim_preview_and_keep_existing(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from src.desktop.ui import dynamic_text_interface as ui
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui.jobs, "read_frame", lambda *_: (scene(), 10, 10))
    w = ui.DynamicTextInterface()
    try:
        w.load_video("test.mp4")
        t = dt.Track("中国", {0:box(),9:box(30)})
        w._show_tracks([t])
        assert not w.preview.isEnabled() and "Giữ" in w.problem()
        w.replace.click()
        assert not w.preview.isEnabled() and w.needs_translation()
        w.vi.setText("Việt Nam")
        w.vi.textEdited.emit("Việt Nam")
        assert t.vi == "Việt Nam" and w.preview.isEnabled()
        assert not w.needs_translation() and not w.problem()
        assert not w.translate.isEnabled()
        w._jump(4)
        w._trim(False)
        assert t.end == 4 and t.quad(5) is None
        w._finished("preview",dt.render(w.raw,[t],4),"")
        assert w.canvas.result
        w.preview.click()
        assert not w.canvas.result
        w._add(box(146))
        w._jump(8)
        w.end_btn.click()
        assert w.tracks[-1].end == 8
        w.all_btn.click()
        w.erase.click()
        assert all(t.action=="erase" for t in w.tracks)
        w.stop = Event()
        w._sync()
        assert not w.scan_btn.isEnabled() and not w.preview.isEnabled()
        w._cancel()
        w._finished("scan",None,"cancel")
        assert w.preview.isEnabled() and t.vi == "Việt Nam"
    finally:
        w.close()
        app.processEvents()


def test_project_roundtrip_motion_style_and_wrong_video(tmp_path):
    from src.core import dynamic_text_video as jobs
    path = tmp_path / "draft.json"
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"abc")
    t = dt.Track("今日价格", {0:box(), 12:box(56)}, "Giá hôm nay", "replace", False)
    t.adjust(7,box(51))
    t.start=2
    jobs.save_draft(path,source,[t])
    restored, = jobs.load_draft(path,source,13)
    assert restored.vi == t.vi and not restored.light and restored.action == t.action
    assert np.allclose(restored.quad(7), box(51)) and restored.quad(1) is None
    source.write_bytes(b"changed")
    with pytest.raises(ValueError):
        jobs.load_draft(path,source,13)


def test_number_change_starts_new_track():
    a,b = dt.track_frames([scene(),scene()], iter_detect(["售价10000元","售价50000元"]), 1)
    assert a.end == 0 and b.start == 1


def iter_detect(texts):
    values=iter(texts)
    return lambda _: [(next(values),box())]


def test_bidirectional_scan_recovers_frames_before_first_read():
    frames = [scene(20+i*2) for i in range(7)]
    def detect(i, frame):
        return [] if i == 0 else [("中国",box(20+i*2))]
    t, = dt.scan_motion(frames, detect, step=3, count=len(frames))
    assert (t.start,t.end)==(1,6)
    assert all(abs(t.quad(i)[0,0]-(20+i*2))<1 for i in range(1,7))


def test_bidirectional_number_change_and_scene_cut():
    frames = [scene()]*4+[255-scene()]*3
    tracks = dt.scan_motion(frames, lambda i,f: [("售价100" if i<3 else "售价500",box())],
                            step=3,count=7)
    assert [(t.start,t.end) for t in tracks]==[(0,2),(3,3),(4,6)]


def test_compact_lama_preserves_source_resolution_and_unselected_pixels():
    from src.core.dynamic_text_video import CompactLama
    class Stub:
        def inpaint(self,image,mask):
            assert set(np.unique(mask))=={0,255}
            assert image.shape[:2]==mask.shape
            assert image.size<=320*224*3
            return np.zeros_like(image)
    original = scene()
    result = dt.render(original,[dt.Track("",{0:box()},action="erase")],0,CompactLama(Stub()))
    assert original.shape==result.shape and not result[30:54,30:100].any()
    assert np.array_equal(original[:,135:],result[:,135:])


def test_export_chronological_batches_and_reject_truncation(tmp_path):
    from src.core import dynamic_text_video as jobs
    source = tmp_path/"in.avi"
    dest = tmp_path/"out.mp4"
    writer = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"MJPG"),10,(270,112))
    for _ in range(6):
        writer.write(scene())
    writer.release()
    track = dt.Track("中国",{3:box(),5:box()},action="erase")
    def export(groups):
        jobs.export(source,dest,[],False,Event(),lambda *_: None,batches=iter(groups))
    export([(3,[]),(6,[track])])
    assert jobs.read_frame(dest,2)[0].max()>200
    assert jobs.read_frame(dest,4)[0].max()<110
    original = dest.read_bytes()
    for bad in [[(3,[])],[(4,[track])],[(6,[])]]:
        with pytest.raises(ValueError):
            export(bad)
        assert dest.read_bytes()==original


def test_ui_select_han_preserves_logo_and_digits(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from src.desktop.ui import dynamic_text_interface as ui
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui.jobs, "read_frame", lambda *_: (scene(), 10, 10))
    w = ui.DynamicTextInterface()
    try:
        w.load_video("test.mp4")
        w._show_tracks([dt.Track("作者",{0:box()*0.2}),dt.Track("00:03",{0:box()}),
                        dt.Track("价格100",{0:box()}),dt.Track("中国",{1:box()})])
        w.match_btn.click()
        assert w._rows()==[]  # None of these boxes is in the lower caption band.
        w.scope.setCurrentIndex(list(ui.SCOPES).index("chinese"))
        w.match_btn.click()
        assert w._rows()==[2,3]
        w.corner.setChecked(False)
        w.match_btn.click()
        assert w._rows()==[0,2,3]
        w.corner.setChecked(True)
        w.match_btn.click()
        w.erase.click()
        assert [t.action for t in w.tracks]==["keep","keep","erase","erase"]
        w.mode.setCurrentIndex(2)
        assert w._model()=="compact"
    finally:
        w.close()
        app.processEvents()


def test_auto_scan_two_pass_filters_and_deduplicates(monkeypatch):
    from src.core import dynamic_text_auto as auto
    def reader(width, dense=False, engine=None):
        hits = [("价格",box()),("00:10",box(140)),("标志",box()*0.2)]
        if width>832:
            hits = [("价",box()),("小牌",box(210))]
        if not dense:
            hits.append(("字幕",box(140)))
        return lambda f: hits
    monkeypatch.setattr(dt,"read_ocr",reader)
    detect = auto._reader(True,Event())
    # The wider pass adds the small sign it alone can read, without repeating the line both can read.
    assert [t for t,_ in detect(0,scene())]==["价格","小牌","字幕"]
    assert [t for t,_ in detect(6,scene())]==["价格","小牌"]
    assert [t for t,_ in auto._reader(False,Event())(6,scene())]==["价格","标志","小牌"]


def test_auto_ui_runs_without_manual_scan(monkeypatch,tmp_path):
    from PySide6.QtWidgets import QApplication
    from src.desktop.ui import dynamic_text_interface as ui
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui.jobs,"read_frame",lambda *_:(scene(),10,10))
    dest = tmp_path/"out.mp4"
    monkeypatch.setattr(ui.torch.cuda,"is_available",lambda:False)
    expected = "compact"
    def run(path,output,tracks,stop,report,*,protect_corner,draft,quality,scope,careful,sharp,stabilize):
        assert stabilize
        assert quality==expected and careful is False and sharp is False
        assert not tracks and protect_corner and draft.parent==tmp_path
        return output,str(draft),[dt.Track("中国",{0:box()},action="erase")]
    monkeypatch.setattr(ui.auto,"run",run)
    w = ui.DynamicTextInterface()
    try:
        w.set_translating(False)
        assert not w.scan_btn.isEnabled()
        w.load_video("test.mp4")
        def synchronous(task,worker):
            assert task=="auto"
            w._finished(task,worker(Event(),lambda *_:None),"")
        monkeypatch.setattr(w,"_run",synchronous)
        w.start(str(dest))
        assert w._model()=="compact" and len(w.tracks)==1 and w.preview.isEnabled()
        assert not w.dirty
        w._show_tracks([])
        w.mode.setCurrentIndex(ui.MODELS.index("video"))
        expected = "video"
        w.start(str(dest))
        assert w._model()=="video"
    finally:
        w.close()
        app.processEvents()


def test_auto_excludes_manual_intervals_without_interpolating_across(monkeypatch):
    from src.core import dynamic_text_auto as auto
    spans = list(auto._new_tracks([dt.Track("中国",{0:box(),5:box()})],6,
                                  [dt.Track("保留",{8:box(),9:box()})],Event()))
    assert [(t.start,t.end) for t in spans]==[(6,7),(10,11)]


def test_auto_rereads_only_lost_motion_between_anchors(monkeypatch):
    from src.core import dynamic_text_auto as auto
    monkeypatch.setattr(dt,"_motion",lambda *_:{})
    calls = []
    def detect(i,frame):
        calls.append(i)
        return [("标志",box(20+i))]
    stop = Event()
    ts = dt.scan_motion([scene()]*7,detect,count=7,
                        repair=lambda *args:auto._repair_gaps(*args,detect,stop))
    assert calls==[0,6,1,2,3,4,5]
    assert len(ts)==1 and sorted(ts[0].samples)==list(range(7))


@pytest.mark.parametrize("style",["plain","gold","fade","tag","vertical"])
def test_vietnamese_overlay_uses_clean_background_and_keeps_style(tmp_path,monkeypatch,style):
    from src.core import dynamic_text_video as jobs
    monkeypatch.setattr(cv2,"inpaint",lambda *a:pytest.fail("Không xóa nền lần hai"))
    source = tmp_path/"clean.mp4"
    source.write_bytes(b"source")
    track = dt.Track("价格",{0:box(),30:box(52)},"Giá sốc | 10 mác","replace",style=style)
    path = tmp_path/"vi.sakai.json"
    jobs.save_draft(path,source,[track],mode="overlay")
    tracks,mode = jobs.load_draft(path,source,31,with_mode=True)
    assert tracks[0].style==style and mode=="overlay"
    original = scene()
    frame = jobs.preview(original,tracks,20,mode,Event())
    assert not np.array_equal(frame,original)
    assert np.array_equal(frame[:,160:],original[:,160:])
    tracks[0].action="erase"
    assert np.array_equal(jobs.preview(original,tracks,20,mode,Event()),original)


def test_localize_translates_missing_only_and_preserves_input(tmp_path,monkeypatch):
    from src.core import dynamic_text_auto as auto, dynamic_text_video as jobs
    source = tmp_path/"source.mp4"
    source.write_bytes(b"source")
    draft = tmp_path/"vi.sakai.json"
    dest = tmp_path/"vi.mp4"
    ts = [dt.Track("价格",{0:box()},"Giá sốc","erase",style="tag"),
          dt.Track("中国",{0:box(140)},action="erase"),dt.Track("保留",{1:box()}),
          dt.Track("中国",{2:box()},action="replace")]
    monkeypatch.setattr(jobs,"read_frame",lambda *a:(scene(),10,3))
    def translate(texts,*args):
        assert texts==["中国"]
        return {"中国":"Trung Quốc"}
    def export(src,path,rows,mode,*args,stabilize=False,careful=False,sharp=False):
        assert mode=="overlay"
        assert [t.action for t in rows]==["replace","replace","keep","replace"]
        assert [t.vi for t in rows]==["Giá sốc","Trung Quốc","","Trung Quốc"]
    monkeypatch.setattr(jobs,"translate",translate)
    monkeypatch.setattr(jobs,"export",export)
    auto.localize(source,dest,ts,{},Event(),lambda *_:None,draft=draft,overlay=True)
    assert ts[0].action=="erase" and ts[1].vi==""
    assert jobs.load_draft(draft,source,3)[0].style=="tag"


def test_localize_scans_before_translation_and_stops_on_missing_result(tmp_path,monkeypatch):
    from src.core import dynamic_text_auto as auto, dynamic_text_video as jobs
    source,dest,draft = tmp_path/"in.avi",tmp_path/"out.mp4",tmp_path/"draft.json"
    writer = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"MJPG"),10,(270,112))
    for _ in range(4):
        writer.write(scene())
    writer.release()
    dest.write_bytes(b"keep")
    monkeypatch.setattr(auto,"_reader",lambda *a,**kw:lambda i,f:[("中国",box())])
    monkeypatch.setattr(jobs,"translate",lambda *a:{"中国":"中国"})
    monkeypatch.setattr(jobs,"export",lambda *a:pytest.fail())
    with pytest.raises(ValueError,match="chưa dịch"):
        auto.localize(source,dest,[],{},Event(),lambda *_:None,draft=draft)
    assert jobs.load_draft(draft,source,4)[0].action=="replace"
    assert dest.read_bytes()==b"keep"


def test_automatic_styles_follow_text_shape_and_placement():
    from src.core.dynamic_text_auto import _suggest_style
    def style(text,q):
        return _suggest_style(dt.Track(text,{1:q,60:q}),(120,200,3))
    assert style("惊爆价",box())=="tag"
    assert style("姓名",np.roll(box(),1,axis=0))=="vertical"
    assert style("好消息",box(y=85))=="plain"
    assert style("条约",box()+np.float32([[0,0],[0,31],[0,31],[0,0]]))=="gold"
    assert style("姓名",box())=="plain"


def test_ui_clean_background_requires_matching_video_and_keeps_tracks(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from src.desktop.ui import dynamic_text_interface as ui
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui.jobs,"read_frame",lambda p,i:(scene(),10,15 if p=="bad" else 10))
    files = iter(["bad","clean"])
    monkeypatch.setattr(ui.FolderMemoryDialog,"getOpenFileName",lambda *a,**k:(next(files),""))
    w = ui.DynamicTextInterface()
    try:
        monkeypatch.setattr(w,"_notice",lambda m:None)
        w.load_video("src")
        track = dt.Track("中国",{0:box()},action="erase")
        w._show_tracks([track])
        w.backdrop.click()
        assert w.path=="src"
        w.backdrop.click()
        assert w.path=="clean" and w.tracks==[track] and w._model()=="overlay"
        assert not w.preview.isEnabled() and w.needs_translation() and not w.problem()
        w.vi.textEdited.emit("Việt Nam")
        w.style.setCurrentIndex(2)
        assert w.preview.isEnabled() and track.style=="gold"
        w.set_translating(False)
        assert w.path=="src" and w._model()==ui.default_model()
    finally:
        w.close()
        app.processEvents()


def test_auto_multiple_batches_preserve_edits_and_partial_draft(tmp_path,monkeypatch):
    from src.core import dynamic_text_auto as auto, dynamic_text_video as jobs
    from contextlib import nullcontext
    source = tmp_path/"source.avi"
    dest = tmp_path/"export.mp4"
    writer = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"MJPG"),10,(270,112))
    for _ in range(9):
        writer.write(scene())
    writer.release()
    monkeypatch.setattr(jobs,"model",lambda _:nullcontext(None))
    monkeypatch.setattr(auto,"_reader",lambda *_,**__:lambda i,f:[("中国",box())])
    t = dt.Track("中国",{0:box(),8:box()},"Trung Quốc","replace")
    t.start,t.end = 1,7
    t.adjust(5,box(22))
    log = []
    _,draft,result = auto.run(source,dest,[t],Event(),lambda n,_:log.append(n),batch_size=3)
    assert t.action=="replace" and t.start==1 and t.end==7
    assert log==sorted(log)
    assert all(u.action=="erase" for u in result)
    loaded,mode = jobs.load_draft(draft,source,9,with_mode=True)
    assert mode=="compact" and len(loaded)==len(result)
    assert np.allclose(next(u for u in loaded if u.vi).quad(5),box(22))
    assert jobs.read_frame(dest,6)[2]==9
    original = dest.read_bytes()
    stop = Event()
    partial = tmp_path/"partial.sakai.json"
    def cancel(n,msg):
        if "Đang xóa" in msg:
            stop.set()
    with pytest.raises(dt.Cancelled):
        auto.run(source,dest,[],stop,cancel,batch_size=3,draft=partial)
    assert max(t.end for t in jobs.load_draft(partial,source,9))>=2
    assert dest.read_bytes()==original


def test_line_breaks_only_when_explicitly_requested(monkeypatch):
    captions = []
    draw = dt.ImageDraw.ImageDraw.multiline_text
    def spy(self,xy,text,*args,**kwargs):
        captions.append(text)
        return draw(self,xy,text,*args,**kwargs)
    monkeypatch.setattr(dt.ImageDraw.ImageDraw,"multiline_text",spy)
    for width in (98,121,243,325):
        dt._lettering("Hòa ước tại Versailles",width,98,True)
    assert captions==["Hòa ước tại Versailles"]*4
    dt._lettering("Nhãn | 100 mác",231,123,True)
    assert captions[-1]=="Nhãn\n100 mác"


def test_protect_blocks_erasure_and_lettering_and_survives_reload(tmp_path):
    from src.core import dynamic_text_video as jobs
    src = tmp_path/"test"
    src.write_bytes(b"test")
    t = dt.Track("中国",{0:box()},"Hà Nội","replace",face="serif",outline=False)
    dt.set_ink(t,(100,210,140))
    guard = dt.Track("",{0:box(60)},action="protect")
    path = tmp_path/"draft.json"
    jobs.save_draft(path,src,[t,guard])
    tracks = jobs.load_draft(path,src,1)
    assert tracks[0].ink=="#64d28c" and tracks[0].face=="serif" and not tracks[0].outline
    for overlay in (False,True):
        image = scene()
        result = dt.render(image,tracks,0,overlay_only=overlay)
        assert np.array_equal(result[24:59,60:164],image[24:59,60:164])
        assert not np.array_equal(result[:,:60],image[:,:60])


def test_sample_color_and_keep_ambiguous_shapes():
    from src.core import dynamic_text_auto as auto
    f = scene()
    f[f[:,:,0]>150]=(33,162,237)
    assert dt.sample_ink(f,box()).tolist()==[237,162,33]
    ts = [dt.Track(text,{0:box(),1:box()},action="erase") for text in ["心★","大","中国"]]
    auto._flag_uncertain(ts)
    assert [t.action for t in ts]==["keep","keep","erase"]


def test_short_dropouts_are_bridged_except_across_cuts_or_changes():
    from src.core import dynamic_text_auto as auto
    def layers():
        return [dt.Track("100元",{0:box(),1:box()}),dt.Track("100元",{4:box(26)})]
    merged, = auto._bridge_same_text(layers(),set())
    assert np.allclose(merged.quad(2),box(22))
    assert len(auto._bridge_same_text(layers(),{3}))==2
    assert len(auto._bridge_same_text(layers()+[dt.Track("500元",{2:box()})],set()))==3


def test_review_finds_single_frame_and_does_not_erase_before_approval(tmp_path,monkeypatch):
    from src.core import dynamic_text_auto as auto
    src = tmp_path/"flash.avi"
    writer = cv2.VideoWriter(str(src),cv2.VideoWriter_fourcc(*"MJPG"),5,(270,112))
    for k in range(20):
        writer.write(scene() if k==10 else np.full_like(scene(),65))
    writer.release()
    monkeypatch.setattr(dt,"read_ocr",lambda *_:lambda f:[("文字",box())] if f.max()>200 else [])
    hits = auto.review_segment(src,[],10,Event(),lambda *_:None,overlay=True)
    assert len(hits)==1 and hits[0].start==hits[0].end==10
    assert hits[0].touchup and hits[0].action=="keep"
    assert np.array_equal(dt.render(scene(),hits,10,overlay_only=True),scene())
    hits[0].action="erase"
    assert dt.render(scene(),hits,10,overlay_only=True).max()<100
    assert not auto.review_segment(src,hits,10,Event(),lambda *_:None,overlay=True)

@pytest.mark.parametrize("style", ["gold","tag","navy","red","chat","paper","teal","plain"])
def test_old_styles_draw_only_glyphs(style):
    frame = np.random.default_rng(0).integers(36,210,(100,320,3),dtype=np.uint8)
    q = np.float32([[5,5],[314,5],[314,94],[5,94]])
    track = dt.Track("莫斯科",{0:q},"Moskva","replace",style=style,ink="#ffe10e")
    result = dt.render(frame,[track],0,overlay_only=True)
    changed = np.any(frame!=result,axis=2)
    assert changed.any()
    assert not changed[7:92,8:15].all()
    assert changed.mean()<.55


def test_bulk_chinese_selection_leaves_flag_for_manual_review(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from src.desktop.ui import dynamic_text_interface as ui
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui.jobs,"read_frame",lambda p,i:(scene(),10,10))
    w = ui.DynamicTextInterface()
    try:
        w.load_video("src")
        w.corner.setChecked(False)
        w._show_tracks([dt.Track("米",{0:box()}),dt.Track("莫斯科",{0:box()})])
        w.scope.setCurrentIndex(list(ui.SCOPES).index("chinese"))
        w._select_matching_text()
        assert list(w._rows())==[1]
    finally:
        w.close()
        app.processEvents()


def test_ink_inside_dark_outline_wins_over_map_and_border():
    f = np.full((100,300,3),(94,111,171),np.uint8)
    for x in range(25,260,45):
        cv2.rectangle(f,(x,20),(x+32,80),(10,2,5),-1)
        cv2.rectangle(f,(x+9,29),(x+23,71),(8,237,249),-1)
    q = np.float32([[0,0],[299,0],[299,99],[0,99]])
    assert dt.sample_ink(f,q).tolist()==[249,237,8]


def test_detect_fades_and_keep_solid_colour_in_draft(tmp_path):
    from src.core import dynamic_text_auto as auto, dynamic_text_video as jobs
    t = dt.Track("中国",{k:box() for k in range(0,49,6)})
    samples = {(k,t.text):[(np.zeros(2),np.array([level,level,level]),level)]
               for k,level in zip(t.keys,[70,133,240,240,240,240,240,150,80])}
    auto._style_tracks([t],scene().shape,samples)
    assert (t.style,t.fade_in,t.fade_out,t.ink)==("dissolve",12,12,"#f0f0f0")
    source = tmp_path/"source.mp4"
    source.write_bytes(b"test")
    draft = tmp_path/"test.json"
    jobs.save_draft(draft,source,[t])
    restored, = jobs.load_draft(draft,source,49)
    opacity = [dt.caption_opacity(restored,k) for k in [0,5,12,24,36,43,48]]
    assert opacity==pytest.approx([1/12,.5,1,1,1,.5,1/12])
    assert auto._fade_length([(0,60),(6,240),(12,240),(18,240)])==0


def _line(x,y,w=400,h=50):
    return np.float32([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])


def test_static_caption_ignores_background_drift_and_short_reading():
    samples = {i:_line(600,900,700) for i in range(26)}
    for i,x in enumerate((640,674,650,634),1):
        samples[i] = _line(x,900,1300-x)
    settled, = dt.settle_static([dt.Track("By the way get to know",samples)])
    assert all(settled.quad(i)[0,0]==600 for i in range(26))


def test_static_caption_bridges_flash_but_moving_text_is_untouched():
    a = dt.Track("顺便摸清它的底细",{0:_line(700,900)})
    b = dt.Track("顺便摸清它的底细",{i:_line(701,900) for i in range(4,20)})
    other = dt.Track("另外一句字幕",{i:_line(701,900) for i in range(23,30)})
    merged = dt.settle_static([a,b,other])
    assert [(t.start,t.end) for t in merged]==[(0,19),(23,29)]
    moving = dt.Track("移动字幕",{i:_line(100+9*i,400) for i in range(20)})
    kept, = dt.settle_static([moving])
    assert len(kept.samples)==20 and kept.quad(10)[0,0]==190


def test_bilingual_caption_takes_translation_line_and_scope_filters_scene_text():
    from src.core import dynamic_text_auto as auto
    shape = (1080,1920,3)
    shirt = np.float32([[306,733],[454,733],[454,1077],[306,1077]])
    readings = [("它的质量非常低",_line(763,927,397,60)),("Its quality is very low",_line(646,985,639,51)),
                ("正丰高",shirt),("VOLTAGE",_line(300,300,200,40)),("作者",_line(1525,23,376,85))]
    assert auto.wanted(readings,shape,"chinese")==({0,1,2,4},{1})
    assert auto.wanted(readings,shape,"subtitle")[0]=={0,1}
    assert auto.wanted(readings,shape,"all")[0]=={0,1,2,3,4}
    tracks = [dt.Track(text,{0:q,9:q}) for text,q in readings]
    auto.mark_companions(tracks)
    assert [t.companion for t in tracks]==[False,True,False,False,False]
    assert [t.text for t in auto.choose(tracks,shape,"subtitle",True)]==["它的质量非常低","Its quality is very low"]


def test_companion_line_is_erased_not_translated(tmp_path,monkeypatch):
    from src.core import dynamic_text_auto as auto, dynamic_text_video as jobs
    source,dest = tmp_path/"a.mp4",tmp_path/"b.mp4"
    source.write_bytes(b"x")
    monkeypatch.setattr(jobs,"read_frame",lambda *_:(scene(),10,10))
    drawn,sent = [],[]
    monkeypatch.setattr(jobs,"export",lambda s,d,tracks,*a,**k:drawn.extend(tracks))
    monkeypatch.setattr(jobs,"translate",lambda texts,*a:sent.extend(texts) or {t:"Chữ" for t in texts})
    rows = [dt.Track("中国",{0:box()},action="erase"),dt.Track("China",{0:box()},action="erase",companion=True)]
    draft = tmp_path/"d.json"
    auto.localize(source,dest,rows,{},Event(),lambda *_:None,draft=draft)
    assert sent==["中国"] and [t.action for t in drawn]==["replace","erase"]
    assert [t.companion for t in jobs.load_draft(draft,source,10)]==[False,True]


def test_last_frame_before_a_cut_is_read_so_lost_lettering_is_covered(monkeypatch):
    from src.core import dynamic_text_auto as auto
    monkeypatch.setattr(dt,"_motion",lambda *_:{})
    monkeypatch.setattr(dt,"_linger",lambda *_:0)
    calls = []
    def detect(i,frame):
        calls.append(i)
        return [("标志",box(20+i))] if i<5 else []
    tracks = auto._scan([scene()]*5+[255-scene()]*2,detect,0,7,Event(),lambda *_:None)
    assert 4 in calls
    assert max(t.end for t in tracks)==4


def test_fading_caption_is_covered_before_ocr_can_read_it(monkeypatch):
    monkeypatch.setattr(dt,"_motion",lambda *_:{})
    plain = np.full((112,270,3),60,np.uint8)
    lettered = plain.copy()
    cv2.putText(lettered,"ABC",(34,52),0,.8,(255,255,255),2)
    frames = [cv2.addWeighted(lettered,a,plain,1-a,0) for a in (0,0,.1,.3,.6,.9,1)]
    tracks = dt.scan_motion(frames,lambda i,f:[("中国",box())] if i==6 else [],count=7)
    assert [(t.start,t.end) for t in tracks]==[(2,6)]


def test_gap_between_different_readings_of_one_sign_is_covered():
    from src.core import dynamic_text_auto as auto
    def pair(text):
        return [dt.Track("100000马克",{0:box(),10:box()}),dt.Track(text,{14:box(24),20:box(24)})]
    a,b = auto._close_gaps(pair("50000马克"),set())
    assert (a.end,b.start)==(12,13) and (a.text,b.text)==("100000马克","50000马克")
    a,b = auto._close_gaps(pair("50000马克"),{12})
    assert (a.end,b.start)==(10,14)
    a,b = auto._close_gaps(pair("你好世界"),set())
    assert (a.end,b.start)==(10,14)


def test_static_line_read_without_its_last_letters_takes_the_full_box():
    def wide(right):
        return np.float32([[20,24],[right,24],[right,59],[20,59]])
    short = dt.Track("密钥：123",{0:wide(150),5:wide(150)},action="erase")
    full = dt.Track("密钥：1234",{6:wide(180),20:wide(180)},action="erase")
    other = dt.Track("你好",{6:wide(180)+[0,45],20:wide(180)+[0,45]},action="erase")
    dt.settle_static([short,full,other])
    assert short.quad(3)[1,0]==180 and short.end==5
    assert other.quad(10)[0,1]==69


def _printed_sign():
    """Dark street, a yellow sign with a red rim, and outlined black letters close to that rim."""
    image = np.full((200,420,3),(45,40,38),np.uint8)
    sign = np.int32([[[70,62],[120,60],[150,40],[190,58],[230,38],[262,58],[320,52],[304,90],
                      [335,110],[304,125],[330,180],[70,180]]])
    cv2.fillPoly(image,sign,(40,200,225))
    cv2.polylines(image,sign,True,(40,40,200),6,cv2.LINE_AA)
    rim = np.zeros(image.shape[:2],np.uint8)
    cv2.polylines(rim,sign,True,255,6)
    ink = np.zeros(image.shape[:2],np.uint8)
    for x in (110,175,240):
        cv2.rectangle(ink,(x,72),(x+44,130),255,8)
        cv2.line(ink,(x+22,72),(x+22,130),255,8)
        cv2.line(ink,(x,100),(x+44,100),255,8)
    outlined = cv2.dilate(ink,np.ones((7,7),np.uint8)) > 0
    image[outlined] = 235
    image[ink>0] = 25
    q = np.float32([[90,45],[310,45],[310,150],[90,150]])
    box = np.zeros(image.shape[:2],np.uint8)
    cv2.fillConvexPoly(box,q.astype(np.int32),1)
    return image,outlined,(rim>0)&(box>0)&~outlined,q


def test_removing_letters_keeps_the_rim_of_the_sign_behind_them():
    image,letters,rim,q = _printed_sign()
    hole,blocked = dt.removal_mask(image.shape,[dt.Track("惊爆价",{0:q},action="erase")],0,image)
    assert hole[letters].all() and blocked[hole>0].all()
    assert (hole[rim]>0).mean() < 0.25


def test_box_drawn_or_corrected_by_hand_is_erased_whole():
    image,_,_,q = _printed_sign()
    drawn = dt.Track("",{0:q},action="erase")
    fixed = dt.Track("惊爆价",{0:q},action="erase",corrections={0:q})
    for t in (drawn,fixed):
        assert np.array_equal(dt.removal_mask(image.shape,[t],0,image)[0],
                              dt.removal_mask(image.shape,[t],0)[0])


def test_faint_lettering_falls_back_to_the_whole_box():
    flat = np.full((90,160,3),60,np.uint8)
    cv2.putText(flat,"ABC",(28,54),0,1,(63,63,63),3)
    assert dt.lettering(flat,box()) is None
    t = dt.Track("中国",{0:box()},action="erase")
    assert np.array_equal(dt.removal_mask(flat.shape,[t],0,flat)[0],dt.removal_mask(flat.shape,[t],0)[0])


def test_line_missing_letters_takes_the_box_of_the_full_reading():
    from src.core import dynamic_text_auto as auto
    def pair(text):
        short = dt.Track("惊爆",{k:box(k) for k in range(5)},action="erase")
        full = dt.Track(text,{k:box(k)+np.float32([[0,0],[40,0],[40,0],[0,0]]) for k in range(5,9)},action="erase")
        return short,full
    short,full = pair("惊爆价")
    right = short.quad(2)[1,0]
    auto._complete([short,full],set())
    assert short.quad(2)[1,0] > right+30 and (short.start,short.end)==(0,4)
    for text,cuts in (("惊爆价",{5}),("你好吗",set())):
        short,full = pair(text)
        auto._complete([short,full],cuts)
        assert short.quad(2)[1,0]==right


def test_single_glyph_split_from_its_line_is_erased_with_it():
    from src.core import dynamic_text_auto as auto
    line = dt.Track("惊爆",{0:np.float32([[20,20],[100,20],[100,60],[20,60]])})
    beside = np.float32([[104,22],[140,22],[140,58],[104,58]])
    assert auto._beside(beside,line.quad(0))
    assert not auto._beside(beside+[120,0],line.quad(0))
    assert not auto._beside(beside+[0,60],line.quad(0))


def test_narrow_slivers_between_erased_lines_are_closed():
    mask = np.zeros((60,120),np.uint8)
    mask[5:25,10:110] = mask[29:50,10:110] = 255
    closed = dt._close_slivers(mask)
    assert closed[5:50,15:105].all() and not closed[:5].any() and not closed[50:].any()


def _line_of_glyphs(image, colours, left=40, top=50, step=50):
    """Blocky glyphs 40 px tall, one colour each. Returns their mask and the text box."""
    ink = np.zeros(image.shape[:2],np.uint8)
    for n,colour in enumerate(colours):
        x = left+n*step
        one = np.zeros_like(ink)
        cv2.rectangle(one,(x,top),(x+34,top+38),255,5)
        cv2.line(one,(x+17,top),(x+17,top+38),255,5)
        cv2.line(one,(x,top+19),(x+34,top+19),255,5)
        image[one>0] = colour
        ink |= one
    right = left+len(colours)*step-step+42
    return ink>0,np.float32([[left-8,top-8],[right,top-8],[right,top+46],[left-8,top+46]])


def test_frame_line_next_to_the_text_is_not_erased():
    image = np.full((150,320,3),190,np.uint8)
    cv2.rectangle(image,(12,45),(300,130),(30,30,30),4)
    frame_line = np.zeros(image.shape[:2],np.uint8)
    cv2.rectangle(frame_line,(12,45),(300,130),255,4)
    ink,q = _line_of_glyphs(image,[(25,25,25)]*4,top=68,step=62)
    q[:2,1] -= 18
    hole,_ = dt.removal_mask(image.shape,[dt.Track("我的奋斗",{0:q},action="erase")],0,image)
    whole,_ = dt.removal_mask(image.shape,[dt.Track("我的奋斗",{0:q},action="erase")],0)
    assert hole[ink].all()
    assert whole[frame_line>0].any() and np.count_nonzero(hole[frame_line>0]) < 0.3*np.count_nonzero(whole[frame_line>0])


@pytest.mark.parametrize("ground,colours",[
    ((25,30,28),[(30,20,235)]*2+[(250,250,250)]*4),
    ((150,150,150),[(245,245,245)]*4+[(25,25,25)]*2),
])
def test_letters_of_a_second_colour_on_the_same_line_are_erased(ground,colours):
    image = np.full((150,360,3),ground,np.uint8)
    ink,q = _line_of_glyphs(image,colours)
    hole,_ = dt.removal_mask(image.shape,[dt.Track("巴巴罗萨计划",{0:q},action="erase")],0,image)
    assert (hole[ink]>0).mean() > 0.97


def test_channel_name_joined_to_a_line_is_split_off():
    from src.core import dynamic_text_auto as auto
    def row(x,r,y=40):
        return np.float32([[x,y],[r,y],[r,y+36],[x,y+36]])
    shape,logos = (1080,1920,3),{}
    alone = [("果冻骑士刘剑神",row(40,300)),("bilibili",row(310,450))]
    assert auto._split_logo(alone,logos,shape)==alone
    name,rest = auto._split_logo([("果冻骑士刘剑神我是你爹",row(40,900))],logos,shape)
    assert dt.logo_corner(name[1],shape) and not dt.logo_corner(rest[1],shape)
    assert rest[0]=="我是你爹" and abs(rest[1][0,0]-450)<=2 and rest[1][1,0]==900
    below = [("果冻骑士刘剑神我是你爹",row(40,900,600))]
    assert auto._split_logo(below,logos,shape)==below


def _row(x0,x1,y=60,h=40):
    return np.float32([[x0,y],[x1,y],[x1,y+h],[x0,y+h]])


def test_channel_name_is_found_in_any_corner_and_scene_text_is_not():
    from src.core import dynamic_text_auto as auto
    titles = ["考研失败","三年之后","回到柏林","餐厅开业","大年初一","最后一天"]*2
    shape = (1080,1920,3)
    readings = []
    for k in range(12):
        frame = [(f"第{k}句台词不同",_row(700,1200,950)),(titles[k],_row(60,400))]
        if k%3 == 0:
            frame += [("摸鱼佬临风",_row(1550,1710)),("bilibili",_row(1730,1880))]
        elif k%3 == 1:
            frame += [("摸鱼佬临风 bilibili",_row(1550,1880))]
        readings.append(frame)
    logos = auto.locate_logos(readings,shape)
    assert logos and all(left > 1500 for left,*_ in logos)
    kept = auto._without_logos([("摸鱼佬临风",_row(1550,1710)),("摸鱼佬临风 bilibili",_row(1550,1880)),
                                ("开场标题",_row(60,400)),("大字标题很长",_row(900,1900,20,200))],logos)
    assert [t for t,_ in kept]==["开场标题","大字标题很长"]


def test_rows_of_a_scan_spare_the_channel_name_on_the_right():
    from src.core import dynamic_text_auto as auto
    name = dt.Track("摸鱼佬临风",{0:_row(1550,1710),1199:_row(1550,1710)})
    title = dt.Track("回到柏林",{100:_row(60,400),160:_row(60,400)})
    shape = (1080,1920,3)
    assert auto.choose([name,title],shape,"chinese",True)==[title]
    assert auto.choose([name,title],shape,"chinese",False)==[name,title]


def test_line_joined_to_a_channel_name_loses_only_the_name():
    from src.core import dynamic_text_auto as auto
    logos = [(1550.,60.,1880.,100.)]
    [(text,q)] = auto._without_logos([("今天天气真好呀摸鱼佬临风啊",_row(1160,1880))],logos)
    assert text.startswith("今天天气") and "临风" not in text and q[:,0].max() <= 1551


def _page(rows, reread):
    """Lines of small print, read again after six frames as the same or as another text."""
    glyphs = "天地玄黄宇宙洪荒日月盈昃辰宿列张寒来暑往秋收冬藏"
    tracks = []
    for n in range(rows):
        q = np.float32([[100,60+n*50],[500,60+n*50],[500,96+n*50],[100,96+n*50]])
        text = glyphs[n]+glyphs[n+1]+glyphs[n+2]
        again = glyphs[n+5]+glyphs[n+6]+glyphs[n+7] if reread else text
        tracks += [dt.Track(text,{0:q,5:q},action="erase"),dt.Track(again,{7:q,12:q},action="erase")]
    return tracks


def test_fine_print_that_ocr_cannot_read_steadily_is_kept():
    from src.core import dynamic_text_auto as auto
    title = dt.Track("我的奋斗",{0:np.float32([[600,100],[1200,100],[1200,300],[600,300]]),12:
                               np.float32([[600,100],[1200,100],[1200,300],[600,300]])},action="erase")
    page = _page(14,True)
    auto._keep_body_text([title,*page],(1080,1920,3))
    assert title.action=="erase" and {t.action for t in page}=={"keep"}
    for steady in (_page(14,False),_page(5,True)):
        auto._keep_body_text(steady,(1080,1920,3))
        assert {t.action for t in steady}=={"erase"}


@pytest.mark.parametrize("name,module,place",[("careful","text_strokes",5),("sharp","sharpen",6)])
def test_model_option_reaches_every_job_and_is_off_by_default(monkeypatch,tmp_path,name,module,place):
    from PySide6.QtWidgets import QApplication
    from src.desktop.ui import dynamic_text_interface as ui
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui.jobs,"read_frame",lambda *_:(scene(),10,10))
    monkeypatch.setattr(getattr(ui,module),"problem",lambda:"")
    seen = []
    monkeypatch.setattr(ui.jobs,"export",lambda *a,**k:seen.append(k[name]))
    monkeypatch.setattr(ui.auto,"run",lambda *a,**k:seen.append(k[name]))
    monkeypatch.setattr(ui.auto,"localize",lambda *a,**k:seen.append(k[name]))
    monkeypatch.setattr(ui.jobs,"preview",lambda *a:seen.append(a[place]))
    w = ui.DynamicTextInterface()
    option,chosen = getattr(w,name),getattr(w,"_"+name)
    try:
        assert not option.isChecked()
        w.load_video("test.mp4")
        assert option.isEnabled()
        monkeypatch.setattr(w,"_run",lambda task,worker:worker(Event(),lambda *_:None))

        def every_job():
            for translating,tracks in ((False,[]),(False,[dt.Track("中国",{0:box()},action="erase")]),(True,[])):
                w.set_translating(translating)
                w._show_tracks(tracks)
                w.start(str(tmp_path/"out.mp4"))
            w._preview()
        every_job()
        assert seen==[False]*4
        option.setChecked(True)
        every_job()
        assert seen[4:]==[True]*4
        w.mode.setCurrentIndex(ui.MODELS.index("overlay"))
        assert not chosen() and option.isHidden()
        setattr(w,"no_"+name,"Thiếu tệp")
        w.mode.setCurrentIndex(ui.MODELS.index("video"))
        assert not chosen() and not option.isEnabled()
    finally:
        w.close()
        app.processEvents()


def _talk(k):
    """One frame of a video with a Chinese caption and its translation in fixed rows."""
    return [(f"第{k}句台词不同",_row(700,1220,930,60)),(f"Line number {k} here",_row(620,1300,985,50))]


def test_subtitle_rows_are_learned_and_spare_pages_and_signs():
    from src.core import dynamic_text_auto as auto
    shape = (1080,1920,3)
    page = [(f"资料页第{k}行文字",_row(560,1500,760+60*k,50)) for k in range(4)]
    rows = auto.locate_captions([_talk(k) if k%3 else page for k in range(24)],shape)
    assert len(rows)==2 and abs(rows[0][0]-960/1080)<.01 and abs(rows[1][0]-1010/1080)<.01
    pick = lambda readings: [readings[i][0] for i in sorted(auto.wanted(readings,shape,"subtitle",rows)[0])]
    assert pick(_talk(99))==["第99句台词不同","Line number 99 here"]
    assert pick([("商店招牌大字",_row(500,1300,820,120)),("右边的小字",_row(1250,1500,930,60))])==[]
    # A wrapped line above, and a translation that OCR split in two.
    wrapped = [("第一行很长的台词",_row(650,1270,868,60)),*_talk(1)[:1],
               ("Line num",_row(620,860,985,50)),("ber one here",_row(880,1300,985,50))]
    assert len(pick(wrapped))==4
    # Without a habit, the lower middle of the picture counts as before.
    assert auto.locate_captions([page]*24,shape)==[]
    assert auto.wanted(_talk(1),shape,"subtitle")[0]=={0,1}


def test_scattered_captions_do_not_make_a_row():
    from src.core import dynamic_text_auto as auto
    frames = [[(f"第{k}句台词不同",_row(600+20*(k%3),1320,(780,850,910,965)[k%4],50+15*(k%4)))] if k%2 else [] for k in range(12)]
    assert auto.locate_captions(frames,(1080,1920,3))==[]


def test_a_line_that_travels_with_the_scene_is_kept_as_a_sign():
    from src.core import dynamic_text_auto as auto
    still = dt.Track("字幕台词",{0:_row(700,1200,950),30:_row(700,1200,950)},action="erase")
    sign = dt.Track("商店招牌",{0:_row(700,1200,950),30:_row(900,1400,950)},action="erase")
    auto._keep_moving_signs([still,sign])
    assert [still.action,sign.action]==["erase","keep"]


def test_survey_only_reads_what_the_choices_need(monkeypatch):
    from src.core import dynamic_text_auto as auto
    asked = []
    monkeypatch.setattr(auto,"_look_over",lambda source,stop,count: asked.append(count) or ([_talk(k) for k in range(count)],(1080,1920,3)))
    assert auto.survey("v",Event(),False,"chinese")==(None,()) and not asked
    assert auto.survey("v",Event(),True,"chinese")==([],()) and asked==[12]
    logos,rows = auto.survey("v",Event(),False,"subtitle")
    assert logos is None and len(rows)==2 and asked==[12,24]
    monkeypatch.setattr(auto,"_look_over",lambda *_:([],None))
    assert auto.survey("v",Event(),True,"subtitle")==(None,())


def test_channel_name_is_found_when_ocr_spells_it_in_many_ways():
    from src.core import dynamic_text_auto as auto
    joined = _row(1520,1902)
    readings = [[("摸鱼佬临风 bilibili",joined)]]*3+[[("bilibili",_row(1720,1900)),("摸鱼佬临风",_row(1532,1734))]]*4
    readings += [[("摸鱼佬临风 Lilibili",joined)]]*2+[[]]*3
    for shift in range(12):
        assert auto.locate_logos(readings[shift:]+readings[:shift],(1080,1920,3))


def test_upright_lines_are_never_turned_over(monkeypatch):
    import rapidocr
    from src.ai_engines.text_reader import TextReader
    seen = []
    monkeypatch.setattr(rapidocr,"RapidOCR",lambda params:seen.append(params))
    TextReader()._build(False)
    TextReader(limit=448)._build(False)
    assert [p["Global.use_cls"] for p in seen] == [False,False]


def _shadowed_line(shadow):
    rng = np.random.default_rng(5)
    ground = cv2.resize(rng.integers(60,120,(12,60,3),np.uint8),(900,180),interpolation=cv2.INTER_CUBIC)
    text = lambda thick: cv2.putText(np.zeros((180,900),np.uint8),"SUBTITLE LINE",(120,110),0,2,255,thick)
    dark = cv2.GaussianBlur(dt._shifted(text(9),5,5),(0,0),2).astype(np.float32)/255*(.6 if shadow else 0)
    frame = np.rint(ground*(1-dark[...,None])).astype(np.uint8)
    frame[text(9)>0] = 10
    frame[text(4)>0] = 250
    (w,h),_ = cv2.getTextSize("SUBTITLE LINE",0,2,4)
    q = np.float32([[114,110-h-8],[126+w,110-h-8],[126+w,122],[114,122]])
    return frame,dt.Track("SUBTITLE LINE",{0:q},action="erase"),dark > .1


def test_soft_shadow_is_erased_with_the_letters(monkeypatch):
    frame,track,shadow = _shadowed_line(True)
    hole,_ = dt.removal_mask(frame.shape,[track],0,frame)
    assert (hole[shadow] > 0).mean() > .97
    monkeypatch.setattr(dt,"_with_shadow",lambda crop,mask,line,others:mask)
    before,_ = dt.removal_mask(frame.shape,[track],0,frame)
    assert (before[shadow] > 0).mean() < .97


def test_mask_does_not_grow_without_a_shadow(monkeypatch):
    frame,track,_ = _shadowed_line(False)
    hole,_ = dt.removal_mask(frame.shape,[track],0,frame)
    monkeypatch.setattr(dt,"_with_shadow",lambda crop,mask,line,others:mask)
    before,_ = dt.removal_mask(frame.shape,[track],0,frame)
    assert np.count_nonzero(hole) <= 1.02*np.count_nonzero(before)


def test_export_keeps_the_colours_of_the_source(tmp_path,monkeypatch):
    """The default conversion rounds every plane down, which shows as a green tint in dark scenes."""
    import subprocess
    from src.core import dynamic_text_video as jobs
    from src.core.config import config
    from src.core.tools.ffmpeg_cli import FFmpegCLI
    monkeypatch.setattr(config.hardwareAcceleration,"value",False)
    source,dest = tmp_path/"in.avi",tmp_path/"out.mp4"
    rng = np.random.default_rng(3)
    frame = cv2.resize(rng.integers(20,130,(6,10,3),np.uint8),(320,180),interpolation=cv2.INTER_CUBIC)
    out = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"FFV1"),25,(320,180))
    for _ in range(12):
        out.write(frame)
    out.release()
    track = dt.Track("",{0:np.float32([[10,10],[40,10],[40,30],[10,30]])},action="erase")
    jobs.export(source,dest,[track],False,Event(),lambda *_: None)

    def planes(path):
        raw = subprocess.run([FFmpegCLI.instance().ffmpeg_path,"-v","error","-i",str(path),"-frames:v","1",
                              "-f","rawvideo","-pix_fmt","yuv420p","-"],capture_output=True,check=True).stdout
        image = np.frombuffer(raw,np.uint8).reshape(270,320).astype(float)
        return image[60:180],image[180:225],image[225:]

    shift = [abs((b-a).mean()) for a,b in zip(planes(source),planes(dest))]
    assert shift[0] <= 1.25 and max(shift[1:]) <= .2, shift


@pytest.mark.parametrize("count",[1,2,3])
def test_video_painter_handles_a_subtitle_of_very_few_frames(count):
    """One or two frames left before a cut used to stop the whole export."""
    from src.core.tools.moving_background import VideoPainter, _hide_passing_objects
    images = [scene() for _ in range(count)]
    hole = np.zeros(images[0].shape[:2],np.uint8)
    hole[40:60,30:90] = 1
    assert len(_hide_passing_objects(images,[hole]*count)) == count

    class Item:
        pass
    painter = VideoPainter(lambda frames,masks:[np.full_like(f,77) for f in frames])
    done = []
    for image in images:
        item = Item()
        item.scene = 0
        item.hole,item.blocked,item.frame,item.payload = hole*255,np.zeros_like(hole),image,None
        done += painter.add(item,image.copy(),hole > 0)
    done += painter.flush()
    assert len(done) == count


def test_review_multilingual_tracks_by_scope_and_shortcuts(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from src.desktop.ui import dynamic_text_interface as ui
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui.jobs, "read_frame", lambda *_: (scene(), 10, 10))
    monkeypatch.setattr(ui.studio_config.ocrLanguage, "value", "vi")
    w = ui.DynamicTextInterface()
    try:
        w.load_video("test.mp4")
        w._show_tracks([dt.Track("Bảng hiệu", {0: box()}), dt.Track("Chào bạn", {0: box(84, 73), 4: box(84, 73)}),
                        dt.Track("字幕", {5: box(84, 73), 9: box(84, 73)}), dt.Track("Giữ lại", {0: box(84, 73)}, action="protect")])
        w.match_btn.click()
        assert w._rows() == [1]
        table = w.table.scene
        table.pick.emit(2, True, False, True)
        assert w._rows() == [1, 2]
        table.pick.emit(0, False, True, False)
        assert w._rows() == [0, 1, 2]
        table.change.emit(1, 1)
        assert [t.action for t in w.tracks] == ["keep", "erase", "keep", "protect"]
    finally:
        w.close()
        app.processEvents()


def test_sign_guard_requires_real_caption_changes_and_keeps_manual_decisions():
    from src.core import dynamic_text_auto as auto
    shape = (1080, 1920, 3)
    def track(text, first, last, y=926):
        q = _row(740, 1180, y, 52)
        return dt.Track(text, {first: q, last: q})
    first = track("Xin chào", 0, 24)
    second = track("Tạm biệt", 25, 49)
    sign = track("CAFE OPEN", 0, 49, 842)
    static = track("BAKERY", 0, 245)
    drift = track("BẢNG HIỆU", 50, 75)
    drift.add(76, drift.samples[75])
    drift.samples[75] = drift.samples[75] + [90, 0]
    drift.samples[63] = drift.samples[75].astype(np.float32)
    drift.keys = sorted(drift.samples)
    tracks = [first, second, sign, static, drift]
    picked = auto.choose(tracks, shape, "subtitle", True, fps=25, explain=True)
    assert picked == [first, second]
    assert all(t.review_reason for t in [sign, static, drift])
    assert all(t.action == "keep" for t in tracks)
    assert sign in auto.choose(tracks, shape, "all", True, fps=25)
    for t in tracks:
        t.action = "erase"
    auto._guard_subtitles(tracks, shape, 25, [(952/1080, 52/1080)])
    assert [t.action for t in tracks] == ["erase", "erase", "keep", "keep", "keep"]


def test_single_sentence_or_spelling_jitter_held_for_review():
    from src.core import dynamic_text_auto as auto
    shape = (1080, 1920, 3)
    q = _row(740, 1180, 926, 52)
    tracks = [dt.Track("BAKERY", {0:q, 24:q}), dt.Track("BAKERY!", {25:q, 49:q}),
              dt.Track("BAKFRY", {50:q, 74:q})]
    for batch in (tracks[:1], tracks):
        assert auto.choose(batch, shape, "subtitle", False, fps=25) == []


def test_join_split_dialogue_without_adding_sign_or_corner_caption():
    shape = (1080, 1902, 3)
    sign = ("Shop", _row(390, 555, 300, 64))
    logo = ("Follow", _row(1480, 1810, 915, 74))
    parts = [("First", _row(493, 855, 908, 88)), ("line", _row(905, 1382, 910, 80))]
    merged = dt.join_caption_parts([sign, *parts, logo], shape)
    assert [text for text, _ in merged] == ["Shop", "First line", "Follow"]
    assert dt.join_caption_parts([parts[1], logo], shape) == [parts[1], logo]
    left = _row(560, 1320, 904, 88)
    a = dt.Track("First... line", {0:left, 19:left})
    b = dt.Track("First line", {20:left, 25:_row(838, 1320, 904, 88), 30:left})
    fragment = dt.Track("First", {21:_row(564, 740, 905, 84), 27:_row(564, 740, 905, 84)})
    moving = dt.Track("First line", {31:left, 44:left+[138,0]})
    assert dt.consolidate_captions([a,b,fragment,moving], shape) == [a,moving]
    assert a.end == 30 and np.array_equal(a.quad(25), left)


def test_preview_renders_short_window_and_releases_source(tmp_path):
    from src.core import dynamic_text_video as jobs
    path = tmp_path / "window.avi"
    stream = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (270,112))
    for i in range(36):
        stream.write(scene())
    stream.release()
    tracks = [dt.Track("CHINA", {18:box(), 34:box()}, action="erase")]
    begin, images = jobs.motion_preview(str(path), tracks, 24, 10, 36, False, Event(), lambda *_: None)
    assert begin == 19 and len(images) == 15
    assert all(f.shape == scene().shape for f in images)
    assert images[5][25:57, 27:110].mean() < scene()[25:57, 27:110].mean()
    with pytest.raises(ValueError, match="đầu phát"):
        jobs.motion_preview(str(path), tracks, 0, 10, 36, False, Event(), lambda *_: None)
    path.unlink()


def test_white_letters_with_dark_rim_expand_only_near_letters():
    crop = np.full((96, 240, 3), 150, np.uint8)
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.rectangle(mask, (40, 25), (76, 71), 255, -1)
    cv2.rectangle(mask, (170, 44), (205, 50), 255, -1)
    assert np.array_equal(dt._cover_dark_outline(crop, mask, 80), mask)
    cv2.rectangle(crop, (36, 21), (80, 75), (40,)*3, -1)
    cv2.rectangle(crop, (46, 31), (70, 65), (255,)*3, -1)
    grown = dt._cover_dark_outline(crop, mask, 80)
    assert grown[48,37] and not mask[48,37]
    assert np.array_equal(grown[:, 140:], mask[:, 140:])


def test_review_reason_survives_draft(tmp_path):
    from src.core import dynamic_text_video as jobs
    source = tmp_path / "clip.avi"
    source.write_bytes(b"video")
    track = dt.Track("SHOP", {0: box()}, review_reason="Chữ di chuyển theo cảnh")
    jobs.save_draft(tmp_path/"sample.json", source, [track])
    assert jobs.load_draft(tmp_path/"sample.json", source, 1)[0].review_reason == track.review_reason


def test_caption_punctuation_requires_dot_and_respects_protection():
    frame = np.full((1080, 1902, 3), 140, np.uint8)
    q = np.float32([[598,904],[1225,904],[1225,999],[598,999]])
    line = dt.Track("小鬼这辈子都忘不了", {0:q}, action="erase")
    frame[928:983,1250:1272] = 30
    frame[936:962,1259:1263] = 245
    assert dt._trailing_exclamation(frame, q) is None
    frame[965:971,1259:1264] = 245
    assert dt._trailing_exclamation(frame, q - [0,500]) is None
    mask, _ = dt.removal_mask(frame.shape, [line], 0, frame)
    assert mask[936:971,1260].all()
    protected = dt.Track("", {0:np.float32([[1240,920],[1280,920],[1280,990],[1240,990]])},
                         action="protect")
    mask, _ = dt.removal_mask(frame.shape, [line, protected], 0, frame)
    assert not mask[936:971,1260].any()


@pytest.mark.parametrize("scale", [1, .5])
def test_outline_does_not_eat_drawing_between_ellipsis(scale):
    image = np.full((180, 800, 3), (135, 145, 125), np.uint8)
    cv2.line(image, (368, 0), (385, 178), (20, 20, 20), 4)
    ink = np.zeros(image.shape[:2], np.uint8)
    for x in (45, 480):
        cv2.putText(ink, "BOOK", (x, 112), 0, 2, 255, 4)
    for x in (290, 310, 330, 420, 440, 460):
        cv2.circle(ink, (x, 106), 3, 255, -1)
    border = cv2.dilate(ink, dt._disc(15)) > 0
    image[border] //= 2
    image[ink > 0] = 250
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    q = np.float32([[35,45],[690,45],[690,135],[35,135]]) * scale
    t = dt.Track("BOOK ... ... BOOK", {0:q}, action="erase")
    assert dt._outlined_caption(image, q) is not None
    mask, _ = dt.removal_mask(image.shape, [t], 0, image)
    assert not mask[:, int(355*scale):int(394*scale)].any()
    expected = cv2.resize(border.astype(np.uint8), image.shape[1::-1]) > 0
    assert (mask[expected] > 0).mean() > .98
    assert all(mask[int(106*scale), int(x*scale)] for x in (290, 310, 330, 420, 440, 460))
