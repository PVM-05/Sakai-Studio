"""Chấm điểm bước tách nét chữ trên các cảnh khó, dùng trước và sau mỗi lần sửa.

Mỗi cảnh vẽ chữ lên một nền đã biết, nên biết chính xác điểm ảnh nào thuộc về chữ.
Hai số đo:
  sót       phần điểm ảnh của chữ không được xóa, càng thấp càng ít chữ còn lại
  xóa nhầm  phần nền cách xa nét chữ nhưng vẫn bị xóa, so với diện tích khung chữ

Cách dùng:
  python -m scripts.cham_diem_xoa_chu
  python -m scripts.cham_diem_xoa_chu --nen thu_muc_anh --anh ket_qua.jpg
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.core import dynamic_text as dt

LINES = ["考不上就二战","今天晚上吃什么","你怎么还不睡觉","欢迎光临小店","我真的没有骗你","三块钱一斤苹果"]
SIZES = (24,40,64,100)
WIDTH,HEIGHT = 1000,260


def _font(size):
    for name in ("msyhbd.ttc","msyh.ttc","simsun.ttc","NotoSansCJK-Bold.ttc"):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            continue
    raise RuntimeError("Thiếu phông chữ Trung để chấm điểm.")


def _backdrop(rng, images):
    """A crop of a real picture when given, otherwise a room of flat shapes with soft light."""
    if images:
        image = images[rng.randrange(len(images))]
        h,w = image.shape[:2]
        if h >= HEIGHT and w >= WIDTH:
            y,x = rng.randint(0,h-HEIGHT),rng.randint(0,w-WIDTH)
            return image[y:y+HEIGHT,x:x+WIDTH].copy()
        return cv2.resize(image,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
    base = np.linspace(rng.randint(40,120),rng.randint(130,220),WIDTH,dtype=np.float32)
    out = np.repeat(np.repeat(base[None,:,None],HEIGHT,0),3,2)*np.float32([rng.uniform(.7,1.1) for _ in range(3)])
    out = np.clip(out,0,255).astype(np.uint8)
    for _ in range(9):
        colour = tuple(rng.randint(20,235) for _ in range(3))
        x,y = rng.randint(0,WIDTH),rng.randint(0,HEIGHT)
        if rng.random() < .5:
            cv2.rectangle(out,(x,y),(x+rng.randint(40,260),y+rng.randint(20,150)),colour,-1,cv2.LINE_AA)
        else:
            cv2.circle(out,(x,y),rng.randint(15,80),colour,-1,cv2.LINE_AA)
    noise = np.random.default_rng(rng.randrange(1<<30)).normal(0,3,out.shape)
    return np.clip(cv2.GaussianBlur(out,(3,3),0)+noise,0,255).astype(np.uint8)


def _write(image, text, size, fill, *, edge=None, stroke=0, opacity=1.0, colours=None):
    """Draw a centred line and return the picture with its text box."""
    font = _font(size)
    layer = Image.new("RGBA",(WIDTH,HEIGHT))
    draw = ImageDraw.Draw(layer)
    left,top,right,bottom = draw.textbbox((0,0),text,font=font,stroke_width=stroke)
    x,y = (WIDTH-right-left)//2,(HEIGHT-bottom-top)//2
    at = x
    for i,letter in enumerate(text):
        colour = colours[i] if colours else fill
        draw.text((at,y),letter,font=font,fill=colour,stroke_width=stroke,stroke_fill=edge)
        at += draw.textlength(letter,font=font)
    rgba = np.asarray(layer).astype(np.float32)
    alpha = rgba[...,3:]/255*opacity
    out = np.rint(rgba[...,2::-1]*alpha+image*(1-alpha)).astype(np.uint8)
    box = np.float32([[x+left,y+top],[x+right,y+top],[x+right,y+bottom],[x+left,y+bottom]])
    return out,box


def _around(size, text, grow):
    half = int(len(text)*size/2+grow*size),int(size*(.62+grow))
    return (WIDTH//2-half[0],HEIGHT//2-half[1]),(WIDTH//2+half[0],HEIGHT//2+half[1])


def outlined(b,text,size,rng):
    return b,_write(b,text,size,"white",edge="black",stroke=max(1,size//14))


def plain(b,text,size,rng):
    return b,_write(b,text,size,"white")


def yellow(b,text,size,rng):
    return b,_write(b,text,size,(255,220,40),edge=(90,20,10),stroke=max(1,size//12))


def sign(b,text,size,rng):
    colour = rng.choice([(40,40,210),(30,190,235),(60,150,40)])
    p,q = _around(size,text,.12)
    cv2.rectangle(b,p,q,colour,-1)
    cv2.rectangle(b,p,q,(245,245,245) if rng.random()<.5 else (30,30,30),max(2,size//16),cv2.LINE_AA)
    return b,_write(b,text,size,"black" if sum(colour)>330 else "white")


def line_through(b,text,size,rng):
    p,q = _around(size,text,.02)
    y = p[1]+int(size*.12)
    cv2.line(b,(0,y),(WIDTH,y+rng.randint(-4,4)),(20,20,20),max(2,size//18),cv2.LINE_AA)
    return b,_write(b,text,size,"white",edge="black",stroke=max(1,size//16))


def two_colours(b,text,size,rng):
    colours = ["white"]*(len(text)-2)+[(230,40,40)]*2
    return b,_write(b,text,size,"white",edge="black",stroke=max(1,size//16),colours=colours)


def faded(b,text,size,rng):
    return b,_write(b,text,size,"white",edge="black",stroke=max(1,size//14),opacity=.45)


def on_paper(b,text,size,rng):
    b[:] = np.clip(np.float32([205,222,232])+np.random.default_rng(rng.randrange(1<<30)).normal(0,5,b.shape),0,255)
    for y in range(12,HEIGHT,34):
        cv2.line(b,(0,y),(WIDTH,y),(150,165,175),1)
    return b,_write(b,text,size,(35,35,35))


def over_figure(b,text,size,rng):
    x = WIDTH//2+rng.randint(-size,size)
    cv2.ellipse(b,(x,HEIGHT//2+size),(int(size*1.2),int(size*2)),0,0,360,(35,30,30),-1,cv2.LINE_AA)
    cv2.circle(b,(x,HEIGHT//2-int(size*.4)),int(size*.6),(150,185,235),-1,cv2.LINE_AA)
    return b,_write(b,text,size,"white",edge="black",stroke=max(1,size//14))


def beside_icons(b,text,size,rng):
    """Stars and an envelope follow the line. They belong to the picture."""
    text = text[:4]
    x,y,r = WIDTH//2+int(size*2.7),HEIGHT//2,size*0.45
    for k in range(2):
        turn = np.arange(10)*np.pi/5-np.pi/2
        reach = np.where(np.arange(10)%2,r*0.45,r)
        star = np.stack([x+k*size*1.1+reach*np.cos(turn),y+reach*np.sin(turn)],1)
        cv2.fillPoly(b,[np.rint(star).astype(np.int32)],(255,255,255),cv2.LINE_AA)
    image,q = _write(b,text,size,"white")
    q[1:3,0] = x+size*1.65
    return b,(image,q)


SCENES = {"Chữ trắng viền đen":outlined,"Chữ trắng không viền":plain,"Chữ vàng viền nâu":yellow,
          "Biển hiệu có viền":sign,"Đường kẻ chạy qua":line_through,"Hai màu chữ":two_colours,
          "Chữ mờ dần":faded,"Chữ trên giấy":on_paper,"Chữ đè lên người":over_figure,"Có ngôi sao cạnh chữ":beside_icons}


def strokes(image, q):
    """The mask that the application erases today."""
    return dt.removal_mask(image.shape,[dt.Track("字",{0:q},action="erase")],0,image)[0]


def cases(images=(), repeats=3):
    for name,scene in SCENES.items():
        for size in SIZES:
            for n in range(repeats):
                rng = random.Random(f"{name}-{size}-{n}")
                text = rng.choice(LINES)
                back,(image,q) = scene(_backdrop(rng,images),text,size,rng)
                # OCR boxes are never exact.
                q = q+np.float32([[rng.uniform(-.05,.05)*size for _ in range(2)] for _ in range(4)])
                yield name,size,back,image,np.float32(q)


def measure(back, image, q, mask):
    changed = np.abs(image.astype(np.int16)-back).max(2)
    text = changed > 24
    size = min(dt._dimensions(q))
    near = cv2.dilate(text.astype(np.uint8),dt._disc(2*int(max(4,size*.12))+1)) > 0
    on = mask > 0
    return (text&~on).sum()/max(1,text.sum()),(on&~near).sum()/max(1,cv2.contourArea(q))


def score(method=strokes, images=(), repeats=3, picture=None):
    """Mean of both measures for every kind of scene, in percent."""
    result,shown = {},[]
    for name,size,back,image,q in cases(images,repeats):
        mask = method(image,q)
        result.setdefault(name,[]).append(measure(back,image,q,mask))
        if picture and size in SIZES[1:3] and not any(s[0]==(name,size) for s in shown):
            view = image.copy()
            view[mask>0] = (view[mask>0]*.35+np.float32([255,0,255])*.65).astype(np.uint8)
            shown.append(((name,size),np.hstack([image,view])))
    if picture:
        sheet = np.vstack([row for _,row in shown])
        cv2.imencode(".jpg",cv2.resize(sheet,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA))[1].tofile(picture)
    return {name:tuple(round(100*float(v),2) for v in np.mean(rows,0)) for name,rows in result.items()}


def read_images(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg",".bmp"})
    return [image for p in files if (image := cv2.imdecode(np.fromfile(p,np.uint8),cv2.IMREAD_COLOR)) is not None]


def main():
    parser = argparse.ArgumentParser(description="Chấm điểm bước tách nét chữ")
    parser.add_argument("--nen",help="Thư mục ảnh nền thật không có chữ")
    parser.add_argument("--anh",help="Lưu ảnh xem vùng xóa")
    parser.add_argument("--luu",help="Lưu điểm ra tệp JSON")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    result = score(images=read_images(args.nen) if args.nen else (),picture=args.anh)
    print(f"{'Cảnh':<24}{'Sót %':>9}{'Xóa nhầm %':>13}")
    for name,(missed,extra) in result.items():
        print(f"{name:<24}{missed:>9.2f}{extra:>13.2f}")
    print(f"{'Trung bình':<24}{np.mean([v[0] for v in result.values()]):>9.2f}{np.mean([v[1] for v in result.values()]):>13.2f}")
    if args.luu:
        Path(args.luu).write_text(json.dumps(result,ensure_ascii=False,indent=1),encoding="utf-8")


if __name__ == "__main__":
    main()
