#!/usr/bin/env python3
"""PBB2 · OpenCV 우천/야간 차선 검토기. 입력은 BGR, 결과는 영상 위의 관측 구간."""
import argparse
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

# 기준 화면 960×540. 세로 위치에 따라 차선 폭과 탐색 중심을 바꾼다.
W, H, TOP = 960, 540, 316
COLORS = ((100, 243, 70), (255, 195, 45))  # 왼쪽 연두 / 오른쪽 하늘색
SIDES = ('left', 'right')


class PaintDetector:
    """프레임을 앞뒤로 이동해도 같은 결과가 나오는 영상 좌표 검출기."""
    def __init__(self):
        y = np.arange(TOP, H, dtype=np.float32)[:, None]
        self.depth = y - H / 2
        self.dx = np.rint(1.5 + self.depth * .052).astype(np.int32)
        self.offset = 166
        self.rows = np.arange(H - TOP, dtype=np.int32)[:, None]
        self.columns = np.arange(W, dtype=np.int32)[None, :]
        self.corridors = []
        col = np.arange(-self.offset, self.offset + 1, dtype=np.int32)
        for sign in (-1, 1):
            self.corridors.append((W//2 + sign * (self.depth + col)).astype(np.int32))

    def _ridge(self, bgr):
        # 양옆 노면과 비교해 한쪽만 밝은 연석과 넓은 반사를 줄인다.
        smooth = cv2.GaussianBlur(bgr[TOP-5:], (5, 5), 1.2)[5:]
        g = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY).astype(np.float32)
        alt = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(alt)
        paint = (sat < 136) | ((hue >= 13) & (hue <= 40) & (sat > 65))
        wing = cv2.blur(g, (5, 1))
        l = wing[self.rows, np.maximum(self.columns - self.dx, 0)]
        r = wing[self.rows, np.minimum(self.columns + self.dx, W-1)]
        ridge = g - np.maximum(l, r)
        yellow = (hue >= 16) & (hue <= 37) & (sat > 102)
        ridge = ridge / (7 + .108 * g) * np.where(yellow, 1.25, 1).astype(np.float32)
        ridge[(val < 24) | ~paint] = 0
        # 노란 격자무늬는 세로획도 차선처럼 보인다. 가로획을 먼저 확인한다.
        b, green, _ = cv2.split(smooth)
        chroma = green.astype(np.float32) - b
        vdiff = chroma[16:-16] - np.maximum(chroma[:-32], chroma[32:])
        transverse = ((vdiff > 4) & (chroma[16:-16] > 9)
                      & (chroma[16:-16] > .30 * green[16:-16])).astype(np.uint8)
        transverse = cv2.morphologyEx(transverse, cv2.MORPH_CLOSE, np.ones((1,13),np.uint8))
        transverse = cv2.morphologyEx(transverse, cv2.MORPH_OPEN, np.ones((1,46),np.uint8))
        if transverse.sum(axis=1).max() > .25*W:
            ridge[yellow] = 0
        return np.clip(ridge, 0, 3.5)

    def _segments(self, ridge, corridor):
        # 탐색 중심을 뺀 좌표에서 여러 기울기의 가느다란 띠를 찾는다.
        data = ridge[self.rows, corridor]
        n = data.shape[1]
        sign = int(np.sign(corridor[0,-1] - corridor[0,0]))
        best = np.zeros_like(data)
        for tilt in (-.95, -.65, -.40, -.20, 0., .20, .40, .65, .95, 1.30):
            kernel = np.zeros((19, 29), np.float32)
            kernel[np.arange(19), np.rint(np.arange(-9,10) * tilt).astype(int) + 14] = 1/19
            response = cv2.filter2D(data, -1, kernel, borderType=cv2.BORDER_REPLICATE)
            np.maximum(best, response, out=best)
        origin = self.offset
        # 가까운 곳은 현재 차로를 우선하고, 먼 곳은 굽은 차선을 넓게 찾는다.
        delta = np.abs(np.arange(n, dtype=np.float32) - origin)
        bias = np.exp(-.5 * (delta / (114 - self.depth*.135))**2)
        strength = best * (.48 + .52 * bias)
        mask = ((best > 1.02) & (data > .54) & (strength > .90)).astype(np.uint8)
        blobs = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5),np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(blobs)
        segments = []
        for label in range(1, count):
            x0, y0, w, h, area = stats[label]
            if h < 13 or w > h*1.65 + 8 or area < 25:
                continue
            region = np.s_[y0:y0+h, x0:x0+w]
            weights = ((labels[region] == label) & (mask[region] > 0)) * strength[region]**2
            rows = np.flatnonzero(weights.sum(1) > 0)
            if len(rows) < 13 or len(rows) < h*.55:
                continue
            cols = x0 + (weights[rows] @ np.arange(w, dtype=np.float32)) / weights[rows].sum(1)
            ys = rows + y0
            xs = corridor[ys, 0] + sign * cols
            deg = 2 if h >= 52 else 1
            poly = np.polyfit(ys, xs, deg)
            residual = np.abs(np.polyval(poly,ys) - xs)
            slope = np.polyval(np.polyder(poly), [ys[0], ys[-1]])
            if np.median(residual)>2.4 or np.max(slope*sign)>2.45 or np.min(slope*sign)<-.15:
                continue
            q = float(np.mean(strength[ys, np.rint(cols).astype(int)]))
            if q < 1.06 or (h < 22 and q < 1.34):
                continue
            if ys.mean() + TOP > 430 and h < 26 and q < 2.12:
                continue
            segments.append((q*np.sqrt(len(rows)), ys, np.polyval(poly,ys), q))
        def compatible(first_y, first_x, second_y, second_x):
            if first_y[0] > second_y[0]:
                first_y, second_y = second_y, first_y
                first_x, second_x = second_x, first_x
            gap = second_y[0] - first_y[-1]
            return gap > 0 and abs(second_x[0] - first_x[-1] - sign*gap) < 18 + .76*gap

        chosen = []
        for score, ys, xs, q in sorted(segments, key=lambda it: -it[0]):
            if not all(compatible(ys, xs, oy, ox) for oy, ox in chosen):
                continue
            chosen.append((ys,xs))
        return [np.rint(np.column_stack((xs,ys+TOP))).astype(np.int32) for ys,xs in chosen], mask

    def detect(self, image):
        bgr = cv2.resize(image, (W,H), interpolation=cv2.INTER_AREA) if image.shape[:2] != (H,W) else image
        ridge = self._ridge(bgr)
        selected = []
        mask = np.zeros((H,W),np.uint8)
        for corridor in self.corridors:
            segments, valid = self._segments(ridge, corridor)
            selected.append(segments)
            mask[TOP:][self.rows, corridor] |= valid*255
        return selected, mask

    def render(self, image):
        segments, mask = self.detect(image)
        out = image.copy()
        scale = np.array([image.shape[1] / W, image.shape[0] / H])
        for group, color in zip(segments, COLORS):
            for points in group:
                pts = np.rint(points * scale).astype(np.int32)
                cv2.polylines(out, [pts], False, color, max(2,round(3*scale[0])),cv2.LINE_AA)
        return out, segments, mask


HERE = Path(__file__).resolve().parent
PROJECT = 'PBB2_OpenCV_lane_prototype'
TITLE = 'PBB2  |  Lane review'
WINDOW_WIDTH = 1248
ACCENT = (183, 232, 71)
MUTED = (184, 177, 163)
INK = (246, 243, 234)
BG = (29, 23, 17)


def find_source(value):
    if value:
        return Path(value).expanduser()
    for folder in (HERE, HERE.parent, Path.cwd(), Path.home() / 'PBB2'):
        for name in ('images.zip', 'images'):
            if (folder / name).exists():
                return folder / name
    raise FileNotFoundError('images.zip을 찾을 수 없어요. --input 뒤에 ZIP 경로를 넣어 주세요.')


def natural_key(name):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)', str(name))]


class Frames:
    def __init__(self, source):
        self.source = source
        self.archive = None
        if source.is_dir():
            names = (p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file())
        elif source.is_file() and zipfile.is_zipfile(source):
            self.archive = zipfile.ZipFile(source)
            names = self.archive.namelist()
        else:
            raise ValueError(f'사진 폴더나 ZIP을 확인해 주세요. {source}')
        self.names = sorted((s for s in names if Path(s).suffix.lower() in
                             ('.png','.jpg','.jpeg','.bmp','.webp')
                             and '__MACOSX' not in s and not Path(s).name.startswith('.')),
                            key=natural_key)
        if not self.names:
            self.close()
            raise ValueError('입력 위치에 사진이 없어요.')
        self.ids = [Path(s).stem for s in self.names]

    def index(self, value):
        if value is None:
            return 0
        for i, name in enumerate(self.ids):
            if name == value or (name.isdigit() and value.isdigit() and int(name) == int(value)):
                return i
        raise ValueError(f'{value}번 사진이 없어요. --frame은 원본 파일 이름의 번호예요.')

    def read(self, i):
        name = self.names[i]
        data = self.archive.read(name) if self.archive else (self.source / name).read_bytes()
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'사진을 읽지 못했어요. {name}')
        return image

    def close(self):
        if self.archive is not None:
            self.archive.close()


def previous_log(source, path):
    paths = [Path(path).expanduser()] if path else []
    if not path and source.name in ('images.zip', 'images'):
        for base in (HERE, source.parent, source.parent / PROJECT, HERE / PROJECT):
            paths.extend((base / 'results' / 'detections.jsonl', base / 'detections.jsonl'))
    for file in paths:
        if not file.is_file():
            continue
        try:
            result = {}
            with file.open(encoding='utf-8') as stream:
                for line in stream:
                    rec = json.loads(line)
                    if rec.get('coordinate_system') == 'normalized_image_x_y':
                        result[str(rec['frame'])] = rec['boundaries']
            if result:
                print('이전 검출 기록', file)
                return result
        except (OSError, ValueError, TypeError, KeyError):
            print('이전 기록을 읽을 수 없어 건너뛰었어요.', file)
    return {}


def draw_old(image, boundaries):
    out = image.copy()
    h, w = image.shape[:2]
    for side, color in zip(SIDES, COLORS):
        b = boundaries.get(side)
        if b:
            y = np.linspace(b['y_min'], b['y_max'], 120)
            x = np.polyval(b['coefficients'],y)
            pts = np.column_stack([x*w,y*h]).astype(np.int32)
            cv2.polylines(out,[pts],False,color,3,cv2.LINE_AA)
    return out


def label(frame, value, x, y, size=.53, color=INK, thick=1):
    cv2.putText(frame, value, (x,y), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, thick, cv2.LINE_AA)


def panel(image, dim):
    w, h = dim
    ratio = min(w / image.shape[1], h / image.shape[0])
    size = (round(image.shape[1]*ratio), round(image.shape[0]*ratio))
    patch = np.zeros((h,w,3),np.uint8)
    x, y = (w-size[0])//2, (h-size[1])//2
    patch[y:y+size[1],x:x+size[0]] = cv2.resize(image,size,interpolation=cv2.INTER_AREA)
    return patch


class Viewer:
    def __init__(self, frames, start=0, fps=12, previous=None, paused=False):
        self.frames = frames
        self.i, self.fps, self.paused = start, fps, paused
        self.count = len(frames.names)
        self.old = previous or {}
        self.detector = PaintDetector()
        self.mode, self.single = 'raw', False
        self.loaded = None
        self.dirty = True
        self.message = ''
        self.bar_y = -100

    def jump(self, new, paused=True):
        self.i = int(np.clip(new, 0, self.count - 1))
        self.paused, self.dirty, self.message = paused, True, ''

    def load(self):
        if self.loaded != self.i:
            self.raw = self.frames.read(self.i)
            self.out, self.groups, self.mask = self.detector.render(self.raw)
            self.loaded = self.i

    def draw(self, video=False):
        self.load()
        name = self.frames.ids[self.i]
        if self.mode == 'old':
            before = draw_old(self.raw, self.old.get(name, {}))
            tag = 'PREVIOUS' if name in self.old else 'ORIGINAL  /  NO PREVIOUS LOG'
        elif self.mode == 'mask':
            before = cv2.cvtColor(self.mask,cv2.COLOR_GRAY2BGR)
            tag = 'PAINT CANDIDATES'
        else:
            before, tag = self.raw, 'ORIGINAL'
        pw, ph = (1216,684) if self.single else (600,338)
        header, footer = 80, 78 if not video else 52
        canvas = np.full((header+ph+footer, WINDOW_WIDTH, 3),BG,dtype=np.uint8)
        label(canvas,'PBB2',16,31,.72,ACCENT,2)
        label(canvas,'LANE REVIEW',94,31,.56,MUTED)
        label(canvas,'FRAME   '+name,474,31,.63,INK,2)
        label(canvas,f'{self.i+1} / {self.count}',915,30,.51,MUTED)
        state = 'PAUSED' if self.paused and not video else f'{self.fps:g} FPS'
        label(canvas,state,1120,30,.55,ACCENT,1)
        right_x = 16 if self.single else 632
        if not self.single:
            canvas[header:header+ph,16:16+pw] = panel(before,(pw,ph))
            label(canvas,tag,16,65,.52,INK)
        canvas[header:header+ph,right_x:right_x+pw] = panel(self.out,(pw,ph))
        label(canvas,'CURRENT',right_x,65,.52,INK)
        for i, (grp, c) in enumerate(zip(self.groups, COLORS)):
            x = right_x + pw - 275 + 134*i
            cv2.circle(canvas,(x,60),5,c if grp else MUTED,-1,cv2.LINE_AA)
            label(canvas,('LEFT' if i==0 else 'RIGHT')+('' if grp else '  --'),
                  x+13,65,.48,c if grp else MUTED)
        self.bar_y = header + ph + 20
        k = 18+round((WINDOW_WIDTH-36)*self.i / max(1,self.count-1))
        cv2.line(canvas,(18,self.bar_y),(WINDOW_WIDTH-18,self.bar_y),(72,67,57),4)
        cv2.line(canvas,(18,self.bar_y),(k,self.bar_y),ACCENT,4)
        cv2.circle(canvas,(k,self.bar_y),7,ACCENT,-1,cv2.LINE_AA)
        if not video:
            help_text = ('SPACE  Play / Pause     A D  Step     R  Restart     B  Previous     M  Mask'
                         '     V  Zoom     +/-  Speed     S  Save     Q  Exit')
            label(canvas,self.message or help_text,17,self.bar_y+36,.50,INK)
        self.dirty = False
        return canvas

    def click(self,event,x,y,flags,userdata):
        if event == cv2.EVENT_LBUTTONDOWN or (event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON):
            if abs(y-self.bar_y) <= 16:
                self.jump(round((self.count-1)*(x-18)/(WINDOW_WIDTH-36)))

    def key(self, key):
        if key < 0:
            return True
        self.dirty, self.message = True, ''
        ch = chr(key).lower() if 0 <= key < 128 else ''
        if key == 27 or ch == 'q':
            return False
        if ch == ' ':
            if self.paused and self.i == self.count-1:
                self.jump(0,False)
            else:
                self.paused = not self.paused
        elif ch == 'a' or key in (81+0xFF00, 2424832, 16777234):
            self.jump(self.i-1)
        elif ch == 'd' or key in (83+0xFF00, 2555904, 16777236):
            self.jump(self.i+1)
        elif ch == 'r':
            self.jump(0, False)
        elif ch in ('+', '='):
            self.fps = min(60, self.fps+2)
        elif ch in ('-', '_'):
            self.fps = max(1, self.fps-2)
        elif ch == 'v':
            self.single = not self.single
        elif ch in ('b','m','o'):
            mode = {'b':'old','m':'mask','o':'raw'}[ch]
            self.mode = 'raw' if mode==self.mode else mode
            self.single = False
            if self.mode == 'old' and not self.old:
                self.message = 'Previous detections.jsonl missing. Showing original.'
        elif ch == 's':
            self.paused = True
            self.load()
            folder = HERE/'review_captures'
            folder.mkdir(exist_ok=True)
            path = folder / f'{self.frames.ids[self.i]}_{time.time_ns()}.png'
            if not cv2.imwrite(str(path), self.draw()):
                raise OSError('화면 저장 실패')
            self.message = 'Saved to review_captures  /  '+path.name
            self.dirty = True
            print(path)
        return True

    def play(self):
        if sys.platform.startswith('linux') and not any(os.getenv(k) for k in
                ('DISPLAY','WAYLAND_DISPLAY','QT_QPA_PLATFORM')):
            raise RuntimeError('화면 연결이 없어요. 우분투 바탕화면에서 터미널을 열거나 --export review.mp4를 사용하세요.')
        if re.search(r'GUI:\s+NONE',cv2.getBuildInformation()):
            raise RuntimeError('현재 OpenCV는 창 표시를 지원하지 않아요. opencv-python 설치가 필요해요.')
        cv2.namedWindow(TITLE,cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
        try:
            cv2.setMouseCallback(TITLE,self.click)
            old_size = None
            deadline = time.perf_counter()
            while True:
                if self.dirty:
                    frame = self.draw()
                    size = (1120,round(frame.shape[0]*1120/frame.shape[1]))
                    if size != old_size:
                        cv2.resizeWindow(TITLE,*size)
                        old_size = size
                    cv2.imshow(TITLE,frame)
                wait = 24 if self.paused else min(16,max(1,int((deadline-time.perf_counter())*1000)))
                key = cv2.waitKeyEx(wait)
                if not self.key(key):
                    break
                try:
                    if cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE) < .5:
                        break
                except cv2.error:
                    break
                if self.paused or key >= 0:
                    deadline = time.perf_counter()+1/self.fps
                elif time.perf_counter() >= deadline:
                    if self.i >= self.count-1:
                        self.paused = self.dirty = True
                    else:
                        self.jump(self.i+1,False)
                    deadline = max(time.perf_counter(),deadline+1/self.fps)
        finally:
            cv2.destroyAllWindows()

    def export(self, path):
        path = Path(path).expanduser()
        if path.exists():
            raise FileExistsError(f'이미 파일이 있어요. 다른 저장 이름을 지정해 주세요. {path}')
        first = self.draw(video=True)
        writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),
                                 self.fps,(first.shape[1],first.shape[0]))
        if not writer.isOpened():
            raise OSError('동영상을 만들 수 없어요. 저장 경로와 mp4 확장자를 확인해 주세요.')
        try:
            for idx in range(self.i,self.count):
                self.jump(idx,False)
                writer.write(self.draw(video=True))
                if idx % 100 == 0:
                    print(f'{idx+1} / {self.count}',flush=True)
        finally:
            writer.release()
        print('저장 완료',path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',help='images.zip 또는 사진 폴더')
    ap.add_argument('--frame',help='지정한 사진 번호에서 일시정지. 예: 588')
    ap.add_argument('--fps',type=float,default=12,help='재생 속도 (기본 12)')
    ap.add_argument('--previous',help='비교할 이전 detections.jsonl 경로')
    ap.add_argument('--export',help='창 대신 MP4 저장')
    args = ap.parse_args()
    if not 1 <= args.fps <= 60:
        ap.error('fps 범위는 1~60입니다.')
    cv2.setNumThreads(1)
    source = find_source(args.input)
    frames = Frames(source)
    try:
        print(f'{source}  /  {len(frames.names)}장')
        viewer = Viewer(frames,frames.index(args.frame),args.fps,
                        previous_log(source,args.previous),args.frame is not None)
        if args.export:
            viewer.export(args.export)
        else:
            print('Space 재생/정지, A/D 한 장씩, R 처음부터, B 이전 결과, M 후보, V 확대, S 저장, Q 닫기')
            viewer.play()
    finally:
        frames.close()


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, cv2.error) as exc:
        sys.exit(str(exc))
