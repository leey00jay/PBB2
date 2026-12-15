#!/usr/bin/env python3
"""PBB2 · OpenCV 우천/야간 차선 검토기. 960×540 BGR. base_link 좌표는 미터. preview는 화면 전용."""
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
            kernel = np.zeros((11, 29), np.float32)
            kernel[np.arange(11), np.rint(np.arange(-5,6) * tilt).astype(int) + 14] = 1/11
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
            if h < 9 or w > h*1.65 + 8 or area < 25:
                continue
            region = np.s_[y0:y0+h, x0:x0+w]
            weights = ((labels[region] == label) & (mask[region] > 0)) * strength[region]**2
            rows = np.flatnonzero(weights.sum(1) > 0)
            if len(rows) < 9 or len(rows) < h*.55:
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
            if (h < 13 and (ys.mean()+TOP>365 or q<1.45)) or q < 1.06 or (h < 22 and q < 1.34):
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
TITLE = 'PBB2   /   Centerline V3'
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




def invalid(reason):
    return dict(offset_6m=None,valid=False,reason=reason,width_m=0.,confidence=0.,centerline=[],source='camera')

def project(p):
    u,v=np.asarray(p,float).T
    z=816/(v-270)
    return np.column_stack((1.6+z,(480-u)*z/480))

def pixels(xy):
    x,y=np.asarray(xy).T
    return np.rint(np.column_stack((480-480*y/(x-1.6),270+816/(x-1.6)))).astype(np.int32)

def boundary(parts):
    if not parts:
        return None
    p=np.vstack(parts)
    xy=project(p[p[:,1]>270])
    xy=xy[(xy[:,0]>=4.6)&(xy[:,0]<=14)]
    if len(xy)<10:
        return None
    x,y=xy[np.argsort(xy[:,0])].T
    if np.ptp(x)<1.3 or np.max(np.diff(x))>5.6:
        return None
    # Only fit across gaps within the observed extent. Require support on both ends.
    f=np.poly1d(np.polyfit(x,y,2 if np.ptp(x)>4 else 1))
    rms=float(np.sqrt(np.mean((f(x)-y)**2)))
    return x,f,rms

class PairEngine:
    def __init__(self):
        self.d=PaintDetector()
        self.prev=None

    def evaluate(self,parts,t,plane_ok=True):
        if not plane_ok:
            return invalid('plane')
        if not all(parts):
            return invalid('one_side' if any(parts) else 'no_lane')
        a,b=map(boundary,parts)
        if a is None or b is None:
            return invalid('short_or_gap')
        l,fl,el=a
        r,fr,er=b
        lo=max(l.min(),r.min())
        hi=min(l.max(),r.max())
        if hi-lo<1.3 or lo>9.5:
            return invalid('overlap')
        x=np.linspace(lo,hi,int(np.ceil((hi-lo)/.4))+1)
        w=fl(x)-fr(x)
        c=(fl(x)+fr(x))/2
        width=float(np.median(w))
        err=max(el,er)
        if min(w)<2.8 or max(w)>4.3 or np.ptp(w)>.5:
            return invalid('width')
        if err>.095 or max(abs(np.diff(c)/np.diff(x)))>.55:
            return invalid('shape')
        # On bends, reject the distant tail instead of discarding a sound near interval.
        cut=np.flatnonzero(abs(c)>1.6)
        trimmed=bool(len(cut))
        if trimmed:
            end=int(cut[0])
            if lo>7.5 or end<2 or x[end-1]-x[0]<1.3:
                return invalid('curve_extent')
            x,c,w=x[:end],c[:end],w[:end]
            hi=x[-1]
            width=float(np.median(w))
        continuity=.5
        if self.prev:
            time,xx,yy=self.prev
            shared=(x>=xx[0])&(x<=xx[-1])
            if 0<t-time<=.4 and shared.any():
                jump=max(abs(c[shared]-np.interp(x[shared],xx,yy)))
                if jump>.45:
                    return invalid('jump')
                continuity=1-jump/.45
        support=np.mean([np.mean(np.min(abs(x[:,None]-s),axis=1)<.35) for s in (l,r)])
        score=(.25*min(1,(hi-lo)/7)+.2*support+.20*(1-np.ptp(w)/.5)
               +.10*max(0,1-abs(width-3.5)/.8)+.15*(1-err/.095)+.10*continuity)
        # A curb can pass absolute width limits. Compare against recent stable widths too.
        history=[w for stamp,w in getattr(self,'widths',[]) if 0<t-stamp<=.8][-7:]
        if len(history)>=3 and abs(width-np.median(history))>.38:
            return invalid('width_jump')
        if score<.52:
            return invalid('low_support')
        # Offset at x=6 m is a look-ahead measurement, not ego pose.
        offset=float(np.interp(6.,x,c)) if lo<=6<=hi else None
        self.prev=t,x,c
        return dict(offset_6m=offset,valid=True,reason='ok',trimmed=trimmed,width_m=width,confidence=float(score),
                    centerline=np.column_stack((x,c)).tolist(),source='camera')


# The public lane fields always represent this image's two-sided observation.
# Model-only points live in preview, never in the control-facing centerline.
MAX_SINGLE_S = 0.60
MAX_COAST_S = 0.25
MAX_INPUT_GAP_S = 0.22
MODE_COLORS = {'BOTH': (5,225,255), 'LEFT': (0,144,255), 'RIGHT': (0,144,255),
               'PREDICT': (255,104,210), 'LOST': (80,95,255)}
MODE_LABELS = {'BOTH':'OBSERVED', 'LEFT':'LEFT EDGE', 'RIGHT':'RIGHT EDGE',
               'PREDICT':'MOTION', 'LOST':'NO CENTER'}


def transverse_mark(gray):
    """Conservative veto for a nearby transverse line or striped crossing.
    gray is the road crop, rows 280..539. This is not intersection recognition.
    """
    v = gray[60:, 190:770].astype(np.float32)
    blur = cv2.blur(v, (9, 3))
    above, below = blur[:-20], blur[20:]
    bright = blur[10:-10] - np.maximum(above, below)
    mark = ((bright > 9) & (blur[10:-10] > 35)).astype(np.uint8)
    runs = cv2.morphologyEx(mark, cv2.MORPH_CLOSE, np.ones((1, 17), np.uint8))
    line = cv2.morphologyEx(runs, cv2.MORPH_OPEN, np.ones((1, 115), np.uint8))
    if np.max(line.sum(axis=1)) >= 150:
        return True
    # Alternating stripes spanning the middle of the road.
    rows = cv2.blur(v, (7, 9))
    jumps = rows[:, 14:] - rows[:, :-14]
    hits=0
    for r in jumps[::5]:
        pos = np.flatnonzero(r > 24)
        neg = np.flatnonzero(r < -24)
        if len(pos) and len(neg):
            up = pos[np.r_[True, np.diff(pos) > 22]]
            down = neg[np.r_[True, np.diff(neg) > 22]]
            if min(len(up),len(down)) >= 5 and min(np.ptp(up),np.ptp(down)) > 290:
                hits+=1
                if hits>=5:
                    return True
    return False


def pose_warp(points, old, new, dt):
    """Optional synchronized (x, y, yaw_rad) in the same right-handed metric frame."""
    a, b = np.asarray(old,float), np.asarray(new,float)
    if a.shape != (3,) or b.shape != (3,) or not np.isfinite([a,b]).all():
        return None
    if np.linalg.norm(a[:2]-b[:2]) > 32*dt+.05 or abs(np.arctan2(
            np.sin(b[2]-a[2]), np.cos(b[2]-a[2]))) > .8*dt+.01:
        return None
    def rot(yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c,-s],[s,c]])
    return (points @ rot(a[2]).T + (a[:2]-b[:2])) @ rot(b[2])


def flow_warp(points, old, new, dt):
    """Forward/backward LK tracks -> robust metric rigid transform of the road."""
    if old is None or new is None or old.shape != new.shape or np.array_equal(old,new):
        return None
    roi = np.zeros_like(old)
    cv2.fillConvexPoly(roi, np.int32([[326,80],[634,80],[877,243],[83,243]]), 255)
    p = cv2.goodFeaturesToTrack(old, 240, .003, 8, mask=roi, blockSize=5)
    if p is None or len(p)<12:
        return None
    opts = dict(winSize=(21,21), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.02))
    q, ok, err = cv2.calcOpticalFlowPyrLK(old,new,p,None,**opts)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(new,old,q,None,**opts)
    good = ((ok[:,0]>0)&(ok2[:,0]>0)&(err[:,0]<16)&
            (np.linalg.norm(back[:,0]-p[:,0],axis=1)<1.0)&
            (q[:,0,1]>65)&(q[:,0,1]<254)&(q[:,0,0]>10)&(q[:,0,0]<950))
    if good.sum()<10:
        return None
    a = project(p[good,0]+[0,280])
    b = project(q[good,0]+[0,280])
    M, use = cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,
                ransacReprojThreshold=.085, maxIters=300, confidence=.99)
    if M is None or use.sum()<10 or use.mean()<.55 or abs(np.linalg.det(M[:,:2])-1)>.055:
        return None
    keep = use[:,0].astype(bool)
    a,b = a[keep],b[keep]
    if np.ptp(a[:,0])<1.3 or np.ptp(a[:,1])<1.25:
        return None
    # Refit without scale. Pitch/grade cannot be recovered from this model.
    pa,pb = a-a.mean(0),b-b.mean(0)
    angle = np.arctan2(np.sum(pa[:,0]*pb[:,1]-pa[:,1]*pb[:,0]),np.sum(pa*pb))
    c,s = np.cos(angle),np.sin(angle)
    R = np.array([[c,s],[-s,c]])
    d = b.mean(0)-a.mean(0)@R
    if (abs(angle)>.8*dt+.015 or abs(d[1])>.22+dt or
            d[0]>.1 or d[0]<-32*dt-.05 or
            np.median(np.linalg.norm(a@R+d-b,axis=1))>.05):
        return None
    return points@R+d


def estimate_edge(groups,width,reference):
    # Pick the longer adjacent boundary. Reject incompatible evidence on the other side.
    options=[]
    for side,group in enumerate(groups):
        edge=boundary(group)
        if edge is None:
            continue
        x,f,rms=edge
        lo,hi=max(4.63,x[0]),min(10.,x[-1])
        if lo>7.5 or hi-lo<1.65 or rms>.065:
            continue
        xs=np.linspace(lo,hi,1+int(np.ceil((hi-lo)/.25)))
        sign=1 if side==0 else -1
        ys=f(xs)-sign*width/2
        cut=np.flatnonzero((np.abs(ys)>1.5)|(np.abs(f.deriv()(xs))>.44))
        if len(cut): xs,ys=xs[:cut[0]],ys[:cut[0]]
        if len(xs)<6 or np.ptp(xs)<1.25:
            continue
        supported=np.min(abs(xs[:,None]-x),axis=1)<.3
        if supported.mean()<.55:
            continue
        if groups[1-side]:
            other=project(np.vstack(groups[1-side]))
            xo,yo=other.T
            overlap=(xo>=xs[0])&(xo<=xs[-1])
            if overlap.any() and np.percentile(abs(f(xo[overlap])-yo[overlap]-sign*width),85)>.28:
                continue
        rx,ry=reference.T
        common=(xs>=rx[0])&(xs<=rx[-1])
        if common.sum()<2:
            continue
        diff=np.max(np.abs(ys[common]-np.interp(xs[common],rx,ry)))
        if diff>.30:
            continue
        grade=float((1-rms/.10)*(1-diff/.50)*supported.mean())
        options.append((np.ptp(xs)*grade, side, np.column_stack((xs,ys)), grade))
    if not options:
        return None
    _,side,xy,grade=max(options,key=lambda x:x[0])
    return ('LEFT' if side==0 else 'RIGHT'),xy,grade


class Engine(PairEngine):
    """One instance per camera. t is the source observation time in seconds."""
    def __init__(self):
        super().__init__()
        self.reset()

    def reset(self):
        self.last_t=None
        self.prev=None
        self.anchor=None
        self.widths=[]
        self.mask=None

    def process(self,bgr,t,plane_ok=True,pose=None,junction=False,drop=None):
        if not isinstance(bgr,np.ndarray) or bgr.shape!=(540,960,3) or bgr.dtype!=np.uint8:
            self.reset()
            return self.lost('image_format'),[[],[]]
        if not plane_ok or junction or not np.isfinite(t) or (self.last_t is not None and t<=self.last_t):
            self.reset()
            return self.lost('junction' if junction else ('plane' if not plane_ok else 'timestamp')),[[],[]]
        groups,self.mask=self.d.detect(bgr)
        if drop:
            if drop not in ('L','R','B'):
                raise ValueError('drop must be L, R or B')
            groups=[[] if drop in (k,'B') else g for k,g in zip('LR',groups)]
        gray=cv2.cvtColor(bgr[280:],cv2.COLOR_BGR2GRAY)
        lane=self.track(groups,gray,t,pose)
        return lane,groups

    @staticmethod
    def lost(reason):
        return dict(invalid(reason),mode='LOST',preview=None,gate=reason)

    def track(self,groups,gray,t,pose=None):
        if self.last_t is not None and (t<=self.last_t or t-self.last_t>MAX_INPUT_GAP_S):
            self.prev=self.anchor=None
            self.widths=[]
        self.last_t=t
        self.widths=[p for p in self.widths if t-p[0]<=1.5]
        result=self.evaluate(groups,t)
        result.update(mode='BOTH' if result['valid'] else 'LOST',preview=None,gate='')
        if result['valid']:
            w=result['width_m']
            if 3.0<=w<=4.1 and result['confidence']>=.50:
                self.widths.append((t,w))
                self.anchor=(t,np.array(result['centerline']),gray.copy(),None if pose is None else np.array(pose,copy=True),result['confidence'])
            else:
                self.anchor=None
            return result
        def stop(reason,clear=False):
            result['gate']=reason
            if clear:
                self.anchor=None
                self.widths=[]
            return result
        if result['reason'] not in ('no_lane','one_side','short_or_gap','overlap','curve_extent'):
            return stop('geometry',True)
        if self.anchor is None:
            return stop('no_history')
        origin,ref,old,old_pose,q0=self.anchor
        age=t-origin
        if age>MAX_SINGLE_S+1e-6:
            return stop('expired',True)
        if len(self.widths)<3:
            return stop('few_pairs')
        widths=np.array([v for _,v in self.widths[-9:]])
        width=float(np.median(widths))
        if np.ptp(widths)>.38 or abs(widths[-1]-width)>.21:
            return stop('unstable_width')
        if np.array_equal(gray,old):
            return stop('duplicate_image',True)
        if gray.std()<3 or np.percentile(gray,95)<18:
            return stop('no_texture',True)
        if transverse_mark(gray):
            return stop('crossing_cue',True)
        if any(groups):
            # Use a synchronized vehicle pose if supplied. The current stripe, not
            # an old line, determines lateral location without a pose.
            compat=ref
            if pose is not None and old_pose is not None:
                compat=pose_warp(ref,old_pose,pose,age)
                if compat is None:
                    return stop('bad_pose',True)
            edge=estimate_edge(groups,width,compat)
            if edge is None:
                return stop('weak_edge')
            mode,xy,grade=edge
            quality=min(.49,q0*.73)*(.55+.45*grade)*np.exp(-age/.75)
            method='width'
        else:
            if age>MAX_COAST_S+1e-6:
                return stop('motion_timeout',True)
            if pose is not None and old_pose is not None:
                xy=pose_warp(ref,old_pose,pose,age)
                method='pose'
            else:
                xy=flow_warp(ref,old,gray,age)
                method='flow'
            if xy is None or not np.isfinite(xy).all():
                return stop('no_motion_fit',True)
            xy=xy[(xy[:,0]>=4.63)&(xy[:,0]<=12)&(np.abs(xy[:,1])<=1.6)]
            if len(xy)<3 or np.ptp(xy[:,0])<.8 or (np.diff(xy[:,0])<=0).any():
                return stop('out_of_view',True)
            mode='PREDICT'
            quality=min(.28,q0*.36)*np.exp(-age/.25)
        result['mode']=mode
        result['preview']=dict(centerline=xy.tolist(),width_m=width,
            quality=float(quality),age_s=float(age),anchor_s=float(origin),method=method)
        return result

    def overlay(self,bgr,t,**kwargs):
        r,g=self.process(bgr,t,**kwargs)
        return annotate(bgr,g,r),r


def annotate(bgr,groups,lane,previous=None):
    out=bgr.copy()
    for g,color in zip(groups,COLORS):
        for p in g:
            cv2.polylines(out,[p],False,(20,20,20),7,cv2.LINE_AA)
            cv2.polylines(out,[p],False,color,4,cv2.LINE_AA)
    mode=lane['mode']
    color=MODE_COLORS[mode]
    item=lane if lane['valid'] else lane['preview']
    if item:
        xy=np.array(item['centerline'])
        if previous is not None and lane['valid']:
            # Display smoothing only, never for metric output.
            x,y=xy.T
            xp,yp=previous.T
            dy=np.interp(x,xp,yp)-y
            keep=(x>=xp[0])&(x<=xp[-1])&(abs(dy)<.16)
            y[keep]+=.25*dy[keep]
        p=pixels(xy)
        for width,ink in [(9,(22,19,18)),(5,color)]:
            cv2.polylines(out,[p],False,ink,width,cv2.LINE_AA)
        if not lane['valid']:
            for pt in p[1:-1:2]:
                cv2.circle(out,tuple(pt),3,(22,19,18),-1,cv2.LINE_AA)
        for pt in (p[0],p[-1]):
            cv2.circle(out,tuple(pt),7,(22,19,18),-1,cv2.LINE_AA)
            cv2.circle(out,tuple(pt),5,color,-1,cv2.LINE_AA)
        lo,hi=xy[0,0],xy[-1,0]
        if lane['valid']:
            off=lane['offset_6m']
            delta="--" if off is None else f"{off:+.2f} m"
            title=f"OBSERVED    /    {lo:.1f} - {hi:.1f} m    Q {lane['confidence']:.2f}"
            detail=f"Width {lane['width_m']:.2f} m      Y at 6 m   {delta}"
        else:
            title=f"{MODE_LABELS[mode]}    /    PREVIEW ONLY"
            detail=f"{lo:.1f} - {hi:.1f} m     Age {item['age_s']:.2f} s     Q {item['quality']:.2f}"
    else:
        title='NO CENTER    /    INVALID'
        detail=(lane['reason']+'   '+lane['gate']).upper().replace('_',' ')
    out[12:104,12:603]=(out[12:104,12:603]*.18+[22,16,11]).astype(np.uint8)
    cv2.rectangle(out,(12,12),(17,103),color,-1)
    label(out,title,32,49,.81,color,2)
    label(out,detail,32,86,.69,(248,245,232),1)
    return out


def timeline(frames,explicit=None,rate=10.):
    """Prefer the sidecar clock. An assumed offline clock must never enter ROS."""
    text=None
    if explicit:
        text=Path(explicit).expanduser().read_text(encoding='utf8')
    elif frames.archive is not None:
        matches=[n for n in frames.archive.namelist() if Path(n).name=='frames.jsonl']
        if len(matches)==1:
            text=frames.archive.read(matches[0]).decode('utf8')
    elif frames.source.name=='images' and (frames.source.parent/'frames.jsonl').exists():
        text=(frames.source.parent/'frames.jsonl').read_text(encoding='utf8')
    if text is None:
        return [i/rate for i in range(len(frames.names))],False
    records=[json.loads(s) for s in text.splitlines() if s.strip()]
    table={Path(r['file']).stem:float(r['timestamp']) for r in records}
    if len(table)!=len(records) or any(k not in table for k in frames.ids):
        raise ValueError("frames.jsonl 파일명과 이미지가 일치하지 않아요.")
    t=[table[k] for k in frames.ids]
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError("촬영 시각이 증가하지 않아요.")
    return t,True


def status(age):
    return 'FAILED' if age is None or age>=1 else ('STALE' if age>=.25 else 'OK')


class Viewer:
    def __init__(self, frames, start=0, fps=10, previous=None, paused=False,
                 times=None,recorded=False,drops=None):
        self.frames = frames
        self.i, self.fps, self.paused = start, fps, paused
        self.count = len(frames.names)
        self.old = previous or {}
        self.engine = Engine()
        self.times=times if times is not None else [i/10 for i in range(self.count)]
        self.recorded=recorded
        self.drops=drops or {}
        self.last_xy = None
        self.mode, self.single = 'raw', False
        self.loaded = None
        self.dirty = True
        self.message = ''
        self.bar_y = -100

    def jump(self, new, paused=True):
        self.i = int(np.clip(new, 0, self.count - 1))
        self.paused, self.dirty, self.message = paused, True, ''

    def load(self):
        if self.loaded==self.i:
            return
        start=self.i
        if self.loaded!=self.i-1:
            self.engine.reset()
            self.last_xy=None
            # Recreate recent history on seek. Never use a future frame.
            start=max(0,int(np.searchsorted(self.times,self.times[self.i]-2.3)))
        for j in range(start,self.i+1):
            self.raw=self.frames.read(j)
            if self.raw.shape!=(540,960,3):
                raise ValueError("960x540 BGR 입력과 기존 보정값이 필요해요.")
            self.drop=self.drops.get(j)
            st=time.perf_counter()
            self.lane,self.groups=self.engine.process(self.raw,self.times[j],drop=self.drop)
            self.ms=(time.perf_counter()-st)*1000
            self.mask=self.engine.mask
            if j==self.i:
                self.out=annotate(self.raw,self.groups,self.lane,self.last_xy)
            self.last_xy=np.array(self.lane['centerline']) if self.lane['valid'] else None
        self.loaded=self.i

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
        header, footer = 82, 103 if not video else 72
        canvas = np.full((header+ph+footer, WINDOW_WIDTH, 3),BG,dtype=np.uint8)
        label(canvas,'PBB2',16,32,.69,ACCENT,2)
        label(canvas,'CENTERLINE   /   V3',98,31,.54,MUTED)
        label(canvas,'FRAME   '+name,405,32,.61,INK,2)
        clock='CAMERA' if self.recorded else 'APPROX'
        label(canvas,f'{clock}  {self.times[self.i]:.2f} s',753,31,.50,MUTED)
        state = 'PAUSED' if self.paused and not video else f'{self.fps:g} FPS'
        label(canvas,state,1120,31,.55,ACCENT,1)
        right_x = 16 if self.single else 632
        if not self.single:
            canvas[header:header+ph,16:16+pw] = panel(before,(pw,ph))
            label(canvas,tag,16,66,.52,INK)
        canvas[header:header+ph,right_x:right_x+pw] = panel(self.out,(pw,ph))
        mode=self.lane['mode']
        label(canvas,'LANE.VALID   '+('TRUE' if self.lane['valid'] else 'FALSE'),right_x,66,.52,MODE_COLORS[mode],1)
        for i, (grp, c) in enumerate(zip(self.groups, COLORS)):
            x = right_x + pw - 238 + 118*i
            cv2.circle(canvas,(x,61),5,c if grp else MUTED,-1,cv2.LINE_AA)
            label(canvas,('LEFT' if i==0 else 'RIGHT')+('' if grp else '  --'),
                  x+13,66,.48,c if grp else MUTED)
        if self.drop:
            note={'L':'LEFT','R':'RIGHT','B':'BOTH'}[self.drop]
            label(canvas,'TEST  /  '+note+' DETECTIONS OFF',205 if not self.single else 380,66,.51,(135,180,255),2)
        self.bar_y = header + ph + 19
        k = 18+round((WINDOW_WIDTH-36)*self.i / max(1,self.count-1))
        cv2.line(canvas,(18,self.bar_y),(WINDOW_WIDTH-18,self.bar_y),(72,67,57),4)
        cv2.line(canvas,(18,self.bar_y),(k,self.bar_y),ACCENT,4)
        cv2.circle(canvas,(k,self.bar_y),7,ACCENT,-1,cv2.LINE_AA)
        for x,key,title in [(22,'BOTH','Two edges'),(243,'LEFT','Single edge estimate'),
                            (550,'PREDICT','Motion prediction'),(866,'LOST','No center')]:
            active=mode==key or (mode=='RIGHT' and key=='LEFT')
            cv2.circle(canvas,(x,self.bar_y+29),6,MODE_COLORS[key],-1,cv2.LINE_AA)
            label(canvas,title,x+15,self.bar_y+35,.51,INK if active else MUTED,2 if active else 1)
        label(canvas,f'{self.i+1} / {self.count}',1100,self.bar_y+35,.50,MUTED)
        if not video:
            help_text = ('SPACE  Play / Pause     A D  Step     R  Restart     B  Previous     M  Mask'
                         '     V  Zoom     +/-  Speed     S  Save     Q  Exit')
            label(canvas,self.message or help_text,17,self.bar_y+67,.49,INK)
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

    def export(self,path=None,log=None):
        from collections import Counter
        files=[Path(p).expanduser() for p in (path,log) if p]
        for p in files:
            if p.exists():
                raise FileExistsError(f'이미 존재하는 경로예요. 다른 이름을 써 주세요. {p}')
        if path and log and files[0].resolve()==files[1].resolve():
            raise ValueError('영상과 로그 경로를 다르게 입력하세요.')
        counts=Counter()
        out=Path(log).expanduser().open('x',encoding='utf8') if log else None
        writer=None
        try:
            for idx in range(self.i,self.count):
                self.jump(idx,False)
                self.load()
                counts[self.lane['mode']]+=1
                if out:
                    data=dict(frame=self.frames.ids[idx],stamp_s=self.times[idx] if self.recorded else None,
                              review_s=self.times[idx],frame_id='base_link',processing_ms=self.ms,
                              test_drop=self.drop,lane=self.lane)
                    print(json.dumps(data,allow_nan=False),file=out)
                if path:
                    im=self.draw(video=True)
                    if writer is None:
                        writer=cv2.VideoWriter(str(files[0]),cv2.VideoWriter_fourcc(*'mp4v'),
                                               self.fps,(im.shape[1],im.shape[0]))
                        if not writer.isOpened():
                            raise OSError('동영상을 만들 수 없어요. mp4 확장자를 확인해 주세요.')
                    writer.write(im)
                if idx%100==0:
                    print(f'{idx+1} / {self.count}',flush=True)
        finally:
            if writer: writer.release()
            if out: out.close()
        print('완료',dict(counts))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',help='images.zip, front_camera.zip 또는 이미지 폴더')
    ap.add_argument('--frame',help='사진 번호에서 일시정지. 예: 594')
    ap.add_argument('--fps',type=float,default=10,help='재생 속도')
    ap.add_argument('--capture-fps',type=float,default=10,help='촬영 시각 파일이 없을 때의 가정')
    ap.add_argument('--timestamps',help='원본 front_camera/frames.jsonl')
    ap.add_argument('--previous',help='비교할 이전 detections.jsonl 경로')
    ap.add_argument('--export',help='창 대신 MP4 저장')
    ap.add_argument('--log',help='창 대신 전체 프레임 JSONL 기록')
    ap.add_argument('--drop',action='append',default=[],help='검출 소실 시험. 예: B:100:106, L:70:72, R:80:82')
    args = ap.parse_args()
    if not 1<=args.fps<=60 or not 0<args.capture_fps<=240:
        ap.error('fps 또는 capture-fps 범위를 확인해 주세요.')
    cv2.setNumThreads(1)
    source = find_source(args.input)
    frames = Frames(source)
    try:
        times,recorded=timeline(frames,args.timestamps,args.capture_fps)
        print(f'{source}  /  {len(frames.names)}장')
        print('원본 카메라 시각' if recorded else f'촬영 시각 파일 없음. 오프라인 {args.capture_fps:g} Hz 가정')
        drops={}
        for spec in args.drop:
            k,start,end=spec.split(':')
            a,b=frames.index(start),frames.index(end)
            if k not in ('L','R','B') or a>b:
                ap.error('--drop 예시 B:100:106')
            drops.update({i:k for i in range(a,b+1)})
        viewer=Viewer(frames,frames.index(args.frame),args.fps,
                      previous_log(source,args.previous),args.frame is not None,
                      times,recorded,drops)
        if args.export or args.log:
            viewer.export(args.export,args.log)
        else:
            print('Space 재생/정지, A/D 한 장씩, R 처음부터, B 이전 결과, M 후보, V 확대, S 저장, Q 닫기')
            viewer.play()
    finally:
        frames.close()


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile, cv2.error) as exc:
        sys.exit(str(exc))
