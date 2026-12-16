import json
import math
from pathlib import Path

import cv2
import numpy as np

XODR = Path('/home/leey00jae/CARLA/CarlaUE4/Content/Carla/Maps/OpenDrive/Town10HD.xodr')


def unknown(stamp, signal_id=''):
    return dict(stamp=stamp,source='camera',signal_id=signal_id,valid=False,
                relevant_to_ego=bool(signal_id),state='UNKNOWN',confidence=0.)


def xyz(p):
    return [p['x'],p['y'],p.get('z',0)] if isinstance(p,dict) else p


def project(point, pose, camera):
    x,y,z,yaw = pose[:4]
    dx,dy,dz = np.subtract(xyz(point),[x,y,z])
    forward = math.cos(yaw)*dx+math.sin(yaw)*dy
    left = -math.sin(yaw)*dx+math.cos(yaw)*dy
    pitch = (pose[4] if len(pose)>4 else 0)+math.radians(camera['pitch_deg'])
    depth = math.cos(pitch)*forward+math.sin(pitch)*dz-camera['x_m']
    up = -math.sin(pitch)*forward+math.cos(pitch)*dz-camera['z_m']
    if depth<2:
        return None
    scale = camera['width']/2/math.tan(math.radians(camera['fov_deg']/2))/depth
    return camera['width']/2-left*scale,camera['height']/2-up*scale,scale


def color(image, uv):
    if uv is None:
        return None
    u,v,scale = uv
    # 노출에 따라 빨강은 주황색, 초록은 흰색에 가깝다.
    # 세 전구 중심의 밝기 차와 HSV 색을 같이 확인한다.
    r = max(1,round(.085*scale))
    x = round(u)
    samples = []
    for offset in (-.36,0,.36):
        y = round(v+offset*scale)
        if not (r<=x<image.shape[1]-r and r<=y<image.shape[0]-r):
            return None
        samples.append(image[y-r:y+r+1,x-r:x+r+1].mean(axis=(0,1)))
    hsv = cv2.cvtColor(np.uint8([samples]),cv2.COLOR_BGR2HSV)[0]
    values = hsv[:,2].astype(float)
    index = int(values.argmax())
    hue,sat,val = hsv[index]
    if val<100 or val-np.partition(values,1)[1]<30:
        return None
    if index==0 and sat>=45 and (hue<=29 or hue>=170):
        return 'RED'
    if index==1 and sat>=70 and 10<=hue<=33:
        return 'YELLOW'
    if index==2 and ((35<=hue<=100 and sat>=12) or
                     (sat<75 and samples[2][1]>samples[2][2]-12)):
        return 'GREEN'
    return None


class Lights:
    def __init__(self, root, camera):
        self.camera = camera
        self.previous = None
        self.signals = []
        path = root/'config/traffic_lights.json'
        if path.exists():
            data = json.loads(path.read_text())
            self.signals = data if isinstance(data,list) else data.get('signals',data.get('lights',data.get('traffic_lights',[])))
        if not self.signals:
            import carla
            self.location = carla.Location
            self.map = carla.Map('Town10HD',XODR.read_text())
        else:
            route = json.loads((root/'config/route.json').read_text())['points']
            self.xy = np.array([[p['x'],p['y']] for p in route])
            self.s = np.array([p['s'] for p in route])
            self.segments = np.diff(self.xy,axis=0)
            self.length2 = np.sum(self.segments**2,axis=1)
            lanes = [(p['road_id'],p['lane_id']) for p in route]
            self.stops = {}
            for signal in self.signals:
                # 교차로 안에 그린 정지선도 접근 차로가 맞는지 확인한다.
                stop = xyz(signal['stop_line'])[:2]
                lane = (signal['road_id'],signal['lane_id'])
                distance = np.linalg.norm(self.xy-stop,axis=1)
                valid = [i for i,l in enumerate(lanes) if l==lane and distance[i]<4]
                if not valid:
                    continue
                stop_s = signal.get('route_s_stop_line')
                if stop_s is None:  # 경로 거리가 없는 옛 형식
                    stop_s = self.s[min(valid,key=distance.__getitem__)]
                heads = [h for h in signal['heads'] if not isinstance(h,dict)
                         or (h.get('height_m',1.)>.6 and h.get('width_m',.4)<.8)]
                self.stops[str(signal['opendrive_id'])] = float(stop_s),heads

    def route_s(self, pose):
        # 가장 가까운 선분에 투영해 경로 점 사이의 진행 거리도 반영한다.
        rel = pose[:2]-self.xy[:-1]
        along = np.sum(rel*self.segments,axis=1)
        fraction = np.clip(along/self.length2,0.,1.)
        error = rel-fraction[:,None]*self.segments
        i = np.argmin(np.sum(error**2,axis=1))
        return float(self.s[i]+fraction[i]*(self.s[i+1]-self.s[i]))

    def select(self, pose):
        x,y = pose[:2]
        if not self.signals:
            wp = self.map.get_waypoint(self.location(x=x,y=-y,z=pose[2]))
            if wp is None:
                return '',[]
            candidates = wp.get_landmarks_of_type(60.,'1000001')
            if not candidates:
                return '',[]
            light = min(candidates,key=lambda l:l.distance)
            t = light.transform
            a = math.radians(t.rotation.yaw)
            # OpenDRIVE는 기둥 원점만 제공한다. 가로대 방향으로 등 위치 추정.
            return str(light.id),[[t.location.x+d*math.sin(a),-t.location.y+d*math.cos(a),
                                   t.location.z+6.] for d in (5.5,9.)]
        ego_s = self.route_s(pose)
        best = 61.
        result = '',[]
        for sid,(stop_s,heads) in self.stops.items():
            delta = stop_s-ego_s
            # 판단의 통과 경계 0.3m에 지도 좌표 반올림 오차 1mm를 더한다.
            if -.301<=delta<=60.+1e-9 and delta<best:
                best = delta
                result = sid,heads
        return result

    def distance(self, pose, sid):
        if not sid or not self.signals or sid not in self.stops:
            return None
        return self.stops[sid][0]-self.route_s(pose)

    def detect(self, image, stamp, pose):
        sid,heads = self.select(pose)
        result = unknown(stamp,sid)
        votes = [color(image,project(p,pose,self.camera)) for p in heads]
        votes = [v for v in votes if v]
        state = votes[0] if len(set(votes))==1 else None
        if state and self.previous and self.previous[:2]==(sid,state) and 0<stamp-self.previous[2]<=.25:
            result.update(valid=True,state=state,confidence=min(.95,.6+.15*len(votes)))
        self.previous = sid,state,stamp
        return result
