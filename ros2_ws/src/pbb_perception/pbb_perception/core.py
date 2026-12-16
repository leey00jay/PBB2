from .road import Road
from collections import deque
import json
import math
import time

import cv2
import numpy as np

from .health import CameraHealth, status
from .lane import LaneDetector, empty_lane
from .lights import Lights, unknown
from .lidar import Tracker


class Poses:
    def __init__(self):
        self.samples = deque()

    def add(self, stamp, pose):
        if self.samples and stamp<=self.samples[-1][0]:
            return
        self.samples.append((stamp,np.asarray(pose,dtype=float)))
        while len(self.samples)>2 and self.samples[1][0]<stamp-2:
            self.samples.popleft()

    def at(self, stamp):
        newer = None
        for t,p in reversed(self.samples):
            if abs(t-stamp)<1e-7:
                return p
            if t<stamp:
                if newer is None or newer[0]-t>.21:
                    return None
                delta = newer[1]-p
                delta[3] = math.remainder(delta[3],2*math.pi)
                return p+delta*((stamp-t)/(newer[0]-t))
            newer = t,p
        return None


class Perception:
    def __init__(self, root, source=None):
        cv2.setNumThreads(1)
        self.poses = Poses()
        config = json.loads((root/'config/perception.json').read_text())
        self.source = source or config['traffic_light_source']
        if self.source not in ('camera','v2x','camera_v2x'):
            raise ValueError('traffic_light_source')
        self.broadcasts = {}
        self.distance = None
        self.camera = config['camera']
        self.lanes = LaneDetector(root,self.camera)
        self.lights = Lights(root,self.camera)
        self.health = CameraHealth()
        self.tracker = Tracker(Road())
        self.sequence = 0
        self.start = None
        self.last = dict.fromkeys(['front_camera','lidar','imu','rear_camera'])
        self.images = deque(maxlen=12)
        self.lane = empty_lane(0.)
        self.light = unknown(0.)
        self.camera_ms = 0.

    def broadcast(self,stamp,sid,state,valid=True):
        history = self.broadcasts.setdefault(sid,deque(maxlen=20))
        light = unknown(stamp,sid)
        light['source'] = 'v2x'
        if valid and state in ('RED','YELLOW','GREEN'):
            light.update(state=state,valid=True,confidence=1.)
        history.append(light)

    def received(self,sid,stamp):
        for light in reversed(self.broadcasts.get(sid,())):
            if -1e-7 <= stamp-light['stamp'] <= .2500001:
                return light
        return dict(unknown(0.,sid),source='v2x')

    def front(self,stamp,image):
        if self.images and self.images[-1][0]>=stamp:
            return
        self.images.append((stamp,image))

    def process(self,stamp,cloud,now=None):
        begin = time.perf_counter()
        if self.start is None:
            self.start = stamp
        if now is None:
            now = stamp
        self.sequence += 1
        if cloud is not None:
            self.last['lidar'] = stamp
        while self.images and self.images[0][0]<=stamp+1e-7:
            t,im = self.images.popleft()
            if self.health.last is not None and t<=self.health.last:
                continue
            t0 = time.perf_counter()
            self.last['front_camera'] = t
            blocked = self.health.update(im,t)
            pose = self.poses.at(t)
            self.lane = empty_lane(t) if blocked else self.lanes.detect(im,t)
            self.light = unknown(t) if blocked or pose is None else self.lights.detect(im,t,pose)
            self.distance = self.lights.distance(pose,self.light['signal_id']) if pose is not None else None
            self.camera_ms = (time.perf_counter()-t0)*1000
        t0 = time.perf_counter()
        pose = self.poses.at(stamp)
        valid = pose is not None and cloud is not None and len(cloud)>0
        objects = self.tracker.detect(cloud,stamp,pose) if valid else []
        lidar_ms = (time.perf_counter()-t0)*1000
        sensors = []
        for name,last in self.last.items():
            front = name=='front_camera'
            camera = front or name=='rear_camera'
            blocked = front and self.health.failed
            code = status(now,last,self.start,blocked,camera=camera)
            detail = f'blocked={self.health.ratio:.3f}' if front else ''
            if camera and code!='OK' and not blocked:
                age = now-(self.start if last is None else last)
                detail = f'stale_age_s={age:.3f}'
            if name=='lidar' and (cloud is None or len(cloud)==0):
                code,detail = 'FAILED','empty'
            sensors.append(dict(sensor_name=name,status=code,last_sample_stamp=last or 0.,detail=detail))
        usable = sensors[0]['status']=='OK'
        camera_light = self.light if usable else unknown(self.light['stamp'])
        sid = self.lights.select(pose)[0] if pose is not None else ''
        radio = self.received(sid,stamp)
        use_camera = self.source=='camera' or (self.source=='camera_v2x'
                      and camera_light['valid'] and camera_light['signal_id']==sid)
        return dict(stamp=now,sequence_id=self.sequence,frame_id='base_link',
                    lane=self.lane if usable else empty_lane(self.lane['stamp']),
                    traffic_light=camera_light if use_camera else radio,
                    camera_light=camera_light,v2x_light=radio,distance_m=self.distance,
                    camera_reference=self.received(camera_light['signal_id'],camera_light['stamp']),
                    obstacles=dict(stamp=stamp,valid=valid,source='lidar',obstacles=objects),
                    sensors=sensors,free_space_valid=False,camera_ms=self.camera_ms,
                    lidar_ms=lidar_ms,processing_ms=1000*(time.perf_counter()-begin))
