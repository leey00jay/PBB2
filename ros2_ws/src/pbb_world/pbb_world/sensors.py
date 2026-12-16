"""자차 센서 4종 (전방·후방 카메라, 라이다, IMU) 붙이기.

센서 콜백은 numpy로 바꾼 뒤 작업 스레드로 넘긴다. 받는 쪽(sink)은
on_front(frame, stamp, bgr), on_rear(...), on_lidar(frame, stamp, pts), on_imu(frame, stamp, accel, gyro).
"""
import json
import math
import queue
import threading
from pathlib import Path

import numpy as np

from .convert import imu_to_ros, lidar_to_base


def load_sensor_config(path='config/sensors.json'):
    return json.loads(Path(path).read_text())


def camera_matrix(cfg):
    f = cfg['width'] / (2 * math.tan(math.radians(cfg['fov_deg']) / 2))
    return [f, 0.0, cfg['width'] / 2, 0.0, f, cfg['height'] / 2, 0.0, 0.0, 1.0]


class Worker:
    """센서 하나당 스레드 하나. 큐가 차면 가장 오래된 것을 버리고 센다."""
    def __init__(self, name, func, size=8):
        self.name, self.func = name, func
        self.q = queue.Queue(maxsize=size)
        self.dropped = 0
        self.error = None
        self.count = 0
        self.accepting = True
        self.late_after_stop = 0
        self.put_lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name=name, daemon=True)
        self.thread.start()

    def put(self, item):
        with self.put_lock:
            if not self.accepting:
                self.dropped += 1
                self.late_after_stop += 1
                return False
            try:
                self.q.put_nowait(item)
            except queue.Full:
                self.dropped += 1
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
                self.q.put_nowait(item)
            return True

    def run(self):
        while not self.stop.is_set() or not self.q.empty():
            try:
                item = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self.func(*item)
                self.count += 1
            except Exception as exc:  # 한 번 실패해도 기록만 하고 계속
                self.error = f'{type(exc).__name__}: {exc}'

    def close(self, timeout=5.0):
        with self.put_lock:
            self.accepting = False
        self.stop.set()
        self.thread.join(timeout=timeout)


class SensorRig:
    def __init__(self, world, vehicle, cfg, sink, use_front=True, use_rear=True,
                 use_lidar=True, use_imu=True):
        import carla
        self.carla = carla
        self.sensors = []
        self.workers = {}
        self.stop_errors = []
        self.producer_stop_attempted = False
        self.cfg = cfg
        lib = world.get_blueprint_library()
        try:
            if use_front:
                self._camera(world, vehicle, lib, cfg['front_camera'], 'front', sink.on_front)
            if use_rear:
                self._camera(world, vehicle, lib, cfg['rear_camera'], 'rear', sink.on_rear)
            if use_lidar:
                self._lidar(world, vehicle, lib, cfg['lidar'], sink.on_lidar)
            if use_imu:
                self._imu(world, vehicle, lib, cfg['imu'], sink.on_imu)
        except Exception:
            self.destroy()
            raise

    def _mount(self, c):
        carla = self.carla
        # base_link(y 왼쪽) -> CARLA(y 오른쪽), pitch는 CARLA에서 위가 +
        return carla.Transform(carla.Location(x=c['x_m'], y=-c.get('y_m', 0.0), z=c['z_m']),
                               carla.Rotation(roll=c.get('roll_deg', 0.0), pitch=c.get('pitch_deg', 0.0),
                                              yaw=-c.get('yaw_deg', 0.0)))

    def _camera(self, world, vehicle, lib, c, name, func):
        bp = lib.find('sensor.camera.rgb')
        for key, value in {'image_size_x': c['width'], 'image_size_y': c['height'],
                           'fov': c['fov_deg'], 'sensor_tick': 1.0 / c['fps'],
                           'lens_k': 0.0, 'lens_kcube': 0.0}.items():
            bp.set_attribute(key, str(value))
        actor = world.spawn_actor(bp, self._mount(c), attach_to=vehicle,
                                  attachment_type=self.carla.AttachmentType.Rigid)
        self.sensors.append(actor)
        worker = self.workers[name] = Worker(name, func, size=6)

        def callback(image):
            bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
            worker.put((int(image.frame), float(image.timestamp), np.ascontiguousarray(bgra[:, :, :3])))
        actor.listen(callback)

    def _lidar(self, world, vehicle, lib, c, func):
        bp = lib.find('sensor.lidar.ray_cast')
        for key, value in {'channels': c['channels'], 'range': c['range_m'],
                           'rotation_frequency': c['rotation_hz'],
                           'points_per_second': c['points_per_second'],
                           'upper_fov': c['upper_fov_deg'], 'lower_fov': c['lower_fov_deg'],
                           'dropoff_general_rate': c.get('dropoff_general_rate', 0.45),
                           'sensor_tick': 1.0 / c['rotation_hz']}.items():
            bp.set_attribute(key, str(value))
        actor = world.spawn_actor(bp, self._mount(c), attach_to=vehicle,
                                  attachment_type=self.carla.AttachmentType.Rigid)
        self.sensors.append(actor)
        worker = self.workers['lidar'] = Worker('lidar', func, size=6)
        mount = (c['x_m'], -c.get('y_m', 0.0), c['z_m'])  # CARLA 축 기준 장착 위치

        def callback(data):
            raw = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4)
            worker.put((int(data.frame), float(data.timestamp), lidar_to_base(raw, mount)))
        actor.listen(callback)

    def _imu(self, world, vehicle, lib, c, func):
        bp = lib.find('sensor.other.imu')
        bp.set_attribute('sensor_tick', str(1.0 / c['rate_hz']))
        actor = world.spawn_actor(bp, self._mount(c), attach_to=vehicle,
                                  attachment_type=self.carla.AttachmentType.Rigid)
        self.sensors.append(actor)
        worker = self.workers['imu'] = Worker('imu', func, size=20)

        def callback(m):
            a, g = m.accelerometer, m.gyroscope
            accel, gyro = imu_to_ros((a.x, a.y, a.z), (g.x, g.y, g.z))
            worker.put((int(m.frame), float(m.timestamp), accel, gyro))
        actor.listen(callback)

    def status(self):
        result = {k: {'count': w.count, 'dropped': w.dropped, 'error': w.error,
                      'late_after_stop': w.late_after_stop} for k, w in self.workers.items()}
        errors = getattr(self, 'stop_errors', [])
        late = sum(w.late_after_stop for w in self.workers.values())
        result['producer_stop'] = {'producer_stop_confirmed': getattr(self, 'producer_stop_attempted', False) and not errors and late == 0,
                                   'late_after_stop': late, 'error': '; '.join(errors) or None}
        return result

    def stop(self):
        """콜백을 중단하고 이미 받은 샘플을 처리한다. 원격 actor 제거는 나중이다."""
        self.producer_stop_attempted = True
        self.stop_errors = getattr(self, 'stop_errors', [])
        for s in self.sensors:
            try:
                s.stop()
            except Exception as exc:
                self.stop_errors.append(f'sensor {getattr(s, "id", "?")}: {type(exc).__name__}: {exc}')
        for w in self.workers.values():
            w.close()

    def destroy(self, *, stop=True):
        if stop:
            self.stop()
        for s in self.sensors:
            try:
                s.destroy()
            except RuntimeError:
                pass
        self.sensors = []
