"""발행한 센서 자료를 비동기로 저장한다. ROS/CARLA 연결 없이도 시험할 수 있다.

기존 녹화 FileSink와 같은 front/lidar/imu/odometry 형식이다.
실행 중 파일 I/O를 센서/동기 tick 스레드에서 하지 않는다.
"""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import threading

import cv2
import numpy as np

from .sensors import camera_matrix

STREAMS = ('front', 'rear', 'lidar', 'imu', 'odometry', 'v2x')


class RecordingSink:
    def __init__(self, out, sensors, route, metadata=None, queue_size=64):
        if queue_size < 1:
            raise ValueError('recording queue_size must be positive')
        self.out = Path(out)
        self.out.mkdir()                 # 기존 자료에 덧쓰기/덮어쓰기 금지
        self.queue = queue.Queue(maxsize=queue_size)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.abort = threading.Event()
        self.accepting = True
        self.close_timeout = False
        self.peak_queue = 0
        self.last_error = None
        self.last_stamp = {}
        self.counts = {name: {key: 0 for key in
            ('received', 'enqueued', 'written', 'dropped_full', 'dropped_closed', 'dropped_shutdown',
             'write_errors', 'out_of_order')} for name in STREAMS}
        self.files = {}
        self.metadata = deepcopy(metadata or {})
        self.metadata.update(name=self.out.name, created=datetime.now(timezone.utc).isoformat(timespec='seconds'),
            status='RUNNING', sensors=deepcopy(sensors), front_camera_K=camera_matrix(sensors['front_camera']),
            route_file='route.json', queue_size=queue_size,
            ego_driving='실제 자율주행 중 발행한 자료 기록. 위치는 CARLA 정답 odometry.',
            front_source='published front image after contamination filter',
            lidar_frame='base_link (same float32 x,y,z,intensity as published PointCloud2)',
            timestamp_source='published ROS header.stamp converted to simulation seconds without decimal truncation',
            completion_scope='writer kept all samples passed to it; does not prove sensor generation rate or ROS subscriber delivery',
            groundtruth_file='../groundtruth.jsonl', events_file='../events.jsonl',
            formats={
                'front.jsonl': 'stamp, frame(CARLA), file(PNG bgr8); published image after contamination',
                'rear.jsonl': 'stamp, frame, file(PNG bgr8)',
                'lidar.jsonl': 'stamp, frame, file(NPY Nx4 float32 base_link), points',
                'imu.jsonl': 'stamp, frame, accel[3], gyro[3]; base_link ROS signs',
                'odometry.jsonl': 'stamp, frame, x,y,z,yaw,q in map; vx,vy,vz,wz in base_link; route_s,cross_track',
                'v2x.jsonl': 'stamp, signal_id, state(RED/YELLOW/GREEN/UNKNOWN), valid, source, confidence'})
        try:
            for name in ('front', 'rear', 'lidar'):
                (self.out / name).mkdir()
            for name in STREAMS:
                self.files[name] = (self.out / f'{name}.jsonl').open('x', buffering=1)
            self._write_json('route.json', route)
            self._write_json('sensors.json', sensors)
            self._write_json('meta.json', self.metadata)
        except BaseException:
            for stream in self.files.values():
                stream.close()
            raise
        self.thread = threading.Thread(target=self._run, name='pbb_sensor_recording', daemon=True)
        self.thread.start()

    def _write_json(self, name, data):
        temp = self.out / (name + '.tmp')
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False) + '\n')
        temp.replace(self.out / name)

    def _put(self, kind, frame, stamp, payload):
        with self.lock:
            counter = self.counts[kind]
            counter['received'] += 1
            if not self.accepting:
                counter['dropped_closed'] += 1
                return False
            if self.queue.full():
                counter['dropped_full'] += 1
                return False
            # 발행 뒤 호출자가 버퍼를 바꿔도 저장 값은 바뀌지 않게 한다.
            if kind in ('front', 'rear'):
                payload = np.array(payload, dtype=np.uint8, copy=True, order='C')
            elif kind == 'lidar':
                payload = np.array(payload, dtype=np.float32, copy=True, order='C')
            else:
                payload = deepcopy(payload)
            self.queue.put_nowait((kind, frame, float(stamp), payload))
            counter['enqueued'] += 1
            self.peak_queue = max(self.peak_queue, self.queue.qsize())
            return True

    def on_front(self, frame, stamp, bgr):
        return self._put('front', frame, stamp, bgr)

    def on_rear(self, frame, stamp, bgr):
        return self._put('rear', frame, stamp, bgr)

    def on_lidar(self, frame, stamp, points):
        return self._put('lidar', frame, stamp, points)

    def on_imu(self, frame, stamp, accel, gyro):
        return self._put('imu', frame, stamp, {'accel': list(accel), 'gyro': list(gyro)})

    def on_odometry(self, row):
        return self._put('odometry', row['frame'], row['stamp'], row)

    def on_v2x(self, row):
        return self._put('v2x', row.get('frame'), row['stamp'], row)

    def _write(self, kind, frame, stamp, payload):
        row = {'stamp': stamp, 'frame': frame}
        if kind in ('front', 'rear'):
            if payload.ndim != 3 or payload.shape[2] != 3:
                raise ValueError('BGR image shape must be HxWx3')
            ok, encoded = cv2.imencode('.png', payload, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise OSError('PNG encode failed')
            name = f'{kind}/{int(frame):08d}.png'
            with (self.out / name).open('xb') as stream:
                stream.write(encoded.tobytes())
            row['file'] = name
        elif kind == 'lidar':
            if payload.ndim != 2 or payload.shape[1] != 4:
                raise ValueError('lidar shape must be Nx4')
            name = f'lidar/{int(frame):08d}.npy'
            with (self.out / name).open('xb') as stream:
                np.save(stream, payload, allow_pickle=False)
            row.update(file=name, points=len(payload))
        else:
            row.update(payload)
        text = json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'
        self.files[kind].write(text)

    def _run(self):
        try:
            while not self.stop.is_set() or not self.queue.empty():
                try:
                    item = self.queue.get(timeout=.05)
                except queue.Empty:
                    continue
                kind, frame, stamp, payload = item
                try:
                    if self.abort.is_set():
                        with self.lock:
                            self.counts[kind]['dropped_shutdown'] += 1
                        continue
                    self._write(kind, frame, stamp, payload)
                    with self.lock:
                        self.counts[kind]['written'] += 1
                        if stamp < self.last_stamp.get(kind, stamp):
                            self.counts[kind]['out_of_order'] += 1
                        self.last_stamp[kind] = stamp
                except Exception as exc:
                    with self.lock:
                        self.counts[kind]['write_errors'] += 1
                        self.last_error = f'{kind} frame={frame}: {type(exc).__name__}: {exc}'
                finally:
                    self.queue.task_done()
        finally:
            for stream in self.files.values():
                stream.close()

    def status(self):
        with self.lock:
            counts = deepcopy(self.counts)
            alive = self.thread.is_alive()
            lost = sum(sum(c[k] for k in ('dropped_full', 'dropped_closed', 'dropped_shutdown',
                                          'write_errors', 'out_of_order')) for c in counts.values())
            return {'counts': counts, 'queue_capacity': self.queue.maxsize, 'peak_queue': self.peak_queue,
                    'pending': self.queue.qsize(), 'worker_alive': alive, 'close_timeout': self.close_timeout,
                    'last_error': self.last_error,
                    'complete_for_published_samples': not alive and not self.close_timeout and lost == 0 and
                        all(c['written'] == c['received'] for c in counts.values())}

    def close(self, sensor_status=None, timeout=5.0):
        with self.lock:
            self.accepting = False
        self.stop.set()
        self.thread.join(timeout=timeout)
        if self.thread.is_alive():
            self.close_timeout = True
            self.abort.set()
        status = self.status()
        status['finalized'] = True
        status['sensor_workers_stopped'] = not any(s.get('worker_alive') for s in (sensor_status or {}).values())
        status['sensor_producers_stopped'] = not any(s.get('producer_stop_confirmed') is False for s in (sensor_status or {}).values())
        if not status['sensor_workers_stopped'] or not status['sensor_producers_stopped']:
            status['complete_for_published_samples'] = False
        self.metadata.update(status='CLOSED' if status['complete_for_published_samples'] else 'INCOMPLETE',
                             finished=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                             recording=status, sensor_status=sensor_status or {})
        self._write_json('meta.json', self.metadata)
        self._write_json('recording_status.json', status)
        return status

    def checkpoint(self, phase):
        """종료 도중 강제 중단되어도 마지막 관측 상태를 남긴다. 완료 주장이 아니다."""
        status = self.status()
        status.update(finalized=False, phase=phase, complete_for_published_samples=False,
                      sensor_workers_stopped=False)
        self.metadata.update(status='STOPPING', recording=status)
        self._write_json('meta.json', self.metadata)
        self._write_json('recording_status.json', status)
        return status
