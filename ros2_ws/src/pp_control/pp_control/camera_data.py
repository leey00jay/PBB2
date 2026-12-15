"""Camera calibration, lossless recording and inspection without a CARLA import."""
from dataclasses import dataclass, asdict
from array import array
import json
import math
from pathlib import Path
import queue
import shutil
import threading
import time

import cv2
import numpy as np
from builtin_interfaces.msg import Time
from sensor_msgs.msg import Image, CameraInfo

FRAME_ID = 'front_camera_optical'
REFLECTION = np.diag([1., -1., 1., 1.])
# Optical x-right,y-down,z-forward -> CARLA camera x-forward,y-right,z-up.
OPTICAL_TO_CARLA = np.array([[0., 0., 1., 0.], [1., 0., 0., 0.],
                              [0., -1., 0., 0.], [0., 0., 0., 1.]])


@dataclass(frozen=True)
class CameraConfig:
    width: int = 960
    height: int = 540
    fov_deg: float = 90.
    fps: float = 10.
    x_m: float = 1.6
    z_m: float = 1.7
    pitch_deg: float = 0.

    def __post_init__(self):
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                   for v in asdict(self).values()):
            raise ValueError('Camera settings must be finite numbers')
        if (not isinstance(self.width, int) or not isinstance(self.height, int)
                or not 160 <= self.width <= 1920 or not 90 <= self.height <= 1080
                or not 50 <= self.fov_deg <= 120 or not 1 <= self.fps <= 20
                or not math.isclose(20/self.fps, round(20/self.fps), abs_tol=1e-6)
                or not 0 <= self.x_m <= 3 or not 1 <= self.z_m <= 3
                or not -20 <= self.pitch_deg <= 10):
            raise ValueError('Invalid camera size/FOV/mount/fps; fps must divide the 20 Hz world tick')

    @classmethod
    def load(cls, filename):
        return cls(**json.loads(Path(filename).read_text()))


def stamp(value):
    sec, ns = divmod(round(value*1e9), 1_000_000_000)
    return Time(sec=int(sec), nanosec=int(ns))


def optical_transform(carla_transform_matrix):
    return REFLECTION @ np.asarray(carla_transform_matrix) @ OPTICAL_TO_CARLA


def base_transform(carla_transform_matrix):
    return REFLECTION @ np.asarray(carla_transform_matrix) @ REFLECTION


def rotation_quaternion(matrix):
    """Unit quaternion x,y,z,w from a proper 3x3 rotation matrix."""
    r = np.asarray(matrix)[:3, :3]
    q = np.zeros(4)
    if np.trace(r) > 0:
        s = math.sqrt(1+np.trace(r))*2
        q[:] = [(r[2, 1]-r[1, 2])/s, (r[0, 2]-r[2, 0])/s, (r[1, 0]-r[0, 1])/s, s/4]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i+1) % 3, (i+2) % 3
        s = math.sqrt(1+r[i, i]-r[j, j]-r[k, k])*2
        q[i], q[j], q[k], q[3] = s/4, (r[j, i]+r[i, j])/s, (r[k, i]+r[i, k])/s, (r[k, j]-r[j, k])/s
    return (q/np.linalg.norm(q)).tolist()


def calibration(config, mount_matrix):
    focal = config.width/(2*math.tan(math.radians(config.fov_deg)/2))
    k = [focal, 0., config.width/2, 0., focal, config.height/2, 0., 0., 1.]
    return {'schema_version': 1, 'source': 'CARLA camera configuration (pinhole, lens distortion disabled)',
        'frame_id': FRAME_ID, 'base_frame_id': 'base_link', 'config': asdict(config),
        'encoding': 'bgr8', 'width': config.width, 'height': config.height,
        'distortion_model': 'plumb_bob', 'D': [0.]*5, 'K': k, 'R': np.eye(3).reshape(-1).tolist(),
        'P': [focal, 0., config.width/2, 0., 0., focal, config.height/2, 0., 0., 0., 1., 0.],
        'T_base_link_from_optical': optical_transform(mount_matrix).tolist(),
        'axes': {'base_link': 'x forward, y left, z up', 'optical': 'x right, y down, z forward'},
        'transform_rule': 'p_base = T_base_link_from_optical @ [x_optical,y_optical,z_optical,1]',
        'image_topic': '/sensors/front/image_raw', 'camera_info_topic': '/sensors/front/camera_info'}


def messages(bgr, sim_time, metadata):
    image = Image()
    image.header.stamp, image.header.frame_id = stamp(sim_time), FRAME_ID
    image.height, image.width = bgr.shape[:2]
    image.encoding, image.is_bigendian, image.step = 'bgr8', 0, image.width*3
    # ROS Humble validates a bytes sequence element-by-element in Python.
    # A typed byte array uses its supported bulk-buffer setter instead.
    # frombytes performs a C-level copy and also owns the payload lifetime.
    payload = array('B')
    payload.frombytes(bgr.tobytes())
    image.data = payload
    info = CameraInfo()
    info.header = image.header
    info.height, info.width = image.height, image.width
    info.distortion_model, info.d = metadata['distortion_model'], metadata['D']
    info.k, info.r, info.p = metadata['K'], metadata['R'], metadata['P']
    return image, info


class CameraRecorder:
    """Bounded disk worker: never wait for image rendering inside world.tick."""
    def __init__(self, output, metadata, publish=None):
        self.output = Path(output)
        self.front = self.output/'front_camera'
        (self.front/'images').mkdir(parents=True, exist_ok=True)
        (self.output/'ground_truth').mkdir(exist_ok=True)
        metadata = dict(metadata, png_compression_level=0)
        self.metadata, self.publish = metadata, publish
        (self.front/'calibration.json').write_text(json.dumps(metadata, indent=2)+'\n')
        self.queue = queue.Queue(maxsize=20)
        self.finished = threading.Event()
        self.lock = threading.Lock()
        self.status_lock = threading.Lock()
        self.saved = self.dropped = 0
        self.last_timestamp = None
        self.processing_last_ms = self.processing_max_ms = self.queue_wait_max_ms = 0.
        self.error = None
        self.closed = False
        self.thread = threading.Thread(target=self._work, name='front-camera-writer', daemon=True)
        self.thread.start()

    def enqueue(self, image):
        if self.finished.is_set():
            return
        packet = {'frame': int(image.frame), 'timestamp': float(image.timestamp),
                  'width': int(image.width), 'height': int(image.height),
                  'raw': bytes(image.raw_data), 'world_matrix': image.transform.get_matrix(),
                  'received_wall': time.perf_counter()}
        try:
            self.queue.put_nowait(packet)
        except queue.Full:
            with self.lock:
                self.dropped += 1
                self.error = 'camera processing queue overflow'

    def status(self):
        with self.lock:
            return dict(saved=self.saved, dropped=self.dropped, last_timestamp=self.last_timestamp,
                        error=self.error, closed=self.closed, queue_depth=self.queue.qsize(),
                        processing_last_ms=self.processing_last_ms,
                        processing_max_ms=self.processing_max_ms, queue_wait_max_ms=self.queue_wait_max_ms)

    def _status_file(self):
        with self.status_lock:
            temporary = self.front/'capture_status.json.tmp'
            temporary.write_text(json.dumps(self.status(), indent=2)+'\n')
            temporary.replace(self.front/'capture_status.json')

    def _work(self):
        previous_frame = -1
        try:
            with (self.front/'frames.jsonl').open('x') as index, (self.output/'ground_truth/camera_poses.jsonl').open('x') as poses:
                while not self.finished.is_set() or not self.queue.empty():
                    try:
                        packet = self.queue.get(timeout=.1)
                    except queue.Empty:
                        continue
                    processing_start = time.perf_counter()
                    queue_wait_ms = (processing_start-packet['received_wall'])*1000
                    frame, timestamp = packet['frame'], packet['timestamp']
                    if frame <= previous_frame or not math.isfinite(timestamp):
                        raise ValueError('Invalid or non-increasing camera frame')
                    if packet['width'] != self.metadata['width'] or packet['height'] != self.metadata['height']:
                        raise ValueError('Camera dimensions differ from calibration')
                    bgra = np.frombuffer(packet['raw'], dtype=np.uint8).reshape(packet['height'], packet['width'], 4)
                    bgr = np.ascontiguousarray(bgra[:, :, :3])
                    filename = f'images/{frame:08d}.png'
                    if self.saved % 10 == 0 and shutil.disk_usage(self.output).free < 256*1024**2:
                        raise OSError('Less than 256 MiB free disk space; recording stopped')
                    # No deflate compression: still lossless PNG, less CPU on
                    # the machine that is also rendering and controlling CARLA.
                    if not cv2.imwrite(str(self.front/filename), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 0]):
                        raise OSError('PNG write failed')
                    if self.publish is not None:
                        self.publish(*messages(bgr, timestamp, self.metadata))
                    index.write(json.dumps({'frame': frame, 'timestamp': timestamp, 'file': filename,
                        'mean_brightness': float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())})+'\n')
                    poses.write(json.dumps({'frame': frame, 'timestamp': timestamp,
                        'source': 'simulator_ground_truth',
                        'T_map_from_optical': optical_transform(packet['world_matrix']).tolist()})+'\n')
                    previous_frame = frame
                    with self.lock:
                        self.saved += 1
                        self.last_timestamp = timestamp
                        self.processing_last_ms = (time.perf_counter()-processing_start)*1000
                        self.processing_max_ms = max(self.processing_max_ms, self.processing_last_ms)
                        self.queue_wait_max_ms = max(self.queue_wait_max_ms, queue_wait_ms)
                    if self.saved % 10 == 0:
                        index.flush()
                        poses.flush()
                        self._status_file()
        except Exception as exc:
            with self.lock:
                self.error = f'{type(exc).__name__}: {exc}'
        finally:
            with self.lock:
                self.closed = True
            self._status_file()

    def close(self):
        self.finished.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            with self.lock:
                self.error = 'camera writer shutdown timed out'
                self.closed = False
        self._status_file()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def inspect_capture(output, minimum_duration=30.):
    """Check acquisition integrity; do not infer lane-recognition success."""
    output = Path(output)
    front = output/'front_camera'
    try:
        metadata = json.loads((front/'calibration.json').read_text())
        status = json.loads((front/'capture_status.json').read_text())
        frames = read_jsonl(front/'frames.jsonl')
        states = {s['frame']: s for s in read_jsonl(output/'ground_truth/vehicle_states.jsonl')}
        poses = {s['frame']: s for s in read_jsonl(output/'ground_truth/camera_poses.jsonl')}
        expected_dt = 1/metadata['config']['fps']
        times = [float(r['timestamp']) for r in frames]
        valid_times = all(math.isfinite(t) for t in times)
        duration = times[-1]-times[0] if len(times) > 1 and valid_times else 0.
        intervals = [b-a for a, b in zip(times, times[1:])]
        # CARLA may emit its first image immediately, then align to the
        # sensor_tick schedule one 50 ms world tick later. Preserve/report it;
        # every subsequent interval must still match the requested cadence.
        startup_extra_tick = bool(intervals) and abs(intervals[0]-expected_dt-.05) < .005
        first_interval_ok = bool(intervals) and (abs(intervals[0]-expected_dt) < .005 or startup_extra_tick)
        decoded = all((img := cv2.imread(str(front/r['file']))) is not None
            and img.shape == (metadata['height'], metadata['width'], 3) for r in frames)
        paired = all(r['frame'] in states and r['frame'] in poses
            and abs(states[r['frame']]['timestamp']-r['timestamp']) < 1e-4
            and abs(poses[r['frame']]['timestamp']-r['timestamp']) < 1e-4 for r in frames)
        checks = {
            'writer_closed_without_error': status['closed'] and not status['error'] and status['dropped'] == 0,
            'all_saved_images_indexed': len(frames) == status['saved'] == len(list((front/'images').glob('*.png'))),
            'at_least_30s': valid_times and duration >= minimum_duration and len(frames) >= math.ceil(minimum_duration/expected_dt),
            'frames_increasing': all(b['frame'] > a['frame'] for a, b in zip(frames, frames[1:])),
            'capture_cadence': valid_times and first_interval_ok and all(abs(dt-expected_dt) < .005 for dt in intervals[1:]),
            'all_pngs_decode_at_configured_size': bool(frames) and decoded,
            'exact_frame_and_time_vehicle_pairing': bool(frames) and paired,
        }
        report = {'integrity_verified': all(checks.values()), 'checks': checks,
            'frames': len(frames), 'duration_sim_s': duration,
            'startup_interval_s': intervals[0] if intervals else None,
            'startup_extra_world_tick': startup_extra_tick,
            'observed_hz': (len(frames)-1)/duration if duration > 0 else 0.,
            'mean_brightness_range': [min((r['mean_brightness'] for r in frames), default=0),
                                      max((r['mean_brightness'] for r in frames), default=0)],
            'visual_review_required': True, 'lane_recognition_verified': False}
        # Real recorded images only; no rendered or generated substitute images.
        samples = frames[::max(1, len(frames)//12)][:12]
        cards = ''.join(f'<figure><img src="{r["file"]}" width="480"><figcaption>Frame {r["frame"]} / {r["timestamp"]:.3f} s</figcaption></figure>' for r in samples)
        (front/'preview.html').write_text('<!doctype html><meta charset="utf-8"><title>Recorded front camera</title>'
            '<style>body{font:16px sans-serif;background:#222;color:white}main{display:flex;flex-wrap:wrap}figure{margin:12px}img{max-width:100%}</style>'
            '<h1>Recorded front camera — visual review required</h1><main>'+cards+'</main>')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report = {'integrity_verified': False, 'error': f'{type(exc).__name__}: {exc}', 'visual_review_required': True}
    (output/'capture_report.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
