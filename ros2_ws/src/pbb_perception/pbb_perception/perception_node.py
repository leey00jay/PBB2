from collections import deque
import json
import math
import os
from pathlib import Path

import numpy as np
from .core import Perception


def seconds(msg):
    t = msg.header.stamp
    return t.sec+t.nanosec*1e-9


def set_time(target,t):
    target.sec,target.nanosec = divmod(round(t*1e9),10**9)


def header(msg,row):
    set_time(msg.header.stamp,row['stamp'])
    msg.header.frame_id = 'base_link'


def vector(dest,values):
    dest.x,dest.y,dest.z = map(float,values)


def message(row):
    from pp_interfaces.msg import Perception as Result, Obstacle, SensorHealth
    from geometry_msgs.msg import Point
    msg = Result()
    header(msg,row)
    msg.sequence_id = row['sequence_id']
    lane,light,arr = msg.lane,msg.traffic_light,msg.obstacles
    for target,key in [(lane,'lane'),(light,'traffic_light'),(arr,'obstacles')]:
        part = row[key]
        header(target,part)
        if part['source']=='v2x':
            target.header.frame_id = 'map'
        target.source = part['source']
        target.valid = part['valid']
    data = row['lane']
    lane.confidence = data['confidence']
    lane.width_m = data['width_m']
    lane.centerline = [Point(x=x,y=y,z=0.) for x,y in data['centerline']]
    data = row['traffic_light']
    light.state = getattr(light,data['state'])
    light.relevant_to_ego = data['relevant_to_ego']
    light.signal_id = data['signal_id']
    light.confidence = data['confidence']
    for obj in row['obstacles']['obstacles']:
        o = Obstacle()
        o.track_id = obj['track_id']
        o.classification = getattr(o,obj['classification'])
        vector(o.pose.position,obj['center'])
        o.pose.orientation.z = math.sin(obj['yaw']/2)
        o.pose.orientation.w = math.cos(obj['yaw']/2)
        vector(o.size_m,obj['size_m'])
        vector(o.velocity_mps,obj['velocity_mps'])
        o.velocity_valid = obj['velocity_valid']
        o.confidence = obj['confidence']
        arr.obstacles.append(o)
    for data in row['sensors']:
        sensor = SensorHealth()
        sensor.sensor_name = data['sensor_name']
        sensor.detail = data['detail']
        sensor.status = getattr(sensor,data['status'])
        set_time(sensor.last_sample_stamp,data['last_sample_stamp'])
        msg.sensors.append(sensor)
    msg.free_space_valid = False
    return msg


def points(msg):
    offsets = {f.name:f.offset for f in msg.fields}
    if not msg.width or not msg.height:
        return None
    dtype = '>f4' if msg.is_bigendian else '<f4'
    return np.column_stack([np.ndarray((msg.height,msg.width),dtype=dtype,buffer=msg.data,
                            offset=offsets[k],strides=(msg.row_step,msg.point_step)).ravel()
                            for k in 'xyz'])


def pose(msg):
    p = msg.pose.pose
    q = p.orientation
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
    pitch = math.asin(max(-1.,min(1.,2*(q.x*q.z-q.w*q.y))))
    return [p.position.x,p.position.y,p.position.z,yaw,pitch]


class Bridge:
    def __init__(self,node):
        from sensor_msgs.msg import Image,CameraInfo,Imu,PointCloud2
        from nav_msgs.msg import Odometry
        from pp_interfaces.msg import Perception as Result
        from rclpy.qos import qos_profile_sensor_data
        self.node = node
        from pp_interfaces.msg import TrafficLightState
        root = Path(node.declare_parameter('project_dir',str(Path.cwd())).value)
        default = json.loads((root/'config/perception.json').read_text())['traffic_light_source']
        self.core = Perception(root,node.declare_parameter('traffic_light_source',default).value)
        self.scans = deque()
        self.calibrated = True
        self.pub = node.create_publisher(Result,'/perception',10)
        self.log = None
        if os.getenv('PBB_RUN_DIR'):
            folder = Path(os.environ['PBB_RUN_DIR'])
            folder.mkdir(exist_ok=True,parents=True)
            self.log = (folder/'perception.jsonl').open('a',buffering=1)
        for cls,topic,callback in [
                (TrafficLightState,'/v2x/traffic_lights',self.broadcast),
                (Image,'/sensors/front/image_raw',self.front),
                (Image,'/sensors/rear/image_raw',lambda m:self.mark('rear_camera',m)),
                (CameraInfo,'/sensors/front/camera_info',self.info),
                (Imu,'/sensors/imu',lambda m:self.mark('imu',m)),
                (Odometry,'/localization/odometry',self.odom),
                (PointCloud2,'/sensors/lidar/points',self.lidar)]:
            node.create_subscription(cls,topic,callback,qos_profile_sensor_data)

    def broadcast(self,msg):
        states = {msg.RED:'RED',msg.GREEN:'GREEN',msg.YELLOW:'YELLOW'}
        if msg.source=='v2x':
            self.core.broadcast(seconds(msg),msg.signal_id,states.get(msg.state,'UNKNOWN'),msg.valid)

    def mark(self,key,msg):
        self.core.last[key] = seconds(msg)

    def info(self,msg):
        self.calibrated = (msg.width,msg.height)==(960,540) and abs(msg.k[0]-480)<1

    def front(self,msg):
        if self.calibrated and (msg.width,msg.height,msg.encoding)==(960,540,'bgr8'):
            image = np.ndarray((540,960,3),np.uint8,buffer=msg.data,strides=(msg.step,3,1))
            self.core.front(seconds(msg),image.copy())

    def odom(self,msg):
        self.core.poses.add(seconds(msg),pose(msg))
        self.flush()

    def lidar(self,msg):
        self.scans.append((seconds(msg),points(msg)))
        self.flush()

    def flush(self):
        samples = self.core.poses.samples
        while self.scans:
            stamp,cloud = self.scans[0]
            if len(self.scans)==1 and (not samples or samples[-1][0]<stamp-1e-7):
                break
            self.scans.popleft()
            now = max(stamp,self.node.get_clock().now().nanoseconds*1e-9)
            result = self.core.process(stamp,cloud,now)
            self.pub.publish(message(result))
            if self.log:
                self.log.write(json.dumps(result,allow_nan=False)+'\n')


def main():
    import rclpy
    rclpy.init()
    node = rclpy.create_node('pbb_perception')
    bridge = Bridge(node)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if bridge.log:
            bridge.log.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=='__main__':
    main()
