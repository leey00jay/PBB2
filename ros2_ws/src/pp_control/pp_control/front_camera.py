"""Live CARLA RGB sensor adapter. Acquisition stamps are never refreshed."""
import json
from pathlib import Path

import carla
from geometry_msgs.msg import TransformStamped
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from tf2_msgs.msg import TFMessage

from .camera_data import CameraRecorder, calibration, base_transform, rotation_quaternion


class FrontCamera:
    def __init__(self, node, world, vehicle, output, config, weather):
        self.sensor = self.recorder = self.states = None
        self.context = node.context
        self.output = Path(output)
        try:
            blueprint = world.get_blueprint_library().find('sensor.camera.rgb')
            for key, value in {'image_size_x': config.width, 'image_size_y': config.height,
                    'fov': config.fov_deg, 'sensor_tick': 1/config.fps,
                    'lens_k': 0., 'lens_kcube': 0.}.items():
                blueprint.set_attribute(key, str(value))
            mount = carla.Transform(carla.Location(x=config.x_m, z=config.z_m),
                                    carla.Rotation(pitch=config.pitch_deg))
            self.sensor = world.spawn_actor(blueprint, mount, attach_to=vehicle,
                                           attachment_type=carla.AttachmentType.Rigid)
            metadata = calibration(config, mount.get_matrix())
            metadata.update(blueprint_attributes=dict(self.sensor.attributes), weather=weather,
                            vehicle_type=vehicle.type_id, sensor_type=self.sensor.type_id)
            self.image_pub = node.create_publisher(Image, '/sensors/front/image_raw', qos_profile_sensor_data)
            self.info_pub = node.create_publisher(CameraInfo, '/sensors/front/camera_info', qos_profile_sensor_data)
            self.tf_pub = node.create_publisher(TFMessage, '/tf_static',
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            tf = TransformStamped()
            tf.header.frame_id, tf.child_frame_id = 'base_link', metadata['frame_id']
            transform = metadata['T_base_link_from_optical']
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = [row[3] for row in transform[:3]]
            q = rotation_quaternion(transform)
            tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = q
            self.tf_pub.publish(TFMessage(transforms=[tf]))
            self.recorder = CameraRecorder(output, metadata, publish=self.publish)
            self.states = (self.output/'ground_truth/vehicle_states.jsonl').open('x')
            self.sensor.listen(self.recorder.enqueue)
        except Exception:
            self.close()
            raise

    def publish(self, image, info):
        # SIGINT closes the ROS context before the disk queue is drained.
        # Keep saving already-acquired frames without treating shutdown as a
        # camera/storage failure; real runtime publication errors still fail.
        if not self.context.ok():
            return
        try:
            self.image_pub.publish(image)
            self.info_pub.publish(info)
        except Exception:
            if self.context.ok():
                raise

    def observe(self, snapshot, actor_state):
        v = actor_state.get_velocity()
        self.states.write(json.dumps({'frame': snapshot.frame, 'timestamp': snapshot.timestamp.elapsed_seconds,
            'source': 'simulator_ground_truth',
            'T_map_from_base_link': base_transform(actor_state.get_transform().get_matrix()).tolist(),
            'velocity_map_mps': [v.x, -v.y, v.z]})+'\n')
        if snapshot.frame % 20 == 0:
            self.states.flush()

    def close(self):
        if self.sensor is not None:
            try:
                self.sensor.stop()
                self.sensor.destroy()
            except RuntimeError:
                pass
            self.sensor = None
        if self.recorder is not None:
            self.recorder.close()
        if self.states is not None:
            self.states.close()
            self.states = None
