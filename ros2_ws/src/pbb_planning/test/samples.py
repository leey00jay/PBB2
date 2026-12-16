from types import SimpleNamespace as NS

from pbb_planning.observations import Pose
from pbb_planning.route import Road, Route


def header(t, frame='base_link'):
    ns = round(t*1e9)
    return NS(stamp=NS(sec=ns//10**9, nanosec=ns%10**9), frame_id=frame)


def lane(t, y=0., confidence=.8):
    return NS(valid=True, header=header(t), source='camera', confidence=confidence,
              centerline=[NS(x=i, y=y) for i in range(5, 12)])


def straight(shoulder=2., length=100):
    return Route([(i, 0., 0.) for i in range(length+1)],
                 [Road(shoulder=shoulder)]*(length+1))


def obstacle(x, y=0., vx=0., vy=0., kind=1, track=1, valid=True):
    size = (4.5, 1.9) if kind == 1 else (.6, .6)
    return NS(track_id=track, classification=kind,
              pose=NS(position=NS(x=x, y=y), orientation=NS(x=0., y=0., z=0., w=1.)),
              size_m=NS(x=size[0], y=size[1]), velocity_mps=NS(x=vx, y=vy),
              velocity_valid=valid)


def perception(t, objects=(), camera=1, lidar=1, confidence=.8, color=0, light_id='1',
               image_time=None, lane_valid=True):
    image_time = t if image_time is None else image_time
    observed = lane(image_time, confidence=confidence)
    observed.valid = lane_valid
    return NS(header=header(t), sequence_id=round(20*t),
              sensors=[NS(sensor_name='front_camera', status=camera),
                       NS(sensor_name='lidar', status=lidar)],
              lane=observed,
              traffic_light=NS(header=header(image_time), valid=bool(color),
                               relevant_to_ego=True, signal_id=light_id, state=color),
              obstacles=NS(header=header(t), valid=True, source='lidar', obstacles=objects))


def step(planner, t=0., x=5., y=0., speed=8., **kwargs):
    planner.on_pose(Pose(t, x, y, 0., speed))
    planner.on_perception(perception(t, **kwargs))
    return planner.step(t)
