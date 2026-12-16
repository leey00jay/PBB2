"""ROS 통신이나 빌드 없이 사용하는 메시지 모양의 입력."""
from types import SimpleNamespace as Obj
import math


def stamp(t):
    sec, nanosec = divmod(round(t*1e9), 10**9)
    return Obj(sec=sec, nanosec=nanosec)


def point(x=0., y=0.):
    return Obj(x=x, y=y, z=0.)


class Planning(Obj):
    STOP, FOLLOW, CAUTIOUS, YIELD, AVOID, EMERGENCY_BRAKE, MINIMAL_RISK_STOP = range(7)
    TURN_NONE, TURN_LEFT, TURN_RIGHT = range(3)


def inputs(t=10., speed=0., x=0., y=0., yaw=0., path=None, target=2.):
    header = Obj(stamp=stamp(t), frame_id='map')
    pose = Obj(position=point(x, y), orientation=Obj(
        x=0., y=0., z=math.sin(yaw/2), w=math.cos(yaw/2)))
    odom = Obj(header=Obj(**vars(header)), child_frame_id='base_link',
               pose=Obj(pose=pose), twist=Obj(twist=Obj(linear=point(speed))))
    if path is None:
        path = [(x+i, 0.) for i in range(-2, 41)]
    poses = [Obj(header=Obj(**vars(header)), pose=Obj(position=point(a, b))) for a, b in path]
    plan = Planning(header=header, valid=True, valid_for=stamp(.3), mode=Planning.FOLLOW,
                    target_speed_mps=target, emergency_stop=False, hazard_lights=False,
                    turn_signal=Planning.TURN_NONE, horn=False, stop_target_valid=False,
                    stop_target=point(), plan_id=1,
                    target_path=Obj(header=Obj(**vars(header)), poses=poses))
    return plan, odom
