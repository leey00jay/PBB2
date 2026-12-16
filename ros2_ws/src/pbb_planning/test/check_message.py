"""빌드된 메시지 변환만 검사한다. 노드와 통신을 시작하지 않는다."""
from io import StringIO
import json
from types import SimpleNamespace as NS

from rclpy.serialization import serialize_message, deserialize_message

from pbb_planning.planning_node import Planning, PlanningNode, message
from pbb_planning.planner import Planner, Mode, TurnSignal
from pbb_planning.maneuver import Shift
from pbb_planning.route import Signal
from pbb_planning.planning_log import plan_line
from samples import obstacle, step, straight

route = straight()
route.signals = [Signal('1', 50., route.point(50.))]
for mode in Mode:
    assert int(mode) == getattr(Planning, mode.name)
for direction in TurnSignal:
    assert int(direction) == getattr(Planning, 'TURN_'+direction.name)
for options in (dict(), dict(color=1), dict(camera=3), dict(objects=[obstacle(6., kind=2)])):
    plan = step(Planner(route, 30), **options)
    stamp = Planning().header.stamp
    stamp.sec = 10
    msg = message(plan, stamp, 1, 3)
    out = deserialize_message(serialize_message(msg), Planning)
    assert out.header.frame_id == out.target_path.header.frame_id == 'map'
    assert out.valid_for.nanosec == 300000000 and out.valid
    assert all(p.header == out.header for p in out.target_path.poses)
    assert out.hazard_lights == plan.hazards and out.horn == plan.horn
    assert out.turn_signal == plan.turn_signal == 0
    assert out.mode == plan.mode and out.emergency_stop == plan.emergency
    assert out.stop_target_valid == (plan.stop is not None)
    print(out.reason, len(out.target_path.poses), len(serialize_message(msg)))

# 지도상 좌우 이동 계획의 직렬화와 로그가 일치해야 한다.
for delta, value in [(-3., Planning.TURN_LEFT), (3., Planning.TURN_RIGHT)]:
    p = Planner(route, 30)
    step(p)
    move = p.plan(Mode.AVOID, 'LANE_CHANGE', 2., offset=Shift(5., 19., delta))
    out = deserialize_message(serialize_message(message(move, stamp, 1, 3)), Planning)
    assert out.turn_signal == value and not out.hazard_lights
    assert json.loads(plan_line(p, move, 0., 1, 3))['turn_signal'] == value
print('turn_signal 0/1/2 OK')

# 노드나 통신 없이 발행 콜백의 JSON 기록만 확인
planner = Planner(route, 30)
step(planner, 10., color=1)
planner.perception.traffic_light.source = 'v2x'
output = []
dummy = NS(get_clock=lambda: NS(now=lambda: NS(to_msg=lambda: stamp)),
           planner=planner, pub=NS(publish=output.append), plan_id=0, log_file=StringIO())
PlanningNode.tick(dummy)
assert output[0].reason == 'RED_LIGHT'
assert json.loads(dummy.log_file.getvalue())['traffic_light_source'] == 'v2x'
print('traffic_light_source v2x')

# 한 번의 기록 오류가 다음 발행을 막지 않아야 한다.
assert json.loads(dummy.log_file.getvalue())['hazard_objects'] == []
assert not hasattr(output[0], 'hazard_objects')
warnings = []
dummy.get_logger = lambda: NS(warning=lambda text, **kwargs: warnings.append(text))
dummy.log_file.close()
step(planner, 10., objects=[obstacle(7., kind=2, track=17)])
PlanningNode.tick(dummy)
assert len(warnings) == 1 and output[-1].emergency_stop
dummy.log_file = StringIO()
PlanningNode.tick(dummy)
row = json.loads(dummy.log_file.getvalue())
assert row['plan_id'] == len(output) == 3 and output[-1].emergency_stop
assert row['hazard_objects'][0]['track_id'] == 17
print('log failure, next tick, hazard_objects OK')
