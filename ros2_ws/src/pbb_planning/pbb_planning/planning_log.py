"""판단 한 틱의 기록. 발행 메시지에는 원인 상자를 넣지 않는다."""
import json


KINDS = ('UNKNOWN', 'VEHICLE', 'PEDESTRIAN', 'CYCLIST', 'STATIC')


def hazard_record(box, s):
    kind = KINDS[box.kind] if 0 <= box.kind < len(KINDS) else 'UNKNOWN'
    return dict(track_id=box.track, classification=kind, gap=round(box.bumper_gap(s), 3),
                d=round(box.d, 3), vs=round(box.vs, 3), vd=round(box.vd, 3),
                half_length=round(box.half_length, 3), half_width=round(box.half_width, 3))


def plan_line(planner, plan, now, plan_id, source_id):
    light = getattr(planner.perception, 'traffic_light', None)
    record = dict(stamp=now, plan_id=plan_id, source_perception_id=source_id,
                  traffic_light_source=getattr(light, 'source', ''),
                  mode=plan.mode.name, reason=plan.reason, path_source=plan.source,
                  target_speed_mps=plan.speed, stop_target=plan.stop,
                  emergency_stop=plan.emergency, hazard_lights=plan.hazards,
                  turn_signal=int(plan.turn_signal), horn=plan.horn, s=planner.s, path_count=len(plan.path),
                  hazard_objects=[hazard_record(b, planner.s) for b in planner.hazard_objects])
    return json.dumps(record, allow_nan=False)+'\n'
