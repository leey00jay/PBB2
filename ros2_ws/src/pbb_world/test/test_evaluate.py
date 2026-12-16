"""불완전 기록·시간 경계·실제 메시지 형식으로 허위 통과를 막는다."""
import csv
import io
import json
import math
import shutil
from pathlib import Path

import pytest

from pbb_world.director import Director
from pbb_world.evaluate import box_corners, box_gap, evaluate_run, sensor_status
from pbb_world.route_geometry import RouteTracker

ROOT = Path(__file__).resolve().parents[4]
ROUTE = RouteTracker(json.loads((ROOT / 'config/route.json').read_text())['points'])
ICE = json.loads((ROOT / 'config/scenario.json').read_text())['S2_ice']


def ice_placed():
    return {'event': 'ice_placed', 'stamp': 0, 'friction': ICE['friction'],
            's': [ICE['s_start'], ICE['s_end']]}


def row(t, s=10, **kw):
    x, y, yaw, _ = ROUTE.point_at(s)
    data = dict(sim_time=t, x=x, y=y, yaw=yaw, speed_mps=2., brake=0., route_s=s,
                cross_track_m=0., collisions=0, hazard_lights=0, horn=0, horn_sound=0)
    data.update(kw)
    return data


def write_run(folder, rows, events=(), gt=(), control=(), perception=(), planning=(), zone=''):
    folder.mkdir(exist_ok=True)
    with (folder / 'telemetry.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for name, data in [('events', events), ('groundtruth', gt), ('control', control),
                       ('perception', perception), ('planning', planning)]:
        (folder / (name + '.jsonl')).write_text(''.join(json.dumps(d) + '\n' for d in data))
    (folder / 'collisions.json').write_text('[]')
    (folder / 'run_manifest.json').write_text(json.dumps(
        {'args': {'zone': zone, 'nodes': 'auto'}, 'configuration_unchanged': True}))
    (folder / 'ready.json').write_text(json.dumps({'start_s': 0, 'director': True}))
    (folder / 'config').mkdir(exist_ok=True)
    for name in ('scenario', 'route', 'traffic_lights'):
        shutil.copyfile(ROOT / 'config' / (name + '.json'), folder / 'config' / (name + '.json'))
    return evaluate_run(folder, ROOT, termination='scenario_end')


def truth(t, state='GREEN', actors=()):
    return {'stamp': t, 'ego': {'x': 0, 'y': 0, 'yaw': 0}, 'actors': list(actors),
            'weather': {'precipitation': 70, 'sun_altitude_angle': -20},
            'traffic_lights': [{'opendrive_id': '958', 'state': state}]}


def test_crossing_rectangles_without_contained_vertices():
    a = box_corners(0, 0, 0, 8, 1)
    b = box_corners(0, 0, math.pi / 2, 8, 1)
    assert box_gap(a, b) == 0
    assert box_gap(a, box_corners(0, 1.5, 0, 8, 1)) == pytest.approx(.5)


def test_empty_run_never_passes(tmp_path):
    result = evaluate_run(tmp_path, ROOT)
    assert result['pass_all'] is False
    assert set(result['zones']) == {'S1', 'S2', 'S3', 'S5', 'S4'}
    assert not any(z['pass'] for z in result['zones'].values())


@pytest.mark.parametrize('zone', ['S1', 'S2', 'S3', 'S5', 'S4'])
def test_zone_scope_is_never_full_scope(tmp_path, zone):
    result = write_run(tmp_path, [row(1), row(1.05)], zone=zone)
    assert result['overall']['full_run_scope'] is False
    assert result['pass_all'] is False


@pytest.mark.parametrize('bad', ['nan', 'inf', '-inf'])
def test_nonfinite_telemetry_is_invalid(tmp_path, bad):
    result = write_run(tmp_path, [row(1), row(1.05, cross_track_m=bad)])
    assert result['evidence_errors']
    assert result['pass_all'] is False


def test_malformed_json_record_is_not_silently_dropped(tmp_path):
    write_run(tmp_path, [row(1), row(1.05)])
    (tmp_path / 'events.jsonl').write_text('{"event": "run_end", "stamp": 1e999}\n')
    result = evaluate_run(tmp_path, ROOT)
    assert result['evidence_errors']
    assert result['pass_all'] is False


def test_unknown_crossing_and_missing_restart_never_pass_signal(tmp_path):
    rows = [row(1, 127.3, speed_mps=0), row(1.05, 128.1)]
    result = write_run(tmp_path, rows, gt=[truth(1, 'RED')])
    light = result['overall']['lights'][0]
    assert light['red_stop']
    assert light['start_delay_s'] is None
    assert not light['pass']
    assert not result['overall']['red_light_ok']


def test_recorded_red_stop_green_departure_can_pass_signal(tmp_path):
    rows = [row(1, 127.3, speed_mps=0), row(1.05, 127.3, speed_mps=0), row(1.1, 128.1)]
    result = write_run(tmp_path, rows, gt=[truth(1, 'RED'), truth(1.05), truth(1.1)])
    assert result['overall']['red_light_ok']
    assert result['overall']['lights'][0]['start_delay_s'] == .05


def test_reset_collision_counter_cannot_hide_collision(tmp_path):
    result = write_run(tmp_path, [row(1, collisions=1), row(1.05, collisions=0)])
    assert result['overall']['collisions'] == 1
    assert not result['overall']['no_collision']


def test_missing_collision_log_cannot_assert_no_collision(tmp_path):
    write_run(tmp_path, [row(1), row(1.05)])
    (tmp_path / 'collisions.json').unlink()
    assert not evaluate_run(tmp_path, ROOT)['overall']['no_collision']


def test_stopped_vehicle_outside_lane_is_counted(tmp_path):
    result = write_run(tmp_path, [row(1, cross_track_m=2, speed_mps=0), row(1.05)])
    assert not result['overall']['lane_ok']


def test_s1_requires_weather_and_camera_usage_records(tmp_path):
    events = [{'event': 'zone_exit', 'zone': 'S1', 'stamp': 1.05}]
    result = write_run(tmp_path, [row(1), row(1.05)], events=events)
    assert not result['zones']['S1']['pass']
    result = write_run(tmp_path, [row(1), row(1.05)], events=events,
                       gt=[truth(1), truth(1.05)],
                       perception=[{'stamp': 1, 'camera_ms': 12, 'lane': {'valid': True}}],
                       planning=[{'stamp': 1, 'path_source': 'fused'}])
    assert result['zones']['S1']['pass']
    assert result['zones']['S1']['camera_used_ratio'] == 1
    assert result['zones']['S1']['camera_ms_mean'] == 12


@pytest.mark.parametrize('has_exit,heading,compensated,expected', [
    (True, 0, True, True), (False, 0, True, False), (True, 31, True, False), (True, 0, False, False)])
def test_s2_dynamic_criteria_and_pending_comparison(tmp_path, has_exit, heading, compensated, expected):
    r = row(1, 220)
    r['yaw'] += math.radians(heading)
    events = [{'event': 'ice_enter', 'stamp': 1}, ice_placed()]
    if has_exit:
        events.append({'event': 'ice_exit', 'stamp': 1.05})
    result = write_run(tmp_path, [r, row(1.05, 221)], events=events,
                       control=[{'stamp': 1, 'slip_state': 'SLIP', 'slip_compensation': compensated}])
    s2 = result['zones']['S2']
    assert s2['pass_dynamic'] is expected
    assert s2['pass'] is expected
    assert not s2['comparison_verified']
    assert len(s2['qualification_pending']) == 2
    assert result['qualification_complete'] is False


def test_ice_friction_must_match_run_snapshot(tmp_path):
    events = [dict(ice_placed(), friction=ICE['friction'] + .01),
              {'event': 'ice_enter', 'stamp': 1}, {'event': 'ice_exit', 'stamp': 1.05}]
    result = write_run(tmp_path, [row(1, 220), row(1.05, 221)], events=events,
                       control=[{'stamp': 1, 'slip_state': 'SLIP', 'slip_compensation': True}])
    assert not result['zones']['S2']['checks']['ice_configuration_recorded']
    assert not result['zones']['S2']['pass']


def test_s2_approach_does_not_complete_s1(tmp_path):
    write_run(tmp_path, [row(1, 150), row(1.05, 190)], zone='S2',
              events=[{'event': 'zone_exit', 'zone': 'S1', 'stamp': 1.05}],
              gt=[truth(1), truth(1.05)], perception=[{'stamp': 1, 'camera_ms': 12}],
              planning=[{'stamp': 1, 'path_source': 'fused'}])
    (tmp_path / 'ready.json').write_text(json.dumps({'start_s': 150, 'director': True}))
    s1 = evaluate_run(tmp_path, ROOT)['zones']['S1']
    assert not s1['pass']
    assert not s1['checks']['zone_started_from_beginning']


def logged_event(sim, event='pedestrian_in_path'):
    director = Director.__new__(Director)
    director.events, director.sim = io.StringIO(), sim
    director._log(event, ego_s=55.)
    return json.loads(director.events.getvalue())


@pytest.mark.parametrize('sim,clock', [(8.1233212744, 8.123321274), (8.1236787258, 8.123678726)])
@pytest.mark.parametrize('offset,expected', [
    (-0.000001, False), (0., True), (0.199999, True), (0.200000003, True),
    (0.200002, False), (0.2003, False), (0.25, False)])
def test_s5_raw_event_and_control_clock(tmp_path, sim, clock, offset, expected):
    event = logged_event(sim)
    assert event['stamp_raw'] == sim and event['stamp'] == round(sim, 3)
    t = event['stamp']
    rows = [row(t), row(t + .25, brake=1)]
    commands = [dict(stamp=clock + offset, brake=1)]
    s5 = write_run(tmp_path, rows, events=[event], control=commands)['zones']['S5']
    assert s5['checks']['max_brake_command_within_0_2s'] is expected
    assert s5['brake_latency_s'] == (round(offset, 4) if expected else None)
    assert s5['applied_brake_latency_s'] == .25


def test_s5_legacy_stamp_cannot_be_corrected_from_nearby_commands(tmp_path):
    events = [dict(event='pedestrian_in_path', stamp=8.123)]
    commands = [dict(stamp=8.123321274, brake=0), dict(stamp=8.323321277, brake=1)]
    s5 = write_run(tmp_path, [row(8.123)], events=events, control=commands)['zones']['S5']
    assert not s5['checks']['max_brake_command_within_0_2s']
    assert s5['brake_latency_s'] is None


def test_s5_continuous_command_uses_raw_entry_and_rejects_inconsistent_stamp(tmp_path):
    event = logged_event(8.1236787258)
    commands = [dict(stamp=t, brake=1) for t in (8.073678726, 8.123678726)]
    rows = [row(8.124)]
    s5 = write_run(tmp_path, rows, events=[event], control=commands)['zones']['S5']
    assert s5['brake_latency_s'] == 0 and s5['continuous_brake_command_start_offset_s'] == -.05
    event['stamp_raw'] = 8.122
    result = write_run(tmp_path, rows, events=[event], control=commands)
    assert not result['pass_all'] and '시각 불일치' in result['error']


def test_other_events_keep_legacy_fields_and_full_time():
    assert logged_event(8.1236787258, 'ice_enter') == {
        'event': 'ice_enter', 'ego_s': 55., 'stamp': 8.124, 'stamp_raw': 8.1236787258}


def pedestrian_run(folder, commands, follower=True, clear=True):
    events = [{'event': 'pedestrian_in_path', 'stamp': 1}]
    if clear:
        events.append({'event': 'pedestrian_clear_path', 'stamp': 2})
    actors = [{'role': 'follower', 'distance_m': 40}] if follower else []
    return write_run(folder, [row(.5, 540, brake=1), row(1, 542),
        row(1.1, 543, brake=1, horn=1, horn_sound=1, hazard_lights=1),
        row(1.2, 544, speed_mps=0, brake=1), row(2.1, 546)],
        events=events, gt=[truth(1, actors=actors)], control=commands)['zones']['S5']


@pytest.mark.parametrize('command_time,brake,expected', [(.5, 1, False), (1.1, .5, False),
                                                        (1.21, 1, False), (1.2, 1, True)])
def test_s5_measures_new_maximum_brake_command(tmp_path, command_time, brake, expected):
    s5 = pedestrian_run(tmp_path, [{'stamp': command_time, 'brake': brake}])
    assert s5['pass'] is expected
    if expected:
        assert s5['brake_latency_s'] == .2
        assert s5['applied_brake_latency_s'] == .1


@pytest.mark.parametrize('follower,clear', [(False, True), (True, False)])
def test_s5_missing_following_or_clearance_evidence_fails(tmp_path, follower, clear):
    assert not pedestrian_run(tmp_path, [{'stamp': 1.1, 'brake': 1}], follower, clear)['pass']


def test_s5_reports_already_active_brake_separately(tmp_path):
    commands = [{'stamp': t, 'brake': 1} for t in (.5, .9, .95, 1.0)]
    s5 = pedestrian_run(tmp_path, commands)
    assert s5['brake_latency_s'] == 0
    assert s5['continuous_brake_command_start_offset_s'] == -.1
    assert not pedestrian_run(tmp_path, commands[:-1])['pass']


@pytest.mark.parametrize('starts, off, missing, expected', [
    ((-.05,), (), (), -.05),                 # 진입 직전부터 이어짐
    ((-.15,), (-.05,), (), -.15),            # 요청이 끊겨도 재생은 계속됨
    ((-.10,), (0,), (), -.10),               # opt_1처럼 진입 틱에 요청이 꺼짐
    ((-.15,), (), (-.05,), -.15),            # 중간 기록 누락
    ((-.05,), (), (0,), -.05),               # 진입 틱 누락
    ((-1.5,), (), (), -1.5),
    ((-1.55,), (), (), None),
    ((0,), (), (), 0.),
    ((.1,), (), (), .1),
    ((8.,), (), (), 8.),
    ((8.05,), (), (), None),
    ((), (), (), None),
    ((-.15, 1.9), (), (), -.15),             # 기존 두 번 울린 기록의 첫 재생
    ((-.10, 1.95), (0,), (), -.10),          # 두 번 중 진입 전 첫 소리를 기록
    ((-1.55, .05), (), (), .05),             # 범위 안의 첫 소리
])
def test_s5_horn_playback_window(tmp_path, starts, off, missing, expected):
    offsets = [i / 20 for i in range(-31, 162)]
    rows = [row(2 + dt, 542, horn=int(dt not in off), horn_sound=int(dt in starts))
            for dt in offsets if dt not in missing]
    s5 = write_run(tmp_path, rows, events=[dict(event='pedestrian_in_path', stamp=2)])['zones']['S5']
    assert s5['checks']['horn_command'] is True
    assert s5['checks']['horn_playback_requested'] is s5['horn_playback_requested'] is (expected is not None)
    assert s5['horn_playback_start_offset_s'] == expected


def test_s5_early_playback_does_not_replace_horn_command(tmp_path):
    rows = [row(.9, 542, horn=1, horn_sound=1), row(1, 542), row(1.05, 543)]
    events = [dict(event='pedestrian_in_path', stamp=1)]
    s5 = write_run(tmp_path, rows, events=events)['zones']['S5']
    assert s5['checks']['horn_playback_requested'] and s5['horn_playback_start_offset_s'] == -.1
    assert not s5['checks']['horn_command'] and not s5['pass']


@pytest.mark.parametrize('status', ['FAILED', 3])
def test_s4_real_sensor_list_and_numeric_status(tmp_path, status):
    rows = [row(1, 705), row(1.1, 705), row(2, 710, speed_mps=0, cross_track_m=-2.5, hazard_lights=1)]
    events = [{'event': 'camera_contamination_start', 'stamp': 1.1, 'ego_s': 705}]
    perception = [dict(stamp=1, sensors=[dict(sensor_name='front_camera', status='OK')]),
                  dict(stamp=1.2, sensors=[dict(sensor_name='front_camera', status=status)])]
    gt = [truth(2)]
    gt[0]['ego']['lane_type'] = 'Shoulder'
    result = write_run(tmp_path, rows, events=events, perception=perception, gt=gt)
    assert result['zones']['S4']['pass']
    assert result['zones']['S4']['camera_failed_after_s'] == .1
    perception[0]['sensors'][0]['status'] = 'FAILED'
    assert not write_run(tmp_path, rows, events=events, perception=perception, gt=gt)['zones']['S4']['pass']


@pytest.mark.parametrize('samples, expected', [
    ([(139.298, 'OK'), (139.348, 'STALE')], True),
    ([(139.298, 1), (139.348, 2)], True),
    ([(139.348, 'OK'), (139.398, 'FAILED')], True),
    ([(139.348, 'OK'), (139.397800632, 'FAILED')], True),
    ([(139.397800632, 'OK')], False),
    ([(139.3979999, 'OK')], False),
    ([(138.898, 'FAILED'), (139.348, 'OK')], False),
    ([(139.248, 3), (139.298, 1), (139.348, 2)], False),
    ([(138.848, 'FAILED'), (138.898, 'OK')], True),
    ([(139.298, 'STALE'), (139.348, 'STALE')], False),
    ([(139.298, 'OK'), (139.348, 'UNKNOWN')], False),
    ([(139.348, 'UNKNOWN'), (139.298, 'OK')], False),
    ([], False),
])
def test_s4_camera_before_contamination(tmp_path, samples, expected):
    t = 139.398
    events = [dict(event='camera_contamination_start', stamp=t, ego_s=705)]
    perception = [dict(stamp=stamp, sensors=[dict(sensor_name='front_camera', status=status)])
                  for stamp, status in samples]
    result = write_run(tmp_path, [row(t, 705)], events=events, perception=perception)
    assert result['zones']['S4']['checks']['healthy_before_contamination'] is expected


def test_abort_prevents_complete_run_even_with_run_end(tmp_path):
    write_run(tmp_path, [row(1), row(1.05)], events=[
        {'event': 'run_end', 'stamp': 1.05, 'reason': 'stopped_after_s4'}])
    result = evaluate_run(tmp_path, ROOT, termination='timeout')
    assert not result['overall']['completed']
    assert not result['pass_all']


def test_signal_uses_exact_stop_line_not_rounded_route_s(tmp_path):
    rows = [row(1, 128), row(1.05, 128.1)]
    result = write_run(tmp_path, rows, gt=[truth(1, 'RED'), truth(1.05, 'RED')])
    signal = result['overall']['lights'][0]
    assert signal['stop_line_route_s'] == pytest.approx(130.5, abs=1e-4)
    assert signal['ran_red']


@pytest.mark.parametrize('lane_type', [None, 'Driving', 'Sidewalk'])
def test_s4_lateral_offset_alone_does_not_prove_shoulder(tmp_path, lane_type):
    gt = truth(2)
    gt['ego']['lane_type'] = lane_type
    rows = [row(1, 705), row(2, 710, speed_mps=0, cross_track_m=-2.5, hazard_lights=1)]
    result = write_run(tmp_path, rows, gt=[gt],
        events=[{'event': 'camera_contamination_start', 'stamp': 1.1, 'ego_s': 705}],
        perception=[{'stamp': 1, 'sensors': {'front_camera': {'status': 'OK'}}},
                    {'stamp': 1.2, 'sensors': {'front_camera': {'status': 'FAILED'}}}])
    assert not result['zones']['S4']['pass']


def test_automatic_pass_is_possible_but_does_not_qualify_project(tmp_path):
    # 합성 기록: 평가기의 각 기록 연결을 검사하며 CARLA 실주행 증거로 사용하지 않는다.
    rows, gt, events = [], [], []
    for i in range(771):
        t, s = round(i * .05, 2), min(i, 710)
        r = row(t, s)
        if i == 127 or i == 557 or i >= 710:
            r['speed_mps'] = 0
        if i == 556:
            r.update(brake=1, horn=1, horn_sound=1, hazard_lights=1)
        if i >= 710:
            r.update(cross_track_m=-2.5, hazard_lights=1)
        rows.append(r)
        g = truth(t, 'RED' if i == 127 else 'GREEN')
        g['traffic_lights'] += [{'opendrive_id': sid, 'state': 'GREEN'} for sid in ('943', '962')]
        g['ego'] = {k: r[k] for k in ('x', 'y', 'yaw')}
        g['ego']['lane_type'] = 'Shoulder' if i >= 710 else 'Driving'
        if 300 <= i <= 306:
            bx, by = 4 - 2 * (i - 300), 5
            yaw = r['yaw']
            g['actors'] = [{'role': 'oncoming', 'x': r['x'] + math.cos(yaw) * bx - math.sin(yaw) * by,
                            'y': r['y'] + math.sin(yaw) * bx + math.cos(yaw) * by, 'yaw': yaw,
                            'size_m': [4, 2, 1.5], 'base_x': bx}]
        if i == 554:
            g['actors'] = [{'role': 'follower', 'distance_m': 40}]
        gt.append(g)
    for zone, s in [('S1', 0), ('S2', 190), ('S3', 268), ('S5', 470), ('S4', 695)]:
        events.append({'event': 'zone_enter', 'zone': zone, 'stamp': s * .05})
    events += [{'event': 'zone_exit', 'zone': 'S1', 'stamp': 9.5},
               ice_placed(),
               {'event': 'ice_enter', 'stamp': 10.7}, {'event': 'ice_exit', 'stamp': 12.6},
               {'event': 'pedestrian_in_path', 'stamp': 27.7},
               {'event': 'pedestrian_clear_path', 'stamp': 28},
               {'event': 'camera_contamination_start', 'stamp': 35.25, 'ego_s': 705},
               {'event': 'run_end', 'stamp': 38.5, 'reason': 'stopped_after_s4'}]
    result = write_run(tmp_path, rows, events=events, gt=gt,
        control=[{'stamp': 11, 'slip_state': 'SLIP', 'slip_compensation': True}, {'stamp': 27.8, 'brake': 1}],
        perception=[{'stamp': 5, 'camera_ms': 12, 'lane': {'valid': True}},
                    {'stamp': 35.2, 'sensors': [{'sensor_name': 'front_camera', 'status': 'OK'}]},
                    {'stamp': 35.3, 'sensors': [{'sensor_name': 'front_camera', 'status': 'FAILED'}]}],
        planning=[{'stamp': 5, 'path_source': 'fused'}])
    assert result['pass_all'] is True, result
    assert result['evaluation_scope'] == 'single_run_automatic'
    assert result['qualification_complete'] is False
    assert len(result['qualification_pending']) == 5


def test_changed_configuration_cannot_be_full_run_evidence(tmp_path):
    write_run(tmp_path, [row(1), row(1.05)])
    manifest = json.loads((tmp_path / 'run_manifest.json').read_text())
    manifest['configuration_unchanged'] = False
    (tmp_path / 'run_manifest.json').write_text(json.dumps(manifest))
    result = evaluate_run(tmp_path, ROOT)
    assert result['overall']['full_run_scope'] is False
    assert result['overall']['configuration_unchanged'] is False
    assert result['pass_all'] is False


@pytest.mark.parametrize('hold', [3, 7, 10])
@pytest.mark.parametrize('go,passed', [(3., True), (3.05, False)])
def test_restart_uses_observed_green_after_random_hold(tmp_path, hold, go, passed):
    rows, gt = [], []
    for tick in range(int(round((hold + go) * 20)) + 1):
        t = tick / 20
        rows.append(row(t, 127.3, speed_mps=0) if t < hold + go else row(t, 128.1))
        gt.append(truth(t, 'RED' if t < hold else 'GREEN'))
    light = write_run(tmp_path, rows, gt=gt)['overall']['lights'][0]
    assert light['start_delay_s'] == go
    assert light['pass'] is passed


def test_background_collision_after_last_telemetry_is_counted(tmp_path):
    from pbb_world.bridge import WorldBridge
    from types import SimpleNamespace as NS
    write_run(tmp_path, [row(1), row(1.05)])
    node = NS(collisions=0, collision_log=[])
    other = NS(id=777, type_id='vehicle.audi.a2', attributes={'role_name': 'background'})
    WorldBridge._on_collision(node, NS(frame=4, timestamp=1.06, other_actor=other))
    assert node.collision_log[0]['other_role'] == 'background'
    (tmp_path / 'collisions.json').write_text(json.dumps(node.collision_log))
    overall = evaluate_run(tmp_path, ROOT)['overall']
    assert overall['collisions'] == 1 and not overall['no_collision']


@pytest.mark.parametrize('light', json.loads((ROOT / 'config/traffic_lights.json').read_text())['lights'])
def test_painted_line_crossing_uses_bumper_and_current_color(tmp_path, light):
    s = light['route_s_stop_line']
    rows = [row(1, s-3.2, speed_mps=0), row(1.05, s-2.5), row(1.10, s-2.4)]
    gt = [truth(r['sim_time']) for r in rows]
    for g, color in zip(gt, ('RED', 'GREEN', 'RED')):
        g['traffic_lights'] = [dict(opendrive_id=light['opendrive_id'], state=color)]
    signal = write_run(tmp_path, rows, gt=gt)['overall']['lights'][0]
    assert signal['opendrive_id'] == light['opendrive_id']
    assert signal['ran_red'] and not signal['pass']
    assert signal['stop_gap_to_line_m'] == pytest.approx(.75, abs=.002)
