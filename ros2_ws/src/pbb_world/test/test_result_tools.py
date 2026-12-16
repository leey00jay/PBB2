"""실행 폴더를 고치지 않고 S2 증거와 S4 차체를 검사한다."""
import hashlib
import json
import math
from pathlib import Path

import pytest

from pbb_world import compare_s2 as pair, evaluate
from pbb_world.summary import summary
from test_evaluate import ROOT, ROUTE, ice_placed, row, truth, write_run


def save(path, value):
    path.write_text(json.dumps(value))


def test_s4_body_does_not_replace_origin_check(monkeypatch, tmp_path):
    points = iter([('Shoulder', 'Any'), ('Shoulder', 'Any'), (None, None), ('Driving', 'Driving')])
    monkeypatch.setattr(evaluate, '_lane_at', lambda *a: next(points))
    gt = truth(2)
    gt['ego']['lane_type'] = 'Shoulder'
    result = write_run(tmp_path, [row(1, 705), row(2, 741.93, x=18.369, y=-143.658, yaw=-.0876,
                       speed_mps=0, cross_track_m=-2.704, hazard_lights=1)],
                       events=[dict(event='camera_contamination_start', stamp=1.1, ego_s=705)], gt=[gt],
                       perception=[dict(stamp=1, sensors={'front_camera': 'OK'}),
                                   dict(stamp=1.5, sensors={'front_camera': 'FAILED'})])
    s4 = result['zones']['S4']
    assert s4['pass'] and s4['vehicle_fully_on_shoulder'] is False
    assert s4['stop_box_source'] == 'mkz_2020_estimate'
    assert s4['stop_heading_error_deg'] == pytest.approx(-4.695, abs=.01)
    assert s4['max_driving_lane_overlap_m'] == pytest.approx(.31, abs=.002)
    assert s4['stop_corners']['rear_left']['lateral_m'] == pytest.approx(-1.44, abs=.002)
    assert s4['stop_corners']['rear_right']['lane_type'] is None


def test_s4_uses_box_offset_and_yaw(monkeypatch):
    monkeypatch.setattr(evaluate, '_lane_at', lambda *a: ('Shoulder', 'Any'))
    pose = row(1, 740, yaw=0)
    box = dict(length_m=4., width_m=2., forward_m=.4, left_m=-3., yaw_rad=math.pi/2)
    result = evaluate.shoulder_metrics(pose, {'ego_box': box}, ROUTE)
    corner = result['stop_corners']['front_left']
    assert corner['x'] == pytest.approx(pose['x'] - .6, abs=.0001)
    assert corner['y'] == pytest.approx(pose['y'] - 1, abs=.0001)
    assert result['stop_box_source'] == 'ready.json'
    assert result['vehicle_fully_on_shoulder'] is True


def test_s4_no_map_does_not_assert_clearance(monkeypatch):
    def missing(*a):
        raise OSError('지도 없음')
    monkeypatch.setattr(evaluate, '_lane_at', missing)
    result = evaluate.shoulder_metrics(row(1, 740), {}, ROUTE)
    assert result['vehicle_fully_on_shoulder'] is None
    assert result['max_driving_lane_overlap_m'] is None
    assert result['stop_geometry_error'] == '지도 없음'


def test_s4_offline_map():
    pytest.importorskip('carla')
    from pbb_world.route_build import XODR
    if not Path(XODR).is_file():
        pytest.skip('로컬 지도 없음')
    pose = row(25.18, 741.93, x=18.369, y=-143.658, yaw=-.0876)
    result = evaluate.shoulder_metrics(pose, {}, ROUTE)
    assert result['stop_corners']['front_left']['lane_type'] == 'Shoulder'
    assert result['stop_corners']['rear_left']['lane_type'] == 'Driving'
    assert result['vehicle_fully_on_shoulder'] is False


def test_reentry_includes_second_peak_and_excludes_slip_outside(tmp_path):
    events = [ice_placed(), dict(event='ice_enter', stamp=1), dict(event='ice_exit', stamp=2),
              dict(event='ice_enter', stamp=3), dict(event='ice_exit', stamp=6)]
    rows = [row(1, 220), row(2, 230), row(5, 244, cross_track_m=3), row(6, 252)]
    control = [dict(stamp=t, slip_state='SLIP', slip_compensation=True) for t in (1.5, 2.5, 5)]
    s2 = write_run(tmp_path, rows, events=events, control=control)['zones']['S2']
    assert s2['ice_entries'] == 2 and s2['slip_detected_records'] == 2
    assert s2['max_cross_track_m'] == 3 and not s2['pass']
    s2 = write_run(tmp_path, rows, events=events[:-1], control=control)['zones']['S2']
    assert not s2['checks']['ice_exit_recorded']


def make_run(folder, enabled, speed=8.5):
    events = [ice_placed() | dict(box_half=[18.4, 4.7], cones=0),
              dict(event='ice_enter', stamp=1, ego_s=214, speed_kmh=round(speed*3.6, 1)),
              dict(event='ice_exit', stamp=1.05), dict(event='zone_exit', stamp=1.1, zone='S2'),
              dict(event='run_end', stamp=1.1, reason='zone_end', ego_s=268)]
    times = [1, 1.05, 1.1]
    control = [dict(stamp=t, slip_state='SLIP', slip_compensation=enabled) for t in times]
    write_run(folder, [row(1, 214, speed_mps=speed), row(1.05, 252), row(1.1, 268)],
              events=events, gt=[truth(t) for t in times], control=control, zone='S2')
    for name in pair.CONFIGS:
        (folder/'config'/name).write_bytes((ROOT/'config'/name).read_bytes())
    args = dict(zone='S2', no_slip_comp=not enabled, map_only=False, no_director=False, nodes='auto')
    save(folder/'run_manifest.json', dict(args=args, configuration_unchanged=True))
    save(folder/'result.json', dict(args=args, status='RECORDED', end_reason='zone_end'))
    save(folder/'ready.json', dict(map='Town10HD', zone='S2', start_s=150, director=True))
    (folder/'code_commit.txt').write_text('aaaaaaa' if enabled else 'bbbbbbb')


def make_friction(folder):
    base = folder/'raw'
    (base/'config').mkdir(parents=True)
    route = (ROOT/'config/route.json').read_bytes()
    (base/'config/route.json').write_bytes(route)
    common = dict(map='Town10HD', weather={}, simulation={}, status='COMPLETED')
    manifest = dict(**common, trials=['dry','ice'], started='start', finished='end',
                    config_sha256={'route.json': hashlib.sha256(route).hexdigest()})
    save(base/'manifest.json', manifest)
    summary = dict(data_dir='raw', status='COMPLETED', ice_s=[214,252], results=[])
    for name, fr, peak in [('dry', None, 10), ('ice', ice_placed()['friction'], 2)]:
        d = base/name
        d.mkdir()
        trial = dict(kind='brake', friction=fr, brake_speed_kmh=3.6, max_decel_mps2=peak,
                     mean_decel_mps2=20, stop_distance_m=.1, stopped=True, trial_dir=name)
        summary['results'].append(trial)
        test = dict(kind='brake', friction=fr, event_s=305, ice_route_s=summary['ice_s'],
                    comparison_window_s=[300,345], friction_box_route_s=[300,345] if fr else None,
                    friction_box_map_xy_yaw_half_extents=[1,2,3,4,5] if fr else None)
        save(d/'metadata.json', dict(**common, test=test, summary=trial, samples=2, kind='brake',
                                     friction=fr, vehicle={'blueprint': 'vehicle.lincoln.mkz_2020'},
                                     sample_loop_end='stopped'))
        rows = [dict(frame=1,t=0,s=305,speed=1,ax=0),
                dict(frame=2,t=.05,s=305.1,speed=0,ax=-peak,control_applied={'brake':1})]
        (d/'samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    save(folder/'friction.json', summary)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    def git(*args):
        if args[0] == 'rev-parse':
            return args[-1][:7].encode()
        if args[0] == 'show':
            return (ROOT/args[-1].split(':')[1]).read_bytes()
        assert args[0] == 'diff'
        return b'docs/a.md\0ros2_ws/src/pbb_control/test/test_a.py\0'
    monkeypatch.setattr(pair, 'git', git)
    off, on = tmp_path/'off', tmp_path/'on'
    make_run(off, False)
    make_run(on, True)
    make_friction(tmp_path)
    return off, on, tmp_path/'friction.json'


def test_pair_verified_without_editing_recordings(inputs):
    off, on, friction = inputs
    before = {p:p.read_bytes() for p in off.parent.rglob('*') if p.is_file()}
    result = pair.compare(*inputs)
    assert result['comparison_verified'] and result['qualification_pending'] == []
    assert len(result['changed_files']) == 2
    assert result['physics']['ice']['max_decel_mps2'] == 2
    assert '구간 완주' in pair.markdown(result)
    text, valid = summary([off,on])
    assert valid and '보정 끔) | 실패' in text and '보정 켬) | 통과' in text
    assert before == {p:p.read_bytes() for p in off.parent.rglob('*') if p.is_file()}


@pytest.mark.parametrize('problem', ['speed','config','friction','commit','missing_control','wrong_switch'])
def test_reject_unmatched_runs(problem, inputs):
    off,on,_ = inputs
    if problem == 'speed':
        make_run(on, True, speed=8.7)  # 0.72km/h 차이: 허용 0.5km/h 초과
    if problem == 'config':
        (on/'config/control.json').write_text('{}')
    if problem == 'friction':
        path = on/'events.jsonl'
        rows = evaluate.read_jsonl(path)
        rows[0]['friction'] += .01
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    if problem == 'commit':
        (off/'code_commit.txt').unlink()
    if problem == 'missing_control':
        (off/'control.jsonl').write_text('')
    if problem == 'wrong_switch':
        make_run(off, True)
    result = pair.compare(*inputs)
    assert not result['comparison_verified'] and pair.S2_PENDING[1] in result['qualification_pending']
    assert result['errors']


def test_reject_runtime_code_difference(monkeypatch):
    monkeypatch.setattr(pair, 'git', lambda *args: b'ros2_ws/src/pbb_control/pbb_control/control_node.py\0')
    with pytest.raises(ValueError, match='운영 코드'):
        pair.code_changes('aaaaaaa','bbbbbbb')


def test_reject_physics_without_raw_samples(inputs):
    (inputs[2].parent/'raw/ice/samples.jsonl').unlink()
    result = pair.compare(*inputs)
    assert not result['comparison_verified']
    assert result['qualification_pending'] == [pair.S2_PENDING[0]]


def test_reject_inconsistent_physics(inputs):
    path = inputs[2]
    data = evaluate.read_json(path)
    data['results'][1]['max_decel_mps2'] = .01
    save(path, data)
    result = pair.compare(*inputs)
    assert not result['comparison_verified']
    assert '원시 자료와 제동 요약 불일치' in result['errors'][0]


def test_summary_does_not_fall_back_to_current_settings(inputs):
    off, _, _ = inputs
    (off/'config/route.json').unlink()
    text, valid = summary([off])
    assert not valid and '설정 사본 누락' in text and '미확인' in text


def test_summary_keeps_missing_and_timeout_separate(inputs):
    off, on, _ = inputs
    saved = evaluate.read_json(on/'result.json')
    save(on/'result.json', saved | dict(status='TIMEOUT'))
    text, valid = summary([on, off/'missing'])
    assert not valid and '시간 초과' in text and '결과 파일 오류' in text
    assert '| 통과 |' not in text


def test_accept_small_entry_speed_difference(inputs):
    # 폐루프 주행의 진입 속도 차이 0.36km/h는 같은 조건으로 본다(허용 0.5km/h).
    off, on, _ = inputs
    make_run(on, True, speed=8.6)
    result = pair.compare(*inputs)
    assert '첫 진입 속도 차이 0.5km/h 초과' not in result['errors']
