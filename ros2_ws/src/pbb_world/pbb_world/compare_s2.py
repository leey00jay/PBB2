"""S2 보정 끔/켬 비교. 원본 폴더에는 쓰지 않는다."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from .evaluate import (MAX_SAMPLE_GAP, S2_PENDING, evaluate_run, first, nearest,
                       read_json, read_jsonl, read_rows)

ROOT = Path(__file__).resolve().parents[4]
CONFIGS = {'route.json', 'scenario.json', 'traffic_lights.json', 'sensors.json',
           'planning.json', 'control.json', 'perception.json'}
BAD_DATA = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, StopIteration)


ENTRY_TOL_MPS = 0.5 / 3.6

def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    result = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True)
    require(result.returncode == 0, '로컬 git 기록 확인 실패')
    return result.stdout


def commit_id(folder):
    value = (folder / 'code_commit.txt').read_text().strip()
    require(re.fullmatch('[0-9a-f]{4,40}', value), '잘못된 커밋 번호')
    return git('rev-parse', '--verify', value + '^{commit}').decode().strip()


def code_changes(a, b):
    files = git('diff', '--no-ext-diff', '--no-renames', '--name-only', '-z', a, b, '--')
    paths = [p for p in files.decode().split('\0') if p]
    for p in paths:
        doc = p.endswith('.md') or p == 'docs/reports/알림.log'
        test = re.fullmatch(r'ros2_ws/src/[^/]+/tests?/.+', p)
        require(doc or test, '운영 코드 차이 ' + p)
    return paths


def config_hashes(folder, commit):
    config = folder / 'config'
    files = {f.name for f in config.glob('*.json')}
    require(CONFIGS <= files, '설정 사본 누락')
    hashes = {}
    for name in sorted(files):
        raw = (config / name).read_bytes()
        require(raw == git('show', commit + ':config/' + name), '커밋과 다른 설정 ' + name)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    return hashes


def run_info(folder, enabled):
    manifest = read_json(folder / 'run_manifest.json')
    result = read_json(folder / 'result.json')
    ready = read_json(folder / 'ready.json')
    args = manifest['args']
    require(manifest['configuration_unchanged'] is True and result['args'] == args, '실행 설정 변경')
    expected_off = not enabled
    require(args['zone'] == ready['zone'] == 'S2'
            and args['no_slip_comp'] is expected_off and ready['director'] is True
            and args['nodes'] == 'auto' and not args['map_only'] and not args['no_director'], 'S2 실행 옵션 오류')
    sc = read_json(folder / 'config/scenario.json')
    ice = sc['S2_ice']
    zone = next(z for z in sc['zones'] if z['name'] == 'S2')
    ev = evaluate_run(folder)
    overall, s2 = ev['overall'], ev['zones']['S2']
    require(not ev.get('error') and not ev['evidence_errors'] and overall['telemetry_continuous']
            and overall['groundtruth_complete'] and overall['collision_log_present'], '실행 기록 누락 또는 불연속')
    events = read_jsonl(folder / 'events.jsonl')
    placed = first(events, 'ice_placed')
    require(s2['checks'].get('ice_configuration_recorded') and ice['friction'] > 0
            and sum(e['event'] == 'ice_placed' for e in events) == 1, '마찰 구간 또는 값 불일치')
    enter = first(events, 'ice_enter')
    t = enter['stamp']
    rows = read_rows(folder / 'telemetry.csv')
    entry = nearest(rows, t, 'sim_time')
    # 같은 실행의 두 파일은 각각 0.001m/s와 0.1km/h로 반올림된다.
    # 끔/켬 사이에서는 아래 compare가 양쪽 기록값 모두 정확히 비교한다.
    require(entry and entry['speed_mps'] > 0 and abs(entry['speed_mps'] * 3.6 - enter['speed_kmh']) <= .052
            and zone['s_start'] <= entry['route_s'] < zone['s_end']
            and abs(entry['route_s'] - enter['ego_s']) <= .056, '빙판 진입 기록 불일치')
    gt = nearest(read_jsonl(folder / 'groundtruth.jsonl'), t)
    commands = read_jsonl(folder / 'control.jsonl')
    last = next((e['stamp'] for e in reversed(events) if e['event'] == 'ice_exit'), rows[-1]['sim_time'])
    require(commands and commands[0]['stamp'] <= t + MAX_SAMPLE_GAP
            and commands[-1]['stamp'] >= last - MAX_SAMPLE_GAP
            and any(t <= c['stamp'] <= last for c in commands)
            and all(c.get('slip_compensation') is enabled and c.get('slip_state') for c in commands)
            and all(0 <= b['stamp'] - a['stamp'] <= MAX_SAMPLE_GAP for a, b in zip(commands, commands[1:])
                    if a['stamp'] <= last and b['stamp'] >= t), '보정 명령 또는 빙판 통과 기록 누락')
    end = first(events, 'run_end')
    completed = bool(result['status'] == 'RECORDED' and result['end_reason'] == 'zone_end'
                     and end and end['reason'] == 'zone_end' and end['ego_s'] >= zone['s_end']
                     and any(e['event'] == 'zone_exit' and e['zone'] == 'S2' for e in events)
                     and max(r['route_s'] for r in rows) >= zone['s_end'])
    collisions = max(len(read_json(folder / 'collisions.json')), int(overall['collisions']))
    metrics = dict(run=folder.name, entry_speed_mps=entry['speed_mps'], entry_speed_kmh=enter['speed_kmh'],
                   friction=placed['friction'], ice_s=placed['s'], ice_entries=s2['ice_entries'],
                   max_cross_track_m=s2['max_cross_track_m'], max_heading_error_deg=s2['max_heading_error_deg'],
                   slip_detected_records=s2['slip_detected_records'], collisions=collisions,
                   completed=completed, ice_exit_recorded=s2['checks']['ice_exit_recorded'],
                   pass_dynamic=s2['pass_dynamic'])
    conditions = dict(args={k: v for k, v in args.items() if k not in ('name', 'project_dir', 'no_slip_comp')},
                      map=ready['map'], start_s=ready['start_s'], weather=gt['weather'],
                      vehicle=ready.get('ego_blueprint', 'vehicle.lincoln.mkz_2020'), box=ready.get('ego_box'),
                      marker_count=placed.get('cones'), box_half=placed['box_half'])
    return metrics, conditions


def brake_trial(base, manifest, summary, friction):
    trials = [r for r in summary['results'] if r['kind'] == 'brake' and r['friction'] == friction]
    require(len(trials) == 1, '제동 시험 누락 또는 중복')
    trial = trials[0]
    name = trial['trial_dir']
    require(name in manifest['trials'] and Path(name).name == name and name not in ('', '..'), '시험 폴더 오류')
    meta = read_json(base / name / 'metadata.json')
    errors = []
    rows = read_jsonl(base / name / 'samples.jsonl', errors)
    test = meta['test']
    require(meta['status'] == 'COMPLETED' and meta['kind'] == test['kind'] == 'brake'
            and meta['friction'] == test['friction'] == friction and test['ice_route_s'] == summary['ice_s']
            and meta['sample_loop_end'] == 'stopped' and meta['samples'] == len(rows) and not errors
            and all(meta[k] == manifest[k] for k in ('map', 'weather', 'simulation'))
            and all(b['frame'] == a['frame'] + 1 and 0 < b['t']-a['t'] <= MAX_SAMPLE_GAP
                    for a, b in zip(rows, rows[1:])), '제동 원시 자료 오류 ' + name)
    require(test['friction_box_route_s'] == (None if friction is None else test['comparison_window_s'])
            and bool(test['friction_box_map_xy_yaw_half_extents']) == (friction is not None), '마찰 상자 오류')
    br = [r for r in rows if r['s'] >= test['event_s']]
    require(len(br) > 1 and br[-1]['speed'] < .1 and br[0]['speed'] > 0
            and test['comparison_window_s'][0] <= br[0]['s'] < br[-1]['s'] <= test['comparison_window_s'][1]
            and all(r['control_applied']['brake'] == 1 for r in br[1:]), '최대 제동 자료 오류')
    values = dict(brake_speed_kmh=round(br[0]['speed']*3.6, 1), max_decel_mps2=round(-min(r['ax'] for r in br), 2),
                  mean_decel_mps2=round(br[0]['speed']/(br[-1]['t']-br[0]['t']), 2),
                  stop_distance_m=round(br[-1]['s']-br[0]['s'], 1), stopped=True)
    require(all(trial[k] == meta['summary'][k] == v for k,v in values.items()), '원시 자료와 제동 요약 불일치')
    common = {k: v for k, v in test.items()
              if k not in ('friction', 'friction_box_route_s', 'friction_box_map_xy_yaw_half_extents')}
    return values, common, meta['vehicle']


def physics(path, metrics, conditions, route_hash):
    summary = read_json(path)
    base = Path(summary['data_dir'])
    if not base.is_absolute():
        base = path.parent / base
    manifest = read_json(base / 'manifest.json')
    require(summary['status'] == manifest['status'] == 'COMPLETED' and summary['ice_s'] == metrics['ice_s']
            and manifest['map'].split('/')[-1] == conditions['map']
            and hashlib.sha256((base/'config/route.json').read_bytes()).hexdigest() ==
            manifest['config_sha256']['route.json'] == route_hash, '마찰 실측 경로 또는 상태 불일치')
    dry, dtest, dv = brake_trial(base, manifest, summary, None)
    ice, itest, iv = brake_trial(base, manifest, summary, metrics['friction'])
    require(dtest == itest and dv == iv and dv['blueprint'] == conditions['vehicle'], '제동 시험 조건 불일치')
    require(0 < ice['max_decel_mps2'] < dry['max_decel_mps2'], '최대 감속 감소 미확인')
    return dict(file=str(path), started=manifest['started'], finished=manifest['finished'],
                friction=metrics['friction'], dry=dry, ice=ice)


def compare(off, on, friction):
    result = dict(comparison_verified=False, qualification_pending=list(S2_PENDING), errors=[], runs={})
    conditions, revisions, configs = {}, {}, {}
    for key, folder in [('off', Path(off)), ('on', Path(on))]:
        try:
            result['runs'][key], conditions[key] = run_info(folder, key == 'on')
            revisions[key] = commit_id(folder)
            result['runs'][key]['commit'] = revisions[key]
            configs[key] = config_hashes(folder, revisions[key])
        except BAD_DATA as exc:
            result['errors'].append(f'{key} 기록 확인 실패 ({exc})')
    if len(configs) == 2:
        a, b = result['runs']['off'], result['runs']['on']
        try:
            result['changed_files'] = code_changes(revisions['off'], revisions['on'])
            require(configs['off'] == configs['on'], '설정 사본 불일치')
            require(conditions['off'] == conditions['on'] and a['friction'] == b['friction'], '실행 조건 불일치')
            require(a['completed'] and b['completed'], '구간 종료 증거 없음')
            require(a['ice_exit_recorded'] and b['ice_exit_recorded'], '빙판 이탈 증거 없음')
            # 폐루프 주행이라 진입 속도가 똑같을 수 없다. 0.5km/h 안이면 같은 조건으로 본다.
            require(abs(a['entry_speed_mps'] - b['entry_speed_mps']) <= ENTRY_TOL_MPS,
                    '첫 진입 속도 차이 0.5km/h 초과')
            result['qualification_pending'].remove(S2_PENDING[1])
        except BAD_DATA as exc:
            result['errors'].append(str(exc))
        try:
            require(a['friction'] == b['friction'] and a['ice_s'] == b['ice_s'] and
                    configs['off']['route.json'] == configs['on']['route.json'], '마찰 자료 연결 조건 불일치')
            result['physics'] = physics(Path(friction), b, conditions['on'], configs['on']['route.json'])
            result['qualification_pending'].remove(S2_PENDING[0])
        except BAD_DATA as exc:
            result['errors'].append(f'마찰 실측 확인 실패 ({exc})')
    result['comparison_verified'] = not result['qualification_pending']
    return result


def markdown(result):
    lines = ['## S2 블랙아이스 보정 비교', '', '자료 검증 ' + ('완료' if result['comparison_verified'] else '거부'),
             *['- ' + e for e in result['errors']], '',
             '| 보정 | 진입 속도(m/s) | 최대 중심 오차(m) | 최대 방향 오차(°) | 미끄럼 감지(건) | 충돌 기록(건) | 구간 완주 |',
             '|---|---:|---:|---:|---:|---:|---|']
    for key,label in [('off','끔'),('on','켬')]:
        r = result['runs'].get(key)
        if r:
            lines.append(f"| {label} | {r['entry_speed_mps']:.3f} | {r['max_cross_track_m']:.3f} | "
                         f"{r['max_heading_error_deg']:.2f} | {r['slip_detected_records']} | "
                         f"{r['collisions']} | {'예' if r['completed'] else '아니요'} |")
    lines.append('')
    for key, r in result['runs'].items():
        label = '끔' if key == 'off' else '켬'
        lines.append(f"- {label} {r['run']} ({r.get('commit', '미확인')[:7]})")
    if 'physics' in result:
        p = result['physics']
        lines.extend(['', f"별도 제동 시험에서 최대 감속은 마른 노면 {p['dry']['max_decel_mps2']}m/s², "
                      f"마찰 {p['friction']} 빙판 {p['ice']['max_decel_mps2']}m/s²였다."])
    lines.extend(['', *['- 미확인 ' + s for s in result['qualification_pending']]])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('off', type=Path, help='보정 끔 실행 폴더')
    parser.add_argument('on', type=Path, help='보정 켬 실행 폴더')
    parser.add_argument('--friction', required=True, type=Path, help='마찰 실측 요약 JSON')
    parser.add_argument('--json', action='store_true', help='검증 결과 JSON 출력')
    args = parser.parse_args()
    result = compare(args.off, args.on, args.friction)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) if args.json else markdown(result))
    return 0 if result['comparison_verified'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
