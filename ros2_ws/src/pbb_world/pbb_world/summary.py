"""여러 실행 폴더를 읽어 구간별 자동 평가를 마크다운 표로 출력한다."""
import argparse
from pathlib import Path

from .evaluate import ZONES, evaluate_run, read_json

NAMES = {'S1': '우천·야간', 'S2': '블랙아이스', 'S3': '역주행', 'S5': '보행자', 'S4': '카메라 오염'}
STATUS = {'RECORDED': '정상 종료', 'RUN_PASS': '정상 종료', 'TIMEOUT': '시간 초과',
          'ABORTED': '중단', 'INTERRUPTED': '중단', 'ERROR': '실행 오류', 'INVALID_CONFIGURATION': '설정 변경'}


def number(value, unit='', digits=2):
    return f'{value:.{digits}f}{unit}' if isinstance(value, (float, int)) else '미확인'


def yes(value):
    return {True: '예', False: '아니요'}.get(value, '미확인')


def details(zone, data):
    if not data.get('checks'):
        return '구간 기록 부족'

    def fmt(key, unit='', digits=2):
        return number(data.get(key), unit, digits)

    if zone == 'S1':
        ratio = data.get('camera_used_ratio')
        used = number(ratio * 100 if ratio is not None else None, '%', 1)
        return (f"중심 오차 RMS {fmt('rms_cross_track_m','m',3)}, 카메라 반영 {used}, "
                f"평균 처리 {fmt('camera_ms_mean','ms')}")
    if zone == 'S2':
        return (f"최대 중심 오차 {fmt('max_cross_track_m','m',3)}, 최대 방향 오차 "
                f"{fmt('max_heading_error_deg','°')}, 미끄럼 감지 {fmt('slip_detected_records','건',0)}")
    if zone == 'S3':
        return f"최소 차체 간격 {fmt('min_box_gap_m','m',3)}, 복귀 {fmt('return_to_lane_s','초')}"
    if zone == 'S5':
        text = (f"진입 후 최대 제동 명령 {fmt('brake_latency_s','초',4)}, 뒤차 {fmt('follower_distance_m','m')}, "
                f"경적 재생 요청 {yes(data.get('horn_playback_requested'))}, 비상등 {yes(data.get('hazard'))}, "
                f"재출발 {yes(data.get('restarted'))}")
        start = data.get('continuous_brake_command_start_offset_s')
        if start is not None and start < 0:
            text += f', 진입 {abs(start):.3f}초 전부터 제동 중'
        return text
    return (f"고장 감지 {fmt('camera_failed_after_s','초')}, 갓길 정차 {fmt('shoulder_stop_after_s','초')}, "
            f"비상등 {yes(data.get('hazard'))}, 네 모서리 갓길 {yes(data.get('vehicle_fully_on_shoulder'))}, "
            f"차로 침범 {fmt('max_driving_lane_overlap_m','m',3)}, 방향 오차 {fmt('stop_heading_error_deg','°')}")


def summary(folders):
    lines = ['# 주행 결과', '', '| 실행 | 종료 상태 | 구간 | 자동 판정 | 충돌 기록 | 주요 수치 |',
             '|---|---|---|---|---:|---|']
    valid = True
    for folder in folders:
        folder = Path(folder)
        name = folder.name.replace('|', '／').replace('\n', ' ')
        saved = read_json(folder/'result.json')
        if not isinstance(saved, dict) or not isinstance(saved.get('args'), dict):
            lines.append(f'| {name} | 결과 파일 오류 | — | 미확인 | — | — |')
            valid = False
            continue
        status = saved.get('status')
        label = STATUS.get(status, '미확인')
        args = saved['args']
        selected = args.get('zone')
        if selected and selected not in ZONES:
            lines.append(f'| {name} | {label} | 알 수 없는 구간 | 미확인 | — | — |')
            valid = False
            continue
        if not all((folder/'config'/f).is_file() for f in ('scenario.json', 'traffic_lights.json', 'route.json')):
            lines.append(f'| {name} | {label} | {selected or "전체"} | 미확인 | — | 실행 설정 사본 누락 |')
            valid = False
            continue
        ev = evaluate_run(folder)
        overall = ev['overall']
        missing = (ev.get('error') or ev.get('evidence_errors') or not overall.get('configuration_unchanged')
                   or not overall.get('telemetry_continuous') or not overall.get('groundtruth_complete')
                   or not overall.get('collision_log_present') or ev.get('scope') != (selected or 'full'))
        if missing:
            valid = False
        count = '미확인'
        if overall.get('collision_log_present'):
            count = number(max(overall['collisions'], len(read_json(folder/'collisions.json'))), '건', 0)
        ok = status in ('RECORDED', 'RUN_PASS')
        if not selected:
            verdict = '미확인' if missing else ('통과' if ok and ev['pass_all'] else '실패')
            lines.append(f"| {name} | {label} | 전체 | {verdict} | {count} | "
                         f"주행 {number(overall.get('duration_s'),'초')}, 신호 준수 {yes(overall.get('red_light_ok'))} |")
        for z in ZONES:
            if selected and selected != z:
                continue
            data = ev['zones'][z]
            verdict = '통과' if ok and data['pass'] else '실패'
            if missing or not data['checks']:
                verdict = '미확인'
            title = f'{z} {NAMES[z]}'
            if z == 'S2':
                title += ' (보정 끔)' if args.get('no_slip_comp') else ' (보정 켬)'
            lines.append(f'| {name} | {label} | {title} | {verdict} | {count} | {details(z, data)} |')
    lines.extend(['', '실행 당시 설정으로 다시 계산했다. 충돌 기록은 실행 전체의 센서 통지 횟수다.',
                  'S2 보정 끔은 비교용이며 자동 통과에는 보정 켬이 필요하다.',
                  'S4 갓길 정차는 자차 원점 기준이다. 네 모서리와 방향 오차는 참고 수치다.',
                  '최종 합격에는 S2 물리·보정 비교, 같은 설정 3회 연속 통과, 화면과 실제 경적 확인이 필요하다.'])
    return '\n'.join(lines), valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path, help='실행 폴더 하나 이상')
    text, valid = summary(parser.parse_args().folders)
    print(text)
    return 0 if valid else 1


if __name__ == '__main__':
    raise SystemExit(main())
