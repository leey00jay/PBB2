"""20Hz 합성 입력. 실제 노드와 제어 없이 간단한 자전거 운동학으로 진행한다."""
import json
import math
import os
from pathlib import Path

import pytest

from pbb_planning.hdmap import load_route
from pbb_planning.planner import Mode, Planner, Pose
from pbb_planning.route import Signal
from samples import obstacle, perception, straight

DT = .05


class Run:
    def __init__(self, name, speed=8.):
        self.name = name
        self.planner = Planner(straight(length=200), 30)
        self.rows = []
        self.x, self.y, self.yaw, self.speed = 10., 0., 0., speed

    def box(self, x, y, vx=0., vy=0., yaw=0., **kwargs):
        # 지도상의 합성 물체 -> 그 시각의 라이다 출력
        c, a = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = x-self.x, y-self.y
        item = obstacle(dx*c+dy*a, dy*c-dx*a, vx*c+vy*a, vy*c-vx*a, **kwargs)
        item.pose.orientation.z = math.sin((yaw-self.yaw)/2)
        item.pose.orientation.w = math.cos((yaw-self.yaw)/2)
        return item

    def tick(self, *, odom=True, sensing=True, **inputs):
        t = len(self.rows)*DT
        if odom:
            self.planner.on_pose(Pose(t, self.x, self.y, self.yaw, self.speed))
        if sensing:
            self.planner.on_perception(perception(t, **inputs))
        p = self.planner.step(t)
        assert 0 <= p.speed <= 30/3.6
        assert all(0 < math.dist(a, b) <= 1.00000001 for a, b in zip(p.path, p.path[1:]))
        if p.speed:
            assert math.dist(p.path[0][:2], (self.x, self.y)) <= 1.
            route = self.planner.route
            end, _ = route.project(*p.path[-1][:2], self.planner.s, ahead=60.)
            assert end >= min(route.length, self.planner.s+max(30., 3*self.speed))-.01
        self.rows.append(dict(t=round(t, 2), x=self.x, y=self.y, speed=self.speed,
                              reason=p.reason, mode=p.mode.name, target=p.speed, stop=p.stop,
                              horn=p.horn, hazards=p.hazards, emergency=p.emergency,
                              turn_signal=p.turn_signal, source=p.source, path=p.path))
        self.move(p)
        return p

    def move(self, plan):
        # 뒤축 앞보기 점을 향하는 원의 곡률로 1틱 적분
        c, a = math.cos(self.yaw), math.sin(self.yaw)
        curvature = 0.
        for x, y, _ in plan.path:
            dx, dy = x-self.x+1.43*c, y-self.y+1.43*a
            if math.hypot(dx, dy) >= 3+.5*self.speed and dx*c+dy*a > 0:
                curvature = 2*(dy*c-dx*a)/(dx*dx+dy*dy)
                break
        delta = max(-(8. if plan.emergency else 3.)*DT, min(2.*DT, plan.speed-self.speed))
        ds = (self.speed+.5*delta)*DT
        self.x += ds*(c-1.43*a*curvature)
        self.y += ds*(a+1.43*c*curvature)
        self.yaw += ds*curvature
        self.speed += delta

    def report(self):
        if os.getenv('PLANNING_TRACE_DIR'):
            folder = Path(os.environ['PLANNING_TRACE_DIR'])
            folder.mkdir(exist_ok=True, parents=True)
            with (folder/(self.name+'.jsonl')).open('w') as f:
                for row in self.rows:
                    f.write(json.dumps(row, allow_nan=False)+'\n')
        last = None
        for row in self.rows:
            state = (row['reason'], row['source'], row['target'] == 0., row['horn'])
            if state != last:
                path = row['path']
                print(self.name, row['t'], row['reason'], row['source'], round(row['target']*3.6, 2),
                      len(path), round(row['x'], 2), round(row['y'], 2), row['stop'],
                      'horn' if row['horn'] else '', 'hazard' if row['hazards'] else '')
                last = state


def test_red_then_green():
    run = Run('signal')
    run.planner.route.signals = [Signal('1', 40., (40., 0., 0.))]
    for i in range(200):
        run.tick(color=1 if i < 150 else 3)
    run.report()
    assert 36.5 <= run.rows[149]['x'] <= 37. and run.rows[149]['speed'] == 0.
    assert all(r['stop'] == (40., 0., 0.) for r in run.rows[:150])
    assert run.rows[150]['reason'] == 'FOLLOW' and run.x > 40.


def test_pass():
    run = Run('oncoming', speed=5.4)
    # 옛 주차열의 저속 진입 조건을 시험 입력에서 명시한다.
    run.planner = Planner(straight(length=200), 20)
    parked = [(x, 3.5) for x in range(5, 75, 7)] + [(x, -2.9) for x in (2, 9, 45, 52, 59)]
    for i in range(400):
        objects = [run.box(x, y, track=j+5) for j, (x, y) in enumerate(parked)]
        if i >= 10:
            objects.append(run.box(70.-5*i*DT, 0., vx=-5.))
        run.tick(objects=objects, confidence=.25)  # 주차열 사이 지도 경로 복귀
    run.report()
    reasons = [r['reason'] for r in run.rows]
    expected = ['FOLLOW', 'ONCOMING_YIELD', 'ONCOMING_AVOID', 'WAIT_PASS',
                'RETURN_PREP', 'RETURN_SIGNAL', 'RETURN_LANE']
    assert [reasons.index(k) for k in expected] == sorted(reasons.index(k) for k in expected)
    assert not any(r['emergency'] for r in run.rows)
    alongside = [r for r in run.rows if abs(70.-5*r['t']-r['x']) <= 5.]
    assert alongside and all(r['y'] <= -2.5 and r['speed'] == 0. for r in alongside)
    assert abs(run.y) < .25 and run.speed > 4.
    assert run.rows[reasons.index('RETURN_LANE')]['t'] > alongside[-1]['t']
    # 예고 대기만큼 늘린 관찰 구간에서 정렬 후 실제 추종을 재개한 시각을 잰다.
    returned = next(r for r in run.rows if r['t'] > alongside[-1]['t']
                    and r['reason'] == 'FOLLOW' and abs(r['y']) < .25 and r['speed'] > 1.)
    assert returned['t']-alongside[-1]['t'] < 10.


def test_pedestrian():
    run = Run('pedestrian')
    for i in range(110):
        objects = [run.box(run.x-14., 0., track=2)]
        if 10 <= i < 40:
            objects.append(run.box(22., -.9+1.8*(i-10)*DT, vy=1.8, kind=2))
        run.tick(objects=objects)
    run.report()
    first = run.rows[10]
    assert first['emergency'] and first['horn'] and first['hazards']
    assert run.rows[39]['x']+2.5 < 21.7 and run.rows[39]['speed'] == 0.
    clear = next(r for r in run.rows[10:] if not r['horn'])
    resume = next(r for r in run.rows[10:] if not r['emergency'])
    assert resume['t']-clear['t'] == pytest.approx(1.5)
    assert run.speed > 3.


def test_failed_then_recovers():
    run = Run('failed')
    for i in range(240):
        run.tick(camera=3 if 10 <= i < 35 else 1,
                 objects=[run.box(21., -2.7)])
    run.report()
    assert all(r['source'] == 'map' and r['hazards'] for r in run.rows[10:])
    assert all(r['mode'] == 'MINIMAL_RISK_STOP' for r in run.rows[10:])
    assert run.y <= -2.5 and run.x > 26. and run.speed == 0.
    assert run.rows[-1]['x'] == run.rows[-40]['x']


def test_weak_lost_then_good():
    run = Run('weak')
    for i in range(80):
        run.tick(confidence=.25 if 10 <= i < 40 else .85, lane_valid=not 40 <= i < 65)
    run.report()
    assert all(r['source'] == 'map' and r['target'] == 30/3.6 for r in run.rows[10:61])
    assert all(r['reason'] == 'LANE_LOST' and r['target'] == 20/3.6 for r in run.rows[61:71])
    assert run.rows[71]['reason'] == 'FOLLOW' and run.rows[71]['source'] == 'fused'


@pytest.mark.parametrize('field', ['sensing', 'odom'])
def test_dropout(field):
    run = Run(field, speed=0.)
    for i in range(80):
        run.tick(**{field: i < 10 or i >= 50})
    run.report()
    assert run.rows[18]['target'] > 0.
    assert all(r['mode'] == 'STOP' and r['hazards'] for r in run.rows[19:50])
    assert run.rows[49]['speed'] == 0. and run.rows[50]['target'] > 0.


def test_still_occupied_after_braking():
    run = Run('occupied')
    for i in range(130):
        objects = [run.box(22., 0., kind=2)] if i < 90 else []
        run.tick(objects=objects)
    run.report()
    assert all(r['emergency'] for r in run.rows[:120])
    assert run.rows[119]['speed'] == 0. and run.rows[120]['target'] > 0.


def test_low_speed_parked_layout():
    # 12/15 20:32 world 배치. 직선을 펼쳐 x를 지도 진행 거리로 둔다.
    run = Run('world_s3', speed=15/3.6)
    run.planner = Planner(straight(length=450), 20)
    run.x = 289.
    gap, incoming_speed = 75., 15/3.6
    free = (300., 342.)
    parked = [(x, 3.5) for x in range(272, 353, 8)]
    parked += [(x, -2.75) for x in (272, 279, 286, 294, 348, 354)]
    alongside = []
    for i in range(440):
        other_x = 289.+gap-incoming_speed*i*DT
        objects = [run.box(x, y, track=j+2) for j, (x, y) in enumerate(parked)]
        objects.append(run.box(other_x, 0., vx=-incoming_speed))
        if abs(run.x-other_x) <= 5:
            alongside.append((i*DT, run.x, run.y, run.speed))
        run.tick(objects=objects, confidence=.25)  # 주차열 사이 지도 경로 복귀
    run.report()
    assert not any(r['emergency'] for r in run.rows)
    for row in run.rows:
        returning = row['reason'] in ('RETURN_SIGNAL', 'RETURN_LANE')
        assert row['hazards'] == (row['mode'] in ('YIELD', 'AVOID') and not returning
                                  and row['reason'] != 'RETURN_PREP')
        assert row['turn_signal'] == int(returning)
    assert all(r['mode'] not in ('YIELD', 'AVOID') for r in run.rows[:2])
    assert run.rows[2]['reason'] == 'ONCOMING_YIELD'
    assert run.rows[5]['reason'] == 'ONCOMING_AVOID'
    assert alongside and all(free[0] < x < free[1] and y <= -2.5 and v == 0
                             for _, x, y, v in alongside)
    returned = next(r for r in run.rows if r['t'] > alongside[-1][0] and abs(r['y']) < .4)
    assert returned['t'] - alongside[-1][0] <= 10.
    assert abs(run.y) < .25 and run.speed > 4.


@pytest.fixture(scope='module')
def town():
    config = Path(__file__).resolve().parents[4]/'config'
    return load_route(config, json.loads((config/'planning.json').read_text())['xodr'])


class TownRun(Run):
    def __init__(self, name, route, start):
        super().__init__(name, speed=30/3.6)
        self.planner = Planner(route, 30)
        self.route = route
        self.x, self.y, _ = route.point(start)
        self.yaw = math.atan2(*route.tangent[route.index(start)][::-1])

    def road_box(self, s, d, vs=0., vd=0., **kwargs):
        x, y, _ = self.route.point(s, d)
        tx, ty = self.route.tangent[self.route.index(s)]
        return self.box(x, y, vs*tx+vd*ty, vs*ty-vd*tx, math.atan2(ty, tx), **kwargs)

    def position(self):
        return self.route.project(self.x, self.y, self.planner.s, yaw=self.yaw)


@pytest.mark.parametrize('tracked', [False, True])
def test_world_s5_layout(town, tracked):
    # 연출기와 같은 출발 거리. 가림 뒤 첫 관측(속도 미정)과 미리 추적한 횡단을 나눠 본다.
    run = TownRun('town_s5_'+str(tracked), town, 520.)
    van, cross, walk, rear = 552., 557., 2., 40.
    edge = town.road(cross).width/2
    start = seen = entered = cleared = None
    for i in range(260):
        s, d = run.position()
        v = max(run.speed, 1.)
        if start is None and cross-s-2.4 <= .4*v + v*v/(2*5.) + 6. + v*1.3/walk:
            start = i
        elapsed = 0. if start is None else (i-start)*DT
        lateral = edge+1.3-walk*min(elapsed, 9.)
        if entered is None and abs(lateral) < edge+.3:
            entered = i
        if cleared is None and lateral < -edge-.3:
            cleared = i
        parked = run.road_box(van, town.road(van).width/2+1.15, track=2)
        parked.size_m.x, parked.size_m.y = 6., 2.  # 밴 관측 크기 가정
        objects = [parked, run.road_box(s-rear, 0., run.speed, track=3)]
        if tracked or entered is not None:
            if seen is None:
                seen = i
            vd = -walk if 0. < elapsed <= 9. else 0.
            objects.append(run.road_box(cross, lateral, vd=vd, kind=2, valid=i-seen >= 2))
        run.tick(objects=objects, confidence=.25)
        run.rows[-1].update(s=s, d=d, pedestrian_d=lateral)
    run.report()
    rows = run.rows
    first = next(i for i, r in enumerate(rows) if r['emergency'])
    expected = start+1 if tracked else seen
    print(run.name, 'start/first risk/in lane/brake/clear', start, expected, entered, first, cleared,
          'latency', (first-entered)*DT, 's', rows[first]['s'])
    assert first == expected
    assert all(rows[i]['horn'] and rows[i]['hazards'] and rows[i]['emergency']
               and rows[i]['target'] == 0. for i in (first, entered))
    assert any(r['speed'] == 0. for r in rows[first:cleared+1])
    assert max(r['s'] for r in rows[:cleared])+2.5 < cross-.3
    free = next(i for i in range(first, len(rows)) if not rows[i]['horn'])
    restart = next(i for i in range(first, len(rows)) if not rows[i]['emergency'])
    assert restart > cleared and (restart-free)*DT == pytest.approx(1.5)
    assert rows[restart]['target'] == 30/3.6 and rows[-1]['s'] > cross+5.


@pytest.mark.parametrize('delay', [14, 30])
def test_world_s4_layout(town, delay):
    run = TownRun('town_s4_'+str(delay), town, 695.)
    trigger, space = 705., (735., 770.)
    contaminated = None
    for i in range(360):
        s, d = run.position()
        if contaminated is None and s >= trigger:
            contaminated = i
        failed = contaminated is not None and i >= contaminated+delay
        run.tick(camera=3 if failed else 1, lane_valid=contaminated is None)
        run.rows[-1].update(s=s, d=d)
    run.report()
    rows = run.rows[contaminated+delay:]
    assert rows[0]['target'] == 15/3.6 and rows[0]['reason'] == 'CAMERA_FAILED_PULL_OVER'
    assert all(r['hazards'] and r['source'] == 'map' and r['mode'] == 'MINIMAL_RISK_STOP'
               and r['stop'] == rows[0]['stop'] for r in rows)
    stopped = next(r for r in rows if r['speed'] == 0.)
    print(run.name, 'FAILED s', rows[0]['s'], 'stopped s/d', stopped['s'], stopped['d'],
          'from contamination', stopped['t']-contaminated*DT)
    assert stopped['t']-contaminated*DT <= 30.
    assert space[0] <= stopped['s'] <= space[1]
    road = town.road(stopped['s'])
    assert road.width/2 < stopped['d'] < road.width/2+road.shoulder
    assert abs(math.degrees(run.planner.route_heading_error())) <= 2.
    c, a = math.cos(run.yaw), math.sin(run.yaw)
    for dx in (-2.445, 2.445):
        for dy in (-1.08, 1.08):
            u, d = town.project(run.x+dx*c-dy*a, run.y+dx*a+dy*c, stopped['s'])
            r = town.road(u)
            assert r.width/2 <= d <= r.width/2+r.shoulder
    assert all(r['speed'] == r['target'] == 0. and r['s'] == stopped['s'] for r in rows[-40:])


def test_world_s4_late_obstacle(town):
    # 실제 고장 판정 위치 부근에서 시작. 두 스캔만 보였던 물체를 끝까지 남겨 검증한다.
    run = TownRun('town_s4_blocked', town, 716.75)
    for i in range(250):
        s, d = run.position()
        objects = []
        if s >= 727.2:
            item = run.road_box(752.42, 4.08, kind=0)
            item.size_m.x, item.size_m.y = .23, 1.34
            objects.append(item)
        run.tick(camera=3, objects=objects)
        run.rows[-1].update(s=s, d=d)
    run.report()
    rows = run.rows
    old = rows[0]['stop']
    change = next(r for r in rows if r['stop'] != old)
    assert change['s'] >= 727.2 and change['d'] < .4
    assert all(r['mode'] == 'MINIMAL_RISK_STOP' and r['hazards'] for r in rows)
    stopped = next(r for r in rows if r['speed'] == 0.)
    assert stopped['t']+1.35 <= 30. and 735. <= stopped['s'] < 752.42-2.9-.115
    assert 1.75 < stopped['d'] < 3.75
    assert rows[-1]['speed'] == 0. and rows[-1]['s'] == stopped['s']
    print(run.name, 'switch', change['s'], 'stop', stopped['s'], stopped['d'], stopped['t'])
