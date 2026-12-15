from copy import deepcopy
import math

import carla
import pytest

from pp_control.longitudinal import SpeedPI
from pp_control.speed_trial import SpeedTrial, TARGET_MPS, straight_opendrive, evaluate_speed_trial
from pp_control.core import compute_control
from test_core import inputs


def test_generated_map_has_a_flat_continuous_900m_driving_route():
    road_map = carla.Map('speed_test', straight_opendrive())
    route = [road_map.get_waypoint_xodr(1, -1, float(s)) for s in range(30, 931, 2)]
    assert all(w is not None for w in route)
    assert all(not w.is_junction and w.lane_width >= 3.5 for w in route)
    assert route[-1].transform.location.x-route[0].transform.location.x == pytest.approx(900)
    assert max(abs(w.transform.rotation.yaw) for w in route) < .01


def test_cruise_timer_resets_when_speed_leaves_band():
    trial = SpeedTrial()
    assert trial.update(0, 0, 900)[0] == 'WARMUP_STOP'
    assert trial.update(2, 0, 900) == ('ACCELERATE_60', TARGET_MPS)
    assert trial.update(10, TARGET_MPS, 800)[0] == 'CRUISE_60'
    assert trial.update(14, TARGET_MPS+1, 750)[0] == 'ACCELERATE_60'
    assert trial.update(15, TARGET_MPS, 730)[0] == 'CRUISE_60'
    assert trial.update(19, TARGET_MPS, 650)[0] == 'CRUISE_60'
    assert trial.update(20.3, TARGET_MPS, 620)[0] == 'PLANNING_DROPOUT'
    assert trial.update(25, 0, 600)[0] == 'PLANNING_DROPOUT'


@pytest.mark.parametrize('now,remaining,phase', [(43, 500, 'TARGET_TIMEOUT'), (10, 99, 'ROUTE_END_STOP')])
def test_failed_attempt_brakes_instead_of_driving_indefinitely(now, remaining, phase):
    trial = SpeedTrial()
    trial.update(0, 0, 900)
    assert trial.update(now, 10, remaining) == (phase, 0.0)
    assert trial.update(now+1, 0, 900) == (phase, 0.0)


def test_pi_reaches_60_against_resistance_and_stops_on_dropout():
    # A simple drag model tests controller/state-machine behavior, not CARLA physics.
    controller, trial = SpeedPI(), SpeedTrial()
    speed, distance, dropped_at = 0.0, 0.0, None
    rows = []
    for index in range(1200):
        now = index*.05
        phase, target = trial.update(now, speed, 900-distance)
        if phase in ('WARMUP_STOP', 'PLANNING_DROPOUT', 'TARGET_TIMEOUT', 'ROUTE_END_STOP'):
            controller.reset()
            throttle, brake = 0.0, 1.0
            reason = 'planning_expired' if phase == 'PLANNING_DROPOUT' else 'planning_stop'
        else:
            throttle, brake = controller.step(target, speed, now)
            reason = 'tracking'
        assert not (throttle > 0 and brake > 0)
        assert 0 <= throttle <= .8 and 0 <= brake <= 1
        speed = max(0.0, speed+(4*throttle-.07*speed-8*brake)*.05)
        distance += speed*.05
        rows.append(dict(sim_time=str(now), phase=phase, speed_mps=str(speed),
            distance_m=str(distance), throttle=str(throttle), brake=str(brake),
            reason=reason, collisions='0', cross_track_m='0'))
        if phase == 'PLANNING_DROPOUT':
            if dropped_at is None:
                dropped_at = now
            if now-dropped_at >= 6:
                break
    checks, metrics = evaluate_speed_trial(rows)
    assert all(checks.values()), checks
    assert 58 <= metrics['cruise_mean_kmh'] <= 62
    assert metrics['final_speed_kmh'] == 0
    assert metrics['whole_test_average_kmh'] < metrics['cruise_mean_kmh']


def test_pi_anti_windup_and_pause_and_reset():
    controller = SpeedPI()
    for index in range(2000):
        controller.step(TARGET_MPS, 0.0, index*.05)
    assert abs(controller.integral) < 8
    before = controller.integral
    result = controller.step(TARGET_MPS, 0.0, 99.95)
    assert controller.integral == before
    assert result[0] <= .8
    controller.reset()
    throttle, brake = controller.step(TARGET_MPS, 18.0, 100)
    assert throttle == 0 and brake > 0


def test_invalid_plan_resets_pi_and_cannot_accelerate_at_60():
    controller = SpeedPI()
    for index in range(100):
        controller.step(TARGET_MPS, 12, index*.05)
    plan, odom = inputs()
    plan.target_speed_mps = float(TARGET_MPS)
    plan.valid = False
    result = compute_control(plan, odom, 10.1, 20, 20, 20.1,
                             max_speed=65/3.6, speed_controller=controller)
    assert result[:3] == (0, 1, 0)
    assert controller.integral == 0 and controller.previous_time is None


def test_new_speed_limit_accepts_60_but_rejects_100_kmh():
    plan, odom = inputs()
    plan.target_speed_mps = float(TARGET_MPS)
    assert compute_control(plan, odom, 10.1, 20, 20, 20.1,
        max_speed=65/3.6, speed_controller=SpeedPI())[3] == 'tracking'
    plan.target_speed_mps = 100/3.6
    assert compute_control(plan, odom, 10.1, 20, 20, 20.1,
        max_speed=65/3.6, speed_controller=SpeedPI())[:3] == (0, 1, 0)


def test_brief_speed_spike_or_old_low_speed_result_cannot_pass():
    rows = [dict(sim_time=str(i*.05), phase='CRUISE_60', speed_mps=str(TARGET_MPS if i == 20 else 1.26),
        distance_m=str(i*.05), throttle='.3', brake='0', reason='tracking', collisions='0', cross_track_m='0')
        for i in range(140)]
    checks, _ = evaluate_speed_trial(rows)
    assert not checks['held_58_to_62_kmh_for_5s']
    assert not checks['planning_dropout_stopped']
    assert not all(evaluate_speed_trial([])[0].values())
