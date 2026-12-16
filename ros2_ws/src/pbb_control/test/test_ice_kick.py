"""외부 각충격량이 들어온 저마찰 선회와 정상 선회를 구분한다."""
import math

import pytest

from ice_trial import CONFIG, GRIP, L, SlipControl, trial


@pytest.mark.parametrize('inertia', [2800., 3860.])
@pytest.mark.parametrize('delay', [0, 1, 2])
def test_yaw_kick_and_return_to_tracking(inertia, delay):
    slip = SlipControl(**CONFIG['slip'])
    rows = trial(slip, GRIP[.19], cruise=True, delay=delay, kick_s=245.,
                 delta_r=1200/inertia, kick_ticks=3, inertia=inertia, end_s=284.)
    start = next(i for i, row in enumerate(rows) if row['s'] >= 245.)
    after = rows[start:]
    assert after[-1]['s'] >= 284. and after[-1]['slip_state'] == 'NORMAL'
    assert max(r['distance'] for r in rows) <= .7
    assert max(r['heading'] for r in rows) < 30.
    assert max(abs(math.degrees(r['beta_rad'])) for r in after) > 7.
    assert any(r['slip_state'] == 'SLIP' and r['wheel_angle_rad'] < 0 and
               r['counter_steer_rad'] < 0 for r in after[:20])
    assert all(r['brake'] == 0. for r in after)
    assert all(0. < r['gas'] < .44 for r in after[:20])
    # 20Hz, 첫 교란 2초 뒤부터 계속 자세와 요 오차가 작아야 한다.
    assert all(r['heading'] <= 3. and abs(r['beta_rad']) <= .06 and
               abs(r['yaw_error_rad_s']) <= .06 for r in after[40:])
    assert any(r['slip_state'] == 'RECOVER' for r in after)
    for prev, row in zip(after, after[1:]):
        if row['slip_state'] != prev['slip_state']:
            assert abs(row['wheel_angle_rad']-prev['wheel_angle_rad']) <= slip.rate_rad_s*.05
            assert abs(row['gas']-prev['gas']) < .05


def test_kick_after_initial_slip_has_cleared():
    # m6_a의 두 번째 선회 중 상태를 초기값으로만 쓴다.
    entry = (238.52, 89.97, 60.651, 2.54124, 8.34433, .02005, .1878)
    rows = trial(SlipControl(**CONFIG['slip']), GRIP[.19], cruise=True, entry=entry,
                 initial_drive=.317, initial_gas=.444, kick_s=245., kick_ticks=3,
                 delta_r=1200/3860, inertia=3860., end_s=284.)
    i = next(i for i, r in enumerate(rows) if r['s'] >= 245.)
    assert rows[i-1]['slip_state'] == 'NORMAL'
    assert rows[i+1]['slip_state'] == 'SLIP'
    assert rows[i+2]['gas'] < rows[i]['gas']
    assert min(r['wheel_angle_rad'] for r in rows[i:i+20]) < 0.
    assert max(r['distance'] for r in rows) <= .7
    assert all(r['heading'] <= 3. for r in rows[i+40:])
    assert rows[-1]['reason'] == 'tracking'


def sample(slip, i, speed, angle, yaw, beta):
    t = 10.+i*.05
    rear = speed*math.sin(beta)-L*yaw/2
    log = {}
    slip.update(t, speed, beta, yaw, speed*math.tan(angle)/L, angle, speed, log, .4,
                rear_beta=math.atan2(rear, speed*math.cos(beta)), rear_vy=rear,
                sample_times=(t, t), wheelbase=L)
    return log


@pytest.mark.parametrize('sign', [-1, 1])
def test_dry_bend_then_outward_slide(sign):
    slip = SlipControl(**CONFIG['slip'])
    # c40_1의 마른 굽이. 뒤축 횡속도만 보면 문턱 0.18m/s를 넘는다.
    for i in range(40):
        log = sample(slip, i, 12., sign*.049, sign*.204, sign*.007)
        assert abs(log['rear_vy_mps']) > slip.rear_speed_enter
        assert log['slip_state'] == 'NORMAL'
    # 같은 속도에서 실제 과회전과 바깥쪽 밀림이 동반되면 양쪽 모두 잡는다.
    for i in range(40, 45):
        log = sample(slip, i, 12., sign*.049, sign*.46, -sign*.09)
    assert log['slip_state'] == 'SLIP'
    assert log['correction_rad']*sign < -.08
    assert log['steer_rate_limit_rad_s'] == pytest.approx(1.5*slip.rate_rad_s)
    assert slip.previous_angle*sign < 0


def test_slow_tight_turn_with_rolling_rear_axle():
    slip = SlipControl()
    for i in range(10):
        log = sample(slip, i, 3., .23, .22, .116)
        assert log['beta_rad'] > slip.beta_enter and abs(log['rear_beta_rad']) < .02
        assert log['slip_state'] == 'NORMAL'


def test_steering_response_one_tick_behind_while_unwinding():
    slip = SlipControl()
    for i in range(6):
        angle = .12-.02*i
        yaw = 9.*math.tan(angle+.02 if i else angle)/L
        log = sample(slip, i, 9., angle, yaw, math.atan(L*yaw/18.))
        if i:
            assert log['yaw_error_rad_s'] > slip.yaw_enter
        assert log['slip_state'] == 'NORMAL'
