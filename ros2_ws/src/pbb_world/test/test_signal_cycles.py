"""실제 신호 그룹 구성과 모의 신호등으로 시드와 시계 검사."""
import json
import random
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from pbb_world.redlight import FirstRedLight, SignalCycles

ROOT = Path(__file__).resolve().parents[4]


class Light:
    def __init__(self, oid, group):
        self.id = int(oid)
        self.group = group
        self.state = None

    def get_opendrive_id(self):
        return str(self.id)

    def get_pole_index(self):
        return self.group.index(self)

    def get_group_traffic_lights(self):
        return self.group

    def set_state(self, state):
        self.state = str(state)

    def get_green_time(self):
        return 10.

    def get_yellow_time(self):
        return 3.

    def get_red_time(self):
        return 2.


def make_cycles(seed, reverse=False):
    lights, freeze = [], []
    for entry in json.loads((ROOT / 'config/traffic_lights.json').read_text())['lights']:
        group = []
        for oid in entry['group_opendrive_ids']:
            group.append(Light(oid, group))
        lights.extend(group)
    if reverse:
        lights.reverse()
    world = NS(get_actors=lambda: NS(filter=lambda _: lights), freeze_all_traffic_lights=freeze.append)
    first = FirstRedLight(world, '958', 123, 70, max_red_s=22, hold_s=10, managed=True)
    return SignalCycles(world, random.Random(seed), first), lights, freeze


def test_seed_and_cycles_are_independent_of_actor_listing():
    pytest.importorskip('carla')
    cycles, lights, freeze = make_cycles(17)
    assert cycles.initial == make_cycles(17, True)[0].initial
    other = make_cycles(18)[0]
    for a, b in zip(cycles.initial, other.initial):
        assert a['cycle_s'] == 45 and 0 < a['remaining_s'] <= 10
        if '958' not in a['ids']:
            assert a['offset_s'] != b['offset_s']
    counts = {tl.id: [] for tl in lights}
    for step in range(901):
        cycles.update(12.5 + step * .05)
        for tl in lights:
            assert sum(member.state != 'Red' for member in tl.group) <= 1
            counts[tl.id].append(tl.state)
    for states in counts.values():
        assert states[0] == states[-1]
        assert [states[:-1].count(color) for color in ('Green', 'Yellow', 'Red')] == [200, 60, 640]
    cycles.release()
    assert freeze == [True, False]


def test_first_hold_does_not_pause_other_intersections():
    pytest.importorskip('carla')
    cycles, lights, _ = make_cycles(99)
    cycles.update(0)
    assert cycles.first.update(0, 70, 5)[0]['stopped_hold_s'] == 10
    assert not cycles.first.update(13, 120, 0)
    assert not cycles.first.update(22.95, 120, 0)
    colors = []
    for i in range(460):
        cycles.update(i * .05)
        colors.append(tuple(tl.state for tl in lights if tl.id <= 945))
        assert all(tl.state == 'Red' for tl in cycles.first.light.group)
    assert len(set(colors)) > 1
    assert cycles.first.update(23, 120, 0)[0]['trigger'] == 'stopped_hold'
    cycles.update(24)
    assert cycles.first.light.state == 'Green'
    cycles.first.update(35, 170, 5)
    cycles.update(35)
    assert cycles.first.light.state == 'Yellow'
    cycles.update(38)
    assert cycles.first.light.state == 'Red'


def test_first_red_uses_front_corner_before_center():
    pytest.importorskip('carla')
    cycles, _, _ = make_cycles(123)
    red = cycles.first
    red.update(0, 71, 5)
    assert red.update(1, 120.4, 5, .01) == []
    green = red.update(1.05, 120.5, 5, -.01)[0]
    assert green['ran_red'] and green['trigger'] == 'crossed_stop_line'


def test_frozen_first_group_no_repeated_light_commands(monkeypatch):
    pytest.importorskip('carla')
    cycles, _, _ = make_cycles(123)
    cycles.update(0)
    light = cycles.first.light
    calls = []
    original = light.set_state

    def record(color):
        calls.append(str(color))
        original(color)

    monkeypatch.setattr(light, 'set_state', record)
    cycles.first.update(0, 70, 5)
    for tick in range(1, 1001):
        cycles.update(tick * .05)
        cycles.first.update(tick * .05, 120, 0)
    assert calls == ['Red', 'Green']
    assert light.state == 'Green'
