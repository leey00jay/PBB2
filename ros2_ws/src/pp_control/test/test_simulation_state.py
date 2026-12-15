from types import SimpleNamespace as State
from unittest.mock import Mock

import pytest

from pp_control.simulation_state import ground_distance, ground_speed, initialize_start_location, vehicle_sample


def make_world(location):
    actor = Mock()
    actor.get_transform.return_value = State(location=location)
    actor.get_velocity.return_value = State(x=0.0, y=0.0, z=-0.49)
    snapshot = State(frame=101, find=lambda actor_id: actor)
    world = Mock()
    world.tick.return_value = 101
    world.get_snapshot.return_value = snapshot
    return world, actor


def test_spawn_baseline_is_read_only_after_completed_tick():
    location = State(x=144.0, y=5.0, z=0.5)
    world, _ = make_world(location)
    def after_tick():
        world.tick.assert_called_once_with(5.0)
        return State(frame=101, find=lambda actor_id: actor)
    actor = Mock()
    actor.get_transform.return_value = State(location=location)
    actor.get_velocity.return_value = State(x=0.0, y=0.0, z=0.0)
    world.get_snapshot.side_effect = after_tick
    start, frame = initialize_start_location(world, 70, location)
    assert ground_distance(location, start) == 0.0
    assert frame == 101


def test_wrong_origin_is_rejected_instead_of_becoming_distance_baseline():
    world, _ = make_world(State(x=0.0, y=0.0, z=0.0))
    with pytest.raises(RuntimeError, match='differs from requested spawn'):
        initialize_start_location(world, 70, State(x=144.0, y=5.0, z=0.5))


def test_actor_missing_from_snapshot_cannot_start():
    world, _ = make_world(State(x=1.0, y=2.0, z=0.0))
    world.get_snapshot.return_value.find = lambda actor_id: None
    with pytest.raises(RuntimeError, match='missing'):
        initialize_start_location(world, 70, State(x=1.0, y=2.0, z=0.0))


def test_old_snapshot_frame_is_rejected():
    world, _ = make_world(State(x=1.0, y=2.0, z=0.0))
    world.get_snapshot.return_value.frame = 100
    with pytest.raises(RuntimeError, match='frame mismatch'):
        initialize_start_location(world, 70, State(x=1.0, y=2.0, z=0.0))


def test_vertical_settling_is_not_counted_as_road_motion():
    assert ground_speed(State(x=0.0, y=0.0, z=-3.0)) == 0.0
    assert ground_distance(State(x=144.0, y=5.0, z=1.0), State(x=144.0, y=5.0, z=0.1)) == 0.0
    assert ground_speed(State(x=3.0, y=4.0, z=0.0)) == 5.0


def test_invalid_snapshot_coordinates_are_rejected():
    world, _ = make_world(State(x=float('nan'), y=2.0, z=0.0))
    with pytest.raises(RuntimeError, match='Non-finite'):
        vehicle_sample(world, 70)
