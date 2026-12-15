"""Read coherent CARLA actor state after a completed simulation frame."""
import math


def ground_distance(a, b):
    return math.hypot(a.x-b.x, a.y-b.y)


def ground_speed(velocity):
    return math.hypot(velocity.x, velocity.y)


def vehicle_sample(world, vehicle_id, expected_frame=None):
    snapshot = world.get_snapshot()
    if expected_frame is not None and snapshot.frame != expected_frame:
        raise RuntimeError(f'Vehicle state frame mismatch: expected {expected_frame}, got {snapshot.frame}')
    actor = snapshot.find(vehicle_id)
    if actor is None:
        raise RuntimeError('Vehicle is missing from the current simulation snapshot')
    location, velocity = actor.get_transform().location, actor.get_velocity()
    if not all(math.isfinite(value) for value in (
            location.x, location.y, location.z, velocity.x, velocity.y, velocity.z)):
        raise RuntimeError('Non-finite vehicle state')
    return snapshot, actor


def initialize_start_location(world, vehicle_id, spawn_location):
    # Actor.get_location() is cached. A just-spawned actor must appear in a
    # completed frame before its position can be used as a distance reference.
    frame = world.tick(5.0)
    snapshot, actor = vehicle_sample(world, vehicle_id, expected_frame=frame)
    location = actor.get_transform().location
    if math.dist((location.x, location.y, location.z),
                 (spawn_location.x, spawn_location.y, spawn_location.z)) > 2.0:
        raise RuntimeError('Initial vehicle position differs from requested spawn by more than 2 m')
    return location, snapshot.frame
