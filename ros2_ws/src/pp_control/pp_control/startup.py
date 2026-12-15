"""Wait for a CARLA server without retaining a failed rpclib connection."""
import json
import socket
import time


def wait_for_server(client_factory, check_processes, host, port, timeout, output,
                    on_progress=None):
    """Check TCP readiness, then create a fresh RPC client for every attempt.

    CARLA 0.9.16 uses rpclib v2.2.1_c5, which connects in its constructor and
    does not reconnect after a refused initial connection. Calling version()
    repeatedly on that same object cannot recover when the server starts later.
    """
    started = time.monotonic()
    deadline, next_report = started + timeout, started + 15
    attempts, last_phase, last_error = 0, 'tcp_wait', 'No connection attempted'
    with (output / 'startup.jsonl').open('w', buffering=1) as log:
        while time.monotonic() < deadline:
            check_processes()
            attempts += 1
            phase, error, version = 'tcp_wait', '', None
            try:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    break
                with socket.create_connection((host, port), timeout=min(1.0, remaining)):
                    pass
                phase = 'rpc_wait'
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Startup deadline reached after TCP connection')
                # Probe needs only one streaming worker, and owns no actors.
                client = client_factory(host, port, 1)
                try:
                    client.set_timeout(min(5.0, remaining))
                    version = client.get_server_version()
                finally:
                    del client
                phase = 'ready'
            except PermissionError:
                # A sandbox restriction is not a temporarily unready server.
                raise
            except (OSError, RuntimeError) as exc:
                error = f'{type(exc).__name__}: {exc}'
            elapsed = time.monotonic()-started
            row = {'attempt': attempts, 'elapsed_s': round(elapsed, 3),
                   'host': host, 'port': port, 'phase': phase, 'error': error}
            if phase == 'ready':
                row['server_version'] = version
            log.write(json.dumps(row) + '\n')
            if phase == 'ready':
                return version
            last_phase, last_error = phase, error
            if time.monotonic() >= next_report:
                remaining = max(0, round(deadline-time.monotonic()))
                detail = 'TCP port not ready' if phase == 'tcp_wait' else 'TCP open; RPC not ready'
                print(f'CARLA: {detail}, port={port}, remaining={remaining}s; {error}', flush=True)
                if on_progress is not None:
                    on_progress()
                next_report = time.monotonic() + 15
            time.sleep(min(0.5, max(0.0, deadline-time.monotonic())))
    raise TimeoutError(f'CARLA startup timed out at {last_phase}: {last_error}; '
                       'see startup.jsonl, carla.log and gpu_status.log')
