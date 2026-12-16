"""실제 동기 호출 없이 호출 시작·반환·오류 기록을 검사한다."""
import csv
from unittest.mock import Mock

import pytest

from pbb_world.sync_log import SyncLog


def test_call_visible_before_return_and_error_preserved(tmp_path):
    log = SyncLog(tmp_path)

    def rows():
        with (tmp_path / 'bridge_sync.csv').open() as f:
            return list(csv.DictReader(f))

    def tick(timeout):
        assert timeout == 10.
        assert rows()[-1]['stage'] == 'begin'
        return 1367

    assert log.call(1343, 'world.tick', '', tick, 10.) == 1367
    failed = Mock(side_effect=TimeoutError('test'))
    with pytest.raises(TimeoutError, match='test'):
        log.call(1343, 'set_path', 100, failed)
    assert [(r['operation'], r['actor_id'], r['stage']) for r in rows()] == [
        ('world.tick', '', 'begin'), ('world.tick', '', 'end'),
        ('set_path', '100', 'begin'), ('set_path', '100', 'error')]
    failed.assert_called_once()
    log.close()


def test_trace_write_failure_does_not_repeat_or_skip_request():
    log = SyncLog(None)
    log.file = Mock()
    log.file.write.side_effect = OSError('test')
    request = Mock(return_value=42)
    assert log.call(1, 'world.tick', '', request) == 42
    request.assert_called_once()
    assert log.file is None
