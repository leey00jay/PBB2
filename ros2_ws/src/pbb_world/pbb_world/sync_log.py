"""C++에서 프로세스가 끝나도 마지막 틱과 TM 요청의 시작·반환을 남긴다."""
import time


class SyncLog:
    def __init__(self, folder):
        self.file = None
        if folder is not None:
            self.file = (folder / 'bridge_sync.csv').open('w', buffering=1)
            self.file.write('wall_time,tick,operation,actor_id,stage\n')

    def mark(self, tick, operation, actor_id, stage):
        if self.file is None:
            return
        try:
            self.file.write(f'{time.monotonic():.6f},{tick},{operation},{actor_id},{stage}\n')
        except OSError as exc:
            print(f'동기 호출 기록 중단: {exc}', flush=True)
            self.close()

    def call(self, tick, operation, actor_id, function, *args):
        if self.file is None:
            return function(*args)
        self.mark(tick, operation, actor_id, 'begin')
        try:
            result = function(*args)
        except BaseException:
            self.mark(tick, operation, actor_id, 'error')
            raise
        self.mark(tick, operation, actor_id, 'end')
        return result

    def close(self):
        if self.file is not None:
            try:
                self.file.close()
            except OSError:
                pass
            self.file = None
