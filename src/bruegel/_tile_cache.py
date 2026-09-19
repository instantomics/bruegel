from collections import OrderedDict
from collections.abc import Callable, Hashable
from concurrent.futures import Future
from threading import Lock


class TileCache:
    """Bound encoded tiles and share concurrent renders without serializing distinct tiles."""

    def __init__(self, max_bytes: int):
        self._max_bytes = max_bytes
        self._bytes = 0
        self._tiles: OrderedDict[Hashable, bytes] = OrderedDict()
        self._pending: dict[Hashable, Future[bytes | None]] = {}
        self._lock = Lock()

    def get_or_render(self, key: Hashable, render: Callable[[], bytes | None]) -> bytes | None:
        with self._lock:
            tile = self._tiles.get(key)
            if tile is not None:
                self._tiles.move_to_end(key)
                return tile
            pending = self._pending.get(key)
            owner = pending is None
            if pending is None:
                pending = Future()
                self._pending[key] = pending
        if not owner:
            return pending.result(timeout=120)
        try:
            tile = render()
            with self._lock:
                if tile is not None and len(tile) <= self._max_bytes:
                    self._tiles[key] = tile
                    self._bytes += len(tile)
                    while self._bytes > self._max_bytes:
                        _, evicted = self._tiles.popitem(last=False)
                        self._bytes -= len(evicted)
            pending.set_result(tile)
            return tile
        except BaseException as error:
            pending.set_exception(error)
            raise
        finally:
            with self._lock:
                del self._pending[key]
