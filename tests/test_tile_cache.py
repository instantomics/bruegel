from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from bruegel import _tile_cache
from bruegel._tile_cache import TileCache


def test_tile_cache_byte_eviction_and_oversize_bypass():
    cache = TileCache(6)
    render = Mock(return_value=b"abc")
    cache.get_or_render("a", render)
    cache.get_or_render("b", render)
    cache.get_or_render("a", render)  # Keep a, evict b next.
    cache.get_or_render("c", render)
    cache.get_or_render("a", render)
    assert render.call_count == 3
    cache.get_or_render("b", render)
    assert render.call_count == 4
    oversized = Mock(return_value=b"1234567")
    cache.get_or_render("large", oversized)
    cache.get_or_render("large", oversized)
    assert oversized.call_count == 2
    cache.get_or_render("a", render)
    assert render.call_count == 4


@pytest.mark.parametrize("fails", [False, True])
def test_concurrent_tiles_share_result_or_failure_and_allow_retry(monkeypatch, fails):
    entered = Event()
    waiting = Event()
    release = Event()

    class ObservedFuture(Future):
        def result(self, timeout=None):
            waiting.set()
            return super().result(timeout=timeout)

    monkeypatch.setattr(_tile_cache, "Future", ObservedFuture)
    cache = TileCache(32)

    def render():
        entered.set()
        assert release.wait(timeout=5)
        if fails:
            raise ValueError("render failed")
        return b"image"

    duplicate = Mock(side_effect=AssertionError("duplicate render"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(cache.get_or_render, "tile", render)
        try:
            assert entered.wait(timeout=5)
            follower = pool.submit(cache.get_or_render, "tile", duplicate)
            assert waiting.wait(timeout=5)
            assert cache.get_or_render("different", lambda: b"other") == b"other"
        finally:
            release.set()
        for result in (owner, follower):
            if fails:
                with pytest.raises(ValueError, match="render failed"):
                    result.result(timeout=5)
            else:
                assert result.result(timeout=5) == b"image"
    duplicate.assert_not_called()
    retry = Mock(return_value=b"image")
    assert cache.get_or_render("tile", retry) == b"image"
    assert retry.call_count == int(fails)
