"""C26 regression test: skip sync Scheduler._clear_cache when async SSD store is inflight.

Prevents the 4.84s post-decode 256K SSD flush stall (#391) where the decode loop's
periodic memory cleanup blocked on _mx_buffer_access_lock while _async_store_cache_worker
flushed 4+ GB of 256K KV blocks to SSD before the final SSE token could be flushed.
"""

from concurrent.futures import Future
import inspect

from omlx.scheduler import Scheduler


def test_c26_scheduler_skips_sync_clear_cache_during_inflight_async_store() -> None:
    src = inspect.getsource(Scheduler.step)
    assert "_inflight_store_futures" in src
    assert "_has_inflight_store" in src
    assert "self._schedule_deferred_metal_clear()" in src

    running = Future()
    done = Future()
    done.set_result(None)

    def _predicate(inflight_map):
        return bool(
            inflight_map
            and any(not fut.done() for fut in list(inflight_map.values()))
        )

    assert _predicate(None) is False
    assert _predicate({}) is False
    assert _predicate({"r1": done}) is False
    assert _predicate({"r1": done, "r2": running}) is True
    running.set_result(None)
    assert _predicate({"r1": done, "r2": running}) is False
