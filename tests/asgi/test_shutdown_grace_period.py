import asyncio
import logging

import pytest

import falcon
from falcon import testing
from falcon.asgi import App


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _OrderRecorder:
    """Records the relative order in which callbacks and the shutdown hook run."""

    def __init__(self):
        self.events: list[str] = []
        self._loop = asyncio.get_event_loop()
        self._async_gate = asyncio.Event()
        self._release_async = asyncio.Event()
        self._sync_started = asyncio.Event()
        self._release_sync = asyncio.Event()

    def mark(self, name: str) -> None:
        self.events.append(name)

    async def async_callback(self, name: str = 'async-callback') -> None:
        self._async_gate.set()
        await self._release_async.wait()
        self.mark(name)

    def sync_callback(self, name: str = 'sync-callback') -> None:
        # NOTE: Runs from the default executor thread; coordinate with the
        #   event loop through thread-safe helpers only.
        loop = self._loop
        loop.call_soon_threadsafe(self._sync_started.set)

        # Block until the test releases us.
        future = asyncio.run_coroutine_threadsafe(self._release_sync.wait(), loop)
        future.result()
        self.mark(name)

    async def failing_async_callback(self) -> None:
        raise RuntimeError('boom: async')

    def failing_sync_callback(self) -> None:
        raise RuntimeError('boom: sync')

    def release_async(self) -> None:
        self._release_async.set()

    async def wait_async_started(self) -> None:
        await asyncio.wait_for(self._async_gate.wait(), 5.0)

    def release_sync(self) -> None:
        self._release_sync.set()

    async def wait_sync_started(self) -> None:
        await asyncio.wait_for(self._sync_started.wait(), 5.0)


class _ShutdownMiddleware:
    def __init__(self, recorder: _OrderRecorder, name: str = 'shutdown-hook'):
        self._recorder = recorder
        self._name = name

    async def process_shutdown(self, scope, event):
        self._recorder.mark(self._name)


def _make_app(
    recorder: _OrderRecorder,
    grace_period,
    *,
    sync=False,
    sse=False,
    stream=False,
    failing=False,
):
    class Resource:
        async def on_get(self, req, resp):
            if failing:
                if sync:
                    resp.schedule_sync(recorder.failing_sync_callback)
                else:
                    resp.schedule(recorder.failing_async_callback)
                return

            if sync:
                resp.schedule_sync(recorder.sync_callback)
            else:
                resp.schedule(recorder.async_callback)

            if sse:
                async def emitter():
                    yield None

                resp.sse = emitter()
            elif stream:
                async def emitter():
                    yield b'data\n'

                resp.stream = emitter()
            else:
                resp.status = falcon.HTTP_202
                resp.data = b'accepted'

    app = App(
        middleware=[_ShutdownMiddleware(recorder)],
        shutdown_grace_period=grace_period,
    )
    app.add_route('/', Resource())
    return app


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_default_is_none_and_keeps_fire_and_forget():
    app = App()
    assert app._shutdown_grace_period is None
    assert app._scheduled_callbacks is None


def test_negative_grace_period_rejected():
    for bad_value in (-1, -0.01):
        with pytest.raises(ValueError):
            App(shutdown_grace_period=bad_value)


def test_zero_is_allowed():
    app = App(shutdown_grace_period=0)
    assert app._shutdown_grace_period == 0
    assert app._scheduled_callbacks == set()


# ---------------------------------------------------------------------------
# Graceful completion: callbacks finish before the shutdown hook
# ---------------------------------------------------------------------------


async def test_async_callback_completes_before_shutdown_hook():
    recorder = _OrderRecorder()
    app = _make_app(recorder, grace_period=5.0)

    async with testing.ASGIConductor(app) as conductor:
        result = await conductor.simulate_get()
        assert result.status_code == 202
        await recorder.wait_async_started()
        assert recorder.events == []
        recorder.release_async()

    assert recorder.events == ['async-callback', 'shutdown-hook']


async def test_sync_callback_completes_before_shutdown_hook():
    recorder = _OrderRecorder()
    app = _make_app(recorder, grace_period=5.0, sync=True)

    async with testing.ASGIConductor(app) as conductor:
        result = await conductor.simulate_get()
        assert result.status_code == 202
        await recorder.wait_sync_started()
        assert recorder.events == []
        recorder.release_sync()

    assert recorder.events == ['sync-callback', 'shutdown-hook']


async def test_callback_scheduling_points_sse_and_stream():
    # NOTE: SSE and streamed responses schedule callbacks at their existing
    #   start points; the grace wait must still find and await them.
    for use_stream in (False, True):
        recorder = _OrderRecorder()
        app = _make_app(
            recorder,
            grace_period=5.0,
            sse=not use_stream,
            stream=use_stream,
        )

        async with testing.ASGIConductor(app) as conductor:
            result = await conductor.simulate_get()
            assert result.status_code == 200
            await recorder.wait_async_started()
            recorder.release_async()

        assert recorder.events == ['async-callback', 'shutdown-hook']


# ---------------------------------------------------------------------------
# Timeout: the framework exits the wait on time and cancels async callbacks
# ---------------------------------------------------------------------------


async def test_async_callback_timeout_is_cancelled_and_hook_runs():
    recorder = _OrderRecorder()
    app = _make_app(recorder, grace_period=0.05)

    loop = asyncio.get_running_loop()
    started = loop.time()

    async with testing.ASGIConductor(app) as conductor:
        await conductor.simulate_get()
        await recorder.wait_async_started()
        # Intentionally never release the callback.

    elapsed = loop.time() - started

    # The callback never marked itself (it was cancelled while waiting).
    assert recorder.events == ['shutdown-hook']
    # The framework did not wait noticeably beyond the grace period.
    assert elapsed < 2.0


async def test_sync_callback_timeout_cannot_be_stopped():
    recorder = _OrderRecorder()
    # A zero grace period guarantees the sync callback is still running.
    app = _make_app(recorder, grace_period=0.0, sync=True)

    loop = asyncio.get_running_loop()
    started = loop.time()

    async with testing.ASGIConductor(app) as conductor:
        await conductor.simulate_get()
        await recorder.wait_sync_started()
        # The shutdown proceeds without waiting; release the thread afterwards.
    elapsed = loop.time() - started
    assert elapsed < 2.0
    assert recorder.events == ['shutdown-hook']

    # Let the background thread finish so the test does not leak it.
    recorder.release_sync()
    # Give the executor a chance to complete and record.
    await asyncio.sleep(0.1)
    assert recorder.events == ['shutdown-hook', 'sync-callback']


async def test_timeout_logs_warning(caplog):
    recorder = _OrderRecorder()
    app = _make_app(recorder, grace_period=0.0)

    with caplog.at_level(logging.WARNING, logger='falcon'):
        async with testing.ASGIConductor(app) as conductor:
            await conductor.simulate_get()
            await recorder.wait_async_started()

    assert any(
        'Shutdown grace period' in record.message for record in caplog.records
    )
    assert recorder.events == ['shutdown-hook']


async def test_timeout_mixed_async_and_sync_callbacks():
    # Both an async and a (blocked) sync callback are pending when the grace
    # period elapses. The async one is cancelled, the sync one keeps running.
    recorder = _OrderRecorder()

    class Resource:
        async def on_get(self, req, resp):
            resp.schedule(recorder.async_callback)
            resp.schedule_sync(recorder.sync_callback)

    app = App(
        middleware=[_ShutdownMiddleware(recorder)],
        shutdown_grace_period=0.0,
    )
    app.add_route('/', Resource())

    async with testing.ASGIConductor(app) as conductor:
        await conductor.simulate_get()
        await recorder.wait_async_started()
        await recorder.wait_sync_started()

    # The shutdown hook ran on time; neither blocked callback marked itself.
    assert recorder.events == ['shutdown-hook']

    # Release both so the threads/tasks can be cleaned up.
    recorder.release_sync()
    recorder.release_async()
    await asyncio.sleep(0.1)
    # The sync callback still completed in the background afterwards, while
    # the async one had already been cancelled.
    assert recorder.events == ['shutdown-hook', 'sync-callback']


# ---------------------------------------------------------------------------
# Individual callback failures do not prevent the others or the shutdown hook
# ---------------------------------------------------------------------------


async def test_failing_async_callback_is_logged_but_others_complete(caplog):
    recorder = _OrderRecorder()

    class Resource:
        async def on_get(self, req, resp):
            resp.schedule(recorder.failing_async_callback)
            resp.schedule(recorder.async_callback)

    app = App(
        middleware=[_ShutdownMiddleware(recorder)],
        shutdown_grace_period=5.0,
    )
    app.add_route('/', Resource())

    with caplog.at_level(logging.ERROR, logger='falcon'):
        async with testing.ASGIConductor(app) as conductor:
            await conductor.simulate_get()
            await recorder.wait_async_started()
            recorder.release_async()
        # Allow the failing task's done-callback log to flush.
        await asyncio.sleep(0.05)

    assert recorder.events == ['async-callback', 'shutdown-hook']
    assert any(
        'boom: async' in (record.exc_text or '')
        and record.exc_info is not None
        for record in caplog.records
    )
    assert any(
        'scheduled response callback raised an exception' in record.message
        for record in caplog.records
    )


async def test_failing_sync_callback_is_logged_but_others_complete(caplog):
    recorder = _OrderRecorder()

    class Resource:
        async def on_get(self, req, resp):
            resp.schedule_sync(recorder.failing_sync_callback)
            resp.schedule(recorder.async_callback)

    app = App(
        middleware=[_ShutdownMiddleware(recorder)],
        shutdown_grace_period=5.0,
    )
    app.add_route('/', Resource())

    with caplog.at_level(logging.ERROR, logger='falcon'):
        async with testing.ASGIConductor(app) as conductor:
            await conductor.simulate_get()
            await recorder.wait_async_started()
            recorder.release_async()

        # Give the executor thread time to run and log.
        for _ in range(50):
            if any('boom: sync' in (r.exc_text or '') for r in caplog.records):
                break
            await asyncio.sleep(0.02)

    assert recorder.events == ['async-callback', 'shutdown-hook']
    assert any(
        'boom: sync' in (record.exc_text or '') for record in caplog.records
    )


# ---------------------------------------------------------------------------
# Default behavior: no waiting
# ---------------------------------------------------------------------------


async def test_default_does_not_wait_for_callbacks():
    recorder = _OrderRecorder()

    class Resource:
        async def on_get(self, req, resp):
            resp.schedule(recorder.async_callback)
            resp.data = b'ok'

    # NOTE: No shutdown_grace_period -> fire and forget; the shutdown hook
    #   runs immediately even though the callback is still blocked.
    app = App(middleware=[_ShutdownMiddleware(recorder)])
    app.add_route('/', Resource())

    async with testing.ASGIConductor(app) as conductor:
        await conductor.simulate_get()
        await recorder.wait_async_started()
        # The shutdown hook runs while the callback remains blocked.
    assert recorder.events == ['shutdown-hook']

    # Clean up the blocked callback so the loop can close.
    recorder.release_async()
    await asyncio.sleep(0.05)


# ---------------------------------------------------------------------------
# Different apps' callbacks are independent
# ---------------------------------------------------------------------------


async def test_callbacks_of_different_apps_are_independent():
    recorder_a = _OrderRecorder()
    recorder_b = _OrderRecorder()

    app_a = _make_app(recorder_a, grace_period=5.0)
    app_b = _make_app(recorder_b, grace_period=0.0, failing=True)

    async with testing.ASGIConductor(app_a) as conductor_a, testing.ASGIConductor(
        app_b
    ) as conductor_b:
        await conductor_a.simulate_get()
        await conductor_b.simulate_get()
        await recorder_a.wait_async_started()
        # app_b's failing callback must not interfere with app_a; release
        # app_a's callback while both apps are still up.
        recorder_a.release_async()

    assert recorder_a.events == ['async-callback', 'shutdown-hook']
    assert recorder_b.events == ['shutdown-hook']
