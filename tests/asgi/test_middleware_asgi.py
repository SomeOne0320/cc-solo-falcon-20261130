import pytest

import falcon


class MiddlewareIncompatibleWithWSGI_A:
    async def process_request(self, req, resp):
        pass


class MiddlewareIncompatibleWithWSGI_B:
    async def process_resource(self, req, resp, resource, params):
        pass


class MiddlewareIncompatibleWithWSGI_C:
    async def process_response(self, req, resp, resource, req_succeeded):
        pass


@pytest.mark.parametrize(
    'middleware',
    [
        MiddlewareIncompatibleWithWSGI_A(),
        MiddlewareIncompatibleWithWSGI_B(),
        MiddlewareIncompatibleWithWSGI_C(),
        (MiddlewareIncompatibleWithWSGI_C(), MiddlewareIncompatibleWithWSGI_A()),
    ],
)
def test_raise_on_incompatible(middleware):
    api = falcon.App()

    with pytest.raises(falcon.CompatibilityError):
        api.add_middleware(middleware)


class _EnteredMiddleware:
    """Signals when a request has entered process_request(), and then waits."""

    def __init__(self, entered, release, name):
        self._entered = entered
        self._release = release
        self.name = name

    async def process_request(self, req, resp):
        self._entered.set()
        await self._release.wait()

    async def process_response(self, req, resp, resource, req_succeeded):
        pass


class _MarkerMiddleware:
    def __init__(self, name):
        self.name = name

    async def process_request(self, req, resp):
        resp.set_header('X-Marker', self.name)

    async def process_request_ws(self, req, ws):
        pass


def test_registration_while_request_is_paused():
    import asyncio

    from falcon import testing

    app = falcon.asgi.App()

    entered = asyncio.Event()
    release = asyncio.Event()

    app.add_middleware(_EnteredMiddleware(entered, release, 'first'))

    class Resource:
        async def on_get(self, req, resp):
            resp.text = 'ok'

    app.add_route('/', Resource())

    async def scenario():
        conductor = testing.ASGIConductor(app)
        async with conductor as c:
            # Start the first request; it will pause inside process_request().
            first = asyncio.create_task(c.simulate_get('/'))
            await entered.wait()

            # While the first request is paused, register another component.
            marker = _MarkerMiddleware('second')
            app.add_middleware(marker)

            # The paused request entered with the old state, so it must not
            # observe the newly registered component.
            release.set()
            result = await first
            assert result.status_code == 200
            assert 'X-Marker' not in result.headers

            # A subsequent request, however, must see the new component.
            result = await c.simulate_get('/')
            assert result.status_code == 200
            assert result.headers['X-Marker'] == 'second'

    falcon.async_to_sync(scenario)


def test_ws_hook_failure_leaves_previous_state():
    class BadWs:
        def process_request_ws(self, req, ws):
            pass

    class Good:
        async def process_request_ws(self, req, ws):
            pass

    app = falcon.asgi.App()
    app.add_middleware(Good())
    previous_http = app._middleware
    previous_ws = app._middleware_ws

    with pytest.raises(falcon.CompatibilityError):
        app.add_middleware(BadWs())

    # NOTE: A failure in the WebSocket preparation must not publish the
    #   HTTP stacks that were prepared in the same call.
    assert app._middleware == previous_http
    assert app._middleware_ws == previous_ws
    assert len(app._unprepared_middleware) == 1

    # Registration may continue after the failure.
    app.add_middleware(Good())
    assert len(app._unprepared_middleware) == 2
    assert len(app._middleware_ws[0]) == 2


def test_middleware_registration_and_inspection():
    from falcon import inspect

    class Component:
        async def process_request(self, req, resp):
            pass

    class BadWs:
        def process_request_ws(self, req, ws):
            pass

    app = falcon.asgi.App()
    app.add_middleware(Component())

    with pytest.raises(falcon.CompatibilityError):
        app.add_middleware(BadWs())

    # The inspection utility reflects only successfully registered components.
    info = inspect.inspect_middleware(app)
    assert len(info.middleware_tree.request) == 1
    assert [cls.name for cls in info.middleware_classes] == ['Component']


def test_lifespan_uses_only_successfully_registered_components():
    from falcon import testing

    calls = []

    class BadWs:
        def process_request_ws(self, req, ws):
            pass

        async def process_startup(self, scope, event):
            calls.append('bad-startup')

        async def process_shutdown(self, scope, event):
            calls.append('bad-shutdown')

    class Good:
        async def process_request_ws(self, req, ws):
            pass

        async def process_startup(self, scope, event):
            calls.append('good-startup')

        async def process_shutdown(self, scope, event):
            calls.append('good-shutdown')

    app = falcon.asgi.App()

    # NOTE: The first component only implements lifespan/WebSocket hooks, so
    #   it must still be accepted.
    app.add_middleware(Good())

    with pytest.raises(falcon.CompatibilityError):
        app.add_middleware(BadWs())

    # NOTE: Registration may continue after the failed attempt, and both
    #   successful components take part in lifespan event handling in order.
    app.add_middleware(Good())

    client = testing.TestClient(app)
    client.simulate_get()

    assert calls == [
        'good-startup',
        'good-startup',
        'good-shutdown',
        'good-shutdown',
    ]
