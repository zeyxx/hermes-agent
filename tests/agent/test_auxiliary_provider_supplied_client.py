"""Auxiliary ``api_key`` routes honor ``ProviderProfile.create_client()`` — parity with the main agent.

``resolve_provider_client()``'s ``api_key`` branch used to build ``openai.OpenAI`` directly,
so an out-of-tree provider registered with ``auth_type="api_key"`` lost its native transport
for auxiliary tasks even though the main-agent path
(``agent_runtime_helpers._provider_supplied_client``) honors the same hook (#112384).
These tests pin the seam through the real resolution entry point: the native client
(sync + async), and the fall-through to the standard client for ordinary providers and
for a broken plugin.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import threading
import time
from types import SimpleNamespace

import pytest

import providers as _providers
from providers.base import ProviderProfile
from tests.waiting import async_wait_until

_PROBE_ENV_VAR = "AUX_SEAM_PROBE_AUTH"
_PROBE_KEY = "probe-sentinel"


class _FakeNativeClient:
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _NativeProfile(ProviderProfile):
    def create_client(self, **kwargs):
        return _FakeNativeClient(**kwargs)


class _PassThroughProfile(ProviderProfile):
    """Ordinary provider: ``create_client`` returns None so the standard client is built."""

    def create_client(self, **kwargs):
        return None


class _ExplodingProfile(ProviderProfile):
    def create_client(self, **kwargs):
        raise RuntimeError("plugin is broken")


def _probe_profile(cls, name: str) -> ProviderProfile:
    return cls(
        name=name,
        auth_type="api_key",
        env_vars=(_PROBE_ENV_VAR,),
        base_url=f"https://{name}.invalid",
        default_aux_model="probe-model",
    )


@pytest.fixture
def registered(monkeypatch):
    """Register provider profiles for one test on copies of both registries.

    Mirrors the import-time synthesis ``hermes_cli.auth`` performs for plugin ``api_key``
    profiles, which is what routes them into ``_resolve_api_key_branch`` in the first place.
    """
    import hermes_cli.auth as _auth
    from hermes_cli.auth_plugin_providers import register_plugin_provider
    from agent import secret_scope as _secret_scope

    _providers._discover_providers()
    monkeypatch.setattr(_providers, "_REGISTRY", dict(_providers._REGISTRY))
    monkeypatch.setattr(_providers, "_ALIASES", dict(_providers._ALIASES))
    monkeypatch.setattr(_providers, "_PROVIDER_LIST_CACHE", None)
    monkeypatch.setattr(_auth, "PROVIDER_REGISTRY", dict(_auth.PROVIDER_REGISTRY))
    scope_token = _secret_scope.set_secret_scope({_PROBE_ENV_VAR: _PROBE_KEY})

    def _register(profile: ProviderProfile) -> None:
        _providers.register_provider(profile)
        register_plugin_provider(profile)

    yield _register
    _secret_scope.reset_secret_scope(scope_token)


@pytest.mark.parametrize(
    "extra",
    [{"task": "title_generation"}, {"async_mode": True}],
    ids=["sync", "async-skips-AsyncOpenAI-rewrap"],
)
def test_native_profile_supplies_the_auxiliary_client(registered, extra):
    from agent.auxiliary_client import resolve_provider_client

    registered(_probe_profile(_NativeProfile, "aux-seam-native"))
    client, model = resolve_provider_client("aux-seam-native", "probe-model", **extra)

    assert isinstance(client, _FakeNativeClient)
    assert model == "probe-model"
    # The hook receives the same mapping the branch would have passed to openai.OpenAI.
    assert client.kwargs == {"api_key": _PROBE_KEY, "base_url": "https://aux-seam-native.invalid"}


@pytest.mark.parametrize(
    "profile_cls", [_PassThroughProfile, _ExplodingProfile], ids=["returns-None", "raises"]
)
def test_profile_without_a_client_falls_back_to_the_standard_client(registered, profile_cls):
    from openai import OpenAI

    from agent.auxiliary_client import resolve_provider_client

    registered(_probe_profile(profile_cls, "aux-seam-fallback"))
    client, model = resolve_provider_client("aux-seam-fallback", "probe-model")

    # A raising plugin can only fail to provide a client, never break auxiliary resolution.
    assert isinstance(client, OpenAI)
    assert model == "probe-model"


def test_sync_opt_out_client_awaitable_on_async_auxiliary_dispatch(registered):
    """ACP-style sync create() opt-out clients must work on async auxiliary dispatch (#112)."""
    import asyncio
    import time
    from types import SimpleNamespace

    from agent.auxiliary_client import _adispatch_chat, resolve_provider_client

    class _SyncACPStyleClient:
        HERMES_SKIP_TRANSPORT_WRAP = True
        HERMES_SKIP_ASYNC_WRAP = True

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content="ok", tool_calls=None),
                    finish_reason="stop",
                )],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                model=kwargs.get("model", "probe-model"),
            )

    class _SyncACPProfile(ProviderProfile):
        def create_client(self, **kwargs):
            return _SyncACPStyleClient(**kwargs)

    registered(_probe_profile(_SyncACPProfile, "aux-seam-acp-sync"))
    client, model = resolve_provider_client("aux-seam-acp-sync", "probe-model", async_mode=True)

    response = asyncio.run(_adispatch_chat(
        client,
        {"model": model, "messages": [{"role": "user", "content": "hi"}]},
        task="background_command",
        force_stream=False,
        provider="aux-seam-acp-sync",
        clock=time.monotonic,
    ))
    assert response.choices[0].message.content == "ok"


class _TrackedSyncStream:
    """Deterministic sync chunk stream: optional first-next() gate plus close/next race tracking."""

    def __init__(self, chunks, *, block_first: bool = True, first_next_error: Exception | None = None):
        self._chunks = list(chunks)
        self._block_first = block_first
        self._first_next_error = first_next_error
        self._index = 0
        self._lock = threading.Lock()
        self._in_next = False
        self._closed_flag = False
        self.next_started = threading.Event()
        self.release_next = threading.Event()
        self.closed_event = threading.Event()
        self.close_calls = 0
        self.close_threads: list[int] = []
        self.concurrent_close = False

    def __iter__(self):
        return self

    def __next__(self):
        with self._lock:
            if self._closed_flag:
                raise StopIteration
            index = self._index
            self._in_next = True
        try:
            if index == 0 and self._block_first:
                self.next_started.set()
                if not self.release_next.wait(10.0):
                    raise TimeoutError("test stream gate was never released")
            if index == 0 and self._first_next_error is not None:
                raise self._first_next_error
            with self._lock:
                if self._closed_flag or index >= len(self._chunks):
                    raise StopIteration
                self._index = index + 1
                return self._chunks[index]
        finally:
            with self._lock:
                self._in_next = False

    def close(self):
        with self._lock:
            self.close_calls += 1
            self.close_threads.append(threading.get_ident())
            if self._in_next:
                self.concurrent_close = True
                raise ValueError("generator already executing")
            self._closed_flag = True
        self.closed_event.set()


def _chat_chunk(content, *, finish_reason=None):
    delta = SimpleNamespace(
        content=content, reasoning=None, reasoning_content=None,
        reasoning_details=None, tool_calls=None,
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(id="chunk-1", model="probe-model", choices=[choice], usage=None)


def test_async_iter_sync_chunks_collects_sync_stream_and_closes_once():
    from agent.auxiliary_client import _async_iter_sync_chunks

    stream = _TrackedSyncStream(["chunk-1", "chunk-2"], block_first=False)

    async def scenario():
        chunks = [chunk async for chunk in _async_iter_sync_chunks(stream)]
        assert chunks == ["chunk-1", "chunk-2"]
        assert stream.closed_event.is_set()
        assert stream.close_calls == 1
        assert stream.concurrent_close is False

    asyncio.run(scenario())


def test_async_iter_sync_chunks_cancellation_closes_stream_once_after_next():
    """Cancelling while next() runs must defer close to the worker, exactly once (#112)."""
    from agent.auxiliary_client import _async_iter_sync_chunks

    stream = _TrackedSyncStream(["chunk-1", "chunk-2"])

    async def scenario():
        loop_thread = threading.get_ident()
        seen = []

        async def consume():
            async for chunk in _async_iter_sync_chunks(stream):
                seen.append(chunk)

        task = asyncio.create_task(consume())
        try:
            await async_wait_until(stream.next_started.is_set, timeout=5.0,
                                   what="stream next() to start")
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=5.0)
            assert task in done, "cancellation must not wait for the blocked next()"
            with pytest.raises(asyncio.CancelledError):
                task.result()
            closes_before_release = stream.close_calls
            stream.release_next.set()
            await async_wait_until(
                stream.closed_event.is_set, timeout=5.0,
                what="stream closed once the in-flight next() returns")
            assert closes_before_release == 0, "close must wait for the in-flight next()"
            assert stream.close_calls == 1
            assert stream.concurrent_close is False
            assert loop_thread not in stream.close_threads
            assert seen == []
        finally:
            stream.release_next.set()
            if not task.done():
                task.cancel()
                await asyncio.wait({task}, timeout=5.0)
            if task.done():
                with contextlib.suppress(BaseException):
                    task.result()

    asyncio.run(scenario())


def test_async_iter_sync_chunks_cancellation_discards_late_worker_error():
    """A next() error raised after caller cancellation is not surfaced or left unretrieved (#112)."""
    from agent.auxiliary_client import _async_iter_sync_chunks

    stream = _TrackedSyncStream(
        ["never-yielded"], first_next_error=RuntimeError("late next failure"))
    loop_errors = []

    async def scenario():
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: loop_errors.append(context))

        async def consume():
            async for _chunk in _async_iter_sync_chunks(stream):
                pass

        task = asyncio.create_task(consume())
        try:
            await async_wait_until(stream.next_started.is_set, timeout=5.0,
                                   what="stream next() to start")
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=5.0)
            assert task in done, "cancellation must not wait for the blocked next()"
            with pytest.raises(asyncio.CancelledError):
                task.result()
            stream.release_next.set()
            await async_wait_until(
                stream.closed_event.is_set, timeout=5.0,
                what="stream closed after its abandoned next() failed")
            assert stream.close_calls == 1
            assert stream.concurrent_close is False
            assert loop_errors == []
        finally:
            stream.release_next.set()
            if not task.done():
                task.cancel()
                await asyncio.wait({task}, timeout=5.0)
            if task.done():
                with contextlib.suppress(BaseException):
                    task.result()

    asyncio.run(scenario())


def test_sync_opt_out_streaming_client_collects_sync_stream(registered):
    """ACP-style sync streaming clients still collect into a complete async response (#112)."""
    from agent.auxiliary_client import _adispatch_chat, resolve_provider_client

    stream = _TrackedSyncStream(
        [_chat_chunk("hello "), _chat_chunk("world", finish_reason="stop")],
        block_first=False,
    )

    class _SyncStreamingACPClient:
        HERMES_SKIP_TRANSPORT_WRAP = True
        HERMES_SKIP_ASYNC_WRAP = True

        def __init__(self, **kwargs):
            self.base_url = str(kwargs.get("base_url", ""))
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            assert kwargs.get("stream") is True
            return stream

    class _SyncStreamingProfile(ProviderProfile):
        def create_client(self, **kwargs):
            return _SyncStreamingACPClient(**kwargs)

    registered(_probe_profile(_SyncStreamingProfile, "aux-seam-acp-stream-collect"))
    client, model = resolve_provider_client(
        "aux-seam-acp-stream-collect", "probe-model", async_mode=True)

    async def scenario():
        return await _adispatch_chat(
            client,
            {"model": model, "messages": [{"role": "user", "content": "hi"}]},
            task="background_command",
            force_stream=True,
            provider="aux-seam-acp-stream-collect",
            clock=time.monotonic,
        )

    response = asyncio.run(scenario())
    assert response.choices[0].message.content == "hello world"
    assert response.choices[0].finish_reason == "stop"
    assert stream.closed_event.is_set()
    assert stream.close_calls == 1
    assert stream.concurrent_close is False


def test_sync_opt_out_streaming_client_cancellation_closes_stream_once(registered):
    from agent.auxiliary_client import _adispatch_chat, resolve_provider_client

    stream = _TrackedSyncStream(["never-yielded"])

    class _SyncStreamingACPClient:
        HERMES_SKIP_TRANSPORT_WRAP = True
        HERMES_SKIP_ASYNC_WRAP = True

        def __init__(self, **kwargs):
            self.base_url = str(kwargs.get("base_url", ""))
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            assert kwargs.get("stream") is True
            return stream

    class _SyncStreamingProfile(ProviderProfile):
        def create_client(self, **kwargs):
            return _SyncStreamingACPClient(**kwargs)

    registered(_probe_profile(_SyncStreamingProfile, "aux-seam-acp-stream-cancel"))
    client, model = resolve_provider_client(
        "aux-seam-acp-stream-cancel", "probe-model", async_mode=True)

    async def scenario():
        loop_thread = threading.get_ident()
        task = asyncio.create_task(_adispatch_chat(
            client,
            {"model": model, "messages": [{"role": "user", "content": "hi"}]},
            task="background_command",
            force_stream=True,
            provider="aux-seam-acp-stream-cancel",
            clock=time.monotonic,
        ))
        try:
            await async_wait_until(stream.next_started.is_set, timeout=5.0,
                                   what="stream next() to start")
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=5.0)
            assert task in done, "cancellation must not wait for the blocked next()"
            with pytest.raises(asyncio.CancelledError):
                task.result()
            closes_before_release = stream.close_calls
            stream.release_next.set()
            await async_wait_until(
                stream.closed_event.is_set, timeout=5.0,
                what="stream closed after cancelled dispatch")
            assert closes_before_release == 0
            assert stream.close_calls == 1
            assert stream.concurrent_close is False
            assert loop_thread not in stream.close_threads
        finally:
            stream.release_next.set()
            if not task.done():
                task.cancel()
                await asyncio.wait({task}, timeout=5.0)
            if task.done():
                with contextlib.suppress(BaseException):
                    task.result()

    asyncio.run(scenario())


def test_sync_opt_out_streaming_create_cancellation_closes_late_stream(registered):
    from agent.auxiliary_client import _adispatch_chat, resolve_provider_client

    stream = _TrackedSyncStream(["late-chunk"], block_first=False)
    create_started = threading.Event()
    release_create = threading.Event()

    class _SlowStreamingACPClient:
        HERMES_SKIP_TRANSPORT_WRAP = True
        HERMES_SKIP_ASYNC_WRAP = True

        def __init__(self, **kwargs):
            self.base_url = str(kwargs.get("base_url", ""))
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            create_started.set()
            if not release_create.wait(10.0):
                raise TimeoutError("test create gate was never released")
            return stream

    class _SlowStreamingProfile(ProviderProfile):
        def create_client(self, **kwargs):
            return _SlowStreamingACPClient(**kwargs)

    registered(_probe_profile(_SlowStreamingProfile, "aux-seam-acp-create-cancel"))
    client, model = resolve_provider_client(
        "aux-seam-acp-create-cancel", "probe-model", async_mode=True)

    async def scenario():
        loop_thread = threading.get_ident()
        task = asyncio.create_task(_adispatch_chat(
            client,
            {"model": model, "messages": [{"role": "user", "content": "hi"}]},
            task="background_command",
            force_stream=True,
            provider="aux-seam-acp-create-cancel",
            clock=time.monotonic,
        ))
        try:
            await async_wait_until(create_started.is_set, timeout=5.0,
                                   what="sync stream create() to start")
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=5.0)
            assert task in done, "cancellation must not wait for the blocked create()"
            with pytest.raises(asyncio.CancelledError):
                task.result()
            assert stream.close_calls == 0
            release_create.set()
            await async_wait_until(
                stream.closed_event.is_set, timeout=5.0,
                what="stream returned after cancellation closed")
            assert stream.close_calls == 1
            assert stream.concurrent_close is False
            assert loop_thread not in stream.close_threads
        finally:
            release_create.set()
            if not task.done():
                task.cancel()
                await asyncio.wait({task}, timeout=5.0)
            if task.done():
                with contextlib.suppress(BaseException):
                    task.result()

    asyncio.run(scenario())


def test_async_completions_adapter_cancelled_stream_creation_closes_late_stream():
    from agent.auxiliary_client import _AsyncCompletionsAdapter

    stream = _TrackedSyncStream(["late-chunk"], block_first=False)
    create_started = threading.Event()
    release_create = threading.Event()

    class _SlowSyncAdapter:
        def create(self, **kwargs):
            create_started.set()
            if not release_create.wait(10.0):
                raise TimeoutError("test adapter create gate was never released")
            return stream

    adapter = _AsyncCompletionsAdapter(_SlowSyncAdapter())

    async def scenario():
        loop_thread = threading.get_ident()
        task = asyncio.create_task(adapter.create(model="probe-model"))
        try:
            await async_wait_until(create_started.is_set, timeout=5.0,
                                   what="adapter sync create() to start")
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=5.0)
            assert task in done, "cancellation must not wait for the blocked create()"
            with pytest.raises(asyncio.CancelledError):
                task.result()
            assert stream.close_calls == 0
            release_create.set()
            await async_wait_until(
                stream.closed_event.is_set, timeout=5.0,
                what="stream returned by cancelled adapter create() closed")
            assert stream.close_calls == 1
            assert stream.concurrent_close is False
            assert loop_thread not in stream.close_threads
        finally:
            release_create.set()
            if not task.done():
                task.cancel()
                await asyncio.wait({task}, timeout=5.0)
            if task.done():
                with contextlib.suppress(BaseException):
                    task.result()

    asyncio.run(scenario())


def test_async_iter_sync_chunks_cancel_during_queued_normal_close_still_closes():
    """Caller cancellation must not drop a queued off-loop close (#112 residual)."""
    from agent.auxiliary_client import _async_iter_sync_chunks

    stream_closed = threading.Event()
    close_calls = []
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    close_submitted = threading.Event()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def blocker():
        blocker_started.set()
        release_blocker.wait(10.0)

    class _EndThenBlockStream:
        def __iter__(self):
            return self

        def __next__(self):
            # Occupy the only executor worker after this next() returns, so the
            # normal finally-close is queued behind this blocker.
            executor.submit(blocker)
            raise StopIteration

        def close(self):
            close_calls.append(threading.get_ident())
            stream_closed.set()

    async def drain(aiter):
        async for _chunk in aiter:
            pass

    async def scenario():
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        loop.set_default_executor(executor)
        real_submit = executor.submit
        loop_submissions = 0
        submit_lock = threading.Lock()

        def tracked_submit(fn, /, *args, **kwargs):
            nonlocal loop_submissions
            if threading.get_ident() == loop_thread:
                with submit_lock:
                    loop_submissions += 1
                    # 1 = _advance, 2 = normal close queued behind blocker.
                    if loop_submissions == 2:
                        close_submitted.set()
            return real_submit(fn, *args, **kwargs)

        executor.submit = tracked_submit
        task = asyncio.create_task(drain(_async_iter_sync_chunks(_EndThenBlockStream())))
        try:
            await async_wait_until(blocker_started.is_set, timeout=5.0,
                                   what="single-worker blocker to start")
            await async_wait_until(close_submitted.is_set, timeout=5.0,
                                   what="normal close submission to be queued behind blocker")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not stream_closed.is_set()
            release_blocker.set()
            await async_wait_until(stream_closed.is_set, timeout=5.0,
                                   what="queued normal close to run after blocker release")
            assert len(close_calls) == 1
        finally:
            release_blocker.set()
            if not task.done():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task

    try:
        asyncio.run(scenario())
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def test_async_iter_sync_chunks_cancelled_queued_close_survives_asyncio_run_shutdown():
    """Normal asyncio.run shutdown must not cancel a queued close future (#112 residual)."""
    from agent.auxiliary_client import _async_iter_sync_chunks

    stream_closed = threading.Event()
    close_calls = []
    blocker_started = threading.Event()
    close_submitted = threading.Event()
    caller_cancelled = threading.Event()
    main_exited = threading.Event()
    release_blocker = threading.Event()
    release_seen = []

    class _ReleaseBlockerOnShutdown(concurrent.futures.ThreadPoolExecutor):
        def shutdown(self, wait=True, *, cancel_futures=False):
            if not release_blocker.is_set():
                release_seen.append((main_exited.is_set(), caller_cancelled.is_set()))
                release_blocker.set()
            return super().shutdown(wait=wait, cancel_futures=cancel_futures)

    executor = _ReleaseBlockerOnShutdown(max_workers=1)

    def blocker():
        blocker_started.set()
        release_blocker.wait(10.0)

    class _EndThenBlockStream:
        def __iter__(self):
            return self

        def __next__(self):
            executor.submit(blocker)
            raise StopIteration

        def close(self):
            close_calls.append(threading.get_ident())
            stream_closed.set()

    async def drain(aiter):
        async for _chunk in aiter:
            pass

    async def main():
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        loop.set_default_executor(executor)
        real_submit = executor.submit
        loop_submissions = 0
        submit_lock = threading.Lock()

        def tracked_submit(fn, /, *args, **kwargs):
            nonlocal loop_submissions
            if threading.get_ident() == loop_thread:
                with submit_lock:
                    loop_submissions += 1
                    if loop_submissions == 2:
                        close_submitted.set()
            return real_submit(fn, *args, **kwargs)

        executor.submit = tracked_submit
        task = asyncio.create_task(drain(_async_iter_sync_chunks(_EndThenBlockStream())))
        try:
            await async_wait_until(blocker_started.is_set, timeout=5.0,
                                   what="single-worker blocker to start")
            await async_wait_until(close_submitted.is_set, timeout=5.0,
                                   what="normal close submission to be queued behind blocker")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            caller_cancelled.set()
            assert not stream_closed.is_set()
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task
            main_exited.set()

    try:
        asyncio.run(main())
        assert caller_cancelled.is_set()
        assert main_exited.is_set()
        assert release_seen == [(True, True)]
        assert stream_closed.is_set()
        assert len(close_calls) == 1
    finally:
        release_blocker.set()
        executor.shutdown(wait=False, cancel_futures=True)
