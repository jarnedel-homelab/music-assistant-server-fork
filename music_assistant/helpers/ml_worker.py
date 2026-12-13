"""
Short-lived subprocess worker client and binary RPC loop for ML inference.

Isolating ML runtimes (ONNX Runtime, PyTorch, librosa) in an on-demand worker
subprocess ensures:
  1. Zero ML libraries, model weights, or BLAS/OpenMP threadpools are ever loaded
     into the main Music Assistant process.
  2. When ``AudioAnalysisProvider._free_models()`` runs after idle, terminating
     the worker returns 100% of its RAM, shared libraries, and threads to the OS.

Framing protocol (stdin/stdout):
  - 4-byte big-endian uint32 ``header_len``
  - ``header_len`` bytes of UTF-8 JSON:
      ``{"id": int, "cmd": str, "payload": dict, "arrays": [...]}``
  - Raw C-contiguous bytes for each entry in ``arrays``, in order.

Cancellation & crash safety:
  - Every RPC carries a monotonic request ``id`` verified on the reply.
  - Any interruption (including ``asyncio.CancelledError``, timeouts, or decode
    errors) kills the subprocess immediately so a stale reply can never be read
    by the next caller.
  - The ``init`` call payload/arrays are remembered and automatically replayed
    if the worker is transparently respawned after a crash or idle exit.
  - Worker ``stderr`` is drained continuously into a tiny bounded ring buffer so
    it can neither deadlock the child nor buffer unbounded RAM in the parent.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import struct
import sys
import threading
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

LOGGER = logging.getLogger(__name__)

_HEADER_STRUCT = struct.Struct(">I")
_MAX_HEADER_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap
_STDERR_RING_LINES = 64

type WorkerHandler = Callable[
    [dict[str, Any], dict[str, npt.NDArray[Any]]],
    tuple[dict[str, Any], dict[str, npt.NDArray[Any]]] | dict[str, Any] | None,
]


def _encode_frame(
    meta: dict[str, Any],
    arrays: dict[str, npt.NDArray[Any]] | None = None,
) -> tuple[bytes, list[bytes]]:
    """Serialize metadata and numpy arrays into header + raw payload chunks."""
    array_specs: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    if arrays:
        for name, arr in arrays.items():
            contig = np.ascontiguousarray(arr)
            raw = contig.tobytes()
            array_specs.append(
                {
                    "name": name,
                    "dtype": str(contig.dtype),
                    "shape": list(contig.shape),
                    "nbytes": len(raw),
                }
            )
            chunks.append(raw)
    envelope = {**meta, "arrays": array_specs}
    header_bytes = json.dumps(envelope, separators=(",", ":")).encode("utf-8")
    return _HEADER_STRUCT.pack(len(header_bytes)) + header_bytes, chunks


def _decode_arrays(
    specs: list[dict[str, Any]],
    read_exact: Callable[[int], bytes],
) -> dict[str, npt.NDArray[Any]]:
    """Read raw array payloads synchronously from a stream."""
    out: dict[str, npt.NDArray[Any]] = {}
    for spec in specs:
        nbytes = int(spec["nbytes"])
        raw = read_exact(nbytes) if nbytes else b""
        arr: npt.NDArray[Any] = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(
            tuple(spec["shape"])
        )
        out[spec["name"]] = arr.copy()
    return out


class MLWorkerError(RuntimeError):
    """Raised when an ML worker subprocess fails or returns an error."""


class MLWorkerClient:
    """Async client managing a single short-lived ML inference subprocess."""

    def __init__(
        self,
        worker_module: str,
        *,
        env_overrides: dict[str, str] | None = None,
        call_timeout: float = 300.0,
        init_timeout: float = 900.0,
    ) -> None:
        """
        Initialize the worker client.

        :param worker_module: Python module path invoked via ``python <script>`` or ``-m``.
        :param env_overrides: Extra environment variables (e.g. thread caps, cache paths).
        :param call_timeout: Default per-RPC timeout in seconds.
        :param init_timeout: Timeout for ``init`` (including one-time ONNX export).
        """
        self._worker_module = worker_module
        self._env_overrides = env_overrides or {}
        self._call_timeout = call_timeout
        self._init_timeout = init_timeout
        self._proc: asyncio.subprocess.Process | None = None
        self._io_lock = asyncio.Lock()
        self._reap_tasks: set[asyncio.Task[None]] = set()
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_ring: deque[str] = deque(maxlen=_STDERR_RING_LINES)
        self._req_id = 0
        self._saved_init: tuple[dict[str, Any], dict[str, npt.NDArray[Any]] | None] | None = None

    @property
    def is_running(self) -> bool:
        """Return True if the worker subprocess is currently alive."""
        return self._proc is not None and self._proc.returncode is None

    @property
    def pid(self) -> int | None:
        """Return the worker PID if running, else None."""
        return self._proc.pid if self.is_running and self._proc is not None else None

    async def start(self) -> None:
        """Spawn the worker subprocess if it is not already running."""
        async with self._io_lock:
            await self._ensure_started_locked(replay_init=False)

    async def call(
        self,
        cmd: str,
        payload: dict[str, Any] | None = None,
        arrays: dict[str, npt.NDArray[Any]] | None = None,
        *,
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
        """Send an RPC command to the worker and return ``(payload, arrays)``."""
        is_init = cmd == "init"
        effective_timeout = (
            (self._init_timeout if is_init else self._call_timeout) if timeout is None else timeout
        )
        req_payload = payload or {}
        async with self._io_lock:
            await self._ensure_started_locked(replay_init=not is_init)
            result = await self._exchange_locked(
                cmd,
                req_payload,
                arrays,
                timeout=effective_timeout,
            )
            if is_init:
                saved_arrays = (
                    {k: np.ascontiguousarray(v).copy() for k, v in arrays.items()}
                    if arrays
                    else None
                )
                self._saved_init = (dict(req_payload), saved_arrays)
            return result

    async def stop(self) -> None:
        """Gracefully shut down and reap the worker subprocess."""
        async with self._io_lock:
            proc = self._proc
            self._proc = None
            if proc is None or proc.returncode is not None:
                return
            if proc.stdin is not None:
                with contextlib.suppress(Exception):
                    self._req_id += 1
                    header, _ = _encode_frame(
                        {"id": self._req_id, "cmd": "shutdown", "payload": {}}
                    )
                    proc.stdin.write(header)
                    await asyncio.wait_for(proc.stdin.drain(), timeout=1.0)
                    proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        await proc.wait()
            await self._finish_stderr_task(timeout=0.5)
            LOGGER.debug("Stopped ML worker %s (pid=%s)", self._worker_module, proc.pid)

    def stop_nowait(self) -> None:
        """
        Terminate the worker subprocess synchronously (for sync ``_free_models()``).

        Closing stdin triggers EOF in the worker loop; terminate() ensures immediate
        reclaim even if the worker is idle or blocked.
        """
        proc = self._proc
        self._proc = None
        if proc is None or proc.returncode is not None:
            return
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        if self._stderr_task is not None and not self._stderr_task.done():
            self._stderr_task.cancel()
        self._stderr_task = None
        try:
            loop = asyncio.get_running_loop()
            reap_task = loop.create_task(self._reap_proc(proc))
            self._reap_tasks.add(reap_task)
            reap_task.add_done_callback(self._reap_tasks.discard)
        except RuntimeError:
            pass

    async def _spawn_process_locked(self) -> asyncio.subprocess.Process:
        env = os.environ.copy()
        for var in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            env.setdefault(var, "2")
        env.update(self._env_overrides)

        worker_cmd = [sys.executable, "-m", self._worker_module]
        parts = self._worker_module.split(".")
        if parts[0] == "music_assistant":
            pkg_root = Path(__file__).resolve().parents[1]
            candidate = pkg_root.joinpath(*parts[1:]).with_suffix(".py")
            if candidate.is_file():
                worker_cmd = [sys.executable, str(candidate)]

        self._stderr_ring.clear()
        proc = await asyncio.create_subprocess_exec(
            *worker_cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            limit=64 * 1024 * 1024,
        )
        self._proc = proc
        if proc.stderr is not None:
            self._stderr_task = asyncio.create_task(self._drain_stderr(proc.stderr))
        LOGGER.debug("Spawned ML worker %s (pid=%s)", self._worker_module, proc.pid)
        return proc

    async def _drain_stderr(self, stream: asyncio.StreamReader) -> None:
        """Continuously drain worker stderr into a small bounded ring buffer."""
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self._stderr_ring.append(text)
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001
            LOGGER.debug("ML worker stderr drain ended: %s", err)

    async def _ensure_started_locked(self, *, replay_init: bool) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        await self._spawn_process_locked()
        if replay_init and self._saved_init is not None:
            init_payload, init_arrays = self._saved_init
            await self._exchange_locked(
                "init",
                init_payload,
                init_arrays,
                timeout=self._init_timeout,
            )

    async def _exchange_locked(
        self,
        cmd: str,
        payload: dict[str, Any],
        arrays: dict[str, npt.NDArray[Any]] | None,
        *,
        timeout: float,
    ) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
        """Perform one cancel-safe request/response exchange on the active process."""
        proc = self._proc
        assert proc is not None
        assert proc.stdin is not None
        assert proc.stdout is not None

        self._req_id += 1
        req_id = self._req_id
        header, chunks = _encode_frame(
            {"id": req_id, "cmd": cmd, "payload": payload},
            arrays,
        )
        try:
            proc.stdin.write(header)
            for chunk in chunks:
                proc.stdin.write(chunk)
            await asyncio.wait_for(proc.stdin.drain(), timeout=timeout)

            len_bytes = await asyncio.wait_for(
                proc.stdout.readexactly(_HEADER_STRUCT.size),
                timeout=timeout,
            )
            (resp_header_len,) = _HEADER_STRUCT.unpack(len_bytes)
            if resp_header_len > _MAX_HEADER_BYTES:
                raise MLWorkerError(f"Worker header too large: {resp_header_len}")  # noqa: TRY301
            resp_header_bytes = await asyncio.wait_for(
                proc.stdout.readexactly(resp_header_len),
                timeout=timeout,
            )
            resp_meta = json.loads(resp_header_bytes.decode("utf-8"))
            if resp_meta.get("id") != req_id:
                raise MLWorkerError(  # noqa: TRY301
                    f"Protocol desync: expected reply id={req_id}, got {resp_meta.get('id')}"
                )

            resp_arrays: dict[str, npt.NDArray[Any]] = {}
            for spec in resp_meta.get("arrays", []):
                nbytes = int(spec["nbytes"])
                raw = (
                    await asyncio.wait_for(
                        proc.stdout.readexactly(nbytes),
                        timeout=timeout,
                    )
                    if nbytes
                    else b""
                )
                arr: npt.NDArray[Any] = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(
                    tuple(spec["shape"])
                )
                resp_arrays[spec["name"]] = arr.copy()
        except asyncio.CancelledError:
            # Cancellation leaves an unread reply in the pipe; kill the worker immediately
            # so the next caller can never read this stale reply.
            self._kill_proc_nowait(proc)
            self._proc = None
            raise
        except BaseException as err:
            stderr_tail = await self._terminate_and_get_stderr(proc)
            self._proc = None
            if isinstance(err, MLWorkerError):
                raise
            raise MLWorkerError(
                f"ML worker {self._worker_module} failed during '{cmd}': {err}"
                + (f" | stderr: {stderr_tail}" if stderr_tail else "")
            ) from err

        if not resp_meta.get("ok", False):
            err_msg = resp_meta.get("error", "unknown worker error")
            raise MLWorkerError(f"ML worker {self._worker_module} '{cmd}' error: {err_msg}")

        return resp_meta.get("payload", {}), resp_arrays

    def _kill_proc_nowait(self, proc: asyncio.subprocess.Process) -> None:
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        if self._stderr_task is not None and not self._stderr_task.done():
            self._stderr_task.cancel()
        self._stderr_task = None
        try:
            loop = asyncio.get_running_loop()
            reap_task = loop.create_task(self._reap_proc(proc))
            self._reap_tasks.add(reap_task)
            reap_task.add_done_callback(self._reap_tasks.discard)
        except RuntimeError:
            pass

    async def _terminate_and_get_stderr(self, proc: asyncio.subprocess.Process) -> str:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
        await self._finish_stderr_task(timeout=0.5)
        return " | ".join(list(self._stderr_ring)[-10:])

    async def _finish_stderr_task(self, *, timeout: float) -> None:
        """
        Let the stderr drain reach EOF (the process is gone), then drop it.

        ``asyncio.wait`` never raises the drained task's own ``CancelledError`` into the
        caller, unlike awaiting a cancelled task, so a stop can't look like a cancellation.
        """
        task = self._stderr_task
        self._stderr_task = None
        if task is None:
            return
        _done, pending = await asyncio.wait({task}, timeout=timeout)
        for leftover in pending:
            leftover.cancel()

    @staticmethod
    async def _reap_proc(proc: asyncio.subprocess.Process) -> None:
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()


def run_worker_loop(  # noqa: PLR0915
    handlers: dict[str, WorkerHandler],
    *,
    idle_timeout: float | None = None,
) -> None:
    """
    Run the synchronous binary RPC server loop inside a worker subprocess.

    Redirects Python's ``sys.stdout`` to ``sys.stderr`` so stray print statements
    from ML libraries never corrupt the binary protocol on file descriptor 1.
    """
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    in_stream = sys.stdin.buffer
    out_stream = os.fdopen(proto_fd, "wb", buffering=0)

    def read_exact(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = in_stream.read(n - len(buf))
            if not chunk:
                raise EOFError("stdin closed")
            buf.extend(chunk)
        return bytes(buf)

    watchdog_timer: threading.Timer | None = None

    def reset_watchdog() -> None:
        nonlocal watchdog_timer
        if watchdog_timer is not None:
            watchdog_timer.cancel()
        if idle_timeout is not None and idle_timeout > 0:
            watchdog_timer = threading.Timer(idle_timeout, os._exit, args=(0,))
            watchdog_timer.daemon = True
            watchdog_timer.start()

    try:
        while True:
            reset_watchdog()
            try:
                len_bytes = read_exact(_HEADER_STRUCT.size)
            except EOFError:
                break
            if watchdog_timer is not None:
                watchdog_timer.cancel()

            (header_len,) = _HEADER_STRUCT.unpack(len_bytes)
            if header_len > _MAX_HEADER_BYTES:
                break
            req_meta = json.loads(read_exact(header_len).decode("utf-8"))
            req_id = req_meta.get("id")
            req_arrays = _decode_arrays(req_meta.get("arrays", []), read_exact)

            cmd = req_meta.get("cmd", "")
            if cmd == "shutdown":
                header, _ = _encode_frame({"id": req_id, "ok": True, "payload": {"status": "bye"}})
                out_stream.write(header)
                break

            handler = handlers.get(cmd)
            if handler is None:
                header, _ = _encode_frame(
                    {"id": req_id, "ok": False, "error": f"Unknown command: {cmd}"}
                )
                out_stream.write(header)
                continue

            try:
                res = handler(req_meta.get("payload", {}), req_arrays)
                resp_arrays: dict[str, npt.NDArray[Any]] | None = None
                if res is None:
                    resp_payload: dict[str, Any] = {}
                elif isinstance(res, tuple):
                    resp_payload, resp_arrays = res
                else:
                    resp_payload = res
                header, chunks = _encode_frame(
                    {"id": req_id, "ok": True, "payload": resp_payload},
                    resp_arrays,
                )
                out_stream.write(header)
                for chunk in chunks:
                    out_stream.write(chunk)
            except Exception as err:  # noqa: BLE001
                header, _ = _encode_frame(
                    {"id": req_id, "ok": False, "error": f"{type(err).__name__}: {err}"}
                )
                out_stream.write(header)
    finally:
        if watchdog_timer is not None:
            watchdog_timer.cancel()
        with contextlib.suppress(Exception):
            out_stream.close()
