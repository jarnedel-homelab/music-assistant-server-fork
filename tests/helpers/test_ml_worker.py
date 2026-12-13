"""Tests for the isolated short-lived ML worker subprocess client and binary RPC protocol."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

from music_assistant.helpers.ml_worker import MLWorkerClient, _encode_frame


def test_encode_frame_roundtrip_metadata() -> None:
    """Binary frame encoding packs header length, JSON metadata, and contiguous array bytes."""
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    header, chunks = _encode_frame({"cmd": "ping", "payload": {"k": "v"}}, {"x": arr})
    assert len(chunks) == 1
    assert len(chunks[0]) == arr.nbytes
    assert np.array_equal(np.frombuffer(chunks[0], dtype=np.float32).reshape(3, 4), arr)
    assert len(header) > 4


@pytest.mark.asyncio
async def test_sonic_analysis_import_never_loads_torch_or_librosa() -> None:
    """Importing SonicAnalysisProvider and SmartFadesProvider never loads torch or librosa."""
    code = (
        "import sys\n"
        "import music_assistant.providers.sonic_analysis\n"
        "import music_assistant.providers.smart_fades.provider\n"
        "for bad in ('torch', 'torchaudio', 'librosa', 'onnxruntime'):\n"
        "    assert bad not in sys.modules, f'{bad} leaked into main process!'\n"
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        code,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    assert proc.returncode == 0, stderr.decode("utf-8", errors="replace")


@pytest.mark.asyncio
async def test_ml_worker_stop_reaps_process(tmp_path: Path) -> None:
    """MLWorkerClient spawns a worker, handles numpy RPC, and terminates cleanly on stop()."""
    worker_script = tmp_path / "echo_worker.py"
    worker_script.write_text(
        "from music_assistant.helpers.ml_worker import run_worker_loop\n"
        "def echo(payload, arrays):\n"
        "    return {'echo': payload.get('msg')}, {'doubled': arrays['arr'] * 2}\n"
        "run_worker_loop({'echo': echo})\n",
        encoding="utf-8",
    )

    class _TempScriptWorker(MLWorkerClient):
        async def _spawn_process_locked(self) -> asyncio.subprocess.Process:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                str(worker_script),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._proc = proc
            return proc

    w = _TempScriptWorker("echo")
    arr = np.array([1.5, -2.5, 4.0], dtype=np.float32)
    payload, out_arrays = await w.call("echo", payload={"msg": "hi"}, arrays={"arr": arr})
    assert payload == {"echo": "hi"}
    assert np.allclose(out_arrays["doubled"], arr * 2)
    pid = w.pid
    assert pid is not None
    await w.stop()
    assert not w.is_running
    assert not Path(f"/proc/{pid}").exists()


@pytest.mark.asyncio
async def test_ml_worker_cancel_and_restart_replays_init(tmp_path: Path) -> None:
    """Cancelled calls never desync replies, and killed workers transparently replay init."""
    worker_script = tmp_path / "stateful_worker.py"
    worker_script.write_text(
        "import time\n"
        "from music_assistant.helpers.ml_worker import run_worker_loop\n"
        "state = {'factor': None}\n"
        "def init(payload, _arrays):\n"
        "    state['factor'] = payload['factor']\n"
        "    return {'ok': True}\n"
        "def slow_mul(payload, arrays):\n"
        "    if state['factor'] is None:\n"
        "        raise RuntimeError('not initialized')\n"
        "    time.sleep(payload.get('delay', 0.0))\n"
        "    return {'tag': payload['tag']}, {'out': arrays['x'] * state['factor']}\n"
        "run_worker_loop({'init': init, 'slow_mul': slow_mul})\n",
        encoding="utf-8",
    )

    class _TempWorker(MLWorkerClient):
        async def _spawn_process_locked(self) -> asyncio.subprocess.Process:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                str(worker_script),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._proc = proc
            return proc

    w = _TempWorker("stateful")
    await w.call("init", payload={"factor": 3.0})

    # C1: cancel an in-flight call; next call must get its own reply (not the cancelled one)
    slow_task = asyncio.create_task(
        w.call("slow_mul", payload={"tag": "stale", "delay": 0.4}, arrays={"x": np.array([1.0])})
    )
    await asyncio.sleep(0.05)
    slow_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await slow_task

    # Next call must transparently respawn, replay init (factor=3.0), and return tag='fresh'
    res, arrays = await w.call(
        "slow_mul", payload={"tag": "fresh", "delay": 0.0}, arrays={"x": np.array([2.0])}
    )
    assert res["tag"] == "fresh"
    assert np.allclose(arrays["out"], np.array([6.0]))

    # C2: hard-kill the worker; next call must transparently respawn and replay init
    assert w._proc is not None
    w._proc.kill()
    await w._proc.wait()
    res2, arrays2 = await w.call(
        "slow_mul", payload={"tag": "after_kill", "delay": 0.0}, arrays={"x": np.array([4.0])}
    )
    assert res2["tag"] == "after_kill"
    assert np.allclose(arrays2["out"], np.array([12.0]))
    await w.stop()


@pytest.mark.asyncio
async def test_ml_worker_stop_with_stderr_drain_never_raises_cancelled(tmp_path: Path) -> None:
    """stop() through the real spawn path (stderr drain task) returns normally, every time."""
    (tmp_path / "noisy_worker_mod.py").write_text(
        "import sys\n"
        "from music_assistant.helpers.ml_worker import run_worker_loop\n"
        "def ping(payload, _arrays):\n"
        "    print('worker log line', file=sys.stderr, flush=True)\n"
        "    return {'pong': payload['n']}\n"
        "run_worker_loop({'ping': ping})\n",
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[2]
    for n in range(5):
        w = MLWorkerClient(
            "noisy_worker_mod",
            env_overrides={"PYTHONPATH": f"{tmp_path}:{repo_root}"},
        )
        payload, _ = await w.call("ping", payload={"n": n})
        assert payload == {"pong": n}
        pid = w.pid
        await w.stop()
        assert not w.is_running
        assert not Path(f"/proc/{pid}").exists()
