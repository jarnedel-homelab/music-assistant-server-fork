# ruff: noqa: BLE001, D103, PLR0915, PTH113, S110, S603, SIM105, SIM108
# Dev-only profiling script: blind excepts and subprocess use are intentional.
"""
Staged memory, native-allocation, and thread profiler for Music Assistant.

Designed for fast, agent-friendly before/after memory optimization loops:
  - Runs under the same jemalloc config as the production Dockerfile (by default)
  - Captures /proc/self/status, smaps_rollup, top smaps regions, thread names,
    jemalloc mallctl stats (allocated/active/resident/mapped), and tracemalloc
    at each lifecycle stage
  - Optionally wraps the run in `memray --native` to attribute C/C++ (PyTorch,
    librosa, numpy, SQLite, Pillow) and Python allocations together
  - Emits a single diffable JSON report and supports `--compare baseline.json`

Usage:
  .venv/bin/python scripts/perf/profile_memory.py --out mem-baseline.json
  .venv/bin/python scripts/perf/profile_memory.py --with-sonic --memray --out mem-sonic.json
  .venv/bin/python scripts/perf/profile_memory.py --compare mem-baseline.json
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import gc
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, NonCallableMagicMock, patch

# ruff: noqa: T201

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JEMALLOC_CONF = "background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:1000,narenas:2"
JEMALLOC_CANDIDATES = (
    "/usr/lib/libjemalloc.so.2",
    "/usr/lib/x86_64-linux-gnu/libjemalloc.so.2",
    "/usr/lib/aarch64-linux-gnu/libjemalloc.so.2",
    "/usr/lib64/libjemalloc.so.2",
)


def _find_jemalloc() -> str | None:
    for path in JEMALLOC_CANDIDATES:
        if os.path.isfile(path):
            return path
    return None


def _read_proc_status() -> dict[str, float | int]:
    """Read key memory and thread counters from /proc/self/status."""
    wanted = {
        "VmPeak": "vm_peak_mb",
        "VmSize": "vm_size_mb",
        "VmRSS": "rss_mb",
        "RssAnon": "rss_anon_mb",
        "RssFile": "rss_file_mb",
        "RssShmem": "rss_shmem_mb",
        "VmData": "vm_data_mb",
        "VmLib": "vm_lib_mb",
        "VmSwap": "vm_swap_mb",
        "Threads": "threads",
    }
    out: dict[str, float | int] = {}
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return out
    for line in status_path.read_text().splitlines():
        key, _, rest = line.partition(":")
        if key not in wanted:
            continue
        val_str = rest.strip().split()[0]
        if key == "Threads":
            out[wanted[key]] = int(val_str)
        else:
            out[wanted[key]] = round(int(val_str) / 1024.0, 2)
    return out


def _read_smaps_summary(top_n: int = 12) -> dict[str, Any]:
    """Read PSS from smaps_rollup and top RSS regions from /proc/self/smaps."""
    result: dict[str, Any] = {}
    rollup = Path("/proc/self/smaps_rollup")
    if rollup.is_file():
        for line in rollup.read_text().splitlines():
            for field, key in (
                ("Pss:", "pss_mb"),
                ("Pss_Anon:", "pss_anon_mb"),
                ("Pss_File:", "pss_file_mb"),
                ("Private_Dirty:", "private_dirty_mb"),
                ("SwapPss:", "swap_pss_mb"),
            ):
                if line.startswith(field):
                    result[key] = round(int(line.split()[1]) / 1024.0, 2)

    smaps = Path("/proc/self/smaps")
    if smaps.is_file():
        rss: dict[str, int] = defaultdict(int)
        anon: dict[str, int] = defaultdict(int)
        cur = "[anon]"
        for line in smaps.read_text().splitlines():
            parts = line.split()
            if parts and "-" in parts[0] and len(parts) >= 5:
                split_line = line.split(None, 5)
                cur = split_line[5].strip() if len(split_line) > 5 else "[anon]"
            elif line.startswith("Rss:"):
                rss[cur] += int(parts[1])
            elif line.startswith("Anonymous:"):
                anon[cur] += int(parts[1])
        top_regions = []
        for region, kb in sorted(rss.items(), key=lambda x: -x[1])[:top_n]:
            if kb < 512:
                continue
            label = region
            if "/site-packages/" in label:
                label = "site-packages/" + label.split("/site-packages/")[-1]
            top_regions.append(
                {
                    "region": label,
                    "rss_mb": round(kb / 1024.0, 2),
                    "anon_mb": round(anon[region] / 1024.0, 2),
                }
            )
        result["top_regions"] = top_regions
    return result


def _read_threads() -> dict[str, int]:
    """Return thread counts grouped by /proc/self/task/*/comm."""
    task_dir = Path("/proc/self/task")
    if not task_dir.is_dir():
        return {}
    counts: Counter[str] = Counter()
    for comm_file in task_dir.glob("*/comm"):
        try:
            counts[comm_file.read_text().strip()] += 1
        except OSError:
            continue
    return dict(counts.most_common(20))


def _read_jemalloc_stats() -> dict[str, float] | None:
    """Query jemalloc mallctl stats if libjemalloc is preloaded."""
    if "jemalloc" not in os.environ.get("LD_PRELOAD", ""):
        return None
    try:
        lib = ctypes.CDLL(None)
        mallctl = lib.mallctl
        mallctl.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        mallctl.restype = ctypes.c_int

        # Advance epoch so cached stats refresh
        epoch = ctypes.c_uint64(1)
        epoch_sz = ctypes.c_size_t(ctypes.sizeof(epoch))
        if (
            mallctl(
                b"epoch", ctypes.byref(epoch), ctypes.byref(epoch_sz), ctypes.byref(epoch), epoch_sz
            )
            != 0
        ):
            return None

        stats: dict[str, float] = {}
        for name in ("allocated", "active", "metadata", "resident", "mapped", "retained"):
            val = ctypes.c_size_t(0)
            sz = ctypes.c_size_t(ctypes.sizeof(val))
            rc = mallctl(
                f"stats.{name}".encode(),
                ctypes.byref(val),
                ctypes.byref(sz),
                None,
                0,
            )
            if rc == 0:
                stats[f"{name}_mb"] = round(val.value / (1024 * 1024), 2)
        return stats or None
    except Exception:
        return None


def _read_tracemalloc_top(limit: int = 12) -> dict[str, Any]:
    """Return current/peak tracemalloc bytes and top allocation sites."""
    if not tracemalloc.is_tracing():
        return {}
    current, peak = tracemalloc.get_traced_memory()
    snap = tracemalloc.take_snapshot()
    top_sites = []
    for stat in snap.statistics("lineno")[:limit]:
        frame = stat.traceback[0]
        fname = frame.filename.replace(os.sep, "/")
        if "/site-packages/" in fname:
            fname = "site-packages/" + fname.split("/site-packages/")[-1]
        elif str(REPO_ROOT) in fname:
            fname = fname.replace(str(REPO_ROOT) + "/", "")
        top_sites.append(
            {
                "site": f"{fname}:{frame.lineno}",
                "size_mb": round(stat.size / (1024 * 1024), 3),
                "count": stat.count,
            }
        )
    return {
        "current_mb": round(current / (1024 * 1024), 2),
        "peak_mb": round(peak / (1024 * 1024), 2),
        "top_sites": top_sites,
    }


def _take_checkpoint(name: str, *, include_tracemalloc: bool = True) -> dict[str, Any]:
    """Collect a full memory + thread snapshot for one lifecycle stage."""
    print(f"  [checkpoint] {name}", file=sys.stderr, flush=True)
    data: dict[str, Any] = {
        "stage": name,
        "timestamp": round(time.monotonic(), 3),
        "proc": _read_proc_status(),
        "smaps": _read_smaps_summary(),
        "threads_by_name": _read_threads(),
    }
    jem = _read_jemalloc_stats()
    if jem is not None:
        data["jemalloc"] = jem
    if include_tracemalloc:
        data["tracemalloc"] = _read_tracemalloc_top()
    return data


def _create_mock_zeroconf() -> MagicMock:
    from zeroconf.asyncio import AsyncZeroconf  # noqa: PLC0415

    mock_zc = MagicMock(spec=AsyncZeroconf)
    mock_inner_zc = NonCallableMagicMock()
    mock_inner_zc.cache = NonCallableMagicMock()
    mock_inner_zc.cache.cache = {}
    mock_zc.zeroconf = mock_inner_zc
    mock_zc.async_register_service = AsyncMock()
    mock_zc.async_update_service = AsyncMock()
    mock_zc.async_unregister_service = AsyncMock()
    mock_zc.async_close = AsyncMock()
    return mock_zc


async def _run_profile_in_process(args: argparse.Namespace) -> dict[str, Any]:
    """Boot a hermetic MusicAssistant instance and record staged memory checkpoints."""
    if args.tracemalloc:
        tracemalloc.start(10)

    checkpoints: list[dict[str, Any]] = []
    checkpoints.append(_take_checkpoint("01_bare_python", include_tracemalloc=args.tracemalloc))

    t0 = time.monotonic()
    from music_assistant.controllers.config.controller import ConfigController  # noqa: PLC0415
    from music_assistant.mass import MusicAssistant  # noqa: PLC0415

    import_secs = round(time.monotonic() - t0, 3)
    checkpoints.append(_take_checkpoint("02_after_import", include_tracemalloc=args.tracemalloc))

    # Optional: measure importing torch/librosa directly if requested
    if args.with_sonic:
        import librosa  # noqa: F401, PLC0415
        import torch  # noqa: F401, PLC0415

        checkpoints.append(
            _take_checkpoint("02b_after_torch_librosa_import", include_tracemalloc=args.tracemalloc)
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="ma-memprof-"))
    try:
        data_dir = str(tmp_dir)
        cache_dir = str(tmp_dir / ".cache")
        Path(cache_dir).mkdir(parents=True, exist_ok=True)

        allowed_builtins = {
            "builtin",
            "loudness_analysis",
            "playlist_metadata",
            "radio_playlist",
            "sync_group",
        }
        if args.with_smart_fades:
            allowed_builtins.add("smart_fades")

        orig_cfg_setup = ConfigController.setup

        async def patched_cfg_setup(self: ConfigController) -> None:
            await orig_cfg_setup(self)
            for core_module, key, value in (
                ("webserver", "bind_ip", "127.0.0.1"),
                ("webserver", "bind_port", args.port),
                ("webserver", "base_url", f"http://127.0.0.1:{args.port}"),
                ("streams", "bind_ip", "127.0.0.1"),
                ("streams", "publish_ip", "127.0.0.1"),
                ("streams", "bind_port", args.port + 1),
            ):
                self.set_raw_core_config_value(core_module, key, value)

        ConfigController.setup = patched_cfg_setup  # type: ignore[method-assign]

        orig_load_builtin = MusicAssistant._load_builtin_providers

        async def patched_load_builtin(self: MusicAssistant) -> None:
            for domain, manifest in list(self._provider_manifests.items()):
                if manifest.builtin and domain not in allowed_builtins:
                    self._provider_manifests.pop(domain)
            await orig_load_builtin(self)

        MusicAssistant._load_builtin_providers = patched_load_builtin  # type: ignore[method-assign]

        patches = [
            patch(
                "music_assistant.controllers.discovery.controller.AsyncZeroconf",
                return_value=_create_mock_zeroconf(),
            ),
            patch(
                "music_assistant.controllers.discovery.controller.AsyncServiceBrowser",
                return_value=NonCallableMagicMock(),
            ),
            patch(
                "music_assistant.controllers.discovery.controller.async_upnp_search",
                new=AsyncMock(),
            ),
            patch("music_assistant.mass.DEFAULT_PROVIDERS", set()),
        ]
        for p in patches:
            p.start()

        try:
            mass = MusicAssistant(data_dir, cache_dir)
            mass.dev_mode = True
            t_boot = time.monotonic()
            await mass.start()
            boot_secs = round(time.monotonic() - t_boot, 3)
            checkpoints.append(
                _take_checkpoint("03_after_boot", include_tracemalloc=args.tracemalloc)
            )

            # Configure and sync the synthetic test music provider
            if args.tracks > 0:
                await mass.config._create_provider_instance(
                    "test",
                    {
                        "num_artists": max(10, args.tracks // 50),
                        "num_albums": max(20, args.tracks // 10),
                        "num_tracks": args.tracks,
                    },
                )
                await mass.music.start_sync()
                deadline = time.monotonic() + 60.0
                while mass.music.active_sync_tasks and time.monotonic() < deadline:
                    await asyncio.sleep(0.1)
                checkpoints.append(
                    _take_checkpoint("04_after_sync", include_tracemalloc=args.tracemalloc)
                )

                # Run two listing rounds to check steady-state vs growth
                for rnd in (1, 2):
                    await mass.music.tracks.library_items(limit=500, offset=0)
                    await mass.music.albums.library_items(limit=500, offset=0)
                    await mass.music.artists.library_items(limit=500, offset=0)
                    await mass.music.search("Track", limit=50)
                    if rnd == 1:
                        checkpoints.append(
                            _take_checkpoint(
                                "05_after_api_round1", include_tracemalloc=args.tracemalloc
                            )
                        )
                    else:
                        checkpoints.append(
                            _take_checkpoint(
                                "06_after_api_round2", include_tracemalloc=args.tracemalloc
                            )
                        )

            # Force GC and (if glibc) malloc_trim to separate live RAM from allocator retention
            gc.collect()
            if "jemalloc" not in os.environ.get("LD_PRELOAD", ""):
                try:
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass
            await asyncio.sleep(0.2)
            checkpoints.append(
                _take_checkpoint("07_after_gc", include_tracemalloc=args.tracemalloc)
            )

            await mass.stop()
            gc.collect()
            checkpoints.append(
                _take_checkpoint("08_after_stop", include_tracemalloc=args.tracemalloc)
            )
        finally:
            for p in patches:
                p.stop()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "meta": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "allocator": "jemalloc" if "jemalloc" in os.environ.get("LD_PRELOAD", "") else "glibc",
            "malloc_conf": os.environ.get("MALLOC_CONF", ""),
            "tracks": args.tracks,
            "with_sonic": args.with_sonic,
            "with_smart_fades": args.with_smart_fades,
            "import_secs": import_secs,
            "boot_secs": boot_secs,
        },
        "checkpoints": checkpoints,
    }


def _print_summary(report: dict[str, Any]) -> None:
    meta = report["meta"]
    print(
        f"\nMemory profile ({meta['allocator']}, python {meta['python']}, "
        f"tracks={meta['tracks']}, sonic={meta['with_sonic']}, smart_fades={meta['with_smart_fades']})"
    )
    print(f"import={meta['import_secs']}s  boot={meta['boot_secs']}s\n")
    header = (
        f"{'Stage':<30} {'RSS':>7} {'Anon':>7} {'File':>7} {'PSS':>7} "
        f"{'VmLib':>7} {'Thr':>4} {'JemAlloc':>9} {'JemRes':>8}"
    )
    print(header)
    print("-" * len(header))
    for cp in report["checkpoints"]:
        p = cp.get("proc", {})
        s = cp.get("smaps", {})
        j = cp.get("jemalloc", {})
        print(
            f"{cp['stage']:<30} "
            f"{p.get('rss_mb', 0):6.1f}M "
            f"{p.get('rss_anon_mb', 0):6.1f}M "
            f"{p.get('rss_file_mb', 0):6.1f}M "
            f"{s.get('pss_mb', 0):6.1f}M "
            f"{p.get('vm_lib_mb', 0):6.1f}M "
            f"{p.get('threads', 0):>4} "
            f"{j.get('allocated_mb', 0):8.1f}M "
            f"{j.get('resident_mb', 0):7.1f}M"
        )

    # Show top smaps regions and threads at the peak/final active stage (after_gc)
    gc_cp = next((c for c in report["checkpoints"] if c["stage"] == "07_after_gc"), None)
    if gc_cp:
        print("\nTop smaps regions at 07_after_gc:")
        for r in gc_cp.get("smaps", {}).get("top_regions", [])[:10]:
            print(f"  {r['rss_mb']:6.1f}M RSS ({r['anon_mb']:6.1f}M Anon)  {r['region']}")
        print("\nThreads at 07_after_gc:", gc_cp.get("threads_by_name", {}))

    if "memray" in report:
        mr = report["memray"]
        print(
            f"\nMemray native+Python summary: peak={mr.get('peak_memory_mb', '?')} MiB, "
            f"allocations={mr.get('total_allocations', '?')}"
        )
        for row in mr.get("top_allocators", [])[:10]:
            print(f"  {row['size_mb']:7.1f}M  {row['location']}")


def _compare_reports(baseline_path: Path, current: dict[str, Any]) -> int:
    base = json.loads(baseline_path.read_text())
    base_by_stage = {c["stage"]: c for c in base.get("checkpoints", [])}
    print(f"\nComparison vs {baseline_path}:")
    print(f"{'Stage':<30} {'Base Anon':>10} {'Curr Anon':>10} {'Delta':>9} {'Thr':>8}")
    print("-" * 72)
    regressed = False
    for cp in current["checkpoints"]:
        stage = cp["stage"]
        if stage not in base_by_stage:
            continue
        b_anon = base_by_stage[stage].get("proc", {}).get("rss_anon_mb", 0.0)
        c_anon = cp.get("proc", {}).get("rss_anon_mb", 0.0)
        delta = c_anon - b_anon
        b_thr = base_by_stage[stage].get("proc", {}).get("threads", 0)
        c_thr = cp.get("proc", {}).get("threads", 0)
        flag = "  <-- REGRESSION" if delta > max(10.0, b_anon * 0.1) else ""
        if flag:
            regressed = True
        print(
            f"{stage:<30} {b_anon:9.1f}M {c_anon:9.1f}M {delta:+8.1f}M {b_thr:>3}->{c_thr:<3}{flag}"
        )
    return 1 if regressed else 0


def _parse_memray_stats(bin_path: Path) -> dict[str, Any]:
    """Extract agent-readable native+Python summary from a memray capture."""
    memray_bin = str(Path(sys.executable).parent / "memray")
    stats_json_path = bin_path.with_suffix(".stats.json")
    subprocess.run(
        [memray_bin, "stats", "--json", "-o", str(stats_json_path), str(bin_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    raw = json.loads(stats_json_path.read_text())
    meta = raw.get("metadata", {})
    top_allocs = []
    for entry in raw.get("top_locations_by_size", [])[:15]:
        loc = entry.get("location", [])
        if isinstance(loc, list):
            loc_str = ":".join(str(x) for x in loc)
        else:
            loc_str = str(loc)
        top_allocs.append(
            {
                "location": loc_str,
                "size_mb": round(entry.get("size", 0) / (1024 * 1024), 2),
            }
        )
    return {
        "capture_file": str(bin_path),
        "peak_memory_mb": round(meta.get("peak_memory", 0) / (1024 * 1024), 2),
        "total_allocations": raw.get("total_num_allocations", 0),
        "top_allocators": top_allocs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracks", type=int, default=1000, help="Synthetic tracks to sync (0 to skip)"
    )
    parser.add_argument("--port", type=int, default=8198, help="Loopback webserver port")
    parser.add_argument(
        "--with-sonic", action="store_true", help="Import torch+librosa to measure ML overhead"
    )
    parser.add_argument(
        "--with-smart-fades", action="store_true", help="Allow smart_fades builtin provider"
    )
    parser.add_argument(
        "--no-jemalloc", action="store_true", help="Run with glibc instead of libjemalloc"
    )
    parser.add_argument(
        "--tracemalloc", action="store_true", help="Enable Python tracemalloc (slower imports)"
    )
    parser.add_argument("--memray", action="store_true", help="Wrap run in `memray run --native`")
    parser.add_argument(
        "--memray-out", type=Path, default=None, help="Path for .bin memray capture"
    )
    parser.add_argument("--out", type=Path, default=None, help="Write JSON report to this path")
    parser.add_argument(
        "--compare", type=Path, default=None, help="Compare against a baseline JSON"
    )
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    # Outer supervisor: handles jemalloc LD_PRELOAD and/or memray --native wrapping
    if not args._worker:
        env = os.environ.copy()
        if not args.no_jemalloc and "jemalloc" not in env.get("LD_PRELOAD", ""):
            jem = _find_jemalloc()
            if jem:
                env["LD_PRELOAD"] = jem
                env.setdefault("MALLOC_CONF", DEFAULT_JEMALLOC_CONF)

        with tempfile.TemporaryDirectory(prefix="ma-memprof-run-") as run_dir:
            worker_out = Path(run_dir) / "report.json"
            worker_cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_worker",
                f"--tracks={args.tracks}",
                f"--port={args.port}",
                f"--out={worker_out}",
            ]
            if args.with_sonic:
                worker_cmd.append("--with-sonic")
            if args.with_smart_fades:
                worker_cmd.append("--with-smart-fades")
            if args.tracemalloc:
                worker_cmd.append("--tracemalloc")

            memray_bin_file: Path | None = None
            if args.memray:
                memray_exe = str(Path(sys.executable).parent / "memray")
                memray_bin_file = args.memray_out or (Path(run_dir) / "capture.bin")
                cmd = [
                    memray_exe,
                    "run",
                    "--native",
                    "--aggregate",
                    "--force",
                    "-o",
                    str(memray_bin_file),
                    *worker_cmd[1:],
                ]
            else:
                cmd = worker_cmd

            subprocess.run(cmd, env=env, check=True)
            report = json.loads(worker_out.read_text())

            if memray_bin_file and memray_bin_file.is_file():
                report["memray"] = _parse_memray_stats(memray_bin_file)

        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2))
            print(f"Wrote report to {args.out}")

        _print_summary(report)
        if args.compare:
            sys.exit(_compare_reports(args.compare, report))
        return

    # Worker process: runs the actual staged profile
    report = asyncio.run(_run_profile_in_process(args))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
