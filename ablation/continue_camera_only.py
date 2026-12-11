"""Finish already-running camera seeds, then run the remaining camera variant.

Used to remove queued phone jobs without interrupting active camera training.
"""
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER_PID = 35320
CHILDREN = {5: 43784, 10: 41620, 15: 41752}
OUT = ROOT / 'outputs' / 'ablation'
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
kernel.OpenProcess.restype = wintypes.HANDLE
kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
kernel.WaitForSingleObject.restype = wintypes.DWORD
kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
kernel.GetExitCodeProcess.restype = wintypes.BOOL
kernel.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
kernel.TerminateProcess.restype = wintypes.BOOL
kernel.CloseHandle.argtypes = (wintypes.HANDLE,)


def open_process(pid, access):
    handle = kernel.OpenProcess(access, False, pid)
    if not handle:
        raise OSError(ctypes.get_last_error(), f'Cannot open process {pid}')
    return handle


def status(seed, state, **extra):
    folder = OUT / 'mscale' / f'seed_{seed}' / 'camera'
    path = folder / 'status.json'
    data = {'status': state, 'variant': 'mscale', 'source': 'camera', 'seed': seed,
            'updated_utc': datetime.now(timezone.utc).isoformat(), **extra}
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def main():
    handles = {}
    parent = None
    try:
        for seed, pid in CHILDREN.items():
            handles[seed] = open_process(pid, 0x00100000 | 0x1000)
            if kernel.WaitForSingleObject(handles[seed], 0) != 258:
                raise RuntimeError(f'Camera seed {seed} is no longer running')
        parent = open_process(LAUNCHER_PID, 0x00100000 | 0x0001)
        if kernel.WaitForSingleObject(parent, 0) != 258:
            raise RuntimeError('The previous launcher is no longer running')
        if not kernel.TerminateProcess(parent, 0):
            raise OSError(ctypes.get_last_error(), 'Unable to stop previous launcher')
        kernel.WaitForSingleObject(parent, 10000)
        print('Stopped the old scheduler; camera training processes continue.', flush=True)
        pending = dict(handles)
        failed = False
        while pending:
            for seed, handle in list(pending.items()):
                result = kernel.WaitForSingleObject(handle, 0)
                if result == 258:
                    continue
                if result != 0:
                    raise OSError(ctypes.get_last_error(), f'Cannot wait for seed {seed}')
                code = wintypes.DWORD()
                if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                    raise OSError(ctypes.get_last_error(), f'Cannot read seed {seed} exit code')
                folder = OUT / 'mscale' / f'seed_{seed}' / 'camera'
                completed = code.value == 0 and (folder / 'best_test_metrics.json').is_file()
                status(seed, 'completed' if completed else 'failed', return_code=code.value)
                print(f'Mscale camera seed {seed} finished: exit={code.value}', flush=True)
                failed |= not completed
                del pending[seed]
            if pending:
                time.sleep(10)
        if failed:
            raise RuntimeError('At least one Mscale camera run failed; DPA was not started')
        command = [sys.executable, '-u', str(ROOT / 'ablation/run_ablation.py'),
                   '--config', 'ablation/ablation.yaml', '--device', 'cuda:0',
                   '--variant', 'dpa', '--source', 'camera']
        print('Starting DPA camera seeds 5, 10 and 15.', flush=True)
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode:
            raise SystemExit(result.returncode)
        print('Camera-only ablation complete.', flush=True)
    finally:
        for handle in handles.values():
            kernel.CloseHandle(handle)
        if parent:
            kernel.CloseHandle(parent)


if __name__ == '__main__':
    # One-time handoff; process IDs expire and must be rechecked before reuse.
    if '--confirm-live-pids' not in sys.argv:
        raise SystemExit('One-time handoff: verify all process IDs before using --confirm-live-pids.')
    main()
