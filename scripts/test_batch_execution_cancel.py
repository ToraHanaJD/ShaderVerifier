"""Windows integration check for the lifetime of a cancelled mixed batch."""
import ctypes as c
from ctypes import wintypes as w
import json
from pathlib import Path
import subprocess
import sys
import time


class Entry(c.Structure):
    _fields_ = [("size", w.DWORD), ("usage", w.DWORD), ("pid", w.DWORD),
                ("heap", c.c_size_t), ("module", w.DWORD), ("threads", w.DWORD),
                ("parent", w.DWORD), ("priority", w.LONG), ("flags", w.DWORD),
                ("exe", w.WCHAR * 260)]


def processes():
    api = c.WinDLL("kernel32", use_last_error=True)
    api.CreateToolhelp32Snapshot.restype = w.HANDLE
    handle = w.HANDLE(api.CreateToolhelp32Snapshot(2, 0))
    if handle.value == w.HANDLE(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        item = Entry(size=c.sizeof(Entry))
        found = api.Process32FirstW(handle, c.byref(item))
        result = {}
        while found:
            result[item.pid] = (item.parent, item.exe.lower())
            found = api.Process32NextW(handle, c.byref(item))
        if not result:
            raise c.WinError(c.get_last_error())
        return result
    finally:
        api.CloseHandle(handle)


def main(exe, root):
    root.mkdir()
    manifest = root / "batch.json"
    jobs = []
    for i, mode in enumerate(["bmc", "liveness"] * 4):
        args = ["protocol", "--model", "protocols/templates/UERenderResourceFence.json", "--mode", mode,
                "--solver", "z3", "--receipt-out", str(root / f"{i}.json")]
        if mode == "bmc":
            args += ["--bmc-depth", "16"]
        else:
            args += ["--tlc-work-dir", str(root / "tlc")]
        jobs.append(dict(id=str(i), args=args))
    manifest.write_text(json.dumps(jobs), encoding="utf-8")
    proc = subprocess.Popen([exe, "batch", "--manifest", str(manifest), "--jobs", "4"])
    children = {proc.pid}
    try:
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline and proc.poll() is None:
            table = processes()
            while extra := {pid for pid, (ppid, _) in table.items() if ppid in children} - children:
                children.update(extra)
            active = {table[pid][1] for pid in children if pid in table}
            if {"java.exe", "z3.exe"} <= active:
                break
            time.sleep(0.02)
        else:
            raise AssertionError("did not observe concurrent Java and Z3 descendants")
    finally:
        proc.kill()
        proc.wait(timeout=5)
    for _ in range(200):
        alive = children.intersection(processes())
        if not alive:
            return
        time.sleep(0.05)
    raise AssertionError(f"surviving batch processes {alive}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
