"""Hold a Windows 'system required' request while a given process is alive.

Usage: python scripts/keep_awake.py <pid>
Uses SetThreadExecutionState (the API media players use); it changes no power
settings and the request disappears when this helper exits.
"""

import ctypes
import sys
import time

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def alive(pid: int) -> bool:
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(handle)
    return code.value == 259  # STILL_ACTIVE


if __name__ == "__main__":
    pid = int(sys.argv[1])
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    while alive(pid):
        time.sleep(30)
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
