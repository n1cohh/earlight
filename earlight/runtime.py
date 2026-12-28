"""Loading the text reader on a Windows that lacks the Visual C++ files it needs.

The msvc-runtime package puts Microsoft's copies in the Python folder, where Windows does
not look for them, so they are loaded by hand.
"""
from __future__ import annotations

import sys
from pathlib import Path

HELP = """Earlight cannot start: Windows is missing the Microsoft Visual C++ files.
Install the X64 file from this page, then start Earlight again:
https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist"""


class Missing(RuntimeError):
    pass


def prepare() -> None:
    if sys.platform == "win32":
        import ctypes
        for name in ("vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll"):
            try:
                ctypes.WinDLL(str(Path(sys.prefix) / name))
            except OSError:
                pass                        # Windows may have its own
    try:
        import onnxruntime                  # noqa: F401
    except ImportError as e:
        if sys.platform == "win32" and "DLL load failed" in str(e):
            raise Missing(HELP) from e
        raise
