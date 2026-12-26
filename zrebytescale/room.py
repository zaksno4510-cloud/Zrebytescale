"""空いているメモリに合わせて、同時に進める数を決める。

大きな絵は、場所に分けて少しずつ作る。何か所を同時に進めるかは、機械の空きメモリと、1 か所が使うメモリから決めるので、
メモリの少ない機械では、時間はかかっても、落ちずに最後まで作れる。
連番では何枚かを同時に描くので、1 枚の中で使うプロセッサの数は、いま描いている枚数で割って決める（drawing・share）。
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from threading import Lock

import cv2

USE = .6             # 空きメモリのうち、使ってよい割合


def free() -> float:
    """いま空いているメモリ（バイト）。聞けない機械では 8 GB と見なす"""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in "total free page page_free room room_free more".split()]
            now = Status(length=ctypes.sizeof(Status))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(now)):
                return float(now.free)
        else:
            return float(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        pass
    return 8e9


_lock, _drawing = Lock(), []                                                     # いま描いている絵の、それぞれが使ってよいプロセッサの数


@contextmanager
def drawing(cores: int):
    """何枚かを同時に描く時の、1 枚。cores：全部で使ってよいプロセッサの数"""
    with _lock:
        _drawing.append(cores)
    try:
        yield
    finally:
        with _lock:
            _drawing.remove(cores)


def share() -> int:
    """1 枚を描くのに、いま使ってよいプロセッサの数"""
    with _lock:
        return -(-max(_drawing) // len(_drawing)) if _drawing else max(1, cv2.getNumThreads())


def at_once(need: float, most: int = 4) -> int:
    """1 か所に need バイト使う仕事を、いくつ同時に進めるか"""
    return max(1, min(share(), most, int(USE * free() / need)))
