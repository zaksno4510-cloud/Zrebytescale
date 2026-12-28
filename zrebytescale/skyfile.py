"""望遠鏡の写真の読み書き：FITS、16 ビット・小数の TIFF / PNG、惑星カメラの動画（SER）。数値は 32 ビットの小数のまま扱い、丸めない。

FITS は、公開されている規格（2880 バイトごとの区切り、80 字ごとの見出し）から書いた、読み書きに要る分だけの物。他のコードは使っていない。
"""
from __future__ import annotations

import struct
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import room

FITS = (".fits", ".fit", ".fts")
OTHER = (".tif", ".tiff", ".png", ".ser")
FILM = (".avi", ".mov", ".mp4", ".mkv")            # 月・惑星の動画だけで使う
TYPES = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}
BLOCK = 2880
HOLD = .25               # 読んだ写真を取っておくのに使う、空きメモリの割合
BAYER = ("RGGB", "BGGR", "GRBG", "GBRG")          # 1 画素に 1 色だけ写るカラーカメラの、左上 2×2 画素の色（左上・右上・左下・右下）
SER_BAYER = {8: "RGGB", 9: "GRBG", 10: "GBRG", 11: "BGGR"}


class SkyFileError(ValueError):
    pass


@dataclass
class Photos:
    """1 つのファイルの中の写真。at(i) で i 枚目を (h, w, 色) の float32 に"""
    path: Path
    many: int
    size: tuple                          # (h, w, 色)
    at: object
    cards: dict = field(default_factory=dict)
    fits: bool = False
    bayer: str | None = None             # カラーカメラの、色の並び（補う前の生の写真の時）
    white: float | None = None           # いちばん明るい時の数。ファイルの数の形で決まる（中身の明るさからは決めない）。小数の写真では None


def is_sky(path) -> bool:
    return Path(path).suffix.lower() in FITS + OTHER


def _cards(f, name) -> tuple[dict, bytes]:
    """見出し 1 つ分：(値, 元の並び)"""
    out, raw = {}, b""
    while True:
        block = f.read(BLOCK)
        if len(block) < BLOCK:
            raise SkyFileError(f"{name}：FITS の見出しが途中で切れています")
        raw += block
        for i in range(0, BLOCK, 80):
            c = block[i:i + 80].decode("ascii", "replace")
            key = c[:8].strip()
            if key == "END":
                return out, raw
            if c[8:10] != "= " or not key:
                continue
            v = c[10:].strip()
            if v.startswith("'"):
                end, text = 1, ""
                while end < len(v):                                      # '' は、' 1 つ
                    if v[end] == "'":
                        if v[end:end + 2] == "''":
                            text, end = text + "'", end + 2
                            continue
                        break
                    text, end = text + v[end], end + 1
                out.setdefault(key, text.rstrip())
                continue
            v = v.split("/")[0].strip()
            try:
                out.setdefault(key, {"T": True, "F": False}[v] if v in ("T", "F") else int(v) if v.lstrip("+-").isdigit() else float(v.replace("D", "E")))
            except ValueError:
                out.setdefault(key, v)


def _fits(path: Path) -> Photos:
    with open(path, "rb") as f:
        first, at = None, 0
        while True:
            try:
                c, _ = _cards(f, path.name)
            except SkyFileError:
                if first is None or f.tell() < path.stat().st_size:
                    raise
                raise SkyFileError(f"{path.name}：絵の入っていない FITS です") from None
            if first is None:
                if c.get("SIMPLE") is not True:
                    raise SkyFileError(f"{path.name}：FITS ではありません")
                first = c
            n = int(c.get("NAXIS", 0))
            size = [int(c.get(f"NAXIS{i + 1}", 0)) for i in range(n)]
            if c.get("ZIMAGE") is True:
                raise SkyFileError(f"{path.name}：圧縮された FITS（.fz）です。圧縮しない FITS に直してください")
            much = int(np.prod(size, dtype=np.int64)) if n else 0
            if n >= 2 and much and (c is first or c.get("XTENSION", "").startswith("IMAGE")):
                at = f.tell()
                break
            f.seek((abs(int(c.get("BITPIX", 8))) // 8 * int(c.get("GCOUNT", 1)) * (int(c.get("PCOUNT", 0)) + much) + BLOCK - 1) // BLOCK * BLOCK, 1)
            if f.tell() >= path.stat().st_size:
                raise SkyFileError(f"{path.name}：絵の入っていない FITS です")
    if c.get("BITPIX") not in TYPES:
        raise SkyFileError(f"{path.name}：読めない数の形です（BITPIX {c.get('BITPIX')}）")
    size = size[:2] + [q for q in size[2:] if q > 1]
    if len(size) > 3:
        raise SkyFileError(f"{path.name}：軸が {len(size)} 本あります。写真 1 枚か、写真の束にしてください")
    w, h, deep = (*size, 1)[:3]
    kind, scale, zero, blank = np.dtype(TYPES[c["BITPIX"]]), float(c.get("BSCALE", 1)), float(c.get("BZERO", 0)), c.get("BLANK")
    if path.stat().st_size < at + h * w * deep * kind.itemsize:
        raise SkyFileError(f"{path.name}：絵のデータが途中で切れています")
    data = np.memmap(path, kind, "r", at, (deep, h, w))
    colour = deep == 3
    cards = {**first, **{k: v for k, v in c.items() if k not in ("XTENSION", "PCOUNT", "GCOUNT")}}
    bayer = str(cards.get("BAYERPAT", "")).upper().strip()

    def one(i: int) -> np.ndarray:
        a = np.asarray(data if colour else data[i])
        out = np.float32(np.float64(a) * scale + zero) if scale != 1 or zero or kind.itemsize > 4 else np.float32(a)
        if blank is not None and kind.kind in "iu":
            out[a == blank] = np.nan
        return np.ascontiguousarray(out.transpose(1, 2, 0)) if colour else out[..., None]
    return Photos(path, 1 if colour else deep, (h, w, 3 if colour else 1), one, cards, True, bayer if bayer in BAYER and not colour else None, {8: 255., 16: 65535.}.get(c["BITPIX"]))


def _ser(path: Path) -> Photos:
    with open(path, "rb") as f:
        head = f.read(178)
    if len(head) < 178 or not head.startswith(b"LUCAM"):
        raise SkyFileError(f"{path.name}：SER ではありません")
    colour, _, w, h, deep, many = struct.unpack("<6i", head[18:42])
    planes, kind = 3 if colour in (100, 101) else 1, np.dtype("<u2" if deep > 8 else "u1")
    much = h * w * planes * kind.itemsize
    many = min(many, (path.stat().st_size - 178) // much if much > 0 else 0)
    if many < 1 or min(h, w) < 1:
        raise SkyFileError(f"{path.name}：写真が入っていません")
    data = np.memmap(path, kind, "r", 178, (many, h, w, planes))

    def one(i: int) -> np.ndarray:
        a = np.float32(data[i])
        return a[..., ::-1].copy() if colour == 101 else a
    return Photos(path, many, (h, w, planes), one, bayer=SER_BAYER.get(colour), white=255. if deep <= 8 else 65535.)


_kept: OrderedDict = OrderedDict()                   # 読んだ写真（ファイルの数の形のまま）。空きメモリの一部だけを使い、古い物から手放す
_lock = threading.Lock()


def _pixels(path: Path, key: tuple) -> np.ndarray:
    with _lock:
        if key in _kept:
            _kept.move_to_end(key)
            return _kept[key]
    a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise SkyFileError(f"{path.name}：開けません")
    a = a[..., None] if a.ndim == 2 else a[..., 2::-1] if a.shape[2] >= 3 else a[..., :1]
    if a.shape[2] == 3 and (a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all():
        a = a[..., :1]
    a = np.ascontiguousarray(a)
    with _lock:
        _kept[key] = a
        much = sum(q.nbytes for q in list(_kept.values()))
        while len(_kept) > 1 and much > HOLD * (room.free() + much):
            much -= _kept.popitem(last=False)[1].nbytes
    return a


def _other(path: Path) -> Photos:
    seen = path.stat()
    key = path, seen.st_mtime_ns, seen.st_size
    a = _pixels(path, key)
    out = Photos(path, 1, a.shape, lambda i: np.float32(_pixels(path, key)), white=float(np.iinfo(a.dtype).max) if a.dtype.kind == "u" else None)
    weakref.finalize(out, _kept.pop, key, None)                         # もう使わない写真は、持っていない
    return out


def _film(path: Path) -> Photos:
    """ふつうの動画（8 ビット）。前から順に読むと速い"""
    def start():
        f = cv2.VideoCapture(str(path))
        if not f.isOpened():
            raise SkyFileError(f"{path.name}：動画を開けません")
        return f
    film = start()
    done, a = film.read()
    if not done:
        raise SkyFileError(f"{path.name}：動画にコマがありません")
    many, grey = max(int(film.get(cv2.CAP_PROP_FRAME_COUNT)), 1), bool((a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all())
    state = {"film": film, "next": 1, "last": a}

    def one(i: int) -> np.ndarray:
        if i < state["next"] - 1:                                        # 戻る時は、最初から（途中へ飛ぶと、コマがずれる動画がある）
            state["film"].release()
            state.update(film=start(), next=0, last=None)
        while state["next"] <= i:
            if state["next"] == i:
                done, b = state["film"].read()
            else:
                done, b = state["film"].grab(), None
            if not done:
                raise SkyFileError(f"{path.name}：{state['next']} コマ目から先が読めません")
            state["next"] += 1
            state["last"] = b
        b = np.float32(state["last"])
        return b[..., :1].copy() if grey else b[..., ::-1].copy()
    return Photos(path, many, (*a.shape[:2], 1 if grey else 3), one, white=255.)


def opened(path, film: bool = False) -> Photos:
    path = Path(path)
    suffix = path.suffix.lower()
    if film and suffix in FILM:
        return _film(path)
    if not is_sky(path):
        raise SkyFileError(f"{path.name}：読めるのは {'・'.join(s[1:] for s in FITS + OTHER)} です")
    try:
        return _fits(path) if suffix in FITS else _ser(path) if suffix == ".ser" else _other(path)
    except OSError as error:
        raise SkyFileError(f"{path.name}：開けません") from error


def _card(key: str, value, note: str = "") -> bytes:
    if isinstance(value, bool):
        v = f"{'T' if value else 'F':>20}"
    elif isinstance(value, (int, np.integer)):
        v = f"{int(value):>20}"
    elif isinstance(value, (float, np.floating)):
        v = f"{float(value):>20.12G}"
        v = v if any(q in v for q in ".EN") else f"{v.strip()}.0".rjust(20)
    else:
        v = "'" + str(value).encode("ascii", "replace").decode().replace("'", "''")[:66].ljust(8) + "'"
    return f"{key[:8]:<8}= {v:<20}{' / ' + note if note else ''}"[:80].ljust(80).encode("ascii", "replace")


def write_fits(path, planes, cards: dict | None = None, history=()) -> None:
    """planes：1 枚の絵か、{名前: 絵} の並び（2 枚目からは、続きの絵として入れる）。絵は (h, w) か (h, w, 3)"""
    planes = planes if isinstance(planes, dict) else {"SCI": planes}
    out = b""
    for i, (name, a) in enumerate(planes.items()):
        a = np.asarray(a, np.float32)
        a = a[..., 0] if a.ndim == 3 and a.shape[2] == 1 else a.transpose(2, 0, 1) if a.ndim == 3 else a
        c = [_card("SIMPLE", True, "FITS standard")] if i == 0 else [_card("XTENSION", "IMAGE")]
        c += [_card("BITPIX", -32), _card("NAXIS", a.ndim)] + [_card(f"NAXIS{j + 1}", n) for j, n in enumerate(a.shape[::-1])]
        c += [_card("EXTEND", len(planes) > 1)] if i == 0 else [_card("PCOUNT", 0), _card("GCOUNT", 1)]
        c += [_card("EXTNAME", name)] + ([_card(k, *(v if isinstance(v, tuple) else (v,))) for k, v in (cards or {}).items()] if i == 0 else [])
        if i == 0:
            c += [f"HISTORY {line.encode('ascii', 'replace').decode()}"[:80].ljust(80).encode() for line in history]
        head = b"".join(c) + b"END".ljust(80)
        body = a.astype(">f4").tobytes()
        out += head.ljust((len(head) + BLOCK - 1) // BLOCK * BLOCK) + body.ljust((len(body) + BLOCK - 1) // BLOCK * BLOCK, b"\0")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.part")
    try:
        part.write_bytes(out)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def write_picture(path, a: np.ndarray, low: float = 0., high: float | None = None) -> None:
    """16 ビットの TIFF か PNG：low を 0、high を 65535 に"""
    path = Path(path)
    high = float(np.nanmax(a)) if high is None else high
    q = np.uint16(np.rint(np.clip((np.nan_to_num(a, nan=low) - low) / max(high - low, 1e-9), 0, 1) * 65535))
    done, data = cv2.imencode(path.suffix.lower(), q[..., ::-1] if q.ndim == 3 and q.shape[2] == 3 else q)
    if not done:
        raise SkyFileError(f"{path.name}：書けません")
    path.parent.mkdir(parents=True, exist_ok=True)
    data.tofile(path)
