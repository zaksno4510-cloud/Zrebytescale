# 元：長編制作デスク v2.14 anime/picfile.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""現場の絵の読み書き (独立 1, 2026-12-20): a picture read with what its file said of itself, and written the same way.

PNG・TGA・TIFF・BMP・JPEG・WebP. What a studio's next tool looks at is not only the pixels: the dpi, the colour profile, the kind of
file, whether the colours are flat (二値・色数の決まったセル). Info carries them over, so an enlarged cel goes back into the same folder
of the same tool. The user, 2026-12-20: 「制作現場に組み込めるように」.

  hard    the colours of a picture with no soft edges (a scanned line made 二値, a painted cel): each of its pixels is one of a few
          colours, and almost none lies between its two neighbours. None for any other picture.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

SUFFIXES = (".png", ".tga", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg", ".webp")
CLEAR = (".png", ".tga", ".tif", ".tiff", ".webp")          # can hold a clear background
GROWN = "Zrebytescale; enlarged "                       # 大きくした絵に付ける印（Exif の Software）。もう一度大きくする時に、元の絵から作るよう知らせるため
MARKED = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".webp")
NOTED = tuple(s for s in SUFFIXES if s != ".bmp")           # 説明（Info.note）を書き込める
XMP = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
       'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:description><rdf:Alt><rdf:li xml:lang="x-default">%s</rdf:li></rdf:Alt></dc:description>'
       '</rdf:Description></rdf:RDF></x:xmpmeta>')
HARD_MOST = 128       # colours at most
SOFT = .02            # of the pixels at an edge: this many between their two neighbours, and the edges are soft


class PicFileError(ValueError):
    pass


@dataclass
class Info:
    suffix: str = ".png"
    mode: str = "RGBA"
    dpi: tuple | None = None
    icc: bytes | None = None
    compression: str | None = None
    deep: bool = False            # more than 8 bits a channel in the file: read as 8
    note: str | None = None       # words to write into the file (NOTED)
    grown: float = 1.             # このソフトで、もう何倍に大きくしてあるか


def is_picture(path) -> bool:
    return Path(path).suffix.lower() in SUFFIXES


def grown(im: Image.Image) -> float:
    """このソフトで大きくした絵なら、その倍率。ほかの絵は 1"""
    try:
        if im.format == "PNG" and "exif" not in im.info:                 # 印の無い PNG で、絵ぜんたいを読みに行かない
            return 1.
        said = str(im.getexif().get(305, ""))
        return max(float(said[len(GROWN):].rstrip("x")), 1.) if said.startswith(GROWN) else 1.
    except Exception:                                                     # 壊れた Exif は、よくある。絵は読めるので、印だけをあきらめる
        return 1.


def size(path) -> tuple[int, int]:
    """(幅, 高さ)。read が返す絵と同じ、「横向き」の印のとおりに起こした後の大きさ。中身は読まない"""
    with Image.open(path) as im:
        marked = im.format != "PNG" or any(n in im.info for n in ("exif", "Raw profile type exif", "XML:com.adobe.xmp"))      # 印の無い PNG で、絵ぜんたいを読みに行かない
        try:
            turned = marked and im.getexif().get(274) in (5, 6, 7, 8)
            if turned and im.format == "TIFF":                            # 新しい Pillow は、TIFF だけは、開いた時にもう起こした大きさを言う
                turned = im.size == (im.tag_v2.get(256), im.tag_v2.get(257))
        except Exception:                                                 # 壊れた Exif は、よくある
            turned = False
        return im.size[::-1] if turned else im.size


def read(path) -> tuple[np.ndarray, Info]:
    """(RGBA uint8, what the file said)."""
    path = Path(path)
    if not is_picture(path):
        raise PicFileError(f"{path.name}：読める絵は {'・'.join(s[1:] for s in SUFFIXES)} です")
    try:
        with Image.open(path) as im:
            im.load()
            if im.mode == "CMYK":
                raise PicFileError(f"{path.name}：CMYK の絵です。RGB で書き出した物を渡してください")
            if getattr(im, "n_frames", 1) > 1:
                raise PicFileError(f"{path.name}：一つのファイルに {im.n_frames} 枚入っています。1 枚ずつに分けてください")
            deep = im.mode.startswith(("I", "F")) or (path.suffix.lower() == ".png" and _bits(path) > 8)
            dpi = im.info.get("dpi")
            info = Info(path.suffix.lower(), im.mode, tuple(float(v) for v in dpi) if dpi and min(dpi) > 0 else None,
                        im.info.get("icc_profile"), im.info.get("compression"), deep, grown=grown(im))
            if im.format != "TIFF":                          # TIFF は、読んだ時に Pillow が起こしている（もう一度起こすと、古い Pillow では 2 回まわる）
                im = ImageOps.exif_transpose(im)             # 写真の「横向き」の印：書く時には残らないので、先に起こす
            if im.mode.startswith(("I", "F")):
                a = np.nan_to_num(np.asarray(im).astype(np.float64), posinf=0, neginf=0)
                im = Image.fromarray(np.clip(np.rint(a / _white(im.mode, path, a) * 255), 0, 255).astype(np.uint8))
            return np.asarray(im.convert("RGBA")).copy(), info
    except PicFileError:
        raise
    except (OSError, SyntaxError, ValueError) as error:
        raise PicFileError(f"{path.name}：開けません（壊れているか、途中までの書き出しです）") from error


def _white(mode: str, path: Path, a: np.ndarray) -> float:
    """いちばん明るい所の値。ファイルの深さで決める（絵の中の値で決めると、暗い絵が明るくなる）"""
    if "16" in mode or path.suffix.lower() == ".png":
        return 65535.
    most = float(a.max())
    whites = (1., 255., 65535., 2. ** 31 - 1) if mode.startswith("F") else (255., 65535., 2. ** 31 - 1)      # 小数・32 ビットは、書いたソフトで違うので、値から見当を付ける
    return next((w for w in whites if most <= w), most)


def _bits(path: Path) -> int:
    with open(path, "rb") as f:
        head = f.read(25)
    return head[24] if len(head) == 25 and head[:4] == b"\x89PNG" else 8


def covers(outs, given) -> bool:
    """書く先 outs のどれかが、渡されたファイル given（元の絵・手本の絵など）と同じか"""
    given = {Path(p).resolve() for p in given}
    return any(Path(p).resolve() in given for p in outs)


def _whole(path: Path, make) -> None:
    """Written whole beside its place first, then put there: a stopped run leaves no half picture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.stem}.{os.getpid()}.part{path.suffix}")
    try:
        make(part)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def copy(src, dst) -> None:
    """ファイルのまま写す"""
    _whole(Path(dst), lambda part: shutil.copyfile(src, part))


def write(path, rgba: np.ndarray, info: Info | None = None) -> None:
    path = Path(path)
    info = info or Info()
    suffix = path.suffix.lower()
    if suffix not in SUFFIXES:
        raise PicFileError(f"{path.name}：書ける絵は {'・'.join(s[1:] for s in SUFFIXES)} です")
    if rgba.ndim == 2:
        rgba = np.dstack([rgba] * 3)
    clear = rgba.shape[2] == 4 and (rgba[..., 3] < 255).any()
    if clear and suffix not in CLEAR:
        raise PicFileError(f"{path.name}：透明な所のある絵は {suffix[1:]} に書けません（{'・'.join(s[1:] for s in CLEAR)} にしてください）")
    if info.note and suffix not in NOTED:
        raise PicFileError(f"{path.name}：{suffix[1:]} には説明を書き込めません（{'・'.join(s[1:] for s in NOTED)} にしてください）")
    had = info.mode in ("RGBA", "LA", "PA")
    a = np.ascontiguousarray(rgba if rgba.shape[2] == 4 and (clear or (had and suffix in CLEAR)) else rgba[..., :3])
    im = Image.fromarray(a)
    grey = a.shape[2] == 3 and (a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all()
    if grey and info.mode == "1" and np.isin(a[..., 0], (0, 255)).all() and suffix in (".png", ".tif", ".tiff", ".bmp"):
        im = Image.fromarray(a[..., 0] > 0)
    elif grey and info.mode[:1] in ("1", "L", "I", "F"):
        im = im.convert("L")
    keep = {}
    if info.dpi and suffix != ".tga":
        keep["dpi"] = info.dpi if suffix not in (".jpg", ".jpeg") else tuple(int(round(v)) for v in info.dpi)
    if info.icc and suffix not in (".tga", ".bmp"):
        keep["icc_profile"] = info.icc
    if suffix == ".tga" and info.compression == "tga_rle":
        keep["compression"] = "tga_rle"
    if suffix in (".tif", ".tiff"):
        keep["compression"] = info.compression if info.compression in ("tiff_lzw", "tiff_adobe_deflate", "packbits", "raw") else "tiff_lzw"
    if suffix in (".jpg", ".jpeg"):
        keep.update(quality=95, subsampling=0)               # 色も 1 画素ずつ書く（まとめて書くと、直した色がまたにじむ）
    if suffix == ".webp":
        keep["lossless"] = True
    if info.note and suffix == ".png":
        keep["pnginfo"] = PngInfo()
        keep["pnginfo"].add_itxt("Description", info.note, "ja", "説明")
    elif info.note and suffix in (".tif", ".tiff"):
        keep["description"] = info.note.encode("utf-8")
    elif info.note and suffix in (".jpg", ".jpeg"):
        keep["comment"] = info.note.encode("utf-8")
    elif info.note and suffix == ".webp":
        keep["xmp"] = (XMP % escape(info.note)).encode("utf-8")
    elif info.note:                                          # tga：255 バイトまで
        keep["id_section"] = info.note.encode("utf-8")[:255].decode("utf-8", "ignore").encode("utf-8")
    if info.grown > 1 and suffix in MARKED:
        keep["exif"] = Image.Exif()
        keep["exif"][305] = f"{GROWN}{info.grown:.4g}x"
    _whole(path, lambda part: im.save(part, **keep))


def hard(rgba: np.ndarray, most: int = HARD_MOST) -> np.ndarray | None:
    """(n, 4) colours of a picture with no soft edges, or None."""
    flat = rgba.reshape(-1, rgba.shape[2]).astype(np.uint32)
    code = flat[:, 0] | flat[:, 1] << 8 | flat[:, 2] << 16 | (flat[:, 3] if flat.shape[1] == 4 else 255) << 24
    few = np.unique(code[:: max(1, len(code) // 20000)])
    if len(few) > most:
        return None
    found = np.unique(code)
    if not 2 <= len(found) <= most:
        return None
    a = rgba.astype(np.int16)
    at = soft = 0
    for b, p, c in ((a[:, :-2], a[:, 1:-1], a[:, 2:]), (a[:-2], a[1:-1], a[2:])):
        off = (b != p).any(-1) & (p != c).any(-1) & (b != c).any(-1)
        v, u = (c - b)[off].astype(np.float32), (p - b)[off].astype(np.float32)
        t = (u * v).sum(1) / np.maximum((v * v).sum(1), 1)
        soft += int(((t > .1) & (t < .9) & (np.abs(u - t[:, None] * v).max(1) < 12)).sum()) if len(v) else 0
        at += int((b != p).any(-1).sum())
    if soft > SOFT * max(at, 1):
        return None
    return np.stack([found & 255, found >> 8 & 255, found >> 16 & 255, found >> 24], 1).astype(np.uint8)
