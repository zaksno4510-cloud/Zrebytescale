# 元：長編制作デスク v2.14 anime/enlargefolder.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""フォルダごと拡大・直す (独立 1「アップスケーラー（直すも含む）」, 2026-12-20).

    python -m zrebytescale folder <フォルダ か 絵 …> -o <出力フォルダ>     既定：2 倍、描き直しの混ぜ具合を絵ごとに決める（auto）
        --method auto|kirei|split|mend|layers|drawn     --scale 2 | --height 2160      --same-size（大きさは変えず、直すだけ）
        --unblur       ぼけを測って戻す    --denoise 4    ノイズをならす     --fill    線ぎわの塗り漏れ・はみ出しを塗る
        --flat 自動|する|しない   色数の決まった絵（二値の線・セル）は、その色だけで拡大する
        --type 元のまま|png|tga|tif     --again（済みの絵も作り直す）     --json（進みを 1 行ずつ JSON で出す。ほかのソフトから呼ぶ時）

The user, 2026-12-20: 「制作現場に組み込めるように　アップスケーラーと中割ソフト　を仕上がったものから独立しようと思う」「（アップスケーラーは）
直すも含めてね」. What a studio hands over is a folder of numbered cels, and it wants the same folder back: the same names, the same kind of
file, dpi and colours, nothing missing. So:
  names     every picture keeps its name and its place in the folder; the originals are never written to
  again     a picture already made from the same original with the same settings is not made again: stopped, it goes on from there
  held      two frames that are the same picture are the same enlarged picture (止め絵 does not shimmer)
  failed    one that cannot be read does not stop the rest: it is named at the end, and the run says it is not whole
  look      the result made small again is set against the original; the ones that moved most are named for a person to look at
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from . import picfile as PF

RECORD = "_拡大の記録.json"
VERSION = 3               # 3: auto and the diagnosis; 2: a veil keeps its thinness (drawing.outline_up); what an older one made is made again
METHODS = ("auto", "kirei", "split", "mend", "layers", "drawn")
LOOK = 30.0            # dB against the original, made small again: below it a person looks
LOOKS = {"kirei": 20.0}      # きれいは、ぼけた絵ほど大きく変えるのが仕事なので、よほどの時だけ
STEP = 0.7             # px of the original
MOST = 8.0
NEEDS = 2400           # bytes a px of the original, at twice its size (split: 10.3 GB for five of 772×1205)


class FolderError(ValueError):
    pass


def pictures(items) -> list[tuple[Path, Path]]:
    """[(file, its place in the output)] of folders (with what is in them, in the order of their names) and single pictures."""
    out, seen = [], {}
    for item in map(Path, items):
        if item.is_dir():
            found = [(f, f.relative_to(item)) for f in sorted(item.rglob("*")) if f.is_file() and PF.is_picture(f) and not f.name.startswith(".")]
        elif item.is_file():
            if not PF.is_picture(item):
                raise FolderError(f"{item.name}：絵ではありません（動画は upscale で）")
            found = [(item, Path(item.name))]
        else:
            raise FolderError(f"ありません: {item}")
        for f, place in found:
            if str(place).lower() in seen:
                raise FolderError(f"同じ名前の絵が二つあります：{seen[str(place).lower()]} と {f}。フォルダを分けて渡してください")
            seen[str(place).lower()] = f
            out.append((f, place))
    if not out:
        raise FolderError("絵がありません")
    return out


def repaired(pic: np.ndarray, denoise: float | None = None, unblur: bool = False, repair: str = "自動") -> tuple[np.ndarray, dict]:
    """(雑音をならし、ぼけを戻した絵, したこと)。repair 自動：測って、傷んでいる時だけ"""
    told: dict = {}
    if repair == "自動":                                    # 傷んでいる所だけを直す。傷んでいない絵には、何もしない
        from ..diagnose import GRAIN, look
        seen = look(pic)
        told["seen"] = seen.dict()
        unblur = unblur or seen.blurred
        denoise = denoise or (min(seen.noise, 8.) if seen.noise > GRAIN else None)
    if denoise:
        from .denoise import denoise_frame
        pic = np.dstack([denoise_frame(np.ascontiguousarray(pic[..., :3]), denoise)[0], pic[..., 3]])
        told["denoise"] = denoise
    if unblur:
        from .unblur import undo
        pic, told["unblur"] = undo(pic)
    return pic, told


def one(rgba: np.ndarray, k: float, method: str = "auto", style: str = "cel", denoise: float | None = None, fill: bool = False,
        flat: str = "自動", unblur: bool = False, thick: float = 0.0, ink: float = 1.0, repair: str = "自動") -> tuple[np.ndarray, dict]:
    """(the picture k times as large, what was done). k = 1: mended at its own size."""
    from . import hardup as HU
    if not 1 <= k <= MOST:
        raise FolderError(f"倍率は 1〜{MOST:g} です（1 は大きさを変えずに直すだけ）")
    told: dict = {}
    pic = np.ascontiguousarray(rgba)
    colours = None if flat == "しない" else PF.hard(pic) if flat == "自動" else _colours(pic)
    if fill:
        from .fill import fix
        pic, rep = fix(pic)
        told["fill"] = {"holes": rep.holes, "spills": rep.spills, "px": rep.pixels}
    size = (int(round(pic.shape[1] * k)), int(round(pic.shape[0] * k)))
    if colours is not None:
        if fill:                                          # the fill's own colour is one of the picture's
            pic = _snap(pic, colours)
        return (HU.enlarge(pic, size, colours) if k > 1 else pic), {**told, "way": "色数のまま", "colours": len(colours)}
    if method == "kirei":                                 # アニメ絵を、描き上げたようにきれいに。傷みは自分で読んで直す
        if denoise or unblur or thick or ink != 1:
            raise FolderError("--method kirei は、ぼけ・雑音・線の太さを自分で決めます。--unblur・--denoise・--thick・--ink は付けずに使ってください")
        from ..kirei import enlarge
        out, how = enlarge(pic, size)
        return out, {**told, "way": "kirei", **how}
    pic, did = repaired(pic, denoise, unblur, repair)
    told.update(did)
    if k == 1 and method in ("auto", "split", "layers"):
        if not (denoise or fill or unblur or repair == "自動"):
            raise FolderError("大きさを変えずに直す時は、--unblur（ぼけを戻す）・--denoise・--fill か、--method kirei（きれいにする）・mend・drawn（線を引き直す）を付けてください")
        return pic, {**told, "way": "直すだけ"}
    if method == "auto":
        if thick or ink != 1:                             # 線の太さ・濃さを変える時は、線を描き直した絵だけを使う
            method = "split"
        else:
            from ..auto import enlarge
            out, how = enlarge(pic, size, style)
            return out, {**told, "way": "auto", **how}
    from .enlarge_set import picture
    return picture(pic, k, method, style, thick, ink), {**told, "way": method}


def _colours(pic: np.ndarray) -> np.ndarray:
    found = np.unique(pic.reshape(-1, 4), axis=0)
    if len(found) > 256:
        raise FolderError(f"この絵は {len(found)} 色あります。--flat する は、色数の決まった絵（256 色まで）に使います")
    return found


def _snap(pic: np.ndarray, colours: np.ndarray) -> np.ndarray:
    far = np.abs(pic[:, :, None].astype(np.int16) - colours[None, None].astype(np.int16)).sum(-1) if pic.size * len(colours) < 4e8 else None
    if far is None:
        out = pic.copy()
        new = ~np.isin(_code(pic), _code(colours))
        out[new] = colours[np.abs(pic[new][:, None].astype(np.int16) - colours[None].astype(np.int16)).sum(-1).argmin(1)]
        return out
    return colours[far.argmin(-1)]


def _code(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.uint32)
    return a[..., 0] | a[..., 1] << 8 | a[..., 2] << 16 | a[..., 3] << 24


def closeness(original: np.ndarray, big: np.ndarray, steps: bool = False) -> float:
    """PSNR (dB) of the result made small again, over grey, against the original. steps: a picture of a few hard colours, whose stairs are drawn
    finer when it is large; that is no change, so both are softened by STEP px first."""
    h, w = original.shape[:2]
    seen = lambda a: a[..., :3].astype(np.float32) * (a[..., 3:].astype(np.float32) / 255) + 128 * (1 - a[..., 3:].astype(np.float32) / 255)      # noqa: E731
    b = seen(big if big.shape[2] == 4 else np.dstack([big, np.full(big.shape[:2], 255, np.uint8)]))
    if b.shape[:2] != (h, w):
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA)
    a = seen(original)
    if steps:
        a, b = cv2.GaussianBlur(a, (0, 0), STEP), cv2.GaussianBlur(b, (0, 0), STEP)
    e = float(((b - a) ** 2).mean())
    return 99.0 if e < 1e-6 else round(float(10 * np.log10(255 ** 2 / e)), 1)


def _inside(a: Path, b: Path) -> bool:
    a, b = a.resolve(), b.resolve()
    return a == b or b in a.parents


def _write_record(out: Path, record: dict) -> None:
    tmp = out / (RECORD + ".part")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out / RECORD)


def _ready(cache: str, threads: int) -> None:
    from . import enlarge_set as ES
    ES._NOW["cache"] = Path(cache)
    cv2.setNumThreads(threads)


def _make(src: str, dst: str, scale: float | None, height: int | None, how: dict) -> dict:
    """One picture read, enlarged and written: what the record says of it."""
    t0 = time.monotonic()
    rgba, info = PF.read(src)
    big, told = one(rgba, height / rgba.shape[0] if height else (scale or 2.0), **how)
    PF.write(dst, big, info)
    return {"from": [rgba.shape[1], rgba.shape[0]], "size": [big.shape[1], big.shape[0]], **told, "db": closeness(rgba, big, told.get("way") == "色数のまま"),
            **({"deep": True} if info.deep else {}), "made": _sha(Path(dst)), "seconds": round(time.monotonic() - t0, 1)}


def _free() -> float:
    """Bytes of memory free now (what cannot be asked: 8 GB)."""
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


def at_once(jobs: int | None, files) -> int:
    """How many pictures at the same time: half the processors, and no more than the memory free now holds."""
    if jobs is not None:
        if jobs < 1:
            raise FolderError("--jobs は 1 以上です")
        return min(jobs, max(1, len(files)))
    from PIL import Image
    most = 1
    for f in files[:: max(1, len(files) // 12)]:
        try:
            with Image.open(f) as im:
                most = max(most, im.width * im.height)
        except (OSError, SyntaxError, ValueError):
            continue
    return max(1, min((os.cpu_count() or 2) // 2, 8, int(.6 * _free() / (NEEDS * most)), len(files)))


def run(*args, **kwargs) -> dict:
    """_run, its readings of the pictures in a place of their own, thrown away after (a night of cels would fill the disk)."""
    from . import enlarge_set as ES
    was, threads = ES._NOW.get("cache"), cv2.getNumThreads()
    with tempfile.TemporaryDirectory(prefix="kakudai_", ignore_cleanup_errors=True) as kept:
        _ready(kept, threads)
        try:
            return _run(*args, cache=kept, **kwargs)
        finally:
            ES._NOW["cache"] = was


def _run(items, out, scale: float | None = 2.0, height: int | None = None, method: str = "auto", style: str = "cel", denoise: float | None = None,
        fill: bool = False, flat: str = "自動", kind: str | None = None, again: bool = False, unblur: bool = False, thick: float = 0.0, ink: float = 1.0, repair: str = "自動", jobs: int | None = 1, cache: str = "", say=print, tell=None) -> dict:
    out = Path(out)
    todo = pictures(items)
    for item in map(Path, items):
        if item.is_dir() and (_inside(out, item) or _inside(item, out)):
            raise FolderError("出力フォルダは、元の絵のフォルダの外にしてください（元の絵を上書きしないため）")
    if any(_inside(f.parent, out) and (out / place).resolve() == f.resolve() for f, place in todo):
        raise FolderError("出力先が元の絵と同じです。別のフォルダにしてください")
    if method not in METHODS:
        raise FolderError(f"--method は {'・'.join(METHODS)} です")
    out.mkdir(parents=True, exist_ok=True)
    try:
        before = json.loads((out / RECORD).read_text(encoding="utf-8"))["pictures"]
    except (OSError, ValueError, KeyError):
        before = {}
    settings = dict(version=VERSION, scale=None if height else scale, height=height, method=method, style=style, denoise=denoise, fill=fill, flat=flat, unblur=unblur,
                    thick=thick, ink=ink, repair=repair)
    record = {"settings": settings, "pictures": dict(before)}
    rows, failed, taken, first, twins, jobs_of = {}, [], {}, {}, [], []
    start, total = time.monotonic(), len(todo)
    how = dict(method=method, style=style, denoise=denoise, fill=fill, flat=flat, unblur=unblur, thick=thick, ink=ink, repair=repair)

    def bad(name, src, error):
        failed.append({"name": src.name, "why": str(error) or type(error).__name__})
        record["pictures"].pop(name, None)
        say(f"  {len(rows) + len(failed)}/{total} {name}　できませんでした：{failed[-1]['why']}")
        if tell:
            tell({"event": "picture", "ok": False, "name": name, "done": len(rows) + len(failed), "total": total, "why": failed[-1]["why"]})

    def good(name, row, **more):
        record["pictures"][name] = row
        rows[name] = {"name": name, **row, **more}
        if tell:
            tell({"event": "picture", "ok": True, "name": name, "done": len(rows) + len(failed), "total": total, "size": row["size"], "db": row["db"],
                  "kept": bool(more), **({"same_as": row["same_as"]} if "same_as" in row else {})})
        if not more:
            _write_record(out, record)
            say(f"  {len(rows) + len(failed)}/{total} {name}　{row['size'][0]}×{row['size'][1]}　{row['seconds']} 秒")

    for src, place in todo:
        place = place.with_suffix("." + kind) if kind else place
        name, dst = place.as_posix(), out / place
        if name.lower() in taken:
            bad(name, src, FolderError(f"出力の名前が {taken[name.lower()]} と重なります"))
            continue
        taken[name.lower()] = src.name
        sha, was = _sha(src), before.get(name)
        same = (sha, dst.suffix.lower())
        if not again and was and was.get("sha") == sha and was.get("settings") == settings and dst.is_file() and was.get("made") == _sha(dst):
            good(name, was, kept=True)
            first.setdefault(same, name)
        elif same in first:
            twins.append((name, src, dst, first[same]))
        else:
            first[same] = name
            jobs_of.append((name, src, dst, sha))
    if jobs_of:
        n = at_once(jobs, [src for _, src, _, _ in jobs_of])
        if n == 1:
            for name, src, dst, sha in jobs_of:
                try:
                    good(name, {"sha": sha, "settings": settings, **_make(str(src), str(dst), scale, height, how)})
                except Exception as error:                # one broken cel does not stop the night's run; it is named
                    bad(name, src, error)
        else:
            with ProcessPoolExecutor(n, mp_context=get_context("spawn"), initializer=_ready,   # fork だと、先に OpenCV を使った親から始めた時に、永久に待つ
                                     initargs=(cache, max(1, (os.cpu_count() or 2) // n))) as ex:
                asked = {ex.submit(_make, str(src), str(dst), scale, height, how): (name, src, sha) for name, src, dst, sha in jobs_of}
                for done in as_completed(asked):
                    name, src, sha = asked[done]
                    try:
                        good(name, {"sha": sha, "settings": settings, **done.result()})
                    except Exception as error:
                        bad(name, src, error)
    for name, src, dst, like in twins:
        if like not in rows:
            bad(name, src, FolderError(f"同じ絵の {like} ができませんでした"))
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / like, dst)
        good(name, {**record["pictures"][like], "same_as": like, "seconds": 0.0})
    failed.sort(key=lambda f: f["name"])
    rows = [rows[k] for k in sorted(rows)]
    record["failed"] = failed
    _write_record(out, record)
    look = sorted((r for r in rows if r["db"] < LOOKS.get(r.get("way"), LOOK)), key=lambda r: r["db"])
    return {"rows": rows, "failed": failed, "look": look, "asked": len(todo), "seconds": round(time.monotonic() - start, 1)}


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_cli(args) -> int:
    lines = {}
    if args.json:                                          # for another program: one line of JSON a picture, and one at the end
        tell = lambda event: print(json.dumps(event, ensure_ascii=False), flush=True)      # noqa: E731
        lines = {"say": lambda *_: None, "tell": tell}
    try:
        got = run(args.items, args.out, 1.0 if args.same_size else args.scale, args.height if not args.same_size else None, args.method, args.style,
                  args.denoise, args.fill, args.flat, None if args.type == "元のまま" else args.type, args.again, args.unblur, args.thick, args.ink, args.repair, args.jobs, **lines)
    except (FolderError, PF.PicFileError) as error:
        if args.json:
            tell({"event": "end", "code": 2, "why": str(error)})
            return 2
        print(f"folder: {error}")
        return 2
    if args.json:
        code = 1 if got["failed"] else 0
        tell({"event": "end", "code": code, "made": len(got["rows"]), "asked": got["asked"], "failed": got["failed"], "look": [r["name"] for r in got["look"]],
              "seconds": got["seconds"], "out": str(args.out)})
        return code
    kept = sum(1 for r in got["rows"] if r.get("kept"))
    print(f"できた絵 {len(got['rows'])} / {got['asked']} 枚" + (f"（うち前にできていた {kept} 枚）" if kept else "") + f"　{got['seconds']} 秒　→ {args.out}")
    if any(r.get("deep") for r in got["rows"]):
        print("8 bit より深い絵がありました。8 bit にして書いています")
    if got["look"]:
        print("元と比べて変わりの大きい絵（目で確かめる）：" + "、".join(f"{r['name']}（{r['db']} dB）" for r in got["look"][:12]))
    if got["failed"]:
        print("できなかった絵：" + "、".join(f"{f['name']}（{f['why']}）" for f in got["failed"]))
        return 1
    return 0


def arguments(p) -> None:
    p.add_argument("items", type=Path, nargs="+", help="絵のフォルダ（中のフォルダも）か、絵")
    p.add_argument("-o", "--out", type=Path, required=True, help="出力フォルダ（元の絵のフォルダの外。名前と並びは元のまま）")
    p.add_argument("--scale", type=float, default=2.0, help="倍率（1〜8、既定 2）")
    p.add_argument("--height", type=int, help="倍率の代わりに、出力の高さ（例 2160）")
    p.add_argument("--same-size", action="store_true", help="大きさは変えず、直すだけ（--method kirei・mend・drawn か、--unblur・--denoise・--fill と一緒に）")
    p.add_argument("--repair", choices=("自動", "しない"), default="自動", help="自動（既定）：雑音・ぼけを測り、傷んでいる絵だけを直す。しない：指定した直しだけをする")
    p.add_argument("--method", choices=METHODS, default="auto", help="auto（既定）：元に忠実に。線の描き直しをどれだけ混ぜるかを、絵ごとに決める。kirei：アニメ絵のぼけ・にじんだ色・小さな字を直し、線を細く濃く入れて、描き上げたようにきれいにする。split：線と色を分けて描き直す。mend：ぼけた線を引き直し、にじんだ面を塗り直す。layers：速い。drawn：部位の中だけで色を補う")
    p.add_argument("--style", choices=["cel", "paint"], default="cel", help="cel（既定。平らな色）か paint（塗りの絵）")
    p.add_argument("--unblur", action="store_true", help="ぼけの量を絵から測って戻す（ぼけていない絵は変えない。淡くなった線が、太らずに濃く戻る）")
    p.add_argument("--denoise", type=float, help="先に平らな所のノイズをならす（強さ、例 4）")
    p.add_argument("--fill", action="store_true", help="線ぎわの塗り漏れ・はみ出しを、その面の色で塗る")
    p.add_argument("--flat", choices=["自動", "する", "しない"], default="自動", help="色数の決まった絵（二値の線・セル）を、その色だけで拡大する。混ざった色を作らない（自動＝絵を見て決める）")
    p.add_argument("--type", choices=["元のまま", "png", "tga", "tif"], default="元のまま", help="書くファイルの種類（既定：元のまま）")
    p.add_argument("--thick", type=float, default=0.0, help="線を、拡大した大きさで何 px 太く（マイナスで細く）するか")
    p.add_argument("--ink", type=float, default=1.0, help="線の濃さ（1 がそのまま）")
    p.add_argument("--jobs", type=int, help="同時に作る枚数（省くと、プロセッサの半分まで。大きい絵では少なくする）")
    p.add_argument("--json", action="store_true", help="進みと結果を 1 行ずつ JSON で出す（ほかのソフトから呼ぶ時）")
    p.add_argument("--again", action="store_true", help="前にできている絵も作り直す")
