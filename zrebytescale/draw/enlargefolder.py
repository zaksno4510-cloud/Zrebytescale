# 元：長編制作デスク v2.14 anime/enlargefolder.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""フォルダごと拡大・直す (独立 1「アップスケーラー（直すも含む）」, 2026-12-20).

    python -m zrebytescale folder <フォルダ か 絵 …> -o <出力フォルダ>     既定：2 倍、描き直しの混ぜ具合を絵ごとに決める（auto）
        --method auto|kirei|kukkiri|split|mend|layers|drawn     --scale 2 | --height 2160      --same-size（大きさは変えず、直すだけ）
        --strength 100 --bokeh 直す|残す     kukkiri の、線を引き直す強さと、最初からぼけている背景の扱い
        --unblur       ぼけを測って戻す    --denoise 4    ノイズをならす     --fill    線ぎわの塗り漏れ・はみ出しを塗る
        --flat 自動|する|しない   色数の決まった絵（二値の線・セル）は、その色だけで拡大する
        --type 元のまま|png|tga|tif     --again（済みの絵も作り直す）     --json（進みを 1 行ずつ JSON で出す。ほかのソフトから呼ぶ時）
        --single       番号の続く絵も、1 枚ずつ別々に直す（既定は、連番としてまとめて直して、ちらつきを防ぐ）
        --from 清書.png    同じ物を描いた、はっきりした絵から、消えた細部を借りる（borrow。何枚でも、フォルダでも）

The user, 2026-12-20: 「制作現場に組み込めるように　アップスケーラーと中割ソフト　を仕上がったものから独立しようと思う」「（アップスケーラーは）
直すも含めてね」. What a studio hands over is a folder of numbered cels, and it wants the same folder back: the same names, the same kind of
file, dpi and colours, nothing missing. So:
  names     every picture keeps its name and its place in the folder; the originals are never written to
  again     a picture already made from the same original with the same settings is not made again: stopped, it goes on from there
  held      two frames that are the same picture are the same enlarged picture (止め絵 does not shimmer)
  row       pictures whose numbers follow each other are frames of one film: mended together, so that what stands still does not shimmer (film.py)
  failed    one that cannot be read does not stop the rest: it is named at the end, and the run says it is not whole
  look      the result made small again is set against the original; the ones that moved most are named for a person to look at
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass, field, replace
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from .. import origin
from ..shake import HAND, by_hand
from ..shake import HELP as SHAKES
from ..shake import told as shaken
from ..room import free as _free
from . import picfile as PF

RECORD = "_拡大の記録.json"
MAPS = "由来"                # 由来の地図（origin）を書く、出力の中のフォルダ
VERSION = 12               # 11: what moves in a film is followed and drawn from one frame; 8: frames of a compressed film are trusted less beside lines; 7: deep grey pictures keep their brightness, colours of a JPEG are written whole; 6: kirei reads the blur in three ways, kukkiri; 5: numbered pictures are frames of one film; 4: kirei tells coloured detail from blots; 3: auto and the diagnosis; 2: a veil keeps its thinness (drawing.outline_up); what an older one made is made again
METHODS = ("auto", "kirei", "kukkiri", "split", "mend", "layers", "drawn")
REDRAWN = ("kirei", "kukkiri")       # 傷みを自分で読んで、絵ぜんたいを描き上げる方法
BOKEH = ("直す", "残す")
FROM = ("同じ物を描いた、はっきりした絵（カットのほかのコマ・縮める前の絵・清書した 1 枚。何枚でも、フォルダでも）。重ねてみて、同じと確かめられた所だけ、"
        "ぼけて消えた細部をそこから借りる。閉じた目のような、変わった所は借りない")
LOOK = 30.0            # dB against the original, made small again: below it a person looks
LOOKS = dict.fromkeys(REDRAWN, 20.0)      # 描き上げる方法は、ぼけた絵ほど大きく変えるのが仕事なので、よほどの時だけ
STEP = 0.7             # px of the original
MOST = 8.0
NEEDS = 2400           # bytes a px of the original, at twice its size (split: 10.3 GB for five of 772×1205)
NUMBER = re.compile(r"(.*?)(\d+)(\D*)$")      # 名前の、いちばん後ろの番号
AFTER = 24             # コマ：連番の途中だけを作り直す時に、続きを見るために余分に読む数
KEPT = {"name", "sha", "settings", "from", "size", "db", "deep", "made", "seconds", "same_as", "same_file", "kept", "cut", "drawn", "frames", "beside", "after", "origin", "edition"}      # 記録のうち、その絵だけの事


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


@dataclass
class Way:
    """描く前に決めること。連番では、カットで一度だけ決めて、どのコマにも同じ物を使う（film）"""
    few: bool = False                    # 色数の決まった絵
    colours: np.ndarray | None = None    # その色
    denoise: float | None = None         # ならす雑音の強さ
    unblur: float | None = 0.            # 戻すぼけ（px。None：描く時に、その絵から測る）
    told: dict = field(default_factory=dict)
    more: object = None                  # auto・kirei が決めたこと（それぞれの Way）

    @property
    def stretched(self) -> float:
        return getattr(self.more, "stretched", 1.)

    def like(self, told: dict) -> "Way":
        """told：同じカットの、絵ぜんたいを描いた時に決まったこと。一部だけを描く時も、同じにする"""
        return replace(self, more=replace(self.more, ends=told["ends"])) if "ends" in told else self

    def behind(self, pic: np.ndarray) -> "Way":
        """kukkiri：どこが、ぼけた背景かを、絵ぜんたいから読んでおく"""
        from ..kukkiri import Way as Clear
        from ..kukkiri import behind
        return replace(self, more=behind(pic, self.more)) if isinstance(self.more, Clear) else self

    def within(self, box: tuple[int, int, int, int]) -> "Way":
        """絵の一部（左・上・右・下）だけを描く時の決めごと"""
        from ..kukkiri import within
        return replace(self, more=within(self.more, *box)) if getattr(self.more, "far", None) is not None else self


def _harm(pics: list, denoise: float | None, unblur: bool, repair: str) -> Way:
    """直し方。repair 自動：測って、傷んでいる時だけ直す。pics：1 枚の絵か、同じカットの何コマか"""
    told: dict = {}
    if repair == "自動":                                    # 傷んでいる所だけを直す。傷んでいない絵には、何もしない
        from ..diagnose import GRAIN, Told, look
        seen = [look(p) for p in pics]
        mid = lambda name, at=.5: float(np.quantile([getattr(s, name) for s in seen], at))      # noqa: E731
        seen = Told(mid("noise"), mid("blur"), mid("sharp", .25), mid("blocks"))                # いちばん鋭いコマに合わせる（ピントの外れたコマに引かれて、鋭い絵を直さない）
        told["seen"] = seen.dict()
        unblur = unblur or seen.blurred
        denoise = denoise or (min(seen.noise, 8.) if seen.noise > GRAIN else None)
    if not unblur:
        return Way(denoise=denoise, told=told)
    if len(pics) == 1:
        return Way(denoise=denoise, unblur=None, told=told)
    from .unblur import CLEAN, blur_of
    blur = float(np.median([blur_of(_calm(p, denoise)) for p in pics]))
    return Way(denoise=denoise, unblur=blur if blur >= CLEAN else 0., told=told)


def _calm(pic: np.ndarray, denoise: float | None) -> np.ndarray:
    if not denoise:
        return pic
    from .denoise import denoise_frame
    return np.dstack([denoise_frame(np.ascontiguousarray(pic[..., :3]), denoise)[0], pic[..., 3]])


def repaired(pic: np.ndarray, denoise: float | None = None, unblur: bool = False, repair: str = "自動", way: Way | None = None) -> tuple[np.ndarray, dict]:
    """(雑音をならし、ぼけを戻した絵, したこと)。way：もう決めてある直し方"""
    way = way or _harm([pic], denoise, unblur, repair)
    told = dict(way.told)
    if way.denoise:
        pic = _calm(pic, way.denoise)
        told["denoise"] = way.denoise
    if way.unblur is None or way.unblur > 0:
        from .unblur import undo
        pic, told["unblur"] = undo(pic, way.unblur)
    return pic, told


def _redrawn(pics: list, method: str, strength: float, bokeh: str):
    """同じカットの何コマか（か、1 枚）の、描き上げ方"""
    from .. import kirei as K
    from ..clear import Dirt
    ways = [K.decide(p) for p in pics]
    most = [(w.stretched / w.wide, w.wide) for w in ways]
    m, n = max(sorted(set(most)), key=most.count)                                # 引き伸ばされた倍率と、ひどいぼけのために縮める倍率は、いちばん多い読みに
    dirt = [(w if q == (m, n) else K.decide(p, m, n)).dirt for w, q, p in zip(ways, most, pics)]
    mid = {q: float(np.quantile([getattr(d, q) for d in dirt], .25 if q == "blur" else .5)) for q in Dirt.__dataclass_fields__}
    way = K.Way(Dirt(**mid), m * n, sorted(K.is_cel(p) for p in pics)[len(pics) // 2], wide=n)
    if method == "kirei":
        return way
    from ..kukkiri import Way as Clear
    return Clear(**vars(way), much=strength / 100, back=bokeh == "直す")


def decide(pics: list[np.ndarray], k: float, method: str = "auto", style: str = "cel", denoise: float | None = None, flat: str = "自動", unblur: bool = False,
           thick: float = 0.0, ink: float = 1.0, repair: str = "自動", strength: float = 100., bokeh: str = "直す", fit: bool = False) -> Way:
    """同じカットの何コマか pics（RGBA）から、直し方をひとつ決める（fit：描いた後に直すかどうかなので、ここでは使わない）"""
    if flat != "しない" and all((PF.hard(p) if flat == "自動" else colours_of(p)) is not None for p in pics):
        return Way(few=True)
    if method in REDRAWN:
        return Way(more=_redrawn(pics, method, strength, bokeh))
    way = _harm(pics, denoise, unblur, repair)
    if method == "auto" and k > 1 and not thick and ink == 1:
        from .. import auto
        way.more = auto.decide(repaired(pics[0], way=way)[0], k, style)
    return way


def one(rgba: np.ndarray, k: float, method: str = "auto", style: str = "cel", denoise: float | None = None, fill: bool = False,
        flat: str = "自動", unblur: bool = False, thick: float = 0.0, ink: float = 1.0, repair: str = "自動", way: Way | None = None,
        strength: float = 100., bokeh: str = "直す", clear=None, fit: bool = False) -> tuple[np.ndarray, dict]:
    """(the picture k times as large, what was done). k = 1: mended at its own size. way：もう決めてある直し方（連番）。
    strength・bokeh：kukkiri の、線を引き直す強さ（0〜100）と、最初からぼけている背景を直すか残すか。
    clear：同じ物を描いた、はっきりした絵の並び（ファイルの名前か RGBA）。消えた細部を、そこから借りる（borrow）。もう重ねてあれば、borrow.Found
    fit：元の絵と違ってしまった所を、元の絵に合わせて直す（origin.mend）"""
    from .. import rim
    from . import hardup as HU
    if not 1 <= k <= MOST:
        raise FolderError(f"倍率は 1〜{MOST:g} です（1 は大きさを変えずに直すだけ）")
    if not 0 <= strength <= 100 or bokeh not in BOKEH:
        raise FolderError(f"--strength は 0〜100、--bokeh は {'・'.join(BOKEH)} です")
    if method != "kukkiri" and (strength != 100 or bokeh != "直す"):
        raise FolderError("--strength と --bokeh は、--method kukkiri と一緒に使います")
    told: dict = {}
    pic = np.ascontiguousarray(rgba)
    colours = (way.colours if way else None) if way or flat == "しない" else PF.hard(pic) if flat == "自動" else colours_of(pic)
    if fill:
        from .fill import fix
        pic, rep = fix(pic)
        told["fill"] = {"holes": rep.holes, "spills": rep.spills, "px": rep.pixels}
    size = (int(round(pic.shape[1] * k)), int(round(pic.shape[0] * k)))
    if colours is not None:
        if fill:                                          # the fill's own colour is one of the picture's
            pic = snap(pic, colours)
        return (rim.finish(HU.enlarge(pic, size, colours), pic, hard=True) if k > 1 else pic), {**told, "way": "色数のまま", "colours": len(colours)}
    found, whole = None, pic if pic.dtype == np.uint8 else np.uint8(np.rint(pic))             # whole：直す前の絵
    if clear:
        from .. import borrow
        found = clear if isinstance(clear, borrow.Found) else borrow.find(rgba, clear)
        told["borrowed"] = round(found.share, 3)

    def lent(out):
        """仕上げ：元の絵と違ってしまった所を直し（fit）、借りられた所に、はっきりした絵を貼る。粗ければ、同じ方法で、先に大きくする"""
        if fit:
            out, touched = origin.mend(whole, out)
            told["fitted"] = round(touched, 4)
        return borrow.lend(out, found, lambda a, n: one(a, n, method, style, strength=strength, bokeh=bokeh)[0]) if found else out
    if method in REDRAWN:                                 # アニメ絵を、描き上げたようにきれいに・くっきりと。傷みは自分で読んで直す
        if denoise or unblur or thick or ink != 1:
            raise FolderError(f"--method {method} は、ぼけ・雑音・線の太さを自分で決めます。--unblur・--denoise・--thick・--ink は付けずに使ってください")
        from .. import kirei, kukkiri
        more = way.more if way else _redrawn([pic], method, strength, bokeh)
        out, how = {"kirei": kirei, "kukkiri": kukkiri}[method].enlarge(pic, size, way=more if way or not found else borrow.surer(more, found))
        return lent(out), {**told, "way": method, **how}
    pic, did = repaired(pic, denoise, unblur, repair, way)
    told.update(did)
    if k == 1 and method in ("auto", "split", "layers"):
        if not (denoise or fill or unblur or found or repair == "自動"):
            raise FolderError("大きさを変えずに直す時は、--unblur（ぼけを戻す）・--denoise・--fill か、--method kirei（きれいにする）・kukkiri（くっきりさせる）・mend・drawn（線を引き直す）を付けてください")
        return lent(pic), {**told, "way": "直すだけ"}
    if method == "auto":
        if thick or ink != 1:                             # 線の太さ・濃さを変える時は、線を描き直した絵だけを使う
            method = "split"
        else:
            from ..auto import enlarge
            out, how = enlarge(pic, size, style, way=way.more if way else None)
            return lent(out), {**told, "way": "auto", **how}
    from .enlarge_set import picture
    return lent(rim.finish(picture(pic, k, method, style, thick, ink), pic)), {**told, "way": method}


def colours_of(pic: np.ndarray) -> np.ndarray:
    found = np.unique(pic.reshape(-1, 4), axis=0)
    if len(found) > 256:
        raise FolderError(f"この絵は {len(found)} 色あります。--flat する は、色数の決まった絵（256 色まで）に使います")
    return found


def snap(pic: np.ndarray, colours: np.ndarray) -> np.ndarray:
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


def _write_record(out: Path, record: dict, name: str = RECORD) -> None:
    tmp = out / (name + ".part")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out / name)


def _ready(cache: str, threads: int) -> None:
    from . import enlarge_set as ES
    ES._NOW["cache"] = Path(cache)
    cv2.setNumThreads(threads)


def _steadied(rgba: np.ndarray, how: bool | str = True) -> tuple[np.ndarray, dict]:
    """手ぶれを戻した絵と、そのぶれ（shake）。how：True なら絵から読む、「長さ,向き」なら、その通りに戻す"""
    from ..shake import unshaken
    return unshaken(rgba, PF.hard(rgba) is not None, how if isinstance(how, str) else None)


def _make(src: str, dst: str, scale: float | None, height: int | None, how: dict, unshake: bool | str = False) -> dict:
    """One picture read, enlarged and written: what the record says of it."""
    t0 = time.monotonic()
    rgba, info = PF.read(src)
    pic, shook = _steadied(rgba, unshake) if unshake else (rgba, {})
    big, told = one(pic, height / rgba.shape[0] if height else (scale or 2.0), **how)
    return _said(pic, big, info, dst, {**told, **shook, **_put(src, dst, rgba, big, info)}, t0)


def _put(src, dst, rgba, big, info) -> dict:
    """できた絵を書く。元から 1 画素も変わらなければ、元のファイルをそのまま写す（JPEG は、書き直すたびに傷むので）"""
    if Path(src).suffix.lower() == Path(dst).suffix.lower() and big.shape == rgba.shape and np.array_equal(big, rgba):
        PF.copy(src, dst)
        return {"same_file": True}
    PF.write(dst, big, replace(info, grown=info.grown * big.shape[1] / rgba.shape[1]))
    return {"again": True} if info.grown > 1 and big.shape[1] > rgba.shape[1] else {}


def _said(rgba, big, info, dst, told: dict, t0: float) -> dict:
    return {"from": [rgba.shape[1], rgba.shape[0]], "size": [big.shape[1], big.shape[0]], **told, "db": closeness(rgba, big, told.get("way") == "色数のまま"),
            **({"deep": True} if info.deep and not told.get("same_file") else {}), "made": _sha(Path(dst)), "seconds": round(time.monotonic() - t0, 1)}


def _place_in_row(place: Path, src: Path) -> tuple | None:
    """番号の付いた絵なら、(どの連番か, 番号)。同じフォルダ・同じ名前・同じ種類・同じ大きさの、番号だけが違う絵が、ひとつの連番"""
    found = NUMBER.match(place.stem)
    if not found:
        return None
    try:
        return (place.parent.as_posix(), found[1], found[3], place.suffix.lower(), PF.size(src)), int(found[2])
    except (OSError, SyntaxError, ValueError):
        return None


class _Row:
    """番号の続く絵 row（名前, 元の絵, 出力先, 元の絵の sha）の、どの絵が、どの絵を見て作られるか。
    1 枚は、そのカットの初めから、AFTER コマ先（カットの終わりまで）を見て作られる。それが変わった時、間に足された時、抜かれた時は、作り直す"""

    def __init__(s, row: list, before: dict, flat: str):
        s.colours = {"自動": PF.hard, "する": colours_of}.get(flat)
        s.row, s.before, s.at, s.new = row, before, {q[0]: i for i, q in enumerate(row)}, {}

    def seen(s, i: int, cut: str, ahead: int | None = None) -> dict | None:
        """i 番目の絵が見た物。cut：カットの初めの絵の名前。ahead：何コマ先まで（省くと AFTER）"""
        at = s.at.get(cut, i + 1)
        ahead = min(AFTER if ahead is None else ahead, len(s.row) - 1 - i)
        return {"ahead": ahead, "sha": hashlib.sha256("\n".join(q[3] for q in s.row[at:i + ahead + 1]).encode()).hexdigest()} if at <= i else None

    def starts(s, i: int) -> bool:
        """i 番目から、別のカットか（前に確かめた 2 枚のままなら、絵は読まない）"""
        if not 0 < i < len(s.row):
            return True
        if i not in s.new:
            (_, a, _, sha), (name, b, _, own) = s.row[i - 1], s.row[i]
            was = s.before.get(name, {})
            if was.get("sha") == own and was.get("after") == sha:
                s.new[i] = True
            else:
                from ..film import parted
                try:
                    s.new[i] = parted(PF.read(a)[0], PF.read(b)[0], s.colours)
                except Exception:                         # 読めない絵：つながっているかどうか分からない
                    s.new[i] = False
        return s.new[i]

    def still(s, i: int, was: dict) -> bool:
        """前に作った時と、同じ物を見ることになるか"""
        cut, then = was.get("cut", s.row[i][0]), was.get("beside")
        if not then:                                      # 見た物の記録が無い（前の版）：ひとりきりで作った絵だけは、変わりようがない
            return len(s.row) == 1 and "cut" not in was
        end = i + then["ahead"] + 1
        if s.seen(i, cut, then["ahead"]) != then:
            return False
        if "cut" not in was:                              # 連番としてまとめて直せず、1 枚だけで作った絵：前後の並びが、その時のままか
            return was.get("after") == (s.row[i - 1][3] if i else None) and (then["ahead"] >= AFTER or end == len(s.row))
        return s.starts(s.at[cut]) and (then["ahead"] >= AFTER or s.starts(end))


def _follow(row: list, made: dict, k: float, jobs: int | None, how: dict, good, bad, say, unshake: bool | str = False) -> None:
    """番号の続く絵 row（名前, 元の絵, 出力先, 元の絵の sha）を、連番としてまとめて直す（film）。made（できた絵の記録）にある絵は、作り直さずに、続きの手がかりにだけ使う。
    直せなかった絵は残して返る（1 枚ずつの方に回る）"""
    from ..film import enlarge
    left = [i for i, q in enumerate(row) if q[0] not in made]
    while left:
        last = next((i for i, j in zip(left, left[1:]) if j - i > AFTER), left[-1])                  # ここまでを続けて作る。離れた所は、次の回に
        first = left[0]
        before = next((i for i in range(first - 1, -1, -1) if row[i][0] in made), None)
        if before is not None:                            # 同じカットの初めから見る（直し方と、止まっている所を、前に作った絵とそろえる）
            began = made[row[before][0]].get("cut")
            first = next((i for i in range(before) if row[i][0] == began), before)
        part, read, near, shook = row[first:last + 1 + AFTER], [], {}, {}

        def frames():
            for q in part:
                try:
                    pic, info = PF.read(q[1])
                except Exception as error:                # 1 枚の壊れた絵で、連番を止めない
                    if q[0] not in made:
                        bad(q[0], q[1], error)
                    continue
                raw = pic
                if unshake:
                    pic, shook[len(read)] = _steadied(pic, unshake)
                near[len(read)] = raw, pic
                read.append((*q, info))
                yield pic

        def done(i):
            name, _, dst, *_ = read[i]
            return (PF.read(dst)[0], {n: v for n, v in made[name].items() if n not in KEPT}) if name in made else None
        cut, same, t0 = (None, None), (None, None, None), time.monotonic()
        try:
            with closing(enlarge(frames(), k, jobs=jobs, done=done, **how)) as film:
                for i, (big, told) in enumerate(film):
                    name, src, dst, sha, info = read[i]
                    raw, pic = near.pop(i)
                    if told["cut"] != cut[0]:
                        cut = told["cut"], name           # カットは、その初めの絵の名前で呼ぶ
                    if name not in made:
                        if same[0] is big and same[1] == info:                   # 前のコマから、何も変わっていない
                            PF.copy(same[2], dst)
                            put = {}
                        else:
                            put = _put(src, dst, raw, big, info)
                        good(name, {"sha": sha, **_said(pic, big, info, dst, {**told, **shook.get(i, {}), **put, "cut": cut[1]}, t0)})
                        same, t0 = (big, info, dst), time.monotonic()
                    if name == row[last][0]:
                        break
        except FolderError:
            return                                        # 設定がこの絵に合わない：1 枚ずつの方で、絵の名前と一緒に知らせる
        except Exception as error:
            say(f"  連番としては直せませんでした（{str(error) or type(error).__name__}）。残りは 1 枚ずつ直します")
            return
        left = [i for i in left if i > last]


def at_once(jobs: int | None, files) -> int:
    """How many pictures at the same time: half the processors, and no more than the memory free now holds."""
    if jobs is not None:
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
        fill: bool = False, flat: str = "自動", kind: str | None = None, again: bool = False, unblur: bool = False, thick: float = 0.0, ink: float = 1.0, repair: str = "自動", jobs: int | None = 1, cache: str = "", say=print, tell=None, single: bool = False,
         strength: float = 100., bokeh: str = "直す", clear=None, maps: bool = False, fit: bool = False, unshake: bool | str = False) -> dict:
    out = Path(out)
    todo = pictures(items)
    clear = [str(f) for f, _ in pictures(clear)] if clear else None              # 同じ物を描いた、はっきりした絵：細部を借りる
    for item in map(Path, items):
        if item.is_dir() and (_inside(out, item) or _inside(item, out)):
            raise FolderError("出力フォルダは、元の絵のフォルダの外にしてください（元の絵を上書きしないため）")
    names = [p.with_suffix("." + kind) if kind else p for _, p in todo]
    if maps and any(p.parts[0] == MAPS for p in names):
        raise FolderError(f"元の絵のフォルダの中に「{MAPS}」という名前のフォルダがあります。--map で書く地図と重なるので、名前を変えてください")
    if PF.covers([*(out / p for p in names), *(_map(out, p.as_posix()) for p in names if maps)], [*(f for f, _ in todo), *(clear or [])]):
        raise FolderError("出力先が、元の絵か、はっきりした絵と同じです。別のフォルダにしてください")
    if method not in METHODS:
        raise FolderError(f"--method は {'・'.join(METHODS)} です")
    if jobs is not None and jobs < 1:
        raise FolderError("--jobs は 1 以上です")
    if isinstance(unshake, str):
        try:
            by_hand(unshake, (1, 1))
        except ValueError as error:
            raise FolderError(str(error)) from None
    out.mkdir(parents=True, exist_ok=True)
    try:
        before = json.loads((out / RECORD).read_text(encoding="utf-8"))
        before, broken = before["pictures"], before.get("broken", {})
    except (OSError, ValueError, KeyError):
        before, broken = {}, {}
    settings = dict(version=VERSION, scale=None if height else scale, height=height, method=method, style=style, denoise=denoise, fill=fill, flat=flat, unblur=unblur,
                    thick=thick, ink=ink, repair=repair, single=single, strength=strength, bokeh=bokeh, **({"clear": sorted(map(_sha, clear))} if clear else {}), **({"fit": True} if fit else {}), **({"unshake": unshake} if unshake else {}))
    record = {"settings": settings, "pictures": dict(before), "broken": {}}      # broken：読めなかった絵と、その中身の印。連番の中では、無い物として扱う
    rows, failed, taken, first, twins, jobs_of, follow, gone, ready, where, shas = {}, [], {}, {}, [], [], {}, set(), {}, {}, {}
    start, total = time.monotonic(), len(todo)
    how = dict(method=method, style=style, denoise=denoise, fill=fill, flat=flat, unblur=unblur, thick=thick, ink=ink, repair=repair, strength=strength, bokeh=bokeh, clear=clear, fit=fit)

    def bad(name, src, error):
        if name in gone:
            return
        gone.add(name)
        failed.append({"name": src.name, "why": str(error) or type(error).__name__})
        record["pictures"].pop(name, None)
        if name in shas:
            record["broken"][name] = shas[name]
        say(f"  {len(rows) + len(failed)}/{total} {name}　できませんでした：{failed[-1]['why']}")
        if tell:
            tell({"event": "picture", "ok": False, "name": name, "done": len(rows) + len(failed), "total": total, "why": failed[-1]["why"]})

    def good(name, row, **more):
        row.setdefault("settings", settings)
        if "origin" in before.get(name, {}) and not more:  # 作り直した絵の、前の地図は、もう合わない
            _map(out, name).unlink(missing_ok=True)
        if name in where and not more:
            r, i = where[name]
            row["beside"] = r.seen(i, row.get("cut", name))
            if row.get("cut", name) == name and i:
                row["after"] = r.row[i - 1][3]
        record["pictures"][name] = row
        rows[name] = {"name": name, **row, **more}
        if tell:
            tell({"event": "picture", "ok": True, "name": name, "done": len(rows) + len(failed), "total": total, "size": row["size"], "db": row["db"], **({"note": shaken(row["shake"], maps, isinstance(unshake, str))} if "shake" in row else {}),
                  "kept": bool(more), **({"same_as": row["same_as"]} if "same_as" in row else {})})
        if not more:
            _write_record(out, record)
            say(f"  {len(rows) + len(failed)}/{total} {name}　{row['size'][0]}×{row['size'][1]}　{row['seconds']} 秒" + (f"　借りた所 {row['borrowed']:.0%}" if "borrowed" in row else "") + (f"　合わせて直した所 {row['fitted']:.1%}" if "fitted" in row else "") + (f"　{shaken(row['shake'], hand=isinstance(unshake, str))}" if "shake" in row else ""))

    for src, place in todo:
        place = place.with_suffix("." + kind) if kind else place
        name, dst = place.as_posix(), out / place
        if name.lower() in taken:
            bad(name, src, FolderError(f"出力の名前が {taken[name.lower()]} と重なります"))
            continue
        taken[name.lower()] = src.name
        sha, was = _sha(src), before.get(name)
        shas[name] = sha
        row = None if single else _place_in_row(place, src)
        same = (sha, dst.suffix.lower(), row and row[0])                         # 同じ連番の中の、同じ絵は、一度だけ作る
        if not again and was and was.get("sha") == sha and was.get("settings") == settings and dst.is_file() and was.get("made") == _sha(dst):
            ready[name] = was
        if same in first:
            twins.append((name, src, dst, first[same]))
            continue
        first[same] = name
        if row:
            follow.setdefault(row[0], []).append((row[1], name, src, dst, sha))
        elif name in ready:
            good(name, ready[name], kept=True)
        jobs_of.append((name, src, dst, sha))
    for (*_, size), row in follow.items():
        row = [q[1:] for q in sorted(row, key=lambda q: q[:2])]
        looks = _Row([q for q in row if broken.get(q[0]) != q[3]], before, flat)
        where |= {q[0]: (looks, i) for i, q in enumerate(looks.row)}
        for i, q in enumerate(looks.row):                       # 前にできた絵は、作る時に見た前後のコマも変わっていなければ、そのまま使う
            if q[0] in ready and looks.still(i, ready[q[0]]):
                if "after" in ready[q[0]] and i:
                    ready[q[0]]["after"] = looks.row[i - 1][3]
                good(q[0], ready[q[0]], kept=True)
        if len(row) > 1:
            _follow(row, rows, height / size[1] if height else scale or 2.0, jobs, how, good, bad, say, unshake)
            row = [q for q in row if q[0] not in gone]
            looks, cuts = _Row(row, before, flat), [record["pictures"].get(q[0], {}).get("cut") for q in row]
            for i, q in enumerate(row):                   # カットの終わりが分かったので、次のカットは見なかったことにする
                if cuts[i] and q[0] in rows and "kept" not in rows[q[0]]:
                    end = next((j for j in range(i + 1, min(i + AFTER + 1, len(row))) if cuts[j] == row[j][0]), None)
                    record["pictures"][q[0]] |= {"beside": looks.seen(i, cuts[i], end and end - 1 - i), **({"after": row[i - 1][3]} if i and cuts[i] == q[0] else {})}
    jobs_of = [q for q in jobs_of if q[0] not in rows and q[0] not in gone]
    if jobs_of:
        n = at_once(jobs, [src for _, src, _, _ in jobs_of])
        if n == 1:
            for name, src, dst, sha in jobs_of:
                try:
                    good(name, {"sha": sha, **_make(str(src), str(dst), scale, height, how, unshake)})
                except Exception as error:                # one broken cel does not stop the night's run; it is named
                    bad(name, src, error)
        else:
            with ProcessPoolExecutor(n, mp_context=get_context("spawn"), initializer=_ready,   # fork だと、先に OpenCV を使った親から始めた時に、永久に待つ
                                     initargs=(cache, max(1, (os.cpu_count() or 2) // n))) as ex:
                asked = {ex.submit(_make, str(src), str(dst), scale, height, how, unshake): (name, src, sha) for name, src, dst, sha in jobs_of}
                for done in as_completed(asked):
                    name, src, sha = asked[done]
                    try:
                        good(name, {"sha": sha, **done.result()})
                    except Exception as error:
                        bad(name, src, error)
    for name, src, dst, like in twins:
        if like not in rows:
            bad(name, src, FolderError(f"同じ絵の {like} ができませんでした"))
            continue
        if name in ready and ready[name]["made"] == rows[like]["made"]:
            good(name, ready[name], kept=True)
            continue
        PF.copy(out / like, dst)
        good(name, {**{n: v for n, v in record["pictures"][like].items() if n not in ("beside", "after", "origin", "edition")}, "same_as": like, "seconds": 0.0})
    for src, name in zip((f for f, _ in todo), (p.as_posix() for p in names)) if maps else ():
        row, at = record["pictures"].get(name), _map(out, name)
        if name not in rows or not row or (row.get("edition") == origin.EDITION and at.is_file()):
            continue
        if row.get("shake"):                              # ぶれたままの元の絵とは、比べられない
            say(f"  {name}　手ぶれを戻したので、由来の地図は作りません")
            continue
        try:
            rgba = PF.read(src)[0]
            o = origin.trace(rgba, PF.read(out / name)[0], clear=clear, steps=STEP if row.get("way") == "色数のまま" and row["size"] != row["from"] else 0.)
            o.write(at)
        except (OSError, ValueError, cv2.error) as error:
            say(f"  {name}　由来の地図は書けませんでした：{error}")
            continue
        row["origin"] = rows[name]["origin"] = o.shares()
        row["edition"] = origin.EDITION
        _write_record(out, record)
        say(f"  {name}　由来：{origin.told(row['origin'])}")
    failed.sort(key=lambda f: f["name"])
    rows = [rows[k] for k in sorted(rows)]
    record["failed"] = failed
    _write_record(out, record)
    look = sorted((r for r in rows if r["db"] < LOOKS.get(r.get("way"), LOOK)), key=lambda r: r["db"])
    return {"rows": rows, "failed": failed, "look": look, "asked": len(todo), "seconds": round(time.monotonic() - start, 1)}


def _map(out: Path, name: str) -> Path:
    """絵 name の、由来の地図の場所"""
    return out / MAPS / (name if name.lower().endswith(".png") else name + ".png")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_cli(args) -> int:
    lines = {}
    if args.json:                                          # for another program: one line of JSON a picture, and one at the end
        tell = lambda event: print(json.dumps(event, ensure_ascii=False), flush=True)      # noqa: E731
        lines = {"say": lambda *_: None, "tell": tell}
    try:
        got = run(args.items, args.out, 1.0 if args.same_size else args.scale, args.height if not args.same_size else None, args.method, args.style,
                  args.denoise, args.fill, args.flat, None if args.type == "元のまま" else args.type, args.again, args.unblur, args.thick, args.ink, args.repair, args.jobs, single=args.single,
                  strength=args.strength, bokeh=args.bokeh, clear=args.clear, maps=args.map, fit=args.fit, unshake=args.shake or args.unshake, **lines)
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
    if args.clear:
        none = [r["name"] for r in got["rows"] if not r.get("borrowed")]
        print(f"はっきりした絵から借りた絵 {len(got['rows']) - len(none)} 枚" + ("。同じ物と確かめられず、借りなかった絵：" + "、".join(none[:12]) + (f" ほか {len(none) - 12} 枚" if len(none) > 12 else "") if none else ""))
    if any(r.get("deep") for r in got["rows"]):
        print("8 bit より深い絵がありました。8 bit にして書いています")
    if again := sum(1 for r in got["rows"] if r.get("again")):
        print(f"もう大きくしてある絵が {again} 枚ありました。元の絵から一度に大きくする方が、きれいです")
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
    p.add_argument("--same-size", action="store_true", help="大きさは変えず、直すだけ（--method kirei・kukkiri・mend・drawn か、--unblur・--denoise・--fill と一緒に）")
    p.add_argument("--repair", choices=("自動", "しない"), default="自動", help="自動（既定）：雑音・ぼけを測り、傷んでいる絵だけを直す。しない：指定した直しだけをする")
    p.add_argument("--method", choices=METHODS, default="auto", help="auto（既定）：元に忠実に。線の描き直しをどれだけ混ぜるかを、絵ごとに決める。kirei：アニメ絵のぼけ・にじんだ色・小さな字を直し、線を細く濃く入れて、描き上げたようにきれいにする。kukkiri：kirei に加えて、線を 1 本ずつ引き直し、最初からぼけている背景も直して、くっきりさせる（時間は kirei の 2〜3 倍）。split：線と色を分けて描き直す。mend：ぼけた線を引き直し、にじんだ面を塗り直す。layers：速い。drawn：部位の中だけで色を補う")
    p.add_argument("--strength", type=float, default=100., help="--method kukkiri の、線を引き直す強さ（0〜100、既定 100。0 は kirei の線のまま）")
    p.add_argument("--bokeh", choices=BOKEH, default="直す", help="--method kukkiri の、最初からぼけている背景の扱い。直す（既定）か、残す（わざとぼかした絵に）")
    shakes = p.add_mutually_exclusive_group()
    shakes.add_argument("--unshake", action="store_true", help=SHAKES)
    shakes.add_argument("--shake", metavar="長さ,向き", help=HAND)
    p.add_argument("--fit", action="store_true", help=origin.MENDS)
    p.add_argument("--map", action="store_true", help=origin.HELP + "（出力の中の「由来」フォルダに）")
    p.add_argument("--from", dest="clear", type=Path, nargs="+", metavar="はっきりした絵", help=FROM)
    p.add_argument("--style", choices=["cel", "paint"], default="cel", help="cel（既定。平らな色）か paint（塗りの絵）")
    p.add_argument("--unblur", action="store_true", help="ぼけの量を絵から測って戻す（ぼけていない絵は変えない。淡くなった線が、太らずに濃く戻る）")
    p.add_argument("--denoise", type=float, help="先に平らな所のノイズをならす（強さ、例 4）")
    p.add_argument("--fill", action="store_true", help="線ぎわの塗り漏れ・はみ出しを、その面の色で塗る")
    p.add_argument("--flat", choices=["自動", "する", "しない"], default="自動", help="色数の決まった絵（二値の線・セル）を、その色だけで拡大する。混ざった色を作らない（自動＝絵を見て決める）")
    p.add_argument("--type", choices=["元のまま", "png", "tga", "tif"], default="元のまま", help="書くファイルの種類（既定：元のまま）")
    p.add_argument("--thick", type=float, default=0.0, help="線を、拡大した大きさで何 px 太く（マイナスで細く）するか")
    p.add_argument("--ink", type=float, default=1.0, help="線の濃さ（1 がそのまま）")
    p.add_argument("--single", action="store_true", help="番号の続く絵も、1 枚ずつ別々に直す（既定：連番とみて、直し方をカットごとにそろえ、止まっている所は同じ絵にして、ちらつきを防ぐ。別々の絵なら、付けなくても 1 枚ずつと同じになる）")
    p.add_argument("--jobs", type=int, help="同時に作る枚数（省くと、プロセッサの半分まで。大きい絵では少なくする）")
    p.add_argument("--json", action="store_true", help="進みと結果を 1 行ずつ JSON で出す（ほかのソフトから呼ぶ時）")
    p.add_argument("--again", action="store_true", help="前にできている絵も作り直す")
