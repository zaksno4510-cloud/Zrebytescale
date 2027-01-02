"""絵の一部を切り抜いて、大きくする。

    zrebytescale crop 背景.png -o 切り抜き.png --box 640,360,200,150 --scale 4        左,上,幅,高さ（px）
    zrebytescale crop 背景.png -o 切り抜き.png --box 40%,30%,12%,16% --width 1600     割合でもよい
    zrebytescale crop 絵.png -o 切り抜き.png --box … --method kirei                    アニメ絵を、描き上げたようにきれいに
    zrebytescale crop 絵.png -o 切り抜き.png --box … --method kukkiri                  さらに、線を 1 本ずつ引き直して、くっきりと
    zrebytescale crop 写真.png -o 切り抜き.png --box 640,360,6,6 --width 2048          数ピクセルの所へ、何百倍でも近づく
    zrebytescale crop 絵.png -o 切り抜き.png --box … --from 清書.png                    消えた細部を、同じ物を描いた、はっきりした絵から借りる

先に切り抜いてから渡すより良い：混ぜ方も傷みも、まわりの絵から決められ、切り口のふちも、外側の続きを見て描ける。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from . import borrow, kirei, origin
from .draw import picfile as PF
from .draw.enlargefolder import BOKEH, FROM, REDRAWN, STEP, FolderError, one, pictures, repaired
from .kirei import NEAR, further
from .shake import HAND, HandError, by_hand
from .shake import HELP as SHAKES
from .shake import told as shaken
from .shake import unshaken

AROUND = 800         # px：混ぜ方と傷みを決めるのに見る、切り抜きのまわりの広さ
MARGIN = 16          # px：切り口の外側に付けて描き、後で落とす分
METHODS = ("auto", *REDRAWN)
DRAWN = 8            # 倍：ここまでを一度に描く。その先は、見る所だけを残して 2 倍ずつ近づく（形は変わらず、輪郭だけがくっきりしていく）
MOST = 8192.         # 倍：2 px が 16384 px になる倍率。仕上がりの大きさの上限の方が、先に効く
LONGEST = 16384      # px：仕上がりの長い辺


class CropError(ValueError):
    pass


def box_of(text: str, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """'左,上,幅,高さ'（px か %）→ px。size：(幅, 高さ)"""
    part = [q.strip() for q in text.replace("％", "%").replace("，", ",").split(",")]
    if len(part) != 4:
        raise CropError("--box は、左,上,幅,高さ の 4 つです（例：640,360,200,150 か 40%,30%,12%,16%）")
    try:
        x, y, w, h = (int(round(float(q[:-1]) / 100 * size[i % 2])) if q.endswith("%") else int(round(float(q))) for i, q in enumerate(part))
    except (ValueError, OverflowError):
        raise CropError(f"--box が読めません：{text}") from None
    if w < 2 or h < 2:
        raise CropError(f"切り抜く所が小さすぎます（{w}×{h} px。2 px 以上にしてください）")
    if x < 0 or y < 0 or x + w > size[0] or y + h > size[1]:
        raise CropError(f"切り抜く所が絵からはみ出しています（絵は {size[0]}×{size[1]} px、切り抜きは 左 {x}・上 {y}・幅 {w}・高さ {h}）")
    return x, y, w, h


def _window(at: int, n: int, size: int, want: int) -> tuple[int, int]:
    """at から n px を真ん中に含む、want px 以下の範囲"""
    want = min(size, max(want, n + 2 * MARGIN))
    a = int(np.clip(at + n // 2 - want // 2, 0, size - want))
    return a, a + want


def _closer(big: np.ndarray, at: tuple[int, int, int, int], k: float, few: bool) -> np.ndarray:
    """DRAWN 倍に描いた絵の、at（左, 上, 幅, 高さ：元の画素）を k 倍に。at の外側は、ふちに要る分だけ残す。few：色数の決まった絵（新しい色を作らない）"""
    x, y, w, h = at
    size, K = (int(round(w * k)), int(round(h * k))), DRAWN
    x, y = x * K, y * K
    while True:
        l, t = min(x, MARGIN), min(y, MARGIN)
        big = np.ascontiguousarray(big[y - t:y + h * K + MARGIN, x - l:x + w * K + MARGIN])
        x, y = l, t
        if K >= k * NEAR:
            break
        big, K, x, y = one(big, 2., repair="しない")[0] if few else further(big), 2 * K, 2 * x, 2 * y
    big = big[y:y + h * K, x:x + w * K]
    how = cv2.INTER_NEAREST if few else cv2.INTER_AREA if K >= k else cv2.INTER_CUBIC
    return big if big.shape[1::-1] == size else cv2.resize(big, size, interpolation=how)


def crop(rgba: np.ndarray, box: tuple[int, int, int, int], k: float, repair: str = "自動", method: str = "auto", strength: float = 100., bokeh: str = "直す", clear=None, fit: bool = False) -> tuple[np.ndarray, dict]:
    """(box を k 倍にした RGBA, 決めたこと)。method：auto（元に忠実に）か kirei（描き上げたようにきれいに）か kukkiri（さらに、線を引き直して、くっきりと）。
    strength・bokeh：kukkiri の、線を引き直す強さ（0〜100）と、最初からぼけている背景を直すか残すか。clear：細部を借りる、はっきりした絵の並び（borrow）"""
    from .auto import enlarge
    if not 1 <= k <= MOST:
        raise CropError(f"倍率は 1〜{MOST:g} です")
    if max(box[2:]) * k > LONGEST:
        raise CropError(f"仕上がりが大きすぎます（長い辺が {max(box[2:]) * k:.0f} px。{LONGEST} px までにしてください）")
    if method not in METHODS:
        raise CropError(f"--method は {'・'.join(METHODS)} です")
    if not 0 <= strength <= 100 or bokeh not in BOKEH:
        raise CropError(f"--strength は 0〜100、--bokeh は {'・'.join(BOKEH)} です")
    if method != "kukkiri" and (strength != 100 or bokeh != "直す"):
        raise CropError("--strength と --bokeh は、--method kukkiri と一緒に使います")
    x, y, w, h = box
    H, W = rgba.shape[:2]
    if k > DRAWN:
        far = (max(x - MARGIN, 0), max(y - MARGIN, 0), min(x + w + MARGIN, W), min(y + h + MARGIN, H))
        big, told = crop(rgba, (far[0], far[1], far[2] - far[0], far[3] - far[1]), DRAWN, repair, method, strength, bokeh, clear, fit)
        few = PF.hard(rgba[far[1]:far[3], far[0]:far[2]]) is not None
        return _closer(big, (x - far[0], y - far[1], w, h), k, few), told
    (l, r), (t, b) = _window(x, w, W, AROUND), _window(y, h, H, AROUND)
    near = np.ascontiguousarray(rgba[t:b, l:r])
    size = (int(round(w * k)), int(round(h * k)))
    if PF.hard(near) is not None:                                        # 色数の決まった絵（二値の線など）は、その色だけで
        x0, y0, x1, y1 = max(x - MARGIN, l), max(y - MARGIN, t), min(x + w + MARGIN, r), min(y + h + MARGIN, b)
        big, told = one(np.ascontiguousarray(rgba[y0:y1, x0:x1]), k, repair="しない")
    else:
        found = borrow.find(rgba, clear, box=(l, t, r, b)) if clear else None            # ぜんたいの重ね方は、絵ぜんたいで決める
        near, told = (near, {}) if method in REDRAWN else repaired(near, repair=repair)
        x0, y0, x1, y1 = max(x - MARGIN, l), max(y - MARGIN, t), min(x + w + MARGIN, r), min(y + h + MARGIN, b)
        part = np.ascontiguousarray(near[y0 - t:y1 - t, x0 - l:x1 - l])
        way = kirei.decide(near) if method in REDRAWN else None
        way = borrow.surer(way, found) if found else way
        if method == "kirei":
            big, told = kirei.enlarge(part, (int(round((x1 - x0) * k)), int(round((y1 - y0) * k))), way=way)
            told = {"way": "kirei", **told}
        elif method == "kukkiri":
            from . import kukkiri as KK
            way = KK.Way(**vars(way), much=strength / 100, back=bokeh == "直す")
            way = KK.within(KK.behind(near, way), x0 - l, y0 - t, x1 - l, y1 - t)
            big, told = KK.enlarge(part, (int(round((x1 - x0) * k)), int(round((y1 - y0) * k))), way=way)
            told = {"way": "kukkiri", **told}
        elif k == 1:
            big, told = part, {**told, "way": "直すだけ"}
        else:
            big, how = enlarge(part, (int(round((x1 - x0) * k)), int(round((y1 - y0) * k))), teach=near)
            told = {**told, "way": "auto", **how}
        if fit:
            big, touched = origin.mend(rgba, big, box=(x0, y0, x1 - x0, y1 - y0))
            told["fitted"] = round(touched, 4)
        if found:
            found = found.within((x0 - l, y0 - t, x1 - l, y1 - t))
            big = borrow.lend(big, found, lambda a, n: one(a, n, method, strength=strength, bokeh=bokeh)[0])
            told["borrowed"] = round(found.share, 3)
    a, c = min(int(round((x - x0) * k)), big.shape[1] - size[0]), min(int(round((y - y0) * k)), big.shape[0] - size[1])
    return np.ascontiguousarray(big[c:c + size[1], a:a + size[0]]), told


def run_cli(a) -> int:
    try:
        clear = [f for f, _ in pictures(a.clear)] if a.clear else None
        if PF.covers([a.out, *([origin.beside(a.out)] if a.map else [])], [a.item, *(clear or [])]):
            raise CropError("出力が、元の絵か、はっきりした絵と同じです。別の名前にしてください")
        if a.shake:
            by_hand(a.shake, (1, 1))
        rgba, info = PF.read(a.item)
        box = box_of(a.box, rgba.shape[1::-1])
        k = a.width / box[2] if a.width else a.scale
        rgba, shook = unshaken(rgba, PF.hard(rgba) is not None, a.shake) if a.unshake or a.shake else (rgba, {})           # ぶれは、切り抜く前の絵の全体から読む
        big, told = crop(rgba, box, k, a.repair, a.method, a.strength, a.bokeh, clear, a.fit)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        PF.write(a.out, big, replace(info, grown=info.grown * k))
        o = origin.trace(rgba, big, clear=clear, box=box, steps=STEP if told.get("way") == "色数のまま" and k > 1 else 0.) if a.map and not shook.get("shake") else None
        if o:
            o.write(origin.beside(a.out))
    except (CropError, FolderError, HandError, PF.PicFileError, OSError) as error:
        print(f"crop: {error}")
        return 2
    mended = "・".join(n for n, on in (("雑音をならした", told.get("denoise")), ("ぼけを戻した", told.get("unblur"))) if on)
    print(f"{box[2]}×{box[3]} → {big.shape[1]}×{big.shape[0]} px（{k:.2f} 倍{'、' + mended if mended else ''}）　→ {a.out}")
    if shook:
        print(shaken(shook["shake"], a.map, bool(a.shake)))
    if a.fit:
        print(f"元の絵に合わせて直した所：{told.get('fitted', 0):.1%}")
    if o:
        print(f"由来：{origin.told(o.shares())}　→ {origin.beside(a.out)}")
    if a.clear:
        print(f"はっきりした絵から借りた所：{told['borrowed']:.0%}" if told.get("borrowed") else "渡された、はっきりした絵とは、同じ物と確かめられなかったので、何も借りていません")
    if info.grown > 1 and k > 1:
        print("もう大きくしてある絵です。大きくする前の絵から切り抜く方が、きれいです")
    if k > 4 and not told.get("borrowed"):
        print("4 倍を超えています。輪郭はなめらかになりますが、元の絵に無い細かさは増えません")
    return 0


def arguments(p) -> None:
    p.add_argument("item", type=Path, help="切り抜く前の絵")
    p.add_argument("-o", "--out", type=Path, required=True, help="書く絵")
    p.add_argument("--box", required=True, help="切り抜く所：左,上,幅,高さ（px か %%）")
    how = p.add_mutually_exclusive_group()
    how.add_argument("--scale", type=float, default=4., help="倍率（1〜8192、既定 4。仕上がりは、長い辺が 16384 px まで）")
    how.add_argument("--width", type=int, help="仕上がりの幅（px）。--scale の代わり")
    p.add_argument("--repair", choices=("自動", "しない"), default="自動", help="自動（既定）：雑音・ぼけを測り、傷んでいる時だけ直す（--method kirei・kukkiri は、いつも自分で決める）")
    p.add_argument("--method", choices=METHODS, default="auto", help="auto（既定）：元に忠実に。kirei：アニメ絵のぼけ・にじんだ色・小さな字を直し、線を細く濃く入れて、きれいにする。kukkiri：さらに、線を 1 本ずつ引き直し、最初からぼけている背景も直して、くっきりさせる")
    shakes = p.add_mutually_exclusive_group()
    shakes.add_argument("--unshake", action="store_true", help=SHAKES)
    shakes.add_argument("--shake", metavar="長さ,向き", help=HAND)
    p.add_argument("--fit", action="store_true", help=origin.MENDS)
    p.add_argument("--map", action="store_true", help=origin.HELP)
    p.add_argument("--from", dest="clear", type=Path, nargs="+", metavar="はっきりした絵", help=FROM)
    p.add_argument("--strength", type=float, default=100., help="--method kukkiri の、線を引き直す強さ（0〜100、既定 100。0 は kirei の線のまま）")
    p.add_argument("--bokeh", choices=BOKEH, default="直す", help="--method kukkiri の、最初からぼけている背景の扱い。直す（既定）か、残す（わざとぼかした絵に）")
