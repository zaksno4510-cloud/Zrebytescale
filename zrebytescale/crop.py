"""絵の一部を切り抜いて、大きくする。

    zrebytescale crop 背景.png -o 切り抜き.png --box 640,360,200,150 --scale 4        左,上,幅,高さ（px）
    zrebytescale crop 背景.png -o 切り抜き.png --box 40%,30%,12%,16% --width 1600     割合でもよい
    zrebytescale crop 絵.png -o 切り抜き.png --box … --method kirei                    アニメ絵を、描き上げたようにきれいに

先に切り抜いてから渡すより良い：混ぜ方も傷みも、まわりの絵から決められ、切り口のふちも、外側の続きを見て描ける。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .draw import picfile as PF
from .draw.enlargefolder import FolderError, one, repaired

AROUND = 800         # px：混ぜ方と傷みを決めるのに見る、切り抜きのまわりの広さ
MARGIN = 16          # px：切り口の外側に付けて描き、後で落とす分
METHODS = ("auto", "kirei")
MOST = 8.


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
    if w < 8 or h < 8:
        raise CropError(f"切り抜く所が小さすぎます（{w}×{h} px。8 px 以上にしてください）")
    if x < 0 or y < 0 or x + w > size[0] or y + h > size[1]:
        raise CropError(f"切り抜く所が絵からはみ出しています（絵は {size[0]}×{size[1]} px、切り抜きは 左 {x}・上 {y}・幅 {w}・高さ {h}）")
    return x, y, w, h


def _window(at: int, n: int, size: int, want: int) -> tuple[int, int]:
    """at から n px を真ん中に含む、want px 以下の範囲"""
    want = min(size, max(want, n + 2 * MARGIN))
    a = int(np.clip(at + n // 2 - want // 2, 0, size - want))
    return a, a + want


def crop(rgba: np.ndarray, box: tuple[int, int, int, int], k: float, repair: str = "自動", method: str = "auto") -> tuple[np.ndarray, dict]:
    """(box を k 倍にした RGBA, 決めたこと)。method：auto（元に忠実に）か kirei（描き上げたようにきれいに）"""
    from .auto import enlarge
    if not 1 <= k <= MOST:
        raise CropError(f"倍率は 1〜{MOST:g} です")
    if method not in METHODS:
        raise CropError(f"--method は {'・'.join(METHODS)} です")
    x, y, w, h = box
    H, W = rgba.shape[:2]
    (l, r), (t, b) = _window(x, w, W, AROUND), _window(y, h, H, AROUND)
    near = np.ascontiguousarray(rgba[t:b, l:r])
    size = (int(round(w * k)), int(round(h * k)))
    if PF.hard(near) is not None:                                        # 色数の決まった絵（二値の線など）は、その色だけで
        x0, y0, x1, y1 = max(x - MARGIN, l), max(y - MARGIN, t), min(x + w + MARGIN, r), min(y + h + MARGIN, b)
        big, told = one(np.ascontiguousarray(rgba[y0:y1, x0:x1]), k, repair="しない")
    else:
        near, told = (near, {}) if method == "kirei" else repaired(near, repair=repair)
        x0, y0, x1, y1 = max(x - MARGIN, l), max(y - MARGIN, t), min(x + w + MARGIN, r), min(y + h + MARGIN, b)
        part = np.ascontiguousarray(near[y0 - t:y1 - t, x0 - l:x1 - l])
        if method == "kirei":
            from .kirei import enlarge as redraw
            big, told = redraw(part, (int(round((x1 - x0) * k)), int(round((y1 - y0) * k))), teach=near)
            told = {"way": "kirei", **told}
        elif k == 1:
            big, told = part, {**told, "way": "直すだけ"}
        else:
            big, how = enlarge(part, (int(round((x1 - x0) * k)), int(round((y1 - y0) * k))), teach=near)
            told = {**told, "way": "auto", **how}
    a, c = min(int(round((x - x0) * k)), big.shape[1] - size[0]), min(int(round((y - y0) * k)), big.shape[0] - size[1])
    return np.ascontiguousarray(big[c:c + size[1], a:a + size[0]]), told


def run_cli(a) -> int:
    try:
        if a.out.exists() and a.out.resolve() == a.item.resolve():
            raise CropError("出力が元の絵と同じです。別の名前にしてください")
        rgba, info = PF.read(a.item)
        box = box_of(a.box, rgba.shape[1::-1])
        k = a.width / box[2] if a.width else a.scale
        big, told = crop(rgba, box, k, a.repair, a.method)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        PF.write(a.out, big, info)
    except (CropError, FolderError, PF.PicFileError, OSError) as error:
        print(f"crop: {error}")
        return 2
    mended = "・".join(n for n, on in (("雑音をならした", told.get("denoise")), ("ぼけを戻した", told.get("unblur"))) if on)
    print(f"{box[2]}×{box[3]} → {big.shape[1]}×{big.shape[0]} px（{k:.2f} 倍{'、' + mended if mended else ''}）　→ {a.out}")
    if k > 4:
        print("4 倍を超えています。輪郭はなめらかになりますが、元の絵に無い細かさは増えません")
    return 0


def arguments(p) -> None:
    p.add_argument("item", type=Path, help="切り抜く前の絵")
    p.add_argument("-o", "--out", type=Path, required=True, help="書く絵")
    p.add_argument("--box", required=True, help="切り抜く所：左,上,幅,高さ（px か %%）")
    how = p.add_mutually_exclusive_group()
    how.add_argument("--scale", type=float, default=4., help="倍率（1〜8、既定 4）")
    how.add_argument("--width", type=int, help="仕上がりの幅（px）。--scale の代わり")
    p.add_argument("--repair", choices=("自動", "しない"), default="自動", help="自動（既定）：雑音・ぼけを測り、傷んでいる時だけ直す（--method kirei は、いつも自分で決める）")
    p.add_argument("--method", choices=METHODS, default="auto", help="auto（既定）：元に忠実に。kirei：アニメ絵のぼけ・にじんだ色・小さな字を直し、線を細く濃く入れて、きれいにする")
