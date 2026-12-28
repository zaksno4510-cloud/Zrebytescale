"""月・惑星・太陽の動画を重ねるコマンド（moon.py を、ファイルに使う）"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from . import proof
from . import skyfile as F
from .draw import picfile as PF
from .frames import _order
from .moon import MoonError, together
from .skyrun import OUT

READ = (*F.FITS, *F.OTHER, *F.FILM)


def gather(items, what: str = "動画") -> list[Path]:
    out = []
    for item in map(Path, items):
        if not item.exists():
            raise MoonError(f"{item}：ありません")
        out += sorted((p for p in item.iterdir() if p.is_file() and p.suffix.lower() in READ and not p.name.startswith(".")), key=_order) if item.is_dir() else [item]
    if not out:
        raise MoonError(f"{what}がありません（読めるのは {'・'.join(s[1:] for s in READ)}）")
    return out


def _mean(items, what: str, size: tuple) -> np.ndarray:
    photos = [F.opened(p, True) for p in gather(items, what)]
    if any(p.size != size for p in photos):
        raise MoonError(f"{what}の大きさか色の数が、動画と違います")
    total, many = 0., 0
    for p in photos:
        for i in range(p.many):
            total, many = total + np.float64(p.at(i)), many + 1
    return np.float32(total / many)


def optics(ratio: float | None, pixel: float | None, wave: float) -> float | None:
    """口径比（F 値）と画素の大きさ（µm）から、望遠鏡で見える限界の細かさ（1 px あたりの波の数）"""
    if ratio is None and pixel is None:
        return None
    if not ratio or not pixel or ratio <= 0 or pixel <= 0 or wave <= 0:
        raise MoonError("--fratio（口径比）と --pixel（画素の大きさ µm）は、両方を正しい数で書いてください")
    return pixel / (wave / 1000 * ratio)


def run(items, out, scale: int = 1, best: float = 100., strength: float = 1., lens: float = 1., fratio=None, pixel=None, wave: float = 550., dark=None, flat=None, bayer: str | None = None, threads: int = 4, entire: bool = False, say=print) -> dict:
    began, out = time.monotonic(), Path(out)
    files = gather(items)
    if out.suffix.lower() not in OUT:
        raise MoonError(f"-o は、{'・'.join(s[1:] for s in OUT)} のどれかの名前にしてください")
    beside = {n: out.with_name(f"{out.stem}_{t}{out.suffix}") for n, t in (("plain", "重ねただけ"), ("one", "一番よい1コマ"))}
    off = out.with_name(f"{out.stem}_合わない所.png")
    if PF.covers([out, *beside.values(), off], [*files, *(p for q in (dark, flat) if q for p in gather(q))]):
        raise MoonError("-o が元の動画と同じです。別の名前にしてください")
    if not 0 < best <= 100:
        raise MoonError("--best は 0 より大きく 100 までです")
    if not (0 <= strength <= 1 and 0 <= lens <= 1):
        raise MoonError("--strength と --lens は 0〜1 です")
    films = [F.opened(p, True) for p in files]
    size = films[0].size
    for p in films:
        if p.size != size:
            raise MoonError(f"{p.path.name}：大きさか色の数が、ほかと違います")
    bayer = films[0].bayer if bayer is None else None if bayer.lower() == "no" else bayer.upper()
    if bayer and bayer not in F.BAYER:
        raise MoonError(f"--bayer は {'・'.join(F.BAYER)}・no のどれかです")
    if bayer and size[2] != 1:
        raise MoonError("--bayer は、色を補う前の（1 画素に 1 色の）動画にだけ使えます")
    cut = optics(fratio, pixel, wave)
    all_ = [(p, i) for p in films for i in range(p.many)]
    black = _mean(dark, "暗い動画", size) if dark else 0.
    even = None
    if flat:
        even = _mean(flat, "平らな動画", size) - black
        step = 2 if bayer else 1
        for y in range(step):
            for x in range(step):
                even[y::step, x::step] /= max(float(np.median(even[y::step, x::step])), 1e-9)
        even = np.maximum(even, .05)

    def load(i):
        p, j = all_[i]
        a = np.float32(p.at(j)) - black
        return np.float32(a / even if even is not None else a)
    grid = np.array(["RGB".index(c) for c in bayer]).reshape(2, 2) if bayer else None
    d, _ = together(load, len(all_), grid, scale, best / 100, cut, 40, strength, lens, threads, say, entire)
    note = [f"zrebytescale {__version__} moon", f"frames {d.used}/{d.many}, D/r0 {d.rough:.1f}, residual jitter {d.shake:.2f} px, scale {scale}"]
    one = d.one
    if bayer:
        one = np.float32(cv2.cvtColor(np.uint16(np.clip((one[..., 0] - one.min()) / max(float(np.ptp(one)), 1e-9) * 65535, 0, 65535)), getattr(cv2, "COLOR_Bayer" + {"RGGB": "BG", "BGGR": "RG", "GRBG": "GB", "GBRG": "GR"}[bayer] + "2RGB"))) / 65535 * float(np.ptp(one)) + float(one.min())
    low, high = min(0., float(np.percentile(d.plain, .01))), float(max(np.percentile(d.picture, 99.99), d.plain.max()))
    for path, a in ((out, d.picture), (beside["plain"], d.plain), (beside["one"], one)):
        if path.suffix.lower() in F.FITS:
            F.write_fits(path, a, {"NCOMBINE": (d.used, "frames used"), "ZSCALE": (scale, "finer than the frames")}, note)
        else:
            F.write_picture(path, a, low, high)
    fits = proof.share(d.off_map, min(16, min(d.off_map.shape) // 8)) if d.off_map is not None else None
    if fits is not None and fits < .99:                                  # 黒：合った所　白：雑音では説明できない食い違い
        beside["off"] = off
        F.write_picture(beside["off"], np.minimum(d.off_map, 2)[..., None], 0., 2.)
    names = [p.path.name + (f"[{j}]" if p.many > 1 else "") for p, j in all_]
    return {"out": str(out), "beside": {k: str(v) for k, v in beside.items()}, "frames": d.many, "used": d.used, "left": [names[i] for i in d.left], "best": names[d.top], "rough": round(d.rough, 1), "shake": round(d.shake, 2), "reach": round(d.reach, 2), "warp": round(d.warp, 2), "agreed": round(d.agreed, 2), "fits": fits if fits is None else round(fits, 3), "off": d.off, "size": d.picture.shape[1::-1], "bayer": bayer, "seconds": round(time.monotonic() - began, 1)}


def run_cli(a) -> int:
    try:
        got = run(a.items, a.out, a.scale, a.best, a.strength, a.lens, a.fratio, a.pixel, a.wave, a.dark, a.flat, a.bayer, entire=a.entire, say=lambda t: print(t, file=sys.stderr, flush=True))
    except (MoonError, F.SkyFileError) as error:
        print(f"moon: {error}")
        return 2
    print(f"{got['used']}/{got['frames']} コマを重ねました　{got['size'][0]}×{got['size'][1]} px　{got['seconds']} 秒　→ {got['out']}")
    limit = "望遠鏡の限界" if a.fratio else "画素で写せる限界"
    print(f"空気のゆがみ {got['warp']} px　粗さ（口径/r0） {got['rough']}　戻せた細かさ：{limit}の {round(got['reach'] * 100)} %　いちばんよく写ったコマ：{got['best']}")
    print(f"偶数番目と奇数番目のコマを別々に重ねても同じ模様が出た細かさ：{limit}の {round(got['agreed'] * 100)} % まで")
    if got["fits"] is not None:
        print(f"もう一度ぼかして、元の重ねと合った所：{got['fits'] * 100:.1f} %" + (f"　合わない所の地図 → {got['beside']['off']}" if "off" in got["beside"] else ""))
    if got["left"]:
        print(f"  使わなかったコマ {len(got['left'])}（同じ物が写っていない）：{'、'.join(got['left'][:5])}{' ほか' if len(got['left']) > 5 else ''}")
    return 0


def arguments(p) -> None:
    p.add_argument("items", type=Path, nargs="+", help="動画（SER・AVI・FITS など）か、連番のフォルダ")
    p.add_argument("-o", "--out", type=Path, required=True, help="書く名前（fits・tif・png）。重ねただけの絵と、いちばんよい 1 コマも、となりに書く")
    p.add_argument("--scale", type=int, default=1, help="細かさ（1〜3、既定 1）。1 コマの画素が粗い時に")
    p.add_argument("--best", type=float, default=100., help="はっきり写った順に、何 %% のコマを使うか（既定 100）")
    p.add_argument("--strength", type=float, default=1., help="空気のぼけを戻す強さ（0〜1、既定 1。0 で重ねるだけ）")
    p.add_argument("--lens", type=float, default=1., help="望遠鏡そのもののぼけを戻す強さ（0〜1、既定 1。0 で、ゆらぎの無い空で見える姿まで）")
    p.add_argument("--fratio", type=float, help="口径比（F 値。バローレンズを入れた後の数）。--pixel と一緒に")
    p.add_argument("--pixel", type=float, help="カメラの画素の大きさ（µm）")
    p.add_argument("--wave", type=float, default=550., help="光の波長（nm、既定 550。水素の赤なら 656）")
    p.add_argument("--dark", type=Path, nargs="+", help="暗い動画（ふたをして写した物）")
    p.add_argument("--flat", type=Path, nargs="+", help="平らな動画（むらとほこりの影を直すための、一様に明るい物）")
    p.add_argument("--entire", action="store_true", help="黒い空も切り落とさず、画面全体を計算する（遅くなる）")
    p.add_argument("--bayer", help="カラーカメラの生の動画の、色の並び（RGGB・BGGR・GRBG・GBRG。省くと見出しから。no で白黒）")
