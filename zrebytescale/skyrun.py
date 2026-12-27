"""望遠鏡の写真を重ねるコマンド（sky.py を、ファイルに使う）"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from . import skyfile as F
from .frames import _order
from .sky import stack
from .skyread import SkyError

OUT = (*F.FITS, ".tif", ".tiff", ".png")
CARDS = ("OBJECT", "FILTER", "DATE-OBS", "EXPTIME", "TELESCOP", "INSTRUME", "BUNIT", "RADESYS", "EQUINOX", "CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CUNIT1", "CUNIT2", "LONPOLE", "LATPOLE")


def gather(items, what: str = "写真") -> list[Path]:
    out = []
    for item in map(Path, items):
        if not item.exists():
            raise SkyError(f"{item}：ありません")
        out += sorted((p for p in item.iterdir() if p.is_file() and F.is_sky(p) and not p.name.startswith(".")), key=_order) if item.is_dir() else [item]
    if not out:
        raise SkyError(f"{what}がありません（読めるのは {'・'.join(s[1:] for s in F.FITS + F.OTHER)}）")
    return out


def _middle(items, what: str, size: tuple, less=0., mosaic: bool = False) -> np.ndarray:
    """何枚かの、画素ごとの真ん中の値（暗い写真・平らな写真を 1 枚にまとめる）"""
    photos = [F.opened(p) for p in gather(items, what)]
    if any(p.size != size for p in photos):
        raise SkyError(f"{what}の大きさか色の数が、写真と違います")
    all_ = [(p, i) for p in photos for i in range(p.many)]
    all_ = [all_[int(i)] for i in np.unique(np.rint(np.linspace(0, len(all_) - 1, min(len(all_), 64))))]
    pile = []
    for p, i in all_:
        a = np.float32(p.at(i)) - less
        if what == "平らな写真":                                          # 1 画素 1 色の写真では、色ごとにならす（色の釣り合いを変えない）
            step = 2 if mosaic else 1
            for y in range(step):
                for x in range(step):
                    a[y::step, x::step] /= max(float(np.nanmedian(a[y::step, x::step])), 1e-9)
        pile.append(a)
    return np.median(np.stack(pile), 0)


def _burnt(photos: list, bayer: str | None = None) -> np.ndarray | None:
    """振り切れた値。見出しにあればそれ。写真からも読む：明るい画素ほど少ないはずなのに、同じ高さにかたまって、その上が無い所が天井。

    カラーカメラでは、天井の高さが色ごとに違うことがある。2×2 画素の並びの 1 つずつで読む。返り値：(2, 2)（1 つに決まらない所は inf）"""
    said = photos[0].cards.get("SATURATE")
    said = float(said) if isinstance(said, (int, float)) and said > 0 else np.inf
    some = [photos[int(q)] for q in np.unique(np.rint(np.linspace(0, len(photos) - 1, min(len(photos), 8))))]
    pile = [[] for _ in range(4)]
    for p in some:
        a = np.float32(p.at(0))
        for q in range(4 if bayer else 1):
            v = a[q // 2::2, q % 2::2].ravel() if bayer else a.ravel()
            v = v[np.isfinite(v)]
            m = float(np.median(v)) if v.size else 0.
            pile[q].append(v[v > m + 100 * max(float(np.median(np.abs(v - m))), 1e-9)] if v.size else v)
    tops = [_ceiling(np.concatenate(v), len(some)) if v else None for v in pile]
    if not bayer:
        tops = tops[:1] * 4
    else:                                                                # ある色で数が足りなくても、カメラが出せるいちばん大きい値なら、振り切れている
        v = np.concatenate([np.concatenate(v) for v in pile])
        if v.size and (v == v.max()).sum() >= 8:
            tops = [float(v.max()) if t is None else t for t in tops]
    full = np.float32([min(said, np.inf if t is None else t) for t in tops]).reshape(2, 2)
    return full if np.isfinite(full).any() else None


def _ceiling(v: np.ndarray, many: int) -> float | None:
    if len(v) < 8:
        return None
    v = np.sort(v)
    if (v == v[-1]).sum() >= 8 + many // 2:                              # ぴったり同じ値で止まるカメラ
        return float(v[-1])
    for top in (v[-1], *np.quantile(v, [.99, .97, .95])):                # 画素ごとに少し違う高さで止まるカメラ。上に少しだけ、宇宙線などが残ることがある
        near = v[(v > .92 * top) & (v <= top)]
        c = float(np.median(near)) if near.size else top
        here, under, above = ((v > .95 * c) & (v <= 1.05 * c)).sum(), ((v > .85 * c) & (v <= .95 * c)).sum(), (v > 1.05 * c).sum()
        if here >= 8 + many // 2 and here > 2.5 * under and above < .1 * here:
            return .95 * c
    return None


def _place(cards: dict, k: int, corner: tuple = (0, 0)) -> dict:
    """空の上の場所（WCS）の見出しを、k 倍の細かさと、左上が corner (横, 縦) の絵に直す"""
    out = {q: cards[q] for q in CARDS if q in cards}
    for q in ("CRPIX1", "CRPIX2"):
        if isinstance(cards.get(q), (int, float)):
            out[q] = (float(cards[q]) - corner[q == "CRPIX2"] - .5) * k + .5
    for q in ("CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2"):
        if isinstance(cards.get(q), (int, float)):
            out[q] = float(cards[q]) / k
    out.update({q: float(cards[q]) for q in ("PC1_1", "PC1_2", "PC2_1", "PC2_2", "CROTA1", "CROTA2") if isinstance(cards.get(q), (int, float))})
    return out


def _apart(a: np.ndarray, err: np.ndarray, stars: np.ndarray, fwhm: float) -> tuple[np.ndarray, np.ndarray]:
    """星と、広がった光を分ける：(星の所を、まわりの空からなめらかに埋めた絵, 星の所の重み)。stars：(x, y, 明るさ)、fwhm：星の太さ（どちらも、この絵の画素で）"""
    a, free, s = a.copy(), np.isfinite(a).all(2), fwhm / 2.3548
    disc = np.zeros(a.shape[:2], np.float32)
    for x, y, f in stars:
        if not (0 <= x < a.shape[1] and 0 <= y < a.shape[0]):
            continue
        peak = f / (2 * np.pi * s * s) / max(float(err[int(y), int(x)]), 1e-12)          # 星のまん中が、雑音の何倍か
        r = s * np.sqrt(2 * np.log(max(peak, 1.) + 1.5)) + .8 * s + (.8 * fwhm * np.log10(peak / 100) if peak > 100 else 0)
        q = int(np.ceil(r + 2))
        x0, y0, x1, y1 = max(int(x) - q, 0), max(int(y) - q, 0), min(int(x) + q + 2, a.shape[1]), min(int(y) + q + 2, a.shape[0])
        far = np.hypot(np.arange(y0, y1)[:, None] - y, np.arange(x0, x1)[None] - x)
        disc[y0:y1, x0:x1] = np.maximum(disc[y0:y1, x0:x1], far < r + 1 if peak > 30 else np.clip((r + 1 - far) / 2, 0, 1))        # 明るい星は、裾の途中で切っても段が付かないよう、丸ごと戻す
    hole = (disc > 0) | ~free
    a[hole] = 0
    out, left, s, w = a.copy(), hole.copy(), 1.5 * fwhm, np.float32(~hole)
    while left.any() and s < 4 * max(disc.shape):                        # 近い空から順に埋める
        q = max(1, int(s / 4))                                           # 大きくならす時は、縮めた絵で
        soft = lambda v: cv2.resize(cv2.GaussianBlur(cv2.resize(v, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA) if q > 1 else v, (0, 0), s / q), v.shape[::-1], interpolation=cv2.INTER_LINEAR)         # noqa: B023, E731
        near = soft(w)
        ok = left & (near > .1)
        for c in range(a.shape[2]):
            out[..., c][ok] = (soft(a[..., c]) / np.maximum(near, 1e-4))[ok]
        left &= ~ok
        s *= 1.6
    return out, disc


def calm(pic: np.ndarray, err: np.ndarray, stars: np.ndarray, fwhm: float, most: int = 6) -> np.ndarray:
    """目で見る絵のための、雑音のならし：星を分けてから、空を細かさごとに分け、まわりが雑音と同じ強さしか無い所だけを弱める。淡く広い光は、広くならした層に残る。

    使うのは元の絵の層だけなので、無い形は作られない（à trous：Holschneider ほか 1989 の、2 倍ずつ広げるならし）"""
    rough = np.nan_to_num(np.float32(err.mean(2)), nan=np.inf)
    usual = max(float(np.median(rough[np.isfinite(rough)])), 1e-12)
    rough = np.clip(rough, .3 * usual, 10 * usual)                       # 場所ごとの雑音（写真の少ない端では大きい）
    sky, disc = _apart(np.float32(pic), rough, stars, fwhm)
    out, rest = np.zeros_like(sky), sky
    for j in range(max(1, min(most, int(np.log2(max(min(sky.shape[:2]), 8) / 8))))):
        k = np.zeros(4 * 2 ** j + 1, np.float32)
        k[::2 ** j] = np.float32([1, 4, 6, 4, 1]) / 16
        soft = np.dstack([cv2.sepFilter2D(rest[..., c], -1, k, k, borderType=cv2.BORDER_REFLECT) for c in range(sky.shape[2])])
        w, there = rest - soft, cv2.GaussianBlur(rough, (0, 0), 2. ** j)[..., None]
        noise = np.maximum(1.4826 * np.median(np.abs(w / there), (0, 1)), 1e-12) * there           # この細かさでの雑音（絵の大半は空なので、真ん中の値で読める）
        power = cv2.GaussianBlur(np.minimum(((w / noise) ** 2).mean(2), 25), (0, 0), 2.5 * 2 ** j)
        out += w * np.clip((power - 1.25) / np.maximum(power, 1e-6), 0, 1)[..., None]
        rest = soft
    return out + rest + (np.nan_to_num(pic) - sky) * disc[..., None]     # 星は、元の画素のまま戻す


def _town(a: np.ndarray) -> np.ndarray:
    """街明かりなどの、空全体の明るさと色の傾き（色ごとの平らな面）。明るい側に外れた所（星雲）には、引っ張られない"""
    s = cv2.resize(a, (24, 24), interpolation=cv2.INTER_AREA).reshape(576, -1)
    y, x = np.mgrid[:24, :24] / 23. - .5
    J, (gy, gx) = np.column_stack([np.ones(576), x.ravel(), y.ravel()]), np.meshgrid(np.linspace(-.5, .5, a.shape[0]), np.linspace(-.5, .5, a.shape[1]), indexing="ij")
    out = np.zeros_like(a)
    for c in range(a.shape[2]):
        w = np.ones(576)
        for _ in range(12):
            q = np.linalg.lstsq(J * w[:, None], s[:, c] * w, rcond=None)[0]
            r = s[:, c] - J @ q
            d = 1.4826 * np.median(np.abs(r[r < np.median(r)] - np.median(r))) + 1e-9
            w = np.where(r > .5 * d, (.5 * d / np.maximum(r, 1e-9)), 1.)
        out[..., c] = np.float32(q[0] + q[1] * gx + q[2] * gy)
    return out


def look(pic: np.ndarray, err: np.ndarray, stars: np.ndarray, fwhm: float) -> np.ndarray:
    """目で見るための絵（8 ビット）：雑音をならし、街明かりの傾きを引いて、暗い所を持ち上げる。星の明るさの違いも残す。数値を測るには、元の絵の方を使うこと"""
    grey = pic.mean(2)
    low = float(np.nanmedian(grey))
    dim = max(1.4826 * float(np.nanmedian(np.abs(grey - low))), 1e-9)
    high = max(float(np.nanpercentile(grey, 99.9)), low + 20 * dim)
    a = calm(pic, err, stars, fwhm)
    a = a - _town(a)
    v = a.mean(2)
    wide = max(1.4826 * float(np.median(np.abs(v - np.median(v)))), .1 * dim)   # ならした後の、空の揺れ：これを基準に持ち上げる
    z = np.clip((a + 1.5 * wide) / (high - low + 1.5 * wide), 0, None)
    soft = max((high - low) / (4 * wide), 5.)
    out = np.uint8(np.rint(np.clip(np.arcsinh(z * soft) / np.arcsinh(soft), 0, 1) * 255))
    out[~np.isfinite(pic).all(2)] = 0                                    # 1 枚も写していない所は、黒
    return out


def run(items, out, k: int = 2, at: int | None = None, dark=None, flat=None, bias=None, fwhm: float | None = None, full: float | None = None, gain: float = 0., bayer: str | None = None, wide: bool = False, say=print) -> dict:
    began, out = time.monotonic(), Path(out)
    files = gather(items)
    if out.suffix.lower() not in OUT:
        raise SkyError(f"-o は、{'・'.join(s[1:] for s in OUT)} のどれかの名前にしてください（おすすめは fits）")
    beside = {"stars": out.with_name(out.stem + "_星.csv"), "look": out.with_name(out.stem + "_見る用.png"), "frames": out.with_name(out.stem + "_写真ごと.csv")}
    mine = {p.resolve() for p in files} | {p.resolve() for q in (dark, flat, bias) if q for p in gather(q)}
    if {p.resolve() for p in (out, *beside.values())} & mine:
        raise SkyError("-o が元の写真と同じです。別の名前にしてください")
    if k not in (1, 2, 3):
        raise SkyError("--scale は 1・2・3 のどれかです")
    photos = [F.opened(p) for p in files]
    size = photos[0].size
    for p in photos:
        if p.size != size:
            raise SkyError(f"{p.path.name}：大きさか色の数が、ほかの写真と違います（{p.size[1]}×{p.size[0]} と {size[1]}×{size[0]}）")
    bayer = photos[0].bayer if bayer is None else None if bayer.lower() == "no" else bayer.upper()
    if bayer and bayer not in F.BAYER:
        raise SkyError(f"--bayer は {'・'.join(F.BAYER)}・no のどれかです")
    if bayer and size[2] != 1:
        raise SkyError("--bayer は、色を補う前の（1 画素に 1 色の）写真にだけ使えます")
    all_ = [(p, i) for p in photos for i in range(p.many)]
    if len(all_) < 2:
        raise SkyError("重ねるには、写真が 2 枚以上要ります")
    if at is not None and not 0 <= at < len(all_):
        raise SkyError(f"--at は 0〜{len(all_) - 1} です")
    less = _middle(bias, "読み出しだけの写真", size) if bias else 0.
    black = _middle(dark, "暗い写真", size) if dark else less
    even = _middle(flat, "平らな写真", size, less, bool(bayer)) if flat else None
    if even is not None:
        even = np.where(even > .05, even, np.nan)
    full = np.full((2, 2), full, np.float32) if full else _burnt(photos, bayer)
    top = None if full is None else np.tile(full, (size[0] // 2 + 1, size[1] // 2 + 1))[:size[0], :size[1], None]

    def load(i):
        p, j = all_[i]
        a = np.float32(p.at(j))
        a = np.where(a >= top, np.float32(np.inf), a) if top is not None else a             # 振り切れた画素は +inf（ただの空白とは分ける）
        a = a - black
        return np.float32(a / even if even is not None else a)

    last = ["", -1, 0.]

    def told(what, n, many):
        much = 100 * n // max(many, 1)
        if what != last[0] or much > last[1] and (time.monotonic() - last[2] > 5 or much == 100):
            last[:] = what, much, time.monotonic()
            say(f"  {what} {much} %")
    d = stack(load, len(all_), k, at, fwhm, None, gain, told=told, bayer=bayer, wide=wide)
    ref, _ = all_[d.at]
    used = [i for i, s in enumerate(d.seen) if s.move is not None]
    names = [p.path.name + (f"[{j}]" if p.many > 1 else "") for p, j in all_]
    if out.suffix.lower() in F.FITS:
        cards = {**_place(ref.cards, k, d.corner), "NCOMBINE": (len(used), "frames used"), "ZSCALE": (k, "finer than the frames"), "ZFWHM": (round(d.fwhm * k, 3), "px, round Gaussian blur of this picture")}
        F.write_fits(out, {"SCI": d.picture, "ERR": d.error, "USED": d.used, "SCORE": d.score}, cards, [f"zrebytescale {__version__} sky", "SCI: same units as the reference frame, per input pixel", "ERR: 1 sigma of SCI. USED: frames used. SCORE: S/N of a star here"])
    else:
        F.write_picture(out, d.picture, min(float(np.nanpercentile(d.picture, .01)), 0.))
    v = look(d.picture, d.error, np.column_stack([(d.stars[:, :2] - d.corner + .5) * k - .5, d.stars[:, 2]]) if len(d.stars) else np.zeros((0, 3)), d.fwhm * k)
    cv2.imencode(".png", v[..., ::-1] if v.shape[2] == 3 else v)[1].tofile(beside["look"])
    with open(beside["stars"], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["x（基準の写真）", "y（基準の写真）", "x（できた絵）", "y（できた絵）", "明るさ", "明るさの誤差", "雑音の何倍"])
        w.writerows([f"{x:.3f}", f"{y:.3f}", f"{(x - d.corner[0] + .5) * k - .5:.3f}", f"{(y - d.corner[1] + .5) * k - .5:.3f}", f"{b:.6g}", f"{e:.3g}", f"{s:.1f}"] for x, y, b, e, s, _ in d.stars)
    with open(beside["frames"], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["写真", "使った", "星の数", "星の太さ（px）", "雑音", "明るさ（基準＝1）", "横のずれ", "縦のずれ", "合わせた後の残り（px）", "使わなかった理由"])
        for n, s in zip(names, d.seen):
            on = s.move is not None
            w.writerow([n, "はい" if on else "いいえ", len(s.stars), f"{s.shape[0]:.2f}", f"{s.noise:.4g}", f"{s.clear:.3f}" if on else "", *([f"{q:.3f}" for q in s.move[:, 2]] if on else ["", ""]), f"{s.off:.3f}" if on else "", s.why])
    one = d.seen[d.at]
    mid = np.float64([(size[1] - 1) / 2, (size[0] - 1) / 2])
    away = np.ptp([np.linalg.inv(s.move[:, :2]) @ (mid - s.move[:, 2]) for s in d.seen if s.move is not None], axis=0) / size[1::-1]      # 写真の向きの散らばり（写真の幅・高さに対する割合）
    return {"wide": wide, "away": float(away.max()), "out": str(out), "beside": {q: str(p) for q, p in beside.items()}, "frames": len(all_), "used": len(used), "left": [(names[i], s.why) for i, s in enumerate(d.seen) if s.move is None], "at": names[d.at],
            "stars": len(d.stars), "stars_one": len(one.stars), "fwhm": round(d.fwhm, 2), "fwhm_one": round(one.shape[0], 2), "size": d.picture.shape[1::-1], "full": None if full is None else sorted({round(float(v), 1) for v in full.ravel() if np.isfinite(v)}), "bayer": bayer, "seconds": round(time.monotonic() - began, 1)}


def run_cli(a) -> int:
    try:
        got = run(a.items, a.out, a.scale, a.at, a.dark, a.flat, a.bias, a.fwhm, a.full, a.gain or 0., a.bayer, a.wide, say=lambda t: print(t, file=sys.stderr, flush=True))
    except (SkyError, F.SkyFileError) as error:
        print(f"sky: {error}")
        return 2
    print(f"{got['used']} 枚を重ねました（基準：{got['at']}）　{got['size'][0]}×{got['size'][1]} px　{got['seconds']} 秒　→ {got['out']}")
    print(f"見つけた星 {got['stars']} 個（基準の写真 1 枚だけでは {got['stars_one']} 個）　星の太さ {got['fwhm_one']} → {got['fwhm']} px（元の画素で）")
    if not got["wide"] and got["away"] > .15:
        print(f"向きの違う写真です（いちばん離れた 2 枚で、写真の幅の {100 * got['away']:.0f} %）。--wide を付けると、全部の範囲を 1 枚の広い空につなぎます")
    for name, why in got["left"][:12]:
        print(f"  使わなかった写真：{name}（{why}）")
    if len(got["left"]) > 12:
        print(f"  ほか {len(got['left']) - 12} 枚")
    return 0


def arguments(p) -> None:
    p.add_argument("items", type=Path, nargs="+", help="写真のフォルダか、写真を 2 枚以上（FITS・16 ビットの TIFF / PNG・SER）")
    p.add_argument("-o", "--out", type=Path, required=True, help="書く名前（fits がおすすめ。雑音・使えた枚数・星の見つけやすさの地図も入る。tif・png は 16 ビット）")
    p.add_argument("--scale", type=int, default=2, help="細かさ（1〜3、既定 2）")
    p.add_argument("--at", type=int, help="基準にする写真の番号（0 から。省くと、いちばんよく写った物）")
    p.add_argument("--wide", action="store_true", help="向きを変えて写した写真をつなぎ、全部の写真の範囲を 1 枚の広い空にする（省くと、基準の写真の範囲だけ）")
    p.add_argument("--dark", type=Path, nargs="+", help="暗い写真（ふたをして、同じ時間で写した物）。フォルダでもよい")
    p.add_argument("--flat", type=Path, nargs="+", help="平らな写真（むらを直すための、一様に明るい写真）")
    p.add_argument("--bias", type=Path, nargs="+", help="読み出しだけの写真（平らな写真からも引く）")
    p.add_argument("--fwhm", type=float, help="仕上げの星の太さ（元の画素で何 px か。省くと、雑音との釣り合いで決める）")
    p.add_argument("--full", type=float, help="振り切れた値（これ以上の画素は使わない。省くと、見出しと写真から読む）")
    p.add_argument("--bayer", help="カラーカメラの生の写真の、左上 2×2 画素の色の並び（RGGB・BGGR・GRBG・GBRG。省くと見出しから読む。no で白黒として扱う）")
    p.add_argument("--gain", type=float, help="光の粒 1 つ分の数値（分かる時だけ）")
