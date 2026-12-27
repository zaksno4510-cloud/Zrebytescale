"""くっきりにする（アニメ絵）：絵ぜんたいのぼけを取り、線を 1 本ずつ引き直す。

「きれい」（kirei）で直した絵から始めて、場所ごとに描き方を変える。
  - 線や塗りの境が読める所     線を取り出して、細く濃く引き直し、境を立てる（strokes）
  - こみ入った所・小さな顔・字  線を読み違えると形が崩れるので、「きれい」の絵のまま
  - 最初からぼけている背景     線は足さず、ぼけだけを取る。空や雲は、柔らかいまま、少しはっきりさせる（faraway）
引き直した後に、ぼかして縮めて入力と比べ、食い違う所は「きれい」の絵に戻す。鼻やほくろのような小さな印が消えたり、無い物が増えたりしない。
もとの絵に線の無い輪郭へ、線を足すことはしない（物には効くが、顔では崩れる）。
入力の 4 倍の細かさで描いてから、頼まれた大きさにする。絵の外の物（学習済みのモデルや、ほかの絵）は使わない。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from threading import Lock

import cv2
import numpy as np
from scipy.special import erf

from . import faraway
from . import kirei as KR
from .clear import Dirt, soft, solve
from .inking import missed, ramp, stand
from .strokes import redraw

K, EDGE, FADE = 4, 24, 4                 # 描く細かさ（入力の何倍か）。入力の px：升のまわりに付けて後で落とす分、となりの升と混ぜる幅の半分
STEPS, POWER = (.012, .064, .3), .4                                      # 解き方：面をより平らに、境をより切り立たせる
SLIM = 1.2                               # 入力の px：ふつうの線の太さ。ぼけてどれだけ薄くなったかを、これで見積もる
DARKEST = 1.6                            # 見えている線を、何倍の濃さまで集めるかの上限。2 倍では、線の色みが消えて、黒く硬くなる
OFF, AGAIN = (7., 16.), (2.5, 7.)        # 0〜255：入力との食い違いがこの範囲をこえた所は、下地へ・「きれい」へ戻す（間は、なだらかに混ぜる）
TANGLED, FAINT = (.3, .45), (10., 30.)   # いろいろな向きの縁の割合：これより多い所は引き直さない。0〜255：明暗の差がこれより小さい所も
ROUND = 2.5, 4.                          # 入力の px：縁の向きがそろっているかを見る広さ（σ）、その割合をならす広さ
SAME = .6                                # 「きれい」の食い違いの、この割合までは、同じくらいと見なす


@dataclass
class Way(KR.Way):
    """描く前に決めること：kirei の Way に、「くっきり」の分を足した物"""
    much: float = 1.                     # 線をどれだけ引き直すか（0〜1。0 は「きれい」のまま）
    back: bool = True                    # 最初からぼけている背景も直すか
    far: np.ndarray | None = None        # 背景のぼけの地図（絵と同じ大きさ。ぼけた所か 0〜1, その幅, 境のある物か 0〜1）。None：描く時に、その絵から読む


def behind(rgba: np.ndarray, way: Way) -> Way:
    """背景のぼけの地図を、絵ぜんたいから読んだ way。絵の一部だけでは、どこが背景かを見分けられないので、切り抜く前に読んでおく（within で切る）"""
    if not way.back:
        return way
    f = KR._less(KR._seen(rgba), way.stretched)
    far = np.float32(np.dstack(faraway.find(f, way.dirt.blur, way.dirt.noise)))
    return replace(way, far=far if far.shape[:2] == rgba.shape[:2] else KR._resize(far, rgba.shape[1::-1], cv2.INTER_LINEAR))


def within(way: Way, x0: int, y0: int, x1: int, y1: int) -> Way:
    """絵の一部（左・上・右・下）だけを描く時の way"""
    return way if way.far is None else replace(way, far=way.far[y0:y1, x0:x1])


def darker(blur: float) -> float:
    """ぼけ σ の絵で、線を何倍濃く集めるか。ぼけの無い絵ではほとんど変えず、ぼけた絵ほど、薄くなった分を戻す"""
    return float(np.clip(1 / erf(SLIM / (2 * 2 ** .5 * (blur ** 2 + 1 / 12) ** .5)), 1.1, DARKEST))


def clean(f: np.ndarray) -> np.ndarray:
    """線や境を引き直してよい所（0〜1、入力の大きさ）：はっきりした差があり、まわりの縁の向きがそろっている所。葉・草・小さな顔・字のように、いろいろな
    向きの縁がつまった所では、線を読み違えて形が崩れる。ほおの赤みや遠くの山のような、わずかな差の所では、なだらかさが失われる"""
    g = soft(f, .6)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8
    xx, yy, xy = (soft(q.sum(2), ROUND[0]) for q in (x * x, y * y, x * y))
    all_, box = xx + yy, np.ones((7, 7), np.uint8)
    many = soft(all_ - np.sqrt((xx - yy) ** 2 + 4 * xy * xy), ROUND[1]) / (soft(all_, ROUND[1]) + 6.)
    return (1 - ramp(many, *TANGLED)) * ramp(soft((cv2.dilate(g, box) - cv2.erode(g, box)).max(2), 1.), *FAINT)


def _back(o, H, off, lo=OFF[0], hi=OFF[1]):
    """入力と食い違う所だけ、下地 H に戻す（線の引き直しで消えた、小さな印など）"""
    w = np.clip((cv2.GaussianBlur(np.abs(off).max(2), (0, 0), .8) - lo) / (hi - lo), 0, 1)
    w = cv2.GaussianBlur(cv2.dilate(w, np.ones((3, 3), np.uint8)), (0, 0), .7)
    return o + (H - o) * np.clip(cv2.resize(w, o.shape[1::-1], interpolation=cv2.INTER_CUBIC), 0, 1)[..., None]


def _worse(o, b, p, dirt):
    """引き直した絵 o の、入力との食い違いが、「きれい」b より大きい所（0〜1、入力の大きさ）"""
    a = np.abs(missed(o, p, dirt)).max(2) - SAME * np.abs(missed(b, p, dirt)).max(2)
    w = np.clip((cv2.GaussianBlur(np.maximum(a, 0), (0, 0), 1.) - AGAIN[0]) / (AGAIN[1] - AGAIN[0]), 0, 1)
    return cv2.GaussianBlur(cv2.dilate(w, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))), (0, 0), 1.2)


def piece(p: np.ndarray, b: np.ndarray, dirt: Dirt, ink: float) -> tuple[np.ndarray, np.ndarray]:
    """升ひとつ。p：入力、b：「きれい」で K 倍に描いた絵 → (引き直した絵, 「きれい」に戻した方がよい所 0〜1)"""
    X = solve(p, dirt, K, start=b, steps=STEPS, turns=1, power=POWER)
    H, blur = stand(X, p, dirt), (dirt.blur ** 2 + 1 / 12) ** .5
    base, line, tint, near = redraw(X, H, K, ink, darker(dirt.blur), blur, lambda q: missed(q, p, dirt))
    o = base + (tint - base) * line[..., None]
    o = _back(o, H, missed(o, p, dirt))
    o = b + (np.clip(o, 0, 255) - b) * soft(near, K / 2)[..., None]                 # 線や境が読めなかった所は、「きれい」のまま
    return o, _worse(o, b, p, dirt)


def _ramp(a, b, n):
    """升 a〜b（入力の px。全体は n）の、FADE だけ広げた所の重さ（1/16 きざみ。となりの升と足すと、どこでもちょうど 16）"""
    w = np.full((b - a + 2 * FADE) * K, 16, np.uint16)
    up = np.uint16(np.rint((np.arange(2 * FADE * K) + .5) * 16 / (2 * FADE * K)))
    w[:len(up)] = up if a > 0 else np.repeat(np.uint16((0, 16)), FADE * K)
    w[-len(up):] = 16 - up if b < n else np.repeat(np.uint16((16, 0)), FADE * K)
    return w


def _strokes(out, f, dirt, ink, where, threads):
    """「きれい」で K 倍に描いた絵 out（uint8。書き換える）の、線と境を引き直す。升どうしは、重ねてなだらかに混ぜる。where：引き直す割合（0〜1、入力の大きさ）"""
    h, w = f.shape[:2]
    page, lock, e = np.zeros((h * K, w * K, 3), np.uint16), Lock(), EDGE - FADE

    def draw(at):
        t, b, l, r = at                                          # noqa: E741
        o = KR._piece(out, *at, k=K, edge=EDGE)
        go = KR._piece(where, *at, edge=EDGE)
        if go[e:-e, e:-e].max() > 0:
            new, worse = piece(KR._piece(f, *at, edge=EDGE), o, dirt, ink)
            o = o + (new - o) * np.clip(cv2.resize(np.minimum(go, 1 - worse), o.shape[1::-1], interpolation=cv2.INTER_CUBIC), 0, 1)[..., None]
        o = np.uint16(np.rint(o[e * K:-e * K, e * K:-e * K])) * (_ramp(t, b, h)[:, None] * _ramp(l, r, w)[None])[..., None]
        y, x, y0, x0 = (t - FADE) * K, (l - FADE) * K, max((FADE - t) * K, 0), max((FADE - l) * K, 0)
        o = o[y0:h * K - y, x0:w * K - x]
        with lock:                                               # 重さの和は、どこでも 256。整数で足すので、描く順番で結果が変わらない
            page[y + y0:y + y0 + len(o), x + x0:x + x0 + o.shape[1]] += o
    KR._each(draw, h, w, threads)
    for r in range(0, h * K, 256):
        out[r:r + 256] = (page[r:r + 256] + 128) >> 8


def enlarge(rgba: np.ndarray, size: tuple[int, int], teach: np.ndarray | None = None, text: bool = True, way: KR.Way | None = None, threads: int | None = None,
            much: float = 1., back: bool = True) -> tuple[np.ndarray, dict]:
    """(size の RGBA, 決めたこと)。much・back：線を引き直す割合（0〜1）と、ぼけた背景も直すか（この部品の Way を渡した時は、そちらに従う）。ほかは kirei.enlarge と同じ"""
    way, told = way or KR.decide(rgba if teach is None else teach), {}
    way = way if isinstance(way, Way) else Way(**vars(way), much=much, back=back)

    def over(out, f, dirt, ends, letters, threads):
        """K 倍に描いた「きれい」の絵の、上から描く。letters：字のある所（0〜1、入力の大きさ）"""
        (h, w), far, wide, hard = f.shape[:2], 0., None, None
        if way.back:
            far, wide, hard = faraway.find(f, dirt.blur, dirt.noise) if way.far is None else cv2.split(KR._resize(way.far, (w, h), cv2.INTER_AREA))
            told["far"] = round(float(far.mean()), 3)
        where = way.much * np.minimum(clean(f), 1 - (far if letters is None else np.maximum(far, letters)))
        told["strokes"] = round(float(where.mean()), 3)
        if where.any():
            _strokes(out, f, dirt, ends[0], where, threads)
        return faraway.mend(out, f, far, wide, hard, dirt.noise, threads) if way.back and far.any() else out
    out, how = KR.enlarge(rgba, size, None, text, way, threads, over)
    return out, {**how, **told}
