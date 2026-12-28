"""連番（動画・セルの続き）を、ちらつかせずに直す・大きくする。

1 枚ずつ別々に直すと、絵が止まっている所でも、雑音や圧縮のゆらぎのせいで、コマごとに少しずつ違う絵になる（ちらつき）。ぼけを直すかどうかの判断まで、
境目の絵ではコマごとに変わる。そこで
  1. 分ける     場面の変わり目（カット）を見つける
  2. 決める     直し方は、カットごとに一度だけ決めて、どのコマにも同じ物を使う
  3. ならす     止まっている所は、続くコマの平均を使う。1 枚で直すより、雑音が少ない
  4. 描く       変わった所だけを描く。止まっている所は、前に描いた絵をそのまま使う（1 画素も変わらない。描かない分、速い）
  5. つなぐ     動いている所（パン・動く人物）は、前後 2 コマの描いた絵を、動きに合わせてずらして、平均する。動かして重ならない所は、混ぜない
止まっているかどうかは、差の大きさだけでは決められない。雑音や圧縮のゆらぎは、何コマ先と比べても差が同じくらいで、動きは、先へ行くほど差が増える。この違いで
そのコマのゆらぎの大きさを測り、それより大きな差だけを「変わった」と見る。比べる相手は前のコマではなく、いま見せている絵の元なので、ごくゆっくりした動きも見落とさない。

    from zrebytescale.film import enlarge
    for big, told in enlarge(frames, 2, method="kirei"): …        frames：RGB か RGBA（uint8）の列。少し先まで読んでから、1 枚ずつ返す
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import room
from .clear import LUMA, read
from .follow import Follow, lay, learn

BLOCK = 8                # px：変わったかどうかを決める升
AHEAD, LAGS = 11, 4      # コマ：平均するのに見る先。ゆらぎか動きかを見分けるのに比べる、前後の長さ
LEAST = 3., 1.           # 0〜255：これより小さい差は、変わっていない（3×3 px でならした点の差、升の平均の差）
MOST = 14., 3.5          # ゆらぎの大きい絵で、許す差の上限
WIDE = 3., 3.5           # 許す差は、そのコマの止まっている升の、ふつうの差（中央値）の何倍か
TAIL = 1.7               # 近くのどのコマにもあるゆらぎなら、大きい方の差（下から 8 割の升と、その升じしん）の何倍か、の方も使う
SLIP = .08               # px：輪郭の、これより小さいずれは、変わっていない
GROWS = 1.25             # 先のコマとの差が、1 コマの差のこの倍まで増えなければ、動きではなく、ゆらぎ
STILL = .25              # 升のうち、止まっている物がこれより少なければ、ゆらぎは測れない
POP = 1.5                # 前後のコマの、この倍ゆらぎの大きいコマは、圧縮の描き直し（I フレーム）
SURELY, FEW = 1.6, 4     # 許す差のこの倍を超える升が無く、つながった升がこれより少ない変化は、ゆらぎと見る
CUT, LIKE = 30., .5      # 0〜255：前のコマとの差の平均がこれより大きいか、縮めた絵どうしの似具合（相関）がこれより低ければ、別のカット
REACH = 6                # px：変わった所の、まわりのこの広さまで描き直す
EDGE = 32                # px：一部だけを描く時に、外側に付けて、後で落とす分
MUCH = .6                # 描き直す所が、絵のこの割合を超えたら、絵ぜんたいを描く
BESIDE = 2               # コマ：動きに合わせて平均する、前後の数
SAME, LEAN = 6., .2      # 動かして重ねた元の絵の差が、これ（0〜255）と、輪郭のこれだけのずれ（px）までなら、同じ物が写っている
BROAD, DIM = 15, (3., 1.)        # px, 0〜255：この広さでならした明るさが、これより違う所は、混ぜない。後の値は、絵ぜんたいの明るさが
FADE = .5                # 0〜255：これより変わっている時（だんだん暗くなる絵で、明るさを前後に引きずらない）
TINY = 32                # px：これより小さな絵では、動きを測らない
PARTLY = ("auto", "kirei", "kukkiri", "split")      # 一部だけを描いても、絵ぜんたいを描いた時と同じになる方法
NEEDS = 2400             # バイト：元の 1 px を描くのに使うメモリ


@dataclass
class Still:
    """止まっている所をならした、1 コマ"""
    pic: np.ndarray                      # float32 (h, w, 3 か 4)
    fresh: np.ndarray                    # bool (h, w)：前のコマから変わった所
    colours: np.ndarray | None = None    # 色数の決まった絵の、色
    starts: list | None = None           # カットの初めのコマなら、そのカットの何コマか（直し方を決めるのに使う）
    soft: np.ndarray | None = None       # float32：いまのコマそのものを、3×3 でならした物（透明さのある絵は、不透明さを掛けた色と、不透明さ）
    noise: float = 0.                    # 0〜255：そのコマのゆらぎとして許した差


class _Look:
    """1 コマと、比べる材料"""

    def __init__(s, pic: np.ndarray, colours: np.ndarray | None):
        s.pic, s.colours, s.start = pic, colours, True
        s.clear = pic.shape[2] == 4 and bool((pic[..., 3] < 255).any())
        a = s.soft()
        s.few = np.ascontiguousarray(a[::2, ::2])                                # ゆらぎを測るには、間引いた物で足りる
        s.seen, s.tol, s.pop = None, None, False                                 # 前のコマとのゆらぎ（中央値, 大きい方）、許す差、圧縮の描き直しか

    def soft(s) -> np.ndarray:
        """3×3 でならした絵。大きさは、升の倍数にそろえる"""
        a = np.float32(s.pic)
        if s.clear:                                                              # 見えない所の色の違いは、数えない
            a = np.dstack([a[..., :3] * (a[..., 3:] / 255), a[..., 3]])
        else:
            a = a[..., :3]
        h, w = a.shape[:2]
        return cv2.blur(cv2.copyMakeBorder(a, 0, -h % BLOCK, 0, -w % BLOCK, cv2.BORDER_REPLICATE), (3, 3))


def _steep(a: np.ndarray) -> np.ndarray:
    """輪郭が SLIP だけずれた時の差"""
    return (np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)) * (SLIP / 8)).max(2)


def _mean(a: np.ndarray, n: int = BLOCK) -> np.ndarray:
    """升ごとの平均"""
    return cv2.resize(a, (a.shape[1] // n, a.shape[0] // n), interpolation=cv2.INTER_AREA).reshape(a.shape[0] // n, a.shape[1] // n, -1)


def _peak(a: np.ndarray, n: int = BLOCK, around: int = 0) -> np.ndarray:
    """升ごとの、いちばん大きい値（まわり around px も）"""
    return cv2.dilate(a, np.ones((n + 2 * around,) * 2, np.uint8), anchor=(around, around), borderType=cv2.BORDER_REPLICATE)[::n, ::n]


def _wide(q: np.ndarray) -> np.ndarray:
    """升ごとの値を、px へ"""
    return np.repeat(np.repeat(q, BLOCK, 0), BLOCK, 1)


def _apart(a: _Look, b: _Look) -> bool:
    """別のカットか"""
    if a.pic.shape != b.pic.shape or a.clear != b.clear or (a.colours is None) != (b.colours is None):
        return True
    if float(np.abs(a.few - b.few).mean()) > CUT:
        return True
    x, y = (cv2.resize(q.few, (24, 14), interpolation=cv2.INTER_AREA).astype(np.float64) for q in (a, b))
    x, y = x - x.mean((0, 1)), y - y.mean((0, 1))
    both = np.sqrt((x * x).sum() * (y * y).sum())
    return both > 9 * x.size and float((x * y).sum()) < LIKE * both               # どちらにも、はっきりした明暗がある時だけ


def parted(a: np.ndarray, b: np.ndarray, colours: Callable | None = None) -> bool:
    """続く 2 コマ（RGB か RGBA）が、別のカットか。colours：steady と同じ"""
    return _apart(*(_Look(p, colours(_full(p)) if colours else None) for p in (a, b)))


def _waver(cut: list[_Look], i: int) -> np.ndarray:
    """cut[i - 1] から cut[i] への、升ごとのゆらぎ（点, 平均）。動いている升は 0。止まっている升が少なすぎれば、どこも 0。cut：同じカットの、続くコマ"""
    a, b, n = cut[i - 1], cut[i], BLOCK // 2

    def far(p, q):
        d = p.few - q.few
        return _mean(d * d, n).mean(2)
    one = far(a, b)
    more = [far(a, q) for q in cut[i + 1:i + LAGS]] + [far(q, b) for q in cut[max(i - LAGS, 0):i - 1]]
    still = one < .09
    if more:                                                                     # 先のコマとの差が増えていかない、絵柄に比べて小さな差
        busy = np.maximum(_mean(b.few * b.few, n) - _mean(b.few, n) ** 2, 0).mean(2)
        still |= (np.max(more, 0) < GROWS ** 2 * one) & (np.sqrt(one) < .25 * np.sqrt(busy) + .75)
    d = b.few - a.few
    seen = np.dstack([_peak(np.abs(d).max(2) - _steep(b.few) / 2, n), np.abs(_mean(d, n)).max(2)])
    return np.where(still[..., None], np.maximum(seen, 1e-3), 0) * (still.mean() >= STILL)


def _allow(cut: list[_Look], i: int) -> np.ndarray:
    """cut[i - 1] から cut[i] への変わり方のうち、ゆらぎとして許す差：升ごとの（点, 平均）。大きい方の差は、近くのどのコマにもある分だけを数える（コマ打ちの動きを、ゆらぎと間違えない）"""
    near = np.stack([q.seen for q in cut[max(i - LAGS, 0):i + LAGS + 1] if q.seen is not None])
    now = cut[i].seen[cut[i].seen[..., 0] > 0]
    if not len(now):
        return np.float32(np.broadcast_to(LEAST, cut[i].seen.shape))
    tail = np.quantile([np.quantile(q[q[..., 0] > 0], .8, axis=0) if q.any() else (0., 0.) for q in near], .25, axis=0)
    own = np.sort(near, 0)[(len(near) - 1) // 4]                                 # その升じしんの、いつものゆらぎ
    return np.float32(np.clip(np.maximum(np.maximum(WIDE * np.median(now, 0), TAIL * tail), TAIL * own), LEAST, MOST))


def _over(a: np.ndarray, b: np.ndarray, steep, tol: np.ndarray) -> np.ndarray:
    """升ごとに、差が、許す差の何倍あるか（1 を超えたら、変わっている）。a・b：3×3 でならした絵。はっきりした変化は、まわり 3 px も数える（輪郭の柔らかいすそを、置き去りにしない）"""
    d = a - b
    q = np.abs(d).max(2) - steep
    return np.maximum(np.maximum(_peak(q), _peak(q, around=3) / 2) / tol[..., 0], np.abs(_mean(d)).max(2) / tol[..., 1])


def _moved(over: np.ndarray) -> np.ndarray:
    """変わった升。ぽつんとある、わずかな差は、ゆらぎと見る"""
    on = np.uint8(over > 1)
    n, lab, seen, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    top = np.zeros(n)
    np.maximum.at(top, lab.ravel(), over.ravel())
    keep = (top > SURELY) | (seen[:, cv2.CC_STAT_AREA] >= FEW)
    keep[0] = False
    return keep[lab]


def _average(run: list[_Look], fresh: np.ndarray, soft: np.ndarray, steep) -> tuple[np.ndarray, np.ndarray]:
    """run[0] で変わった升 fresh の、そこから止まっている間の平均（絵, 3×3 でならした絵）"""
    first, total, look = run[0], np.float32(run[0].pic), soft.copy()
    if first.colours is not None:                                                # 色数の決まった絵には、混ざった色を作らない
        return total, look
    h, w = total.shape[:2]
    alive, many, shift, before = fresh.copy(), np.ones(fresh.shape, np.float32), 0., soft
    cover = total[..., 3:].copy() if first.clear else None                       # 透明さのある絵：色は、不透明さの重みで平均する
    tint = total[..., :3] * cover if first.clear else None
    for q in run[1:]:
        now = q.soft()
        if q.pop:                                                                # 圧縮の描き直しの分は、変化と数えない（描き直しと同時に動いた所は、変化）
            alive &= _over(now, before, steep, q.tol) <= 1
            shift = shift + (now - before)
        before = now
        alive &= _over(now - shift, soft, steep, q.tol) <= 1
        if not alive.any():
            break
        on = _wide(np.float32(alive))[..., None]
        look += (now - shift) * on
        p, on = np.float32(q.pic), on[:h, :w]
        total += p * on
        if first.clear:
            tint, cover = tint + p[..., :3] * p[..., 3:] * on, cover + p[..., 3:] * on
        many += alive
    n = _wide(many)[..., None]
    mean = total / n[:h, :w]
    if first.clear:
        mean[..., :3] = np.where(cover > 0, tint / np.maximum(cover, 1e-6), mean[..., :3])
    return mean, look / n


def steady(frames: Iterable[np.ndarray], colours: Callable | None = None, ahead: int | None = None) -> Iterator[Still]:
    """止まっている所を、続くコマの平均に置きかえた列。colours：色数の決まった絵なら、その色を返す関数（picfile.hard）"""
    source, near, now, ended = iter(frames), [], 0, False                        # near：前の LAGS コマと、いまのコマ now と、先のコマ
    ref = base = None                                                            # 見せている絵の元と、それを 3×3 でならした物
    while True:
        while not ended and len(near) - now < (ahead or AHEAD) + 2 * LAGS + 1:
            p = next(source, None)
            ended = p is None
            if not ended:
                if ahead is None:                                                # 大きな絵では、空きメモリに入る数だけ、先を見る
                    ahead = int(np.clip(.15 * room.free() / (p.shape[0] * p.shape[1] * 8) - 3 * LAGS - 1, 3, AHEAD))
                q = _Look(p, colours(p) if colours else None)
                q.start = not near or _apart(near[-1], q)
                near.append(q)
        if now >= len(near):
            return
        at = max((i for i in range(now + 1) if near[i].start), default=0)
        cut = near[at:next((i for i in range(now + 1, len(near)) if near[i].start), len(near))]
        i, look = now - at, near[now]
        last = min(i + ahead + 1, len(cut))
        whole = ended or at + len(cut) < len(near)                               # カットの終わりまで読めている
        for j in range(1, len(cut)):                                             # それぞれのコマの、ゆらぎの大きさ
            if cut[j].seen is None and look.colours is None and (whole or j + LAGS <= len(cut)):
                cut[j].seen = _waver(cut, j)
        for j in range(max(i, 1), last):
            cut[j].tol = _allow(cut, j) if look.colours is None else np.full((1, 1, 2), 1e-3, np.float32)
        level = [LEAST[0] if q.tol is None else float(np.median(q.tol[..., 0])) for q in cut[:last]]
        for j in range(max(i, 1), last):
            cut[j].pop = level[j] > POP * max(level[j - 1:j] + level[j + 1:j + 2])
        now_soft = soft = look.soft()
        steep = _steep(soft) if look.colours is None else 0.
        if look.start:
            fresh = np.ones((soft.shape[0] // BLOCK, soft.shape[1] // BLOCK), bool)
        else:
            over = 0.
            if look.pop:                                                         # 圧縮の描き直しの分は、比べる相手にも足しておく（描き直しと同時に動いた所は、変化）
                before = near[now - 1].soft()
                over, base = _over(soft, before, steep, look.tol), base + (soft - before)
            fresh = _moved(np.maximum(_over(soft, base, steep, look.tol), over))
        on = _wide(fresh)
        h, w = look.pic.shape[:2]
        if fresh.any():
            mean, soft = _average(cut[i:i + ahead + 1], fresh, soft, steep)
            ref, base = (mean, soft) if look.start else (np.where(on[:h, :w, None], mean, ref), np.where(on[..., None], soft, base))
        yield Still(ref, on[:h, :w], look.colours, [q.pic for q in cut[i:]] if look.start else None, now_soft[:h, :w], level[i] if i < len(level) else 0.)
        now += 1
        if now > LAGS:                                                           # もう使わないコマを手放す
            del near[:now - LAGS]
            now = LAGS


def _step(k: float, stretched: float, w: int, h: int) -> int | None:
    """一部だけを描く時の、枠の刻み（px）：この倍数なら、k 倍しても、引き伸ばされる前の小ささに戻しても、ちょうど画素の境に乗る。無ければ None"""
    def whole(*q):
        return all(abs(a - round(a)) < 1e-6 for a in q)
    if not whole(w * k, h * k, w / stretched, h / stretched):
        return None
    return next((n for n in range(BLOCK, 8 * BLOCK + 1, BLOCK) if whole(n * k, n / stretched)), None)


def _areas(on: np.ndarray, step: int | None) -> list[tuple[int, int, int, int]]:
    """描き直す所 on を囲む枠（左, 上, 右, 下）の並び。EDGE だけ外へ広げ、重なる物はひとつにまとめる。広すぎれば、絵ぜんたい"""
    h, w = on.shape
    if step is None:
        return [(0, 0, w, h)]
    n, _, seen, _ = cv2.connectedComponentsWithStats(np.uint8(on), connectivity=8)
    todo = [(max((x - EDGE) // step * step, 0), max((y - EDGE) // step * step, 0), min(-(-(x + a + EDGE) // step) * step, w), min(-(-(y + b + EDGE) // step) * step, h))
            for x, y, a, b in seen[1:n, :4].tolist()]
    boxes: list = []
    while todo:
        x0, y0, x1, y1 = todo.pop()
        hit = next((q for q in boxes if x0 < q[2] and q[0] < x1 and y0 < q[3] and q[1] < y1), None)
        if hit is None:
            boxes.append((x0, y0, x1, y1))
        else:
            boxes.remove(hit)
            todo.append((min(x0, hit[0]), min(y0, hit[1]), max(x1, hit[2]), max(y1, hit[3])))
    if sum((q[2] - q[0]) * (q[3] - q[1]) for q in boxes) > MUCH * w * h:
        return [(0, 0, w, h)]
    return sorted(boxes)


def _paste(shown: np.ndarray, big: np.ndarray, box, on: np.ndarray, k: float, few: bool) -> np.ndarray:
    """見せている絵の、変わった所だけを描きかえた、新しい絵。few：色数の決まった絵（混ざった色を作らない）"""
    x0, y0, x1, y1 = box
    X, Y, (H, W) = int(round(x0 * k)), int(round(y0 * k)), big.shape[:2]
    m = cv2.resize(np.uint8(on[y0:y1, x0:x1]), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    out = shown.copy()
    under = out[Y:Y + H, X:X + W]
    under[m] = big[m]
    if not few:                                                                  # 境は、なめらかに混ぜる
        v = np.clip(cv2.GaussianBlur(np.float32(m), (0, 0), 1.5 * k) * 2, 0, 1)
        some = (v > .01) & ~m
        q = v[some][:, None]
        under[some] = np.uint8(np.rint(under[some] * (1 - q) + big[some] * q))
    return out


def _full(pic: np.ndarray) -> np.ndarray:
    """RGBA"""
    return pic if pic.shape[2] == 4 else np.dstack([pic, np.full(pic.shape[:2], 255, pic.dtype)])


@dataclass
class _Drawn:
    """描いた 1 コマ"""
    big: np.ndarray                      # RGBA uint8：描いたままの絵（変わっていない所は、前のコマの物）
    on: np.ndarray                       # bool (h, w)：前のコマから変わった所
    soft: np.ndarray                     # Still.soft
    noise: float
    told: dict
    kept: bool = False                   # 前に作ってある絵
    ways: dict = field(default_factory=dict)      # {±1: となりのコマへの動き}
    thick: np.ndarray | None = None      # 透明さのある絵：色に不透明さを掛けた物

    def light(s) -> np.ndarray:
        """動きを測るための、明るさ。透明な所は、中くらいの灰色に重ねた物とみなす"""
        y = s.soft[..., :3] @ LUMA
        if s.soft.shape[2] == 4:
            y = y + 128 - s.soft[..., 3] * (128 / 255)
        return np.uint8(np.clip(np.rint(y), 0, 255))

    def laid(s) -> np.ndarray:
        """混ぜる時の絵"""
        if s.soft.shape[2] == 3:
            return s.big
        if s.thick is None:
            s.thick = _thick(s.big, s)
        return s.thick


def _thick(big: np.ndarray, d: _Drawn) -> np.ndarray:
    """混ぜる時の絵：透明さのある絵では、色に不透明さを掛ける"""
    if d.soft.shape[2] == 3:
        return big
    a = np.uint16(big[..., 3:])
    return np.dstack([np.uint8((big[..., :3] * a + 127) // 255), big[..., 3]])


def _thin(thick: np.ndarray, was: np.ndarray, d: _Drawn) -> np.ndarray:
    """_thick の逆。was：透明な所の色を取る絵"""
    if d.soft.shape[2] == 3:
        return thick
    a = np.float32(thick[..., 3:])
    out = np.dstack([np.uint8(np.clip(np.rint(thick[..., :3] * (255 / np.maximum(a, 1))), 0, 255)), thick[..., 3]])
    out[..., :3][thick[..., 3] == 0] = was[..., :3][thick[..., 3] == 0]
    return out


def _spots(w: int, h: int, top: int = 0) -> np.ndarray:
    """px の位置 (x, y)"""
    y, x = np.mgrid[top:top + h, :w].astype(np.float32)
    return np.dstack([x, y])


def _take(a: np.ndarray, at: np.ndarray, how=cv2.INTER_LINEAR) -> np.ndarray:
    return cv2.remap(a, at[..., 0], at[..., 1], how, borderMode=cv2.BORDER_REPLICATE)


def _way(near: list[_Drawn], a: int, side: int) -> np.ndarray:
    """コマ a の px が、となりのコマ a + side では、どこにあるか（ずれ x, y）。変わっていない所は 0"""
    p, q = near[a], near[a + side]
    if side not in p.ways:
        on = (q if side > 0 else p).on
        if on.any():
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            p.ways[side] = dis.calc(p.light(), q.light(), None) * on[..., None]
        else:
            p.ways[side] = np.zeros((*on.shape, 2), np.float32)
    return p.ways[side]


def _alike(d: _Drawn, off: np.ndarray, inside: np.ndarray, fade: float = FADE) -> np.ndarray:
    """動かして重ねた絵との差 off から、混ぜてよい度合い 0〜1"""
    three = np.ones((3, 3), np.uint8)
    good = np.clip(2 - cv2.dilate(np.abs(off).max(2) - LEAN * _steep(d.soft) / SLIP, three) / max(SAME, d.noise), 0, 1)
    level = off.mean(2)
    same = inside & (np.abs(level) < 2 * max(SAME, d.noise))                     # 明るさの変わりは、重なって、同じ物が写っている所だけで見る
    dim = DIM[1] if same.any() and abs(float(level[same].mean())) > fade else max(DIM[0], d.noise / 2)
    good *= np.clip(2 - np.abs(cv2.blur(off, (BROAD, BROAD))).max(2) / dim, 0, 1)
    return cv2.erode(np.float32(good * inside), three)


def _beside(near: list[_Drawn], now: int) -> list[tuple[_Drawn, np.ndarray, np.ndarray]]:
    """near[now] に、動かして重ねられるコマ：(コマ, ずれ, 重ねてよい度合い 0〜1)。near：同じカットの、続くコマ"""
    d, out = near[now], []
    h, w = d.on.shape
    spots = _spots(w, h)
    for side in (-1, 1):
        far = np.zeros((h, w, 2), np.float32)
        for j in range(now, now + side * BESIDE, side):
            if not 0 <= j + side < len(near):
                break
            far = far + _take(_way(near, j, side), spots + far)                  # 動きをつなげる
            at, q = spots + far, near[j + side]
            off = _take(q.soft, at).reshape(d.soft.shape) - d.soft
            good = _alike(d, off, (at[..., 0] >= 0) & (at[..., 1] >= 0) & (at[..., 0] <= w - 1) & (at[..., 1] <= h - 1))
            if good.any():
                out.append((q, far, good))
    return out


def _join(d: _Drawn, beside: list, rows: int = 256) -> tuple[np.ndarray, float]:
    """(前後の絵と平均した絵, 変わった所で平均した枚数)。横長の帯に分けて進める（大きな絵でも、メモリを食わない）"""
    out, (H, W), (h, w) = d.big.copy(), d.big.shape[:2], d.on.shape
    many = 1 + sum(good for _, _, good in beside)
    kx, ky, mine = W / w, H / h, d.laid()
    for top in range(0, H, rows):
        n = min(rows, H - top)
        if not d.on[int(top / ky):int(np.ceil((top + n) / ky)) + 1].any():
            continue
        spots = _spots(W, n, top)
        small = (spots + .5) / np.float32((kx, ky)) - .5
        total, count = np.float32(mine[top:top + n]), np.ones((n, W, 1), np.float32)
        for q, far, good in beside:
            v = _take(good, small)[..., None]
            if v.any():
                total += (mine[top:top + n] if q.big is d.big else _take(q.laid(), spots + _take(far, small) * np.float32((kx, ky)), cv2.INTER_LANCZOS4)) * v
                count += v
        total /= count
        if d.soft.shape[2] == 4:
            total[..., :3] *= 255 / np.maximum(total[..., 3:], .5)
        mixed = count[..., 0] > 1
        out[top:top + n][mixed] = np.uint8(np.clip(np.rint(total[mixed]), 0, 255))
    if d.soft.shape[2] == 4:
        out[..., :3][out[..., 3] == 0] = d.big[..., :3][out[..., 3] == 0]
    return out, float(many[d.on].mean())


def _along(drawn: Iterator[_Drawn], k: float) -> Iterator[tuple[np.ndarray, dict]]:
    """動いている所を、基準のコマからたどり（follow）、たどれない所は前後のコマとつないで、見せる絵にする"""
    path = Follow(lambda d, off, inside: _alike(d, off, inside, 2 * FADE))        # 圧縮のゆらぎで、ぜんたいの明るさは .5 くらい揺れる
    near, now, ended, shown = [], 0, False, None                                 # near：前の BESIDE コマと、いまのコマ now と、先のコマ
    while True:
        while not ended and len(near) - now <= BESIDE:
            d = next(drawn, None)
            ended = d is None
            if not ended:
                near.append(d)
        if now >= len(near):
            return
        d = near[now]
        cut = [q for q in near if q.told["cut"] == d.told["cut"]]
        few, i = "colours" in d.told, next(i for i, q in enumerate(cut) if q is d)
        used, same = 1., None
        if not few and min(d.on.shape) >= TINY and (d.on.any() or i == 0):       # 前に作ってある絵でも、次のコマのために、たどっておく
            same = path.seek(d, d.told["cut"], _way(cut, i, -1) if i else None)
        if d.kept:
            pic = d.big
        elif few or not d.on.any():
            pic = d.big if few or shown is None else shown
        else:
            beside = _beside(cut, i) if len(cut) > 1 and min(d.on.shape) >= TINY else []
            pic = d.big
            if any(q.big is not d.big for q, _, _ in beside):
                pic, used = _join(d, beside)
            if same:
                own = _thick(pic, d)
                learn(own, same, d.on.shape[::-1])
                pic = _thin(lay(own, same, d.on.shape[::-1]), pic, d)
            if not d.on.all() and shown is not None:
                pic = _paste(shown, pic, (0, 0, *d.on.shape[::-1]), d.on, k, False)
        shown = pic
        if same is not None:
            path.keep(d, _thick(shown, d), same)
        yield shown, {**d.told, "frames": round(used, 1)}
        now += 1
        if now > BESIDE:                                                         # もう使わないコマを手放す
            del near[:now - BESIDE]
            now = BESIDE


def enlarge(frames: Iterable[np.ndarray], k: float, method: str = "kirei", jobs: int | None = None, done: Callable | None = None, **how) -> Iterator[tuple[np.ndarray, dict]]:
    """k 倍の RGBA と、したことを、1 枚ずつ、同じ順に返す（前のコマと同じ絵なら、同じ配列をそのまま返す）。
    method・how：draw.enlargefolder.one と同じ（style・repair・denoise・unblur・fill・flat・thick・ink・strength・bokeh・clear）。jobs：同時に描くコマの数（省くと、空きメモリとプロセッサから決める）
    done：前に作ってある絵を渡す時に。done(何番目のコマか) が (RGBA, したこと) を返せば、そのコマは描かずにそれを使い、つながりだけを次のコマへ渡す。None なら描く
    したこと：cut（何番目のカットか、0 から）・drawn（描いた割合、0〜1）・frames（動いている所で平均した、描いた絵の枚数）と、one が返す物"""
    with closing(_draw(frames, k, method, jobs, done, **how)) as drawn:
        yield from _along(drawn, k)


class Kin:
    """差分：基準の絵と、その一部だけが違う絵（目や口だけを描きかえた表情など）を、そろえて k 倍する。
    直し方は、基準の絵で一度だけ決め、差分は、違う所だけを描く。だから、違わない所は 1 画素も違わず、貼った境も見えず、速い。
    base：RGBA。how：draw.enlargefolder.one と同じ（fill・clear は使わない）。big・told：基準の絵の、k 倍の RGBA と、したこと"""

    def __init__(self, base: np.ndarray, k: float, method: str = "kirei", **how):
        from .draw.enlargefolder import decide, one
        self.base, self.k, self.method, self.how = np.ascontiguousarray(base), k, method, how
        h, w = self.base.shape[:2]
        with room.drawing(max(1, cv2.getNumThreads())):
            way = decide([self.base], k, method, **how)
            if way.few:
                self.big, self.told = one(self.base, k, method, **how)
            else:
                way = way.behind(self.base)
                self.big, self.told = one(self.base, k, method, way=way, **how)
                if way.unblur is None:                                           # 測ったぼけを、差分にも使う
                    way = replace(way, unblur=self.told.get("unblur", 0.))
        self.way, self.step = way.like(self.told), _step(k, way.stretched, w, h) if method in PARTLY else None

    def draw(self, pic: np.ndarray) -> tuple[np.ndarray, dict]:
        """(k 倍の RGBA, したこと)。told の drawn：描いた割合（0〜1）。ほとんど違う絵は、差分とは見ずに、その絵だけで直し方を決めて描く"""
        from .draw.enlargefolder import one
        if pic.shape != self.base.shape:
            raise ValueError("差分は、基準の絵と同じ大きさの RGBA にしてください")
        on = (pic != self.base).any(-1)
        if not on.any():
            return self.big, {**self.told, "drawn": 0.}
        h, w = on.shape
        on = cv2.dilate(np.uint8(on), np.ones((2 * REACH + 1,) * 2, np.uint8)) > 0
        boxes = _areas(on, self.step)
        with room.drawing(max(1, cv2.getNumThreads())):
            if self.way.few or boxes == [(0, 0, w, h)]:
                big, told = one(pic, self.k, self.method, **self.how)
                return big, {**told, "drawn": 1.}
            big = self.big
            for x0, y0, x1, y1 in boxes:
                part, _ = one(np.ascontiguousarray(pic[y0:y1, x0:x1]), self.k, self.method, way=self.way.within((x0, y0, x1, y1)), **self.how)
                big = _paste(big, part, (x0, y0, x1, y1), on, self.k, False)
        return big, {**self.told, "drawn": round(sum((q[2] - q[0]) * (q[3] - q[1]) for q in boxes) / (w * h), 3)}


def _draw(frames, k, method, jobs, done, **how) -> Iterator[_Drawn]:
    """カットごとに直し方を決めて、変わった所だけを描く"""
    from . import borrow
    from .draw import picfile
    from .draw.enlargefolder import REDRAWN, colours_of, decide, one, snap
    fill, flat, owns = how.pop("fill", False), how.pop("flat", "自動"), borrow.owns(how.pop("clear", None) or [])
    colours = {"自動": picfile.hard, "する": colours_of}.get(flat)
    threads, pool, waiting = cv2.getNumThreads(), None, deque()                  # waiting：描いている途中のコマ
    cut, way, whole, shown, told = -1, None, None, None, {}                      # whole：いまのカットの、絵ぜんたいを描いている仕事
    lent, dirt, blur = [], None, None                                            # いまのカットに重なる、はっきりした絵と、傷みの読みと、測ったぼけ

    def draw(pic, way, whole, seek, box):
        """一部だけの絵からは、ぜんたいの濃さが読めないので、whole で決まった物を使う。seek：はっきりした絵を重ねている仕事、box：その中の、この絵の場所"""
        pic = np.ascontiguousarray(pic if method in REDRAWN and not way.few else np.uint8(np.rint(pic)))                     # 描き上げる方法は、平均した絵の細かい値を、そのまま使える
        way = way.like(whole.result()[1]) if whole else way
        found = seek.result().within(box) if seek else None
        with room.drawing(max(1, threads)):
            return one(pic, k, method, way=way, clear=found, **how)

    def finish(d, parts):
        """描けた所を、見せている絵に貼る。d：big がまだ無い物"""
        nonlocal shown, told
        told = {**(told if told.get("cut") == d.told["cut"] else {}), **d.told}
        for box, job in parts:
            big, did = job.result()
            told |= {n: v for n, v in did.items() if n != "borrowed" or not box}                 # 借りた割合は、絵ぜんたいの物だけを伝える
            shown = _paste(shown, big, box, d.on, k, "colours" in did) if box else big
        if d.kept:
            shown = d.big
        return replace(d, big=shown, told=told)
    try:
        for i, s in enumerate(steady(frames, colours and (lambda p: colours(_full(p))))):
            pic, on, seek = _full(s.pic), s.fresh, None
            h, w = on.shape
            if s.starts:
                cut, whole, n = cut + 1, None, len(s.starts)
                seen = [_full(s.starts[j]) for j in sorted({0, n // 2, n - 1})]
                way = decide(seen, k, method, flat=flat, **how)
                lent, dirt = [], read(pic) if owns and not way.few else None
                if dirt:
                    lent = borrow.fitting(seen, owns, dirt.blur)
                if lent:                                                         # ぼけは、はっきりした絵と比べて、カットごとに一度だけ測る
                    seek = Future()
                    seek.set_result(borrow.find(pic, lent, dirt))
                    way.more, blur = borrow.surer(way.more, seek.result()), seek.result().blur
                if pool is None:
                    pool = ThreadPoolExecutor(jobs or room.at_once(NEEDS * h * w, max(1, threads)))
                    if pool._max_workers > 1:
                        cv2.setNumThreads(1)                                     # 1 コマの中をいくつに分けるかは、同時に描いているコマの数で決まる（room.share）
            kept = done(i) if done else None
            if kept:
                if whole is None:
                    whole = Future()
                    whole.set_result((None, kept[1]))
                waiting.append((_Drawn(kept[0], on, s.soft, s.noise, {**kept[1], "cut": cut}, True), []))
            else:
                did = {"cut": cut}
                if fill and on.any():                                            # 塗りは、離れた所の形でも変わるので、いつも絵ぜんたいを
                    from .draw.fill import fix
                    pic, rep = fix(np.uint8(np.rint(pic)))
                    pic, did["fill"] = np.float32(pic if s.colours is None else snap(pic, s.colours)), {"holes": rep.holes, "spills": rep.spills, "px": rep.pixels}
                    on = np.ones_like(on)
                if on.any() and not on.all():
                    on = cv2.dilate(np.uint8(on), np.ones((2 * REACH + 1,) * 2, np.uint8)) > 0
                boxes = [] if not on.any() else [(0, 0, w, h)] if on.all() else _areas(on, _step(k, way.stretched, w, h) if method in PARTLY else None)
                use, parts = replace(way, colours=s.colours), []
                use = use.behind(pic) if boxes and boxes != [(0, 0, w, h)] else use
                area = (0, 0, w, h)
                if boxes and lent and (fill or not seek):                        # 描く所だけを、細かく重ねる
                    area = (*(min(q[j] for q in boxes) for j in (0, 1)), *(max(q[j] for q in boxes) for j in (2, 3)))
                    seek = pool.submit(borrow.find, pic, lent, dirt, area, blur)
                for x0, y0, x1, y1 in boxes:
                    every = (x1 - x0, y1 - y0) == (w, h)
                    job = pool.submit(draw, pic[y0:y1, x0:x1], use if every else use.within((x0, y0, x1, y1)), None if every else whole,
                                      seek, (x0 - area[0], y0 - area[1], x1 - area[0], y1 - area[1]))
                    whole = job if every else whole
                    parts.append((None if every and on.all() else (x0, y0, x1, y1), job))
                did["drawn"] = round(sum((q[2] - q[0]) * (q[3] - q[1]) for q in boxes) / (w * h), 3)
                waiting.append((_Drawn(None, on, s.soft, s.noise, did), parts))
            while len(waiting) > pool._max_workers:
                yield finish(*waiting.popleft())
        while waiting:
            yield finish(*waiting.popleft())
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        cv2.setNumThreads(threads)
