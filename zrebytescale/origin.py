"""由来の地図：できた絵の 1 画素ごとに、元の絵に写っていた物か、描き足した物かを記録する。

どの描き方の絵でも、元の絵とできた絵だけから決める（描き方の自己申告には頼らない）。
  0 元の絵の情報    縮めれば元の絵に戻り、元の絵に写る細かさで描いてある
  1 推定で補った    縮めれば元の絵に戻るが、元の絵には写らない細かさまで描いてある。ほかの描き方でも、元の絵には同じように合う
  2 元の絵と違う    どうぼかして縮めても、元の絵に戻らない。描き足した物・消した物・色を変えた所
  3 借りた          渡された、はっきりした絵から写した所
  4 教わって描いた  渡された字や見本で描いた所
元の絵に写る細かさは、できた絵をどれだけぼかすと元の絵に戻るかから、場所ごとに決める。強いぼけを戻した所ほど、写っていた細かさは粗い。
見つけられない：弱い違い（雑音や圧縮の荒れと見分けられない物）と、ぼけの強さの違い（元の絵が、わざとぼかした絵だったかどうかは、分からない）。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .clear import Dirt, read, solve, ycc
from .kirei import _each

KINDS = ("元の絵の情報", "推定で補った", "元の絵と違う", "借りた", "教わって描いた")
PAINT = ((238, 238, 238), (86, 180, 233), (213, 94, 0), (0, 158, 115), (240, 228, 66))       # 色の見え方の違う人にも見分けやすい組（Okabe & Ito 2008）
HELP = "由来の地図も書く：1 画素ごとに、元の絵に写っていた物か、推定で補った物か、元の絵と違う物かを、色と番号で記録した PNG"
MENDS = "できた絵の、元の絵と違ってしまった所だけを、自分で見つけて、元の絵に合うように直す（セルなど色数の決まった絵と、透明なふちは、そのまま）"
EDITION = 2                 # 地図の作り方の番号：変えたら、前に書いた地図は、folder が作り直す（2：ぼけの強さの刻みと、切り抜きの端の読み違いを直した）
ENDING = "_由来"            # 1 枚だけを書く命令で、出力の名前の後ろに付ける
BLURS = (0., .35, .42, .5, .6, .7, .85, 1., 1.1, 1.2, 1.32, 1.45, 1.6, 1.75, 1.92, 2.1, 2.3, 2.6, 3., 3.5, 4., 4.6)      # px：できた絵をぼかして、元の絵と比べる強さ（いちばん合う物で比べる）
USUAL = 2.3                 # px：元の絵のぼけの読みが小さくても、この強さまでは試す（読み違いがあるため）
FAINT, EDGE = 2.5, .1       # 0〜255, 輪郭の濃さの割合：これより小さい違いは数えない
STAIR = .35                 # 段々の絵での EDGE：段々は、輪郭の本当の場所から、半画素までずれている
PRESSED = 4., 2., 9         # 圧縮された絵：明るさの荒れの下限（0〜255）、色を比べる粗さ（σ px）、輪郭の荒れが届く広さ（px）
NEAR, WIDE = .8, 6.         # px：違いをならす広さ、ぼけの強さを選ぶ広さ
SEEN = .15                  # 元の絵で、この割合より弱まる細かさは、写っていないと見る
MORE = 4.                   # 0〜255：写らない細かさの強さが、これを超えたら「推定で補った」
FINE = 8                    # 倍：これより大きくした絵は、このくらいに縮めてから、細かさを調べる
MOST = 4.                   # ぼけの強さを選ぶ時に、1 画素の食い違い（2 乗）を、これより大きくは数えない
GOAL, TURNS = .7, 6          # 直す時に目ざす食い違い（1 を超えたら「違う」）と、繰り返す数
BAD = 1.5, 3.               # この食い違いから先は、合わせる前に、ぼけを戻しただけの絵へ置き換えていく（はじめと終わり）
RING, INSIDE = 16, 24       # px：切り抜きを調べる時に、外に足す広さと、そこを解くために内側も見る広さ
AROUND = 96                 # px：一部だけの絵で、借りた所を探す時に、まわりを見る広さ
BAND, SPARE = 256, 40       # px（元の絵）：いちどに調べる行の数と、上下に付ける余り


@dataclass
class Origin:
    """kinds：uint8 (高さ, 幅)。KINDS の番号"""
    kinds: np.ndarray

    def shares(self) -> dict:
        """種類ごとの割合（0〜1）"""
        n = np.bincount(self.kinds.ravel(), minlength=len(KINDS)) / self.kinds.size
        return {k: round(float(q), 4) for k, q in zip(KINDS, n)}

    def write(self, path) -> None:
        """色の付いた PNG（番号のまま入っているので、ほかのソフトからも、そのまま読める）"""
        from PIL import Image

        from .draw.picfile import _whole
        im = Image.fromarray(self.kinds)
        im.putpalette([c for q in PAINT for c in q])
        _whole(Path(path), lambda part: im.save(part, format="PNG", optimize=False))


def shares_of(path) -> dict | None:
    """書いた地図の、種類ごとの割合。地図でなければ None"""
    from PIL import Image
    with Image.open(path) as im:
        return Origin(np.asarray(im)).shares() if im.mode == "P" and im.getpalette()[:3 * len(PAINT)] == [c for q in PAINT for c in q] else None


def told(shares: dict) -> str:
    return "　".join(f"{k} {q:.1%}" for k, q in shares.items() if q or k in KINDS[:3])


def beside(out: Path) -> Path:
    """1 枚だけを書く命令の、地図の名前"""
    return out.with_name(out.stem + ENDING + ".png")


def _soft(a: np.ndarray, s: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), s) if s > .03 else a


def _solid(a: np.ndarray) -> np.ndarray:
    """混ぜても、見えない所の色が出てこない絵（uint8）：灰色の紙に載せた色と、不透明さ"""
    if a.shape[2] == 3 or (a[..., 3] == 255).all():
        return a[..., :3]
    v = np.float32(a[..., 3:]) / 255
    return np.dstack([np.uint8(np.rint(np.float32(a[..., :3]) * v + 128 * (1 - v))), a[..., 3]])


def _ycc(a: np.ndarray) -> np.ndarray:
    a = np.float32(a)
    return ycc(a) if a.shape[2] == 3 else np.dstack([ycc(a[..., :3]), a[..., 3]])


def _apart(own: np.ndarray, small: np.ndarray, m: int, dirt: Dirt, steps: float, known: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """元の絵 own と、できた絵を own の m 倍まで縮めた small との食い違い（1 を超えたら、荒れや雑音では説明できない）と、いちばん合ったぼけ（BLURS の番号）。known：もう分かっている、ぼけの番号"""
    size, pressed = own.shape[1::-1], dirt.pressed > 0
    l, s = _soft(_ycc(own), steps), _ycc(small)                              # noqa: E741
    z = np.ones((PRESSED[2],) * 2 if pressed else (3, 3), np.uint8)
    steep = np.dstack([cv2.dilate(l[..., i], z) - cv2.erode(l[..., i], z) for i in range(l.shape[2])])
    rough = [max(1.8 * dirt.noise, PRESSED[0]), *[1.8 * max(1., dirt.blots)] * 2, 0.] if pressed else [dirt.noise, *[max(dirt.noise, dirt.blots)] * 2, 0.]
    let = FAINT ** 2 + np.float32(rough[:l.shape[2]]) ** 2 + ((STAIR if steps else EDGE) * steep) ** 2
    least = odd = None
    way = np.zeros(own.shape[:2], np.uint8)
    for i, blur in enumerate(BLURS):
        if known is not None and not (known == i).any():
            continue
        if known is None and blur > max(1.5 * dirt.blur + .4, USUAL):
            break
        f = _soft(s, float(np.hypot(blur, steps)) * m)
        f = (f if m == 1 else cv2.resize(f, size, interpolation=cv2.INTER_AREA)) - l
        if pressed:                                                          # 圧縮された絵の色は、2 px ずつまとめて残っている
            f[..., 1:3] = _soft(f[..., 1:3], PRESSED[1])
        e = (f * f / let).max(2)
        if known is not None:
            odd = np.where(known == i, e, 0 if odd is None else odd)
            continue
        w = _soft(np.minimum(e, MOST), WIDE)                                 # 大きく違う所に引きずられて、まわりのぼけまで読み違えないように
        if least is None:
            least, odd = w, e
        else:
            k = w < least
            least, odd, way = np.where(k, w, least), np.where(k, e, odd), np.where(k, np.uint8(i), way)
    return np.sqrt(_soft(odd, NEAR)), way if known is None else known


def _plain(pic: np.ndarray, dirt: Dirt, m: int) -> np.ndarray:
    """ぼけを戻しただけの絵（RGB の float32、m 倍）"""
    e, size = 16, (pic.shape[1] * m, pic.shape[0] * m)
    a = solve(cv2.copyMakeBorder(np.ascontiguousarray(pic[..., :3]), e, e, e, e, cv2.BORDER_REFLECT), dirt, 2)[2 * e:-2 * e, 2 * e:-2 * e]
    return np.ascontiguousarray(a) if m == 2 else cv2.resize(a, size, interpolation=cv2.INTER_AREA)


def _ringed(whole: np.ndarray, box, small: np.ndarray, m: int, dirt: Dirt) -> tuple[np.ndarray, np.ndarray, int, int]:
    """切り抜き small（whole の box の m 倍）のまわりに、外の絵を足す：(元の絵, できた絵, 足した幅の左, 上)。
    端のそばの画素には、外の物もぼけて混ざっているので、外が無いと「違う」と読み違える"""
    x, y, w, h = box
    l, t, r, d = max(x - RING, 0), max(y - RING, 0), min(x + w + RING, whole.shape[1]), min(y + h + RING, whole.shape[0])      # noqa: E741
    own = np.ascontiguousarray(whole[t:d, l:r])
    if (l, t, r, d) == (x, y, x + w, y + h):
        return own, small, 0, 0
    a, b, W, H = x - l, y - t, r - l, d - t
    out = np.zeros((H * m, W * m, small.shape[2]), np.uint8)
    for u, v, p, q in ((0, 0, W, b), (0, b + h, W, H), (0, 0, a, H), (a + w, 0, W, H)):                     # 上・下・左・右
        if p > u and q > v:
            e, f, g, k = max(u - INSIDE, 0), max(v - INSIDE, 0), min(p + INSIDE, W), min(q + INSIDE, H)
            part = _plain(own[f:k, e:g], dirt, m)
            if small.shape[2] == 4:
                part = np.dstack([part, cv2.resize(own[f:k, e:g, 3], part.shape[1::-1], interpolation=cv2.INTER_LINEAR)])
            out[v * m:q * m, u * m:p * m] = np.uint8(np.rint(part[(v - f) * m:(q - f) * m, (u - e) * m:(p - e) * m]))
    out[b * m:(b + h) * m, a * m:(a + w) * m] = small
    return own, out, a, b


def _checked(own: np.ndarray, small: np.ndarray, m: int, dirt: Dirt, steps: float) -> tuple[np.ndarray, np.ndarray]:
    """_apart を、絵の全体で"""
    h, w = own.shape[:2]
    odd, way = np.zeros((h, w), np.float32), np.zeros((h, w), np.uint8)
    for t in range(0, h, BAND):
        a, b = max(t - SPARE, 0), min(t + BAND + SPARE, h)
        odd[t:t + BAND], way[t:t + BAND] = (q[t - a:][:BAND] for q in _apart(own[a:b], small[a * m:b * m], m, dirt, steps))
    return odd, way


def _nearer(own: np.ndarray, small: np.ndarray, m: int, dirt: Dirt, odd: np.ndarray, way: np.ndarray, may: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(small（own の m 倍。RGB）を、食い違い odd の大きい所だけ、元の絵 own に合わせた絵（float32）, ぼけを戻しただけの絵に置き換えた割合)。may：直してよい所"""
    size, x, mine = own.shape[1::-1], np.float32(small), np.float32(own)
    near = _soft(cv2.dilate(np.float32((odd > 1) & (may > 0)), np.ones((7, 7), np.uint8)), 1.5) * may
    worst = _soft(cv2.dilate(np.clip((odd - BAD[0]) / (BAD[1] - BAD[0]), 0, 1) * may, np.ones((5, 5), np.uint8)), .7) * may
    swap = cv2.resize(worst, x.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    if worst.max() > 0:
        x += (_plain(own, dirt, m) - x) * swap[..., None]
        odd, way = _apart(own, x, m, dirt, 0.)                               # 置き換える前は、ぼけの強さを読み違えている
    for n in range(TURNS):
        if n:
            odd = _apart(own, x, m, dirt, 0., way)[0]
        gain = np.clip(1 - GOAL / np.maximum(odd, 1e-3), 0, 1) * near
        if gain.max() < .02:
            break
        add = np.zeros_like(x)
        for i in np.unique(way[gain > 0]):
            f = _soft(x, BLURS[i] * m)
            e = (mine - (f if m == 1 else cv2.resize(f, size, interpolation=cv2.INTER_AREA))) * (gain * (way == i))[..., None]
            add += _soft(e if m == 1 else cv2.resize(e, x.shape[1::-1], interpolation=cv2.INTER_LINEAR), .5 * BLURS[i] * m)
        x = np.clip(x + 1.3 * add, 0, 255)
    return x, swap


def mend(rgba: np.ndarray, big: np.ndarray, dirt: Dirt | None = None, box=None) -> tuple[np.ndarray, float]:
    """(big の、元の絵 rgba と違ってしまった所だけを直した絵, 直した所の割合)。dirt・box は trace と同じ。透明な所のそばは変えない"""
    x, y, w, h = box or (0, 0, rgba.shape[1], rgba.shape[0])
    own, (H, W) = np.ascontiguousarray(rgba[y:y + h, x:x + w]), big.shape[:2]
    dirt = dirt or _read(rgba, (x, y, w, h), False)
    m = 2 if W > 1.01 * w else 1
    small = np.ascontiguousarray(big[..., :3])
    if (W, H) != (w * m, h * m):
        small = cv2.resize(small, (w * m, h * m), interpolation=cv2.INTER_AREA if W > w * m else cv2.INTER_CUBIC)
    may = np.ones((h, w), np.float32)
    for a in (own, big):
        if a.shape[2] == 4 and (a[..., 3] < 255).any():
            may *= cv2.erode(np.float32(cv2.resize(a[..., 3], (w, h), interpolation=cv2.INTER_AREA) == 255), np.ones((5, 5), np.uint8))
    own, small, l, t = _ringed(np.ascontiguousarray(rgba[..., :3]), (x, y, w, h), small, m, dirt)
    at = np.s_[t * m:(t + h) * m, l * m:(l + w) * m]
    may = cv2.copyMakeBorder(may, t, own.shape[0] - t - h, l, own.shape[1] - l - w, cv2.BORDER_CONSTANT, value=0)
    odd, way = _checked(own, small, m, dirt, 0.)
    wrong = cv2.dilate(np.uint8((odd > 1) & (may > .5)), np.ones((25, 25), np.uint8)) > 0
    if not wrong.any():
        return big, 0.
    change, swap = np.zeros(small.shape, np.float16), np.zeros(small.shape[:2], np.float16)       # 足す分と、置き換える割合

    def work(cell):
        t, b, l, r = cell                                                    # noqa: E741
        if wrong[t:b, l:r].any():
            u, d, e, f = max(t - SPARE, 0), min(b + SPARE, own.shape[0]), max(l - SPARE, 0), min(r + SPARE, own.shape[1])
            part, k = np.ascontiguousarray(small[u * m:d * m, e * m:f * m]), np.s_[u:d, e:f]
            new, gone = _nearer(np.ascontiguousarray(own[k]), part, m, dirt, odd[k], way[k], may[k])
            here, there = np.s_[t * m:b * m, l * m:r * m], np.s_[(t - u) * m:(b - u) * m, (l - e) * m:(r - e) * m]
            change[here], swap[here] = (new - part)[there], gone[there]
    _each(work, *own.shape[:2], None)
    change, swap, small, out = change[at], swap[at], small[at], big.copy()
    touched = 0
    for a in range(0, H, 512):                                               # 大きい絵でも、途中の小数の絵を小さく
        b = min(a + 512, H)
        same = (W, H) == (w * m, h * m)
        new = change[a:b] if same else _part(change, a, b, H, W)
        if not new.any():
            continue
        if not same:                                                         # 置き換える所では、big にしか無い細かい縁も消す
            new += _part(swap, a, b, H, W)[..., None] * (_part(small, a, b, H, W) - big[a:b, :, :3])
        new = np.rint(np.clip(big[a:b, :, :3] + np.float32(new), 0, 255))
        touched += int((np.abs(new - big[a:b, :, :3]).max(2) >= 2).sum())
        out[a:b, :, :3] = np.uint8(new)
    return out, touched / (H * W)


def _part(a: np.ndarray, top: int, end: int, H: int, W: int) -> np.ndarray:
    """a を (H, W) に広げた絵の、top〜end の行だけ"""
    h, w = a.shape[:2]
    y = np.float32((np.arange(top, end) + .5) * h / H - .5)
    u, d = max(int(y[0]) - 2, 0), min(int(y[-1]) + 4, h)
    x = np.float32((np.arange(W) + .5) * w / W - .5)
    gx, gy = np.meshgrid(x, y - u)
    return cv2.remap(np.float32(a[u:d]), gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _finest(blur: float) -> float:
    """元の絵に写る、いちばん細かい波（元の 1 px あたりの数）"""
    f = np.linspace(.01, .5, 99)
    k = np.nonzero(np.exp(-2 * (np.pi * blur * f) ** 2) * np.sinc(f) < SEEN)[0]
    return float(f[k[0]]) if len(k) else .5


def _beyond(big: np.ndarray, f: float, k: float) -> np.ndarray:
    """波の数 f（1 px あたり）より細かい分の強さ。k：big は元の絵の何倍か"""
    if f >= .499:
        return np.zeros(big.shape[:2], np.float32)
    r = int(np.ceil(1.5 / f))
    x = np.arange(-r, r + 1)
    w = np.float32(np.sinc(2 * f * x) * np.sinc(x / (r + 1)))
    w /= w.sum()
    a = _ycc(big)
    a -= cv2.sepFilter2D(a, cv2.CV_32F, w, w, borderType=cv2.BORDER_REFLECT_101)
    return np.sqrt(_soft((a * a).max(2), .35 * k))


def _read(rgba: np.ndarray, box, whole: bool) -> Dirt:
    x, y, w, h = box
    a, b = (rgba.shape[1], rgba.shape[0]) if whole else (max((96 - w) // 2, 8), max((96 - h) // 2, 8))      # 小さな切り抜きでは、まわりも読む
    return read(np.float32(_solid(np.ascontiguousarray(rgba[max(y - b, 0):y + h + b, max(x - a, 0):x + w + a]))[..., :3]))


def _lent(rgba: np.ndarray, clear, box):
    """はっきりした絵から借りた所の確かさ（0〜1。box の大きさ）を、1 枚ずつ"""
    from . import borrow
    x, y, w, h = box
    l, t, r, d = max(x - AROUND, 0), max(y - AROUND, 0), min(x + w + AROUND, rgba.shape[1]), min(y + h + AROUND, rgba.shape[0])      # noqa: E741
    return [np.ascontiguousarray(s.sure[y - t:y - t + h, x - l:x - l + w]) for s in borrow.find(rgba, clear, box=(l, t, r, d)).sheets] if clear else []


def trace(rgba: np.ndarray, big: np.ndarray, dirt: Dirt | None = None, clear=None, box=None, given: np.ndarray | None = None, steps: float = 0.) -> Origin:
    """元の絵 rgba（RGB か RGBA）と、それから作った big（同じ所。大きさは同じか、より大きい）から、由来の地図を作る。
    box：big が rgba の一部（左, 上, 幅, 高さ）の時の、その場所。dirt：元の絵の傷み（省くと読む）。clear：細部を借りた絵の並び。
    given：教わって描いた所（big と同じ大きさ。0 でない所）。steps：段々をなめらかに描き直した絵を比べる時の、ならす強さ（px）"""
    x, y, w, h = box or (0, 0, rgba.shape[1], rgba.shape[0])
    own = np.ascontiguousarray(rgba[y:y + h, x:x + w])
    H, W = big.shape[:2]
    dirt = dirt or _read(rgba, (x, y, w, h), bool(clear))
    k = max(W / w, 1.)
    if own.shape[2] != big.shape[2]:
        own, big = (q if q.shape[2] == 4 else np.dstack([q, np.full(q.shape[:2], 255, np.uint8)]) for q in (own, big))
    clean = big.shape[2] == 4 and ((own[..., 3] < 255).any() or (big[..., 3] < 255).any())
    if clean and not ((own[..., 3] > 0) & (own[..., 3] < 255)).any():        # 段々の切り抜き：外枠は、なめらかな線に描き直される
        steps = max(steps, .7)
    flat = (lambda a: _solid(a) if clean else a[..., :3])
    full = (lambda a: a if not clean or a.shape[2] == 4 else np.dstack([a, np.full(a.shape[:2], 255, np.uint8)]))
    m = 2 if k >= 2 else 1
    small = cv2.resize(full(flat(big)), (w * m, h * m), interpolation=cv2.INTER_AREA) if (W, H) != (w * m, h * m) else full(flat(big))
    mine, small, l, t = _ringed(full(flat(rgba if rgba.shape[2] == big.shape[2] else np.dstack([rgba, np.full(rgba.shape[:2], 255, np.uint8)]))), (x, y, w, h), small, m, dirt)
    odd, way = (q[t:t + h, l:l + w] for q in _checked(mine, small, m, dirt, steps))
    kinds = np.zeros((H, W), np.uint8)
    fine = max(k / FINE, 1.)                                                 # とても大きくした絵は、縮めて調べる
    size = (max(int(round(W / fine)), 1), max(int(round(H / fine)), 1))
    seen = full(flat(big if fine == 1 else cv2.resize(big, size, interpolation=cv2.INTER_AREA)))
    kk = size[0] / w
    more, way, step = np.zeros(size[::-1], np.uint8), cv2.resize(way, size, interpolation=cv2.INTER_NEAREST), int(BAND * kk)
    for i in np.unique(way):
        cut = _finest(BLURS[i]) / kk
        room = int(np.ceil(1.5 / cut)) + int(2 * kk) + 2
        for t in range(0, size[1], step):
            on = way[t:t + step] == i
            if on.any():
                a, b = max(t - room, 0), min(t + step + room, size[1])
                more[t:t + step][on & (_beyond(seen[a:b], cut, kk) > MORE)[t - a:][:step]] = 1
    kinds[cv2.resize(more, (W, H), interpolation=cv2.INTER_NEAREST) > 0] = 1
    for s in _lent(rgba, clear, (x, y, w, h)):
        kinds[cv2.resize(s, (W, H), interpolation=cv2.INTER_LINEAR) > .5] = 3
    kinds[cv2.resize(odd, (W, H), interpolation=cv2.INTER_LINEAR) > 1] = 2
    if given is not None:
        kinds[np.asarray(given) > 0] = 4
    return Origin(kinds)
