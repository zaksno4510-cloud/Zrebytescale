"""由来の地図（zrebytescale.origin）が正しいかを、答えのある自作の絵で測る。

使い方：python bench/origin.py [題材 …]        題材：kao kanban（anime.py）、sen iro ha moji（hard.py）。省くと全部（1 題材 1 分ほど）
  誤報    答えの絵そのものを渡した時に、「元の絵と違う」と言った割合（0 % が正しい）
  発見    答えの絵に、わざと線と丸を描き足した時に、見つけた割合。濃さ（0〜255）ごと
  誤差    直した絵の、答えとの差（0〜255 の平均）。「元の絵の情報」で小さく、「推定で補った」で大きければ、地図は当たっている
  --fit   kirei の絵の「元の絵と違う」割合と、答えとの差（絵の全体）が、--fit でどう変わるか。傷：わざと描き足した濃さ 90 の線と丸が、どれだけ残るか
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import anime                                                                      # noqa: E402
import hard                                                                       # noqa: E402

from zrebytescale.draw.enlargefolder import one                                   # noqa: E402
from zrebytescale.origin import mend, trace                                             # noqa: E402

SIDE, K = 144, 2
KINDS = {"そのまま": (0., .5, 0), "ぼけ 1.1 px": (1.1, 1., 0), "ぼけ 1.8 px": (1.8, 1., 0), "JPEG 80": (.6, 1., 80)}
FAINT = 10, 20, 30, 45


def spoiled(big: np.ndarray, blur: float, noise: float, quality: int) -> np.ndarray:
    a = np.float32(big) if not blur else cv2.GaussianBlur(np.float32(big), (0, 0), blur * big.shape[0] / SIDE)
    a = cv2.resize(a, (SIDE, SIDE), interpolation=cv2.INTER_AREA) + np.random.default_rng(3).normal(0, noise, (SIDE, SIDE, 3))
    a = np.uint8(np.clip(np.rint(a), 0, 255))
    return cv2.imdecode(cv2.imencode(".jpg", a[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1)[..., ::-1].copy() if quality else a


def forged(true: np.ndarray, much: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """much だけ濃さの違う線（元の絵で 1 px の太さ）と丸を描き足した絵と、その場所"""
    r, on = np.random.default_rng(seed), np.zeros(true.shape[:2], np.uint8)
    x, y = (int(v) for v in r.integers(30, 220, 2))
    cv2.line(on, (x, y), (x + 40, y + 16), 255, K, cv2.LINE_AA)
    x, y = (int(v) for v in r.integers(40, 240, 2))
    cv2.circle(on, (x, y), 5 * K, 255, -1, cv2.LINE_AA)
    a = np.float32(true)
    a += np.where(a.mean(2, keepdims=True) > 127, -much, much) * (on[..., None] / 255)
    return np.uint8(np.clip(np.rint(a), 0, 255)), on > 200


def main(names) -> None:
    for name in names or ("kao", "kanban", "sen", "iro", "ha", "moji"):
        got = (anime if name in ("kao", "kanban") else hard).paint(name, 1, SIDE)
        big = np.asarray(got[0] if isinstance(got, tuple) else got)[..., :3]
        true = cv2.resize(big, (SIDE * K,) * 2, interpolation=cv2.INTER_AREA)
        for kind, how in KINDS.items():
            pic = spoiled(big, *how)
            line = [f"{name:7}{kind:12}", f"誤報 {trace(pic, true).shares()['元の絵と違う']:.1%}", "発見"]
            for much in FAINT:
                seen = []
                for seed in range(4):
                    a, on = forged(true, much, seed)
                    seen.append(float((trace(pic, a).kinds[on] == 2).mean()))
                line.append(f"{much}:{np.mean(seen):.0%}")
            for method in ("auto", "kirei"):
                out = one(np.dstack([pic, np.full(pic.shape[:2], 255, np.uint8)]), K, method)[0]
                k, far = trace(pic, out).kinds, np.abs(np.float32(out[..., :3]) - true).max(2)
                line.append(f"{method} " + "/".join(f"{far[k == c].mean():.0f}({(k == c).mean():.0%})" if (k == c).mean() > .001 else "–" for c in range(3)))
            done, far = mend(pic, out[..., :3])[0], (lambda a: np.abs(np.float32(a) - true).max(2).mean())
            line.append(f"--fit 違う {(k == 2).mean():.1%}→{(trace(pic, done).kinds == 2).mean():.1%} 差 {far(out[..., :3]):.2f}→{far(done):.2f}")
            left = []
            for seed in range(3):
                a, on = forged(out[..., :3], 90, seed)
                left.append(np.abs(np.float32(mend(pic, a)[0]) - out[..., :3])[on].mean() / np.abs(np.float32(a) - out[..., :3])[on].mean())
            line.append(f"傷 {np.mean(left):.0%}")
            print("  ".join(line), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
