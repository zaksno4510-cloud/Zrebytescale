"""診断：直す前に、絵のどこがどれだけ傷んでいるかを測る。傷んでいない所を直して壊さないため。

  noise   1 枚の雑音（0〜255）
  blur    輪郭のやわらかさの、ふつうの値（ガウスの σ、px）
  sharp   いちばん鋭い輪郭（下から 5 %）のやわらかさ。塗りの柔らかい絵にも鋭い輪郭は少しあるが、全体がぼけた絵には一つも無い
  blocks  JPEG の、8 px ごとのます目の跡（0：跡なし）。拡大・縮小した後の JPEG では、跡が消えるので分からない
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .draw.unblur import blur_of
from .stack import noise_of

BLOCKS = .12         # これより大きければ、ます目の跡がある（きれいな絵 58 枚の最大 .05。品質 60 の JPEG は、どれも .26 以上）

GRAIN = 3.6          # 0〜255：雑音がこれより大きければ、ならす（傷んでいない絵は、1/4 まで縮めて細かさを詰めても最大 3.5。σ 3 の雑音は 4 ほどに出る）
SOFTEST = .69       # px：いちばん鋭い輪郭がこれより柔らかければ、ぼけている（傷んでいない絵 93 枚の最大 .67、σ 1.4 でぼかした絵の最小 .73）


@dataclass
class Told:
    noise: float
    blur: float
    sharp: float
    blocks: float

    @property
    def jpeg(self) -> bool:
        return self.blocks > BLOCKS

    @property
    def blurred(self) -> bool:
        return self.sharp > SOFTEST

    def dict(self) -> dict:
        return {k: round(float(v), 2) for k, v in asdict(self).items()} | {"jpeg": self.jpeg, "blurred": self.blurred}


def blocks_of(pic: np.ndarray) -> float:
    """8 px ごとの境だけにある、となりとの段差の飛び出し（縦の境と横の境の、小さい方）。2 番目に強い列を引くので、4 px ごとの跡（WebP）は数えない。
    組ごとに、強い方の 3 割の列は除いて平均する（窓や看板の、まっすぐな線に引っ張られない）"""
    g = np.float32(pic[..., :3]) @ np.float32((.299, .587, .114))
    out = []
    for a in (g, g.T):
        if min(a.shape) < 64:
            return 0.
        d = np.abs(np.diff(a, axis=1))
        jump = np.maximum(d[:, 1:-1] - (d[:, :-2] + d[:, 2:]) / 2, 0)              # となりの変化より飛び出た分だけ（輪郭やなだらかな変化を数えない）
        jump = np.minimum(jump, 6.).mean(0)
        by = np.sort([np.sort(jump[i::8])[:max(1, int(len(jump[i::8]) * .7))].mean() for i in range(8)])
        out.append(float((by[-1] - by[-2]) / np.sqrt(np.median(by) + .05)))
    return min(out)


def look(rgba: np.ndarray) -> Told:
    return Told(noise_of(np.float32(rgba[..., :3])), blur_of(rgba), blur_of(rgba, .05), blocks_of(rgba))
