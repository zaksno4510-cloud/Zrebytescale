"""python -m zrebytescale camera <動画 か 連番のフォルダ> --at 秒 -o <出力.png> [--box 左,上,幅,高さ]"""
from __future__ import annotations

import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from . import proof, room, seeing
from . import skyfile as F
from .camera import CameraError, enlarge, movers
from .draw import picfile as PF
from .moonrun import MoonError, gather

OUT = ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"
NOTE = "何コマも重ねて計算で直した、参考の絵です。証拠や鑑定には使えません。字や顔は、直す前のコマと見比べてください"      # 絵のファイルの説明に書く
REDRAWN = "輪郭を描き直した、目で見るための絵です。字や番号の形が、元と変わっていることがあります。読み取りには使わず、直した絵と、直す前のコマを見てください"      # 描き直した方の絵に書く
BESIDE = {"beside": "1コマ", "clear": "描き直し_見やすい版", "off": "合わない所"}      # となりに書く絵の、名前の後ろ
MOST = 5                   # 枠を教わらない時に、何個まで直すか


def _write(path: Path, a: np.ndarray, note: str | None = None) -> None:
    PF.write(path, np.uint8(np.clip(np.rint(a), 0, 255)), PF.Info(note=note if path.suffix.lower() in PF.NOTED else None))


def _source(items):
    films = [F.opened(p, True) for p in gather(items)]
    if any(p.size != films[0].size for p in films):
        raise CameraError("絵の大きさが揃っていません")
    all_ = [(p, i) for p in films for i in range(p.many)]
    if films[0].white is None:                                           # 小数の写真だけは、初めの 1 枚の明るさから決める
        whites = [65535. if float(np.nanmax(all_[0][0].at(0))) > 255 else 255.] * len(films)
    else:                                                                # 16 ビットの絵も、0〜255 にそろえる。暗い絵でも、1 枚ごとに変えない
        whites = [p.white or films[0].white for p in films]
    top = {id(p): 255 / w for p, w in zip(films, whites)}
    kept: OrderedDict = OrderedDict()

    def frame(i: int):
        if not 0 <= i < len(all_):
            return None
        a = kept.pop(i, None)
        if a is None:
            p, j = all_[i]
            a = np.float32(p.at(j)) * np.float32(top[id(p)])
            a = np.uint8(np.clip(np.rint(np.repeat(a, 3, 2) if a.shape[2] == 1 else a[..., :3]), 0, 255))
            while kept and (len(kept) + 1) * a.nbytes > F.HOLD * (room.free() + len(kept) * a.nbytes):      # 空きメモリに入る分だけ持つ
                kept.popitem(last=False)
        kept[i] = a                                                      # 新しく使った物ほど、後ろに
        return a
    rate = 0.
    if len(films) == 1 and films[0].path.suffix.lower() in F.FILM:
        v = cv2.VideoCapture(str(films[0].path))
        rate = float(v.get(cv2.CAP_PROP_FPS)) or 0.
        v.release()
    return frame, len(all_), rate


def _named(out: Path, j: int = 0) -> dict:
    """書く絵の名前（j：何個目の物か。0 は、1 個だけの時）"""
    name = out.with_name(f"{out.stem}_{j}{out.suffix}") if j else out
    return {"out": name, **{k: name.with_name(f"{name.stem}_{v}{'.png' if k == 'off' else name.suffix}") for k, v in BESIDE.items()}}


def _apart(items, out: Path) -> None:
    """元の動画や連番の絵を、上書きしないか"""
    if PF.covers([p for j in range(MOST + 1) for p in _named(out, j).values()], gather(items)):
        raise CameraError("-o が元の動画か絵と同じです。別の名前にしてください")
    if out.parent.resolve() in {Path(p).resolve() for p in items if Path(p).is_dir()}:
        raise CameraError("-o は、元の連番のフォルダの外にしてください（次に走らせた時、できた絵が連番に混ざります）")


def run(items, out, at: str | None = None, box=None, scale: int = 4, reach: int = 30, say=print) -> dict:
    began, out = time.monotonic(), Path(out)
    if out.suffix.lower() not in OUT:
        raise CameraError(f"-o は、{'・'.join(s[1:] for s in OUT)} のどれかの名前にしてください")
    if not 2 <= reach <= 300:
        raise CameraError("--reach は 2〜300 です")
    _apart(items, out)
    frame, many, rate = _source(items)
    if many < 4:
        raise CameraError("4 コマ以上いります")
    try:
        n = many // 2 if at is None else int(round(float(at[:-1]) * rate)) if at.endswith("s") else int(at)
    except ValueError:
        raise CameraError("--at は、コマの番号（120）か秒（4.5s）です") from None
    if at and at.endswith("s") and not rate:
        raise CameraError("連番の絵に秒はありません。--at にコマの番号を書いてください")
    if not 0 <= n < many:
        raise CameraError(f"--at のコマがありません（0〜{many - 1}）")
    boxes = [box] if box else movers(frame, many, n)[:MOST]
    if not boxes:
        raise CameraError("動く物が見つかりません。--box 左,上,幅,高さ で、物の場所を教えてください")
    done, failed = [], []
    out.parent.mkdir(parents=True, exist_ok=True)
    for j, b in enumerate(boxes):
        named = _named(out, 0 if len(boxes) == 1 else j + 1)
        name, beside, clear = named["out"], named["beside"], named["clear"]
        try:
            m = enlarge(frame, n, b, scale, reach, say)
        except CameraError as error:
            if box:
                raise
            failed.append((b, str(error)))
            continue
        _write(name, m.picture, NOTE)
        _write(beside, m.single)
        _write(clear, seeing.easier(m.picture, m.scale), REDRAWN)
        solid = m.sure > .5
        fits = proof.share(m.off_map[solid][None]) if solid.any() else 0.
        off = None
        if fits < .99:                                                   # 黒：合った所　白：雑音では説明できない食い違い
            off = named["off"]
            _write(off, np.clip(m.off_map / 2, 0, 1) * 255)
        done.append({"out": str(name), "beside": str(beside), "clear": str(clear), "off": str(off) if off else None, "box": list(m.box), "used": len(m.used), "blur": m.blur, "noise": round(m.noise, 1),
                     "worth": round(m.worth, 2), "still": m.told["still"], "curved": m.told["curved"], "solid": round(float(solid.mean()), 2), "fits": round(fits, 3)})
    if not done:
        raise CameraError("動く物は見つかりましたが、どれも追えませんでした：" + failed[0][1])
    return {"at": n, "many": many, "scale": scale, "things": done, "failed": failed, "seconds": round(time.monotonic() - began, 1)}


def tell(q: dict, scale: int) -> list[str]:
    """人に見せる言葉"""
    x, y, w, h = q["box"]
    out = [f"{q['out']}　枠 {x},{y},{w},{h}　{q['used']} コマから　レンズのぼけ {q['blur']} px　雑音 {q['noise']}"]
    if q["still"]:
        out.append("  この物はほとんど動いていないので、画素より細かい所は増えません（雑音とぼけだけ直しました）")
    elif q["worth"] <= 1.1:
        out.append(f"  写っている細かさは、コマの画素のおよそ {q['worth']:.1f} 倍まで。新しい細かさは増えていません（雑音・ぼけ・圧縮の荒れを直しました）")
    else:
        out.append(f"  写っている細かさは、コマの画素のおよそ {q['worth']:.1f} 倍まで。{scale} 倍に広げても、それより細かい物は見えません")
    out.append(f"  人が見るための、輪郭を描き直した絵 → {q['clear']}（字や番号を読む時は、はじめの絵と 1 コマの方を見てください）")
    if q["solid"] < .97:
        out.append(f"  直したのは枠の {q['solid'] * 100:.0f} %。残りは、別の動きをしたか、形が変わったので、1 コマのままにしました")
    out.append(f"  もう一度ぼかして、元のコマと合った所：{q['fits'] * 100:.1f} %" + (f"　合わない所の地図 → {q['off']}" if q["off"] else ""))
    return out


def run_cli(a) -> int:
    try:
        got = run(a.items, a.out, a.at, a.box, a.scale, a.reach, say=lambda t: print(t, file=sys.stderr, flush=True))
    except (CameraError, MoonError, F.SkyFileError, PF.PicFileError) as error:
        print(f"camera: {error}")
        return 2
    print(f"{got['at']} コマ目（全 {got['many']} コマ）の物を {len(got['things'])} 個、{got['scale']} 倍にしました　{got['seconds']} 秒")
    for q in got["things"]:
        print("\n".join(tell(q, got["scale"])))
    print("参考の絵です。証拠や鑑定には使えません。字や顔は、直す前のコマと見比べてください")
    for b, why in got["failed"]:
        print(f"  直せなかった物　枠 {','.join(map(str, b))}：{why}")
    return 0


def _box(text: str) -> tuple:
    q = tuple(int(v) for v in text.split(","))
    if len(q) != 4:
        raise ValueError
    return q


def arguments(p) -> None:
    p.add_argument("items", type=Path, nargs="+", help="動画（mp4・avi・mov・mkv）か、連番のフォルダ")
    p.add_argument("-o", "--out", type=Path, required=True, help="書く名前（png など）。そのまま広げた 1 コマと、輪郭を描き直した「見やすい版」も、となりに書く")
    p.add_argument("--at", help="どのコマを直すか。コマの番号（120）か秒（4.5s）。省くと、まん中")
    p.add_argument("--box", type=_box, help="直す物の枠：左,上,幅,高さ（画素）。省くと、動く物を自分で探す")
    p.add_argument("--scale", type=int, default=4, help="何倍に広げるか（2〜8、既定 4）")
    p.add_argument("--reach", type=int, default=30, help="前と後ろへ、何コマまで使うか（既定 30）")
