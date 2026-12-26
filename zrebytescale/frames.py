"""連番・連写の絵を、重ねて拡大するコマンド（stack.py を、ファイルに使う）"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from .draw import picfile as PF
from .draw.enlargefolder import VERSION, _sha, _write_record
from .stack import SPREAD, redraw, stack

RECORD = "重ね.json"


class FramesError(ValueError):
    pass


def _order(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def gather(items) -> list[Path]:
    """絵のファイル。フォルダなら、その中の絵を番号の順に"""
    out = []
    for item in map(Path, items):
        if not item.exists():
            raise FramesError(f"{item}：ありません")
        out += sorted((p for p in item.iterdir() if p.is_file() and PF.is_picture(p) and not p.name.startswith(".")), key=_order) if item.is_dir() else [item]
    return out


def _read(p: Path):
    a, info = PF.read(p)
    if (a[..., 3] < 255).any():
        raise FramesError(f"{p.name}：透明な所のある絵は、まだ重ねられません（folder で 1 枚ずつ拡大してください）")
    return a[..., :3], info


def _write(path: Path, r, info) -> None:
    PF.write(path, np.clip(np.rint(r.picture), 0, 255).astype(np.uint8), info)


def _say(name: str, r) -> dict:
    used = sum(p["used"] for p in r.places)
    return {"name": name, "frames": len(r.places), "used": used, "used_mean": round(float(r.used.mean()), 2), "spread": round(r.apart, 3),
            "finer": used > 1 and r.apart >= SPREAD, "noise": round(r.noise, 2), "places": r.places}


def run(items, out, k: int = 2, at: int | None = None, whole: bool = False, near: int = 3, draw: bool = True, noise: float | None = None, again: bool = False, say=print) -> dict:
    """whole でなければ、全部を重ねた 1 枚（out はファイル）。whole なら、どのコマも前後 near 枚と重ねて作る（out はフォルダ）。"""
    files, out = gather(items), Path(out)
    if len(files) < 2:
        raise FramesError("重ねるには、絵が 2 枚以上要ります（1 枚なら folder を使ってください）")
    if k not in (1, 2, 3, 4):
        raise FramesError("--scale は 1・2・3・4 のどれかです")
    began, drawn, rows = time.monotonic(), redraw(k) if draw and k > 1 else None, []
    if not whole:
        if not PF.is_picture(out):
            raise FramesError("-o は、書く絵の名前にしてください（例 重ね.png）。全部のコマを作る時は --all")
        if out.resolve() in {f.resolve() for f in files}:
            raise FramesError("-o が元の絵と同じです")
        at = len(files) // 2 if at is None else at
        if not 0 <= at < len(files):
            raise FramesError(f"--at は 0〜{len(files) - 1} です")
        got = [_read(f) for f in files]
        r = stack([g[0] for g in got], k, at, drawn, noise)
        _write(out, r, got[at][1])
        rows.append(_say(files[at].name, r))
        out.with_suffix(".json").write_text(json.dumps(rows[0], ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        if out.resolve() in {f.resolve().parent for f in files}:
            raise FramesError("-o は、元の絵のフォルダの外にしてください")
        if len({f.name for f in files}) != len(files):
            raise FramesError("同じ名前の絵があります。フォルダを 1 つずつ渡してください")
        out.mkdir(parents=True, exist_ok=True)
        try:
            before = json.loads((out / RECORD).read_text(encoding="utf-8"))["pictures"]
        except (OSError, ValueError, KeyError, TypeError):
            before = {}
        settings = dict(version=VERSION, scale=k, near=near, draw=draw, noise=noise)
        shas, record, kept = [_sha(f) for f in files], {"settings": settings, "pictures": dict(before)}, {}
        for i, f in enumerate(files):
            lo, hi, dst, was = max(0, i - near), min(len(files), i + near + 1), out / f.name, before.get(f.name)
            source = {"at": i - lo, "sha": shas[lo:hi]}                   # 重ねる絵のどれかが変わっても、作り直す
            if not again and was and was.get("settings") == settings and was.get("from") == source and dst.is_file() and was.get("made") == _sha(dst):
                rows.append({**was, "kept": True})
                continue
            kept = {j: kept.get(j) or _read(files[j]) for j in range(lo, hi)}
            r = stack([kept[j][0] for j in range(lo, hi)], k, i - lo, drawn, noise)
            _write(dst, r, kept[i][1])
            rows.append({**_say(f.name, r), "settings": settings, "from": source, "made": _sha(dst)})
            say(f"{i + 1}/{len(files)} {f.name}　重ねた枚数の平均 {rows[-1]['used_mean']}")
            record["pictures"][f.name] = rows[-1]
            _write_record(out, record, RECORD)
    return {"rows": rows, "seconds": round(time.monotonic() - began, 1), "out": str(out)}


def run_cli(a) -> int:
    try:
        got = run(a.items, a.out, a.scale, a.at, a.all, a.near, not a.no_draw, a.noise, a.again)
    except (FramesError, PF.PicFileError, ValueError) as error:
        print(f"stack: {error}")
        return 2
    kept = sum(1 for r in got["rows"] if r.get("kept"))
    print(f"できた絵 {len(got['rows'])} 枚" + (f"（うち前にできていた {kept} 枚）" if kept else "") + f"　{got['seconds']} 秒　→ {got['out']}")
    still = [r["name"] for r in got["rows"] if not r["finer"]]
    if still:
        print("写真どうしのずれが散らばっておらず、細かさはあまり増えない絵（ノイズは減ります）：" + "、".join(still[:12]) + (f" ほか {len(still) - 12} 枚" if len(still) > 12 else ""))
    return 0


def arguments(p) -> None:
    p.add_argument("items", type=Path, nargs="+", help="連番のフォルダか、絵を 2 枚以上")
    p.add_argument("-o", "--out", type=Path, required=True, help="書く絵（--all の時は出力フォルダ）")
    p.add_argument("--scale", type=int, default=2, help="倍率（1〜4 の整数、既定 2。1 はノイズを減らすだけ）")
    p.add_argument("--at", type=int, help="基準にする絵の番号（0 から。省くと真ん中）")
    p.add_argument("--all", action="store_true", help="どのコマも、前後の絵と重ねて作る")
    p.add_argument("--near", type=int, default=3, help="--all の時、前と後ろに何枚ずつ使うか（既定 3）")
    p.add_argument("--no-draw", action="store_true", help="描き足さない（写真から決まることだけ。計測・観察向き）")
    p.add_argument("--noise", type=float, help="1 枚の雑音の大きさ（0〜255。省くと絵から測る）")
    p.add_argument("--again", action="store_true", help="前にできている絵も作り直す")
