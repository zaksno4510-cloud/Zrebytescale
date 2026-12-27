"""python -m zrebytescale folder <絵のフォルダ か 絵 …> -o <出力フォルダ>
python -m zrebytescale crop   <絵> --box 左,上,幅,高さ -o <出力の絵>
python -m zrebytescale letter <絵> -o <出力の絵> --box 左,上,幅,高さ --text 正しい字
python -m zrebytescale sample <絵> -o <出力の絵> --with 形の見本.png --box 左,上,幅,高さ
python -m zrebytescale stack  <連番のフォルダ か 絵 …> -o <出力の絵 か フォルダ（--all）>
python -m zrebytescale sky    <望遠鏡の写真のフォルダ か 写真 …> -o <出力.fits>
python -m zrebytescale moon   <月・惑星の動画（SER・AVI・FITS） か 連番のフォルダ> -o <出力.fits>
python -m zrebytescale camera <監視カメラなどの動画> --at 秒 -o <出力.png>
python -m zrebytescale ui      （画面で使う）"""
from __future__ import annotations

import argparse
import sys

from . import __version__


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="zrebytescale", description="絵の拡大と直し（AI なし）")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="what", required=True)
    from .draw import enlargefolder
    q = sub.add_parser("folder", help="絵を 1 枚ずつ拡大・直す（フォルダごと。止まっても続きから）")
    enlargefolder.arguments(q)
    q.set_defaults(run=enlargefolder.run_cli)
    from . import crop
    q = sub.add_parser("crop", help="絵の一部を切り抜いて、大きくする")
    crop.arguments(q)
    q.set_defaults(run=crop.run_cli)
    from . import retype
    q = sub.add_parser("letter", help="正しい字を教えて、つぶれた字を描き直す")
    retype.arguments(q)
    q.set_defaults(run=retype.run_cli)
    from . import sample
    q = sub.add_parser("sample", help="形の見本を渡して、ぼけた・小さすぎる物を、その形で描き直す")
    sample.arguments(q)
    q.set_defaults(run=sample.run_cli)
    from . import frames
    q = sub.add_parser("stack", help="少しずつずれた何枚かを重ねて、1 枚には無い細かさを取り戻す")
    frames.arguments(q)
    q.set_defaults(run=frames.run_cli)
    from . import skyrun
    q = sub.add_parser("sky", help="望遠鏡の写真を何枚も重ねて、暗い星と細かさを取り戻す（FITS など。何も描き足さない）")
    skyrun.arguments(q)
    q.set_defaults(run=skyrun.run_cli)
    from . import moonrun
    q = sub.add_parser("moon", help="月・惑星・太陽の動画を重ねて、空気のゆらぎで消えた細かさを取り戻す（何も描き足さない）")
    moonrun.arguments(q)
    q.set_defaults(run=moonrun.run_cli)
    from . import camrun
    q = sub.add_parser("camera", help="画素の粗い動画から、動く物を追って、細かく直す（何も描き足さない）")
    camrun.arguments(q)
    q.set_defaults(run=camrun.run_cli)
    from . import ui
    q = sub.add_parser("ui", help="画面で使う（このコンピューター内でのみ動作。外部へは送信しない）")
    ui.arguments(q)
    q.set_defaults(run=ui.run_cli)
    a = p.parse_args(argv)
    return a.run(a)
