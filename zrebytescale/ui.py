"""python -m zrebytescale ui：画面で使う。自分の計算機の中（127.0.0.1）だけで動く小さなサーバーと、画面 1 枚（ui.html）。

外へは何も送らない。ほかの計算機からも、ほかのホームページからも、使えない（起動のたびに変わる合言葉が無いと、答えない）。
仕事は 1 つずつ、ふだんの命令（folder・crop・camera・stack・sky・moon）を別のプロセスで走らせる。途中で止められ、画面も固まらない。
元の絵は書き換えない。できた絵は、別の名前で保存先に置く。同じ名前があれば、番号を付ける。"""
from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from . import __version__, origin
from . import skyfile as F
from .draw import picfile as PF
from .draw.enlargefolder import MAPS
from .shake import HandError, by_hand

PICTURE = tuple(PF.SUFFIXES)
SKY = F.FITS + (".ser",)
KINDS = {"finish": PICTURE, "camera": F.FILM + PICTURE, "stack": tuple(dict.fromkeys(PICTURE + SKY + F.FILM))}
SHOWN = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp"}      # そのまま画面に出せる物
METHODS = {"auto": "標準", "kirei": "イラスト補正", "kukkiri": "輪郭強調"}
MAP_NAME = "由来マップ"
NAMES = ((origin.ENDING, "_" + MAP_NAME), ("一番よい1コマ", "最良フレーム"), ("描き直し_見やすい版", "視認性強調_描き直し"), ("合わない所", "不一致マップ"), ("重ねただけ", "合成のみ"), ("写真ごと", "画像別情報"), ("見る用", "表示用"), ("1コマ", "処理前"), ("_星.csv", "_恒星一覧.csv"))   # 命令の書く名前 → 画面での名前
WORDS = NAMES + ((r"^元の絵に合わせて直した所：", "自動修正した範囲："), (r"^由来：.*$", ""), (r"手ぶれを(?:、決めた通りに)?戻した：", "手ぶれを補正しました："), (r"透明な所のある絵の手ぶれは、戻せません", "透明な部分のある画像は、手ぶれを補正できません"), (r"手ぶれは見つかりませんでした", "手ぶれは検出されませんでした"),
    (r"。?ぶれたままの元の絵とは比べられないので、由来の地図は作りません|手ぶれを戻したので、由来の地図は作りません", "（由来マップは出力されません）"),                                   # 命令の説明 → 画面での言い方（由来の割合は、地図の横に出す）
    (r"^(.*)　枠 ([\d,]+)　(\d+) コマから　レンズのぼけ ([\d.]+) px　雑音 ([\d.]+)", r"対象範囲：\2　使用フレーム：\3　推定ぼけ量：\4 px　ノイズ量：\5"),
    (r"^\s*写っている細かさは、コマの画素のおよそ ([\d.]+) 倍まで。", r"有効解像度：処理前の約 \1 倍。"),
    (r"新しい細かさは増えていません（雑音・ぼけ・圧縮の荒れを直しました）", "解像度の向上は見込めませんが、ノイズ・ぼけ・圧縮劣化を補正しました"),
    (r"倍に広げても、それより細かい物は見えません", "倍に拡大しても、これより細かい情報は得られません"),
    (r"この物はほとんど動いていないので、.*$", "対象物の動きが小さいため、解像度は向上しませんでした（ノイズとぼけは補正しました）"),
    (r"^\s*直せなかった物　枠 ([\d,]+)：", r"処理できなかった対象物（範囲：\1）："),
    (r"動く物が見つかりません。.*$", "動いている対象物が見つかりませんでした。「対象物を指定」で囲んでから実行してください"),
    (r"動く物は見つかりましたが、どれも追えませんでした：.*$", "動いている対象物は見つかりましたが、前後のフレームで追跡できませんでした。別のフレームを選ぶか、「対象物を指定」で囲んでください"),
    (r"(?:物を追えた|同じ物を写した)コマが 4 コマありません.*$", "対象物を追跡できたフレームが足りません（4 フレーム以上必要です）。対象物の範囲を囲み直すか、別のフレームを選んでください"),
    (r"枠が画面（(.*?)）からはみ出ているか、小さすぎます.*$", "指定した範囲が小さすぎるか、画面の外に出ています（縦横 12 px 以上で指定してください）"),
    (r"^(?:camera: )?4 コマ以上いります$", "4 フレーム以上の映像が必要です"), (r"8 コマ以上いります（.*?）", "8 フレーム以上必要です。数百フレームあると、よりきれいに仕上がります"),
    (r"同じ物が写ったコマが、8 コマありません", "同じ天体が写ったフレームが足りません（8 フレーム以上必要です）"),
    (r"絵の大きさが揃っていません|^(?:sky: )?(\d+) 枚目の大きさが、1 枚目と違います", "画像の大きさがそろっていません。同じ大きさの画像だけを選んでください"),
    (r"大きさか色の数が、ほか(?:の写真)?と違います.*$", "ほかの画像と、大きさまたはカラー／モノクロの種類が異なります。一覧のチェックを外してから実行してください"),
    (r"(?:基準の写真（.*?）に、)?星が 3 つ以上見つかりません.*$", "星が 3 つ以上見つかりませんでした。月・惑星・太陽を撮影した場合は、対象の種類で「天体（月・惑星・太陽）」を選んでください"),
    (r"(\d+) 枚のうち (\d+) 枚で、星の並びが基準の写真（.*?）と合いません。.*$", r"\1 枚のうち \2 枚は、星の並びが一致しませんでした。同じ場所を撮影した画像か、星がはっきり写っているかをご確認ください"),
    (r"つないだ空が大きすぎて、メモリに入りません（.*?）。.*$", "出力画像が大きすぎて、メモリが足りません。出力サイズを小さくするか、画像の枚数を減らしてください"),
    (r"重ねるには、(?:絵|写真)が 2 枚以上要ります.*$", "合成には、画像が 2 枚以上必要です"), (r"透明な所のある絵は、まだ重ねられません.*$", "透明な部分のある画像は合成できません"),
    (r"はっきりした絵から借りた所：", "参照画像から補った範囲："), (r"渡された、はっきりした絵とは、.*$", "参照画像と同じ被写体であることを確認できなかったため、参照画像は使用していません"),
    (r"（同じ物が写っていない）", "（対象が写っていないため）"),
    (r"^参考の絵です。.*$", ""), (r"^もう大きくしてある絵(?:が \d+ 枚ありました|です)。.*$", "拡大済みの画像が含まれています。元の画像から拡大すると、よりきれいに仕上がります"),
    (r"^\s*人が見るための、.*$", ""), (r"^\d+ コマ目（全.*$", ""),
    (r"直したのは枠の (\d+) %。残りは、.*$", r"補正範囲：対象範囲の \1 %（動きや形状の異なる部分は、処理前の画像を維持）"),
    (r"もう一度ぼかして、元の(?:コマ|重ね)と合った所：([\d.]+) %.*$", r"元データとの整合率：\1 %"),
    (r"^(\d+)/(\d+) コマを重ねました　(\S+ px)　.*$", r"使用フレーム：\1 / \2　出力解像度：\3"),
    (r"空気のゆがみ (\S+) px　粗さ（口径/r0） (\S+)　戻せた細かさ：(.*?)の (\d+) %　いちばんよく写ったコマ：", r"大気の揺らぎ：\1 px（口径/r0：\2）　復元できた解像度：\3の \4 %　最良フレーム："),
    (r"偶数番目と奇数番目のコマを別々に重ねても同じ模様が出た細かさ：(.*?)の (\d+) % まで", r"再現性を確認できた解像度：\1の \2 %"),
    (r"^(\d+) 枚を重ねました（基準：(.*?)）　(\S+ px)　.*$", r"使用画像：\1 件（基準：\2）　出力解像度：\3"),
    (r"見つけた星 (\d+) 個（基準の写真 1 枚だけでは (\d+) 個）　星の太さ (\S+) → (\S+) px（元の画素で）", r"検出した恒星：\1 個（単一画像では \2 個）　星像の幅：\3 → \4 px"),
    (r"^向きの違う写真です（.*?の (\d+) %）.*$", r"撮影範囲の異なる画像が含まれています（最大で画像幅の \1 %）。出力範囲を「全画像の範囲」にすると、1 枚の広い画像につなぎます"),
    (r"^(\d+×\d+) → (\d+×\d+ px)（([\d.]+) 倍(.*?)）　→ .*$", r"\1 → \2（\3 倍\4）"),
    (r"^できた絵 (\d+) 枚.*$", r"出力画像：\1 件"), (r"^(\d+) 行を描き直しました　(\S+ px)　.*$", r"修復した行数：\1　出力解像度：\2"),
    (r"合い具合 ([\d.]+)", r"一致度 \1"), (r"← 低めです。字・書体・枠のどれかが違うかもしれません（.*?）", "（一致度が低めです。文字または範囲をご確認ください）"),
    (r"使わなかったコマ", "除外したフレーム"), (r"使わなかった写真", "除外した画像"),
    (r"写真どうしのずれが散らばっておらず、細かさはあまり増えない絵（ノイズは減ります）：.*$", "画像間の位置の差が小さいため、解像度の向上は限定的です（ノイズは低減します）"),
    (r"4 倍を超えています。輪郭はなめらかになりますが、元の絵に無い細かさは増えません", "4 倍を超える拡大では、輪郭は滑らかになりますが、元画像にない細部は増えません"))
HEAD = "zrebytescale_ui_"
MARK = "\x01"              # 命令の、途中の知らせ（結果と分けるための印）
MOST = 3000                # 一度に足せる絵の数
TELL = 1 << 20             # 指示の大きさの上限（バイト）
WIDE = 3840, 2160
BIG = 1 << 30              # 画面から送れる絵 1 枚の、大きさの上限（バイト）。動画と FITS は、空き容量まで
TRIED = 200_000            # 手ぶれを合わせる時に、一度に試す広さ（px）。広いと、つまみに付いてこない
SPARE = 2 << 30            # 受け取った後も、残しておく空き容量（バイト）


class UiError(ValueError):
    pass


@dataclass
class Item:
    id: str
    tab: str
    path: Path
    name: str
    size: tuple = (0, 0)
    many: int = 1
    note: str = ""
    grown: float = 1.                                                    # このソフトで、もう何倍に大きくしてあるか
    many_files: bool = False                                             # 連番のフォルダ（camera）


@dataclass
class Job:
    id: str
    tab: str
    items: list
    title: str
    command: list                                                        # zrebytescale に続く指示
    room: Path                                                           # 書きかけの置き場
    into: str = ""                                                       # 保存先の中の、フォルダの名前（まとめて作る時）
    box: tuple | None = None
    at: int | None = None
    state: str = "待機中"                                           # 待機中・処理中・完了・エラー・中止
    done: int = 0
    total: int = 1
    base: str = ""                                                       # 重ねる時に基準にした絵（処理前として見せる）
    wide: bool = False                                                   # つないだ広い絵（処理前の絵とは、写っている範囲が違う）
    now: str = ""                                                        # 今していること
    said: list = field(default_factory=list)                             # 結果の説明
    logs: list = field(default_factory=list)
    made: list = field(default_factory=list)                             # [(名前, 場所, どの絵の物か, 由来の地図なら、種類ごとの割合)]
    stems: dict = field(default_factory=dict)                            # 書く名前（種類を除く、小文字）→ 絵
    began: float = 0.
    took: float = 0.
    process: object = None


def formal(line: str) -> str:
    for a, b in WORDS:
        line = re.sub(a, b, line)
    return line.strip()


def safe(name: str) -> str:
    """ファイルの名前だけにする（場所の区切りと、Windows で使えない字を除く）"""
    name = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", str(name).replace("\\", "/").rsplit("/", 1)[-1]).strip(" .")
    stem, dot, tail = name.rpartition(".")
    stem = stem or tail
    if re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", stem):
        stem = "_" + stem
    return (stem[:120] + (dot + tail[:12] if dot and stem != tail else "")) or "絵"


def sweep(room: Path | None = None) -> None:
    """窓ごと閉じられた時などに残った、前の回の写しを消す（今も動いている画面の物には触らない）"""
    for old in Path(room or tempfile.gettempdir()).glob(HEAD + "*"):
        try:
            port = int((old / "port").read_text())
        except (OSError, ValueError):
            continue
        with socket.socket() as s:
            s.settimeout(.5)
            if s.connect_ex(("127.0.0.1", port)):
                shutil.rmtree(old, ignore_errors=True)


def pictures_folder() -> Path:
    home = Path.home()
    for place in (home / "Pictures", home / "OneDrive" / "Pictures", home / "OneDrive" / "画像", home / "ピクチャ", home / "画像"):
        if place.is_dir():
            return place / "Zrebytescale"
    return home / "Zrebytescale"


def for_eyes(path: Path, at: int = 0) -> np.ndarray:
    """画面に出せる 8 ビットの絵（RGB か RGBA）"""
    if path.suffix.lower() in SKY + F.FILM:
        p = F.opened(path, True)
        a = np.float32(p.at(min(at, p.many - 1)))
        a = np.repeat(a, 3, 2) if a.shape[2] == 1 else a[..., :3]
        if path.suffix.lower() in F.FILM:
            return np.uint8(np.clip(np.rint(a), 0, 255))
        good = a[np.isfinite(a)]
        low, high = np.percentile(good[:: max(1, good.size // 400000)], (1, 99.8)) if good.size else (0, 1)       # 星空は、暗い所を持ち上げて見せる
        b = np.clip(np.nan_to_num(a - low) / max(float(high - low), 1e-9), 0, 1)
        return np.uint8(255 * (np.arcsinh(6 * b) / np.arcsinh(6.) if path.suffix.lower() in F.FITS else b) + .5)
    return PF.read(path)[0]


def joined(boxes: list) -> list:
    """1 台の車が、窓と車体に割れて見つかった時など、上下にすぐ続いている枠を 1 つにする（大きい順）"""
    boxes, again = [list(b) for b in boxes], True
    while again:
        again = False
        boxes.sort(key=lambda b: -b[2] * b[3])
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                over = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
                gap = max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3])
                if over >= .7 * min(a[2], b[2]) and gap <= .08 * max(a[2], a[3]):
                    x, y = min(a[0], b[0]), min(a[1], b[1])
                    a[:] = x, y, max(a[0] + a[2], b[0] + b[2]) - x, max(a[1] + a[3], b[1] + b[3]) - y
                    boxes.remove(b)
                    again = True
                    break
            if again:
                break
    return boxes


def packed(a: np.ndarray, most: int | None = None) -> tuple[bytes, str]:
    if most and max(a.shape[:2]) > most:
        k = most / max(a.shape[:2])
        a = cv2.resize(a, (max(1, round(a.shape[1] * k)), max(1, round(a.shape[0] * k))), interpolation=cv2.INTER_AREA)
    clear = a.shape[2] == 4 and (a[..., 3] < 255).any()
    b = a[..., [2, 1, 0, 3]] if clear else a[..., 2::-1]
    if most and not clear:
        return cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(), "image/jpeg"
    return cv2.imencode(".png", b, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes(), "image/png"


class Desk:
    """絵の一覧・仕事の列・保存先"""
    def __init__(self, out: Path | None = None):
        self.lock = threading.RLock()
        self.reading = threading.Lock()                                  # 動画は、同時に 1 か所からだけ読む
        self.work = Path(tempfile.mkdtemp(prefix=HEAD)).resolve()
        self.out = Path(out).expanduser() if out else pictures_folder()
        self.items: OrderedDict[str, Item] = OrderedDict()
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.films, self.looks, self.kept = {}, {}, OrderedDict()
        self.count, self.closing = 0, False
        self.tuning, self.near = threading.Lock(), None
        self.bell = threading.Condition(self.lock)
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def _id(self, head: str) -> str:
        with self.lock:
            self.count += 1
            return f"{head}{self.count}"

    # ── 絵を足す ─────────────────────────────────────
    def room_for(self, name: str, long: int) -> None:
        """受け取ってよい大きさか（中身を受け取る前に見る）"""
        if long <= 0:
            raise UiError(f"{safe(name)}：ファイルが空です")
        if Path(name).suffix.lower() in PICTURE and long > BIG:
            raise UiError(f"{safe(name)}：画像のサイズが上限（{BIG >> 30} GB）を超えています")
        if long > shutil.disk_usage(self.work).free - SPARE:
            raise UiError(f"{safe(name)}：空き容量が足りません。「パスを指定」を使うと、コピーせずに読み込めます")

    def place(self, tab: str, group: str, name: str) -> Path:
        """画面から送られた絵の、置き場"""
        if tab not in KINDS:
            raise UiError("対応していない機能です")
        name = safe(name)
        if Path(name).suffix.lower() not in KINDS[tab]:
            raise UiError(f"{name}：対応していないファイル形式です")
        room = self.work / "up" / re.sub(r"[^\w-]", "", group)[:40]
        room.mkdir(parents=True, exist_ok=True)
        to, n = room / name, 2
        with self.lock:
            while to.exists():
                to, n = room / f"{Path(name).stem}_{n}{Path(name).suffix}", n + 1
            to.touch()
        return to

    def add(self, tab: str, path: Path, missed: list | None = None) -> list[str]:
        """計算機の中の絵・動画・フォルダを、一覧に入れる"""
        path = Path(path).expanduser()
        if tab not in KINDS:
            raise UiError("対応していない機能です")
        if not path.exists():
            raise UiError(f"{path}：ファイルまたはフォルダが見つかりません")
        path = path.resolve()
        if path.is_dir():
            files = sorted((f for f in path.iterdir() if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in KINDS[tab]), key=lambda f: f.name)
            if not files:
                raise UiError(f"{path.name}：対応形式のファイルが含まれていません")
            if tab == "camera":
                shots = [f for f in files if f.suffix.lower() in PICTURE]
                return [self._in(tab, path, True)] if len(shots) >= 4 else [self._in(tab, f) for f in files if f.suffix.lower() in F.FILM]
            if len(files) > MOST:
                raise UiError(f"ファイル数が上限を超えています（{len(files)} 件。一度に {MOST} 件まで）")
            got, bad = [], []
            for f in files:                                              # 壊れた絵が混ざっていても、ほかの絵は受け取る
                try:
                    got.append(self._in(tab, f))
                except UiError as error:
                    bad.append(str(error))
            if not got:
                raise UiError("\n".join(bad[:3]))
            if missed is not None:
                missed += bad
            return got
        if path.suffix.lower() not in KINDS[tab]:
            raise UiError(f"{path.name}：対応していないファイル形式です")
        if tab == "camera" and path.suffix.lower() in PICTURE:            # 連番の絵は、フォルダで 1 つの動画とみなす
            return [self._in(tab, path.parent, True)]
        return [self._in(tab, path)]

    def _in(self, tab: str, path: Path, folder: bool = False) -> str:
        with self.lock:
            for i in self.items.values():
                if i.tab == tab and i.path == path:
                    self.films.pop(i.id, None)                           # 連番に、絵が増えた
                    if folder:
                        i.many = len([f for f in path.iterdir() if f.suffix.lower() in PICTURE])
                    return i.id
        i = Item(self._id("i"), tab, path, path.name, many_files=folder)
        try:
            if folder:
                shots = sorted(f for f in path.iterdir() if f.suffix.lower() in PICTURE)
                i.many, i.name = len(shots), (shots[0].name + " ほか" if self.work in path.parents else path.name)
                i.size = PF.read(shots[0])[0].shape[1::-1]
            elif path.suffix.lower() in SKY + F.FILM:
                p = F.opened(path, True)
                i.many, i.size = p.many, (p.size[1], p.size[0])
            else:
                from PIL import Image
                with Image.open(path) as im:
                    i.size, i.grown = PF.size(path), PF.grown(im)
        except (F.SkyFileError, PF.PicFileError, OSError, ValueError) as error:
            why = "ファイルを開く権限がありません" if isinstance(error, PermissionError) else "ファイルを読み込めません。壊れているか、対応していない形式です"
            if isinstance(error, (F.SkyFileError, PF.PicFileError)):
                why = "ファイルを読み込めません（" + formal(str(error).removeprefix(path.name + "：")) + "）"
            raise UiError(f"{path.name}：{why}") from None
        with self.lock:
            self.items[i.id] = i
        return i.id

    def drop(self, ids) -> None:
        with self.lock:
            for i in ids:
                gone = self.items.pop(i, None)
                self.films.pop(i, None)
                self.looks.pop(i, None)
                if gone and not gone.many_files and self.work in gone.path.parents and not any(i in j.items and j.state in ("待機中", "処理中") for j in self.jobs.values()):
                    try:
                        gone.path.unlink(missing_ok=True)                 # 画面から送られた写しだけを消す。元の絵には触らない
                    except OSError:
                        pass

    def item(self, i: str) -> Item:
        with self.lock:
            if i not in self.items:
                raise UiError("指定されたファイルは一覧にありません")
            return self.items[i]

    # ── 見せる ───────────────────────────────────────
    def seen(self, key: tuple, make) -> tuple[bytes, str]:
        with self.lock:
            if key in self.kept:
                self.kept.move_to_end(key)
                return self.kept[key]
        got = make()
        with self.lock:
            self.kept[key] = got
            while len(self.kept) > 1 and sum(len(v[0]) for v in self.kept.values()) > 300 << 20:
                self.kept.popitem(last=False)
        return got

    def show(self, path: Path, most: int | None, at: int = 0) -> tuple[bytes, str]:
        if not most and path.suffix.lower() in SHOWN and PF.read(path)[1].mode in ("RGB", "RGBA", "L", "P"):
            return path.read_bytes(), SHOWN[path.suffix.lower()]
        return self.seen((str(path), path.stat().st_mtime_ns, most, at), lambda: packed(for_eyes(path, at), most))

    def film(self, i: Item):
        from .camrun import _source
        if i.id not in self.films:
            self.films[i.id] = _source([i.path])
        return self.films[i.id]

    def frame(self, i: Item, n: int, most: int | None = None) -> tuple[bytes, str]:
        with self.reading:
            get, many, _ = self.film(i)
            a = get(int(np.clip(n, 0, many - 1)))
            if a is None:
                raise UiError("指定されたフレームを読み込めません")
            return packed(a, most)

    def movers(self, i: Item, n: int) -> dict:
        from .camera import movers
        with self.reading:
            get, many, rate = self.film(i)
            return {"boxes": joined([list(map(int, b)) for b in movers(get, many, int(np.clip(n, 0, many - 1)))])[:8], "rate": rate}

    def look(self, i: Item) -> list:
        """絵の傷み：[名前, 0〜3]"""
        if i.id not in self.looks:
            from . import clear
            a = PF.read(i.path)[0]
            d = clear.read(np.float32(a[..., :3]))
            step = lambda v, *at: int(sum(v >= q for q in at))           # noqa: E731
            self.looks[i.id] = [["ぼけ", step(d.blur, .5, .9, 1.6)], ["色にじみ", step(d.bleed, .9, 1.5, 2.4)], ["色むら", step(d.blots, .8, 2., 4.)], ["圧縮ノイズ", step(max(d.jpeg, .5 * d.pressed), .3, .55, .8)]]
        return self.looks[i.id]

    def busiest(self, i: Item) -> dict:
        """いちばん細かい物が写っている所（手ぶれを合わせる時に、初めに見せる）"""
        a = self.pixels(i)[0]
        k = max(1., max(a.shape[:2]) / 800)
        g = cv2.cvtColor(cv2.resize(a, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        g = np.abs(np.float32(g) - cv2.GaussianBlur(np.float32(g), (0, 0), 3))
        n = max(3, int(200 / k)) | 1
        y, x = np.unravel_index(int(cv2.GaussianBlur(g, (0, 0), n / 2, borderType=cv2.BORDER_CONSTANT).argmax()), g.shape)
        return {"x": int(x * k), "y": int(y * k)}

    def pixels(self, i: Item) -> tuple[np.ndarray, float]:
        """絵（RGB）と、その雑音。つまみを動かすたびに読み直さないように、1 枚だけ取っておく"""
        from .stack import noise_of
        key = i.path, i.path.stat().st_mtime_ns
        with self.tuning:
            if self.near is None or self.near[0] != key:
                rgba = PF.read(i.path)[0]
                if rgba.shape[2] == 4 and rgba[..., 3].min() < 255:
                    raise UiError("透明な部分のある画像は、手ぶれを補正できません")
                self.near = key, np.ascontiguousarray(rgba[..., :3]), noise_of(np.float32(rgba[..., :3]))
            return self.near[1:]

    def tuned(self, i: Item, box: tuple, value: str) -> tuple[bytes, str]:
        """手ぶれを value の通りに戻した時の、box の中だけを試しに見せる"""
        from scipy.fft import set_workers

        from . import shake as K
        a, noise = self.pixels(i)
        h, w = a.shape[:2]
        got = K.by_hand(value, (h, w))
        x0, y0 = int(np.clip(box[0], 0, w - 1)), int(np.clip(box[1], 0, h - 1))
        x1, y1 = int(np.clip(box[0] + box[2], x0 + 1, w)), int(np.clip(box[1] + box[3], y0 + 1, h))
        m = int(2 * got.length) + 16                                     # まわりも少し入れて解く（端が乱れない）
        l, t = max(x0 - m, 0), max(y0 - m, 0)
        part = np.float32(a[t:y1 + m, l:x1 + m])
        k = max(1., (part.shape[0] * part.shape[1] / TRIED) ** .5)        # 広い所は、小さくして見せる
        part = K._small(part, k)
        with set_workers(min(os.cpu_count() or 1, 8)):
            out = K.steady(part, replace(got.scaled(1 / k), shape=part.shape[:2]), noise, small=max(1., K.shrunk(got, h, w) / k))
        c, d = round((y0 - t) / k), round((x0 - l) / k)
        out = out[c:c + max(1, round((y1 - y0) / k)), d:d + max(1, round((x1 - x0) / k))]
        return cv2.imencode(".png", np.uint8(np.clip(np.rint(out), 0, 255))[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes(), "image/png"

    # ── 仕事 ─────────────────────────────────────────
    def ask(self, q: dict) -> str:
        tab = q.get("tab")
        items = [self.item(i) for i in q.get("items", [])]
        if not items or any(i.tab != tab for i in items):
            raise UiError("ファイルを選択してください")
        room = self.work / "job" / self._id("r")
        room.mkdir(parents=True)
        first, one = items[0], len(items) == 1
        size = lambda name, low, high, usual: str(int(np.clip(int(q.get(name) or usual), low, high)))       # noqa: E731
        box = q.get("box")
        if box:
            box = tuple(int(v) for v in box)
            w, h = first.size
            x0, y0 = max(box[0], 0), max(box[1], 0)
            box = x0, y0, min(box[0] + box[2], w) - x0, min(box[1] + box[3], h) - y0
            if min(box[2:]) < 4:
                raise UiError("指定範囲が小さすぎます。範囲を広げてください")
        job = Job(self._id("j"), tab, [i.id for i in items], "", [], room, box=box, total=len(items))
        if tab == "finish":
            how = q.get("method", "kirei")
            if how not in METHODS:
                raise UiError("対応していない補正モードです")
            power = float(np.clip(float(q.get("strength", 100)), 0, 100))
            much = str(q.get("scale", "2"))
            if much not in ("1", "2", "3", "4", "8", "4K"):
                raise UiError("対応していない出力サイズです")
            label = METHODS[how] + ("" if much == "1" else "4K" if much == "4K" else f"{much}倍")
            more = ["--method", how] + (["--strength", f"{power:g}", "--bokeh", "残す" if q.get("bokeh") else "直す"] if how == "kukkiri" else [])
            if q.get("fit") and not str(q.get("text") or "").strip():
                more += ["--fit"]
            if q.get("unshake") and not str(q.get("text") or "").strip():
                more += ["--unshake"]
            if q.get("shake") and not str(q.get("text") or "").strip():
                if not one:
                    raise UiError("手動の手ぶれ補正は、1 件ずつ実行してください")
                by_hand(q["shake"], (1, 1))
                more = [v for v in more if v != "--unshake"] + ["--shake=" + str(q["shake"])]
            if q.get("map"):
                more += ["--map"]
            if q.get("clear"):
                more += ["--from", *(str(self.item(i).path) for i in q["clear"])]
            text = str(q.get("text") or "").strip()
            if text:
                if not (box and one):
                    raise UiError("修復する文字の範囲を指定してください")
                k = self._to4k(first.size) if much == "4K" else float(much)
                job.title = f"{Path(first.name).stem}_文字修復{'' if much == '1' else label[len(METHODS[how]):]}.png"
                job.command = ["letter", str(first.path), "-o", str(room / job.title), "--box=" + ",".join(map(str, box)), "--text=" + text, "--scale", f"{k:g}"] + ((["--map"] if q.get("map") else []) if k == 1 else more)      # 等倍では、字のほかは変えない
                job.box = None                                            # 仕上がりは、絵の全体
            elif box and one:
                k = float(much) if much != "4K" else self._to4k(box[2:])
                job.title = f"{Path(first.name).stem}_切り抜き_{label}.png"
                job.command = ["crop", str(first.path), "-o", str(room / job.title), "--box=" + ",".join(map(str, box)), "--scale", f"{k:g}", *more]
            else:
                scale = ["--same-size"] if much == "1" else ["--scale", f"{self._to4k(first.size) if much == '4K' else float(much):g}"]
                if much == "4K" and len({i.size for i in items}) > 1:
                    raise UiError("4K 出力の一括処理は、解像度が同じ画像のみ対応しています")
                job.title = f"{Path(first.name).stem}_{label}.png" if one else label
                job.into = "" if one else time.strftime("%m月%d日_%H時%M分_") + label
                files = self._apart(items, room, job.stems)
                job.command = ["folder", *files, "-o", str(room), *scale, *more, "--type", "png", "--json"]
        elif tab == "camera":
            if not one:
                raise UiError("動画は 1 件ずつ処理してください")
            job.at = int(np.clip(int(q.get("at", 0)), 0, first.many - 1))
            job.title = f"{safe(Path(first.name).stem)}_フレーム{job.at}.png"
            job.command = ["camera", str(first.path), "-o", str(room / job.title), "--at", str(job.at), "--scale", size("scale", 2, 8, 4), "--reach", size("reach", 5, 120, 30)]
            if not box:                                                   # 囲みが無ければ、いちばん大きい動く物を 1 つ（全部を直すと、とても時間がかかる）
                found = self.movers(first, job.at)["boxes"] if first.many >= 4 else []
                if not found:
                    raise UiError("このフレームでは移動体を検出できませんでした。対象物の範囲を指定してください")
                box = job.box = tuple(found[0])
            job.command += ["--box=" + ",".join(map(str, box))]
        else:
            how = q.get("how", "stack")
            files = [str(i.path) for i in items]
            shots = sum(i.many for i in items)
            if shots < 2:
                raise UiError("合成には 2 件以上の画像、または動画が必要です")
            stem = safe(Path(first.name).stem)
            if how == "stack":
                if any(i.path.suffix.lower() not in PICTURE for i in items):
                    raise UiError("「一般の写真・連番画像」は画像ファイルのみ対応しています。動画や FITS は、天体の種類を選択してください")
                job.title = f"{stem}_合成{size('scale', 1, 4, 2)}倍.png"
                job.base = items[len(items) // 2].id
                job.command = ["stack", *files, "-o", str(room / job.title), "--scale", size("scale", 1, 4, 2)] + (["--no-draw"] if q.get("plain") else [])
            elif how in ("sky", "moon"):
                kind = q.get("kind") if q.get("kind") in ("fits", "tif", "png") else "png"
                job.title = f"{stem}_{'恒星合成' if how == 'sky' else '月惑星合成'}.{kind}"
                job.command = [how, *files, "-o", str(room / job.title), "--scale", size("scale", 1, 3, 2 if how == "sky" else 1)]
                job.command += ["--best", size("best", 5, 100, 100)] if how == "moon" else ["--wide"] if q.get("wide") else []
                job.wide = "--wide" in job.command
            else:
                raise UiError("対応していない合成方法です")
        with self.bell:
            self.jobs[job.id] = job
            self.bell.notify_all()
        return job.id

    def _apart(self, items: list, room: Path, stems: dict) -> list[str]:
        """書く名前がぶつからないように：同じ名前の絵（a.png と a.jpg も）は、番号を付けた写しを渡す"""
        out, copies = [], room.with_name(room.name + "_in")
        for i in items:
            stem, n = i.path.stem, 2
            while stem.lower() in stems:
                stem, n = f"{i.path.stem}_{n}", n + 1
            stems[stem.lower()] = i.id
            if stem == i.path.stem:
                out.append(str(i.path))
            else:
                copies.mkdir(exist_ok=True)
                out.append(shutil.copyfile(i.path, copies / (stem + i.path.suffix)))
        return list(map(str, out))

    @staticmethod
    def _to4k(size) -> float:
        w, h = size
        wide = WIDE if w >= h else WIDE[::-1]
        k = min(wide[0] / w, wide[1] / h)
        if k <= 1:
            raise UiError("この画像は、すでに 4K 以上の解像度です")
        if k > 8:
            raise UiError("解像度が低いため、8 倍に拡大しても 4K に達しません。「8 倍」を選択してください")
        return k

    def stop(self, j: str) -> None:
        with self.lock:
            job = self.jobs.get(j)
            if not job or job.state not in ("待機中", "処理中"):
                return
            job.state = "中止"
            if job.process:
                _kill(job.process)

    def _work(self) -> None:
        while True:
            with self.bell:
                job = next((j for j in self.jobs.values() if j.state == "待機中"), None)
                while job is None and not self.closing:
                    self.bell.wait()
                    job = next((j for j in self.jobs.values() if j.state == "待機中"), None)
                if self.closing:
                    return
                job.state, job.began = "処理中", time.monotonic()
            try:
                self._run(job)
            except Exception as error:                                    # 1 つの仕事の失敗で、列を止めない
                job.state = "エラー"
                job.said.append(str(error))
            finally:
                job.took = round(time.monotonic() - job.began, 1)
                shutil.rmtree(job.room, ignore_errors=True)
                shutil.rmtree(job.room.with_name(job.room.name + "_in"), ignore_errors=True)

    def _run(self, job: Job) -> None:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        env["PYTHONPATH"] = os.pathsep.join(q for q in (str(Path(__file__).resolve().parent.parent), env.get("PYTHONPATH")) if q)
        apart = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        told = job.room.with_name(job.room.name + ".json")                # 指示はファイルで渡す（何千枚でも、命令が長くなりすぎない）
        told.write_text(json.dumps(job.command, ensure_ascii=False), encoding="utf-8")
        with self.lock:
            if job.state != "処理中":
                return
            job.process = subprocess.Popen([sys.executable, "-m", "zrebytescale.ui", str(told)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, text=True, encoding="utf-8", errors="replace", **apart)
        for line in job.process.stdout:
            line = line.rstrip()
            if not line:
                continue
            if "--json" in job.command and line.startswith("{"):
                self._tell(job, json.loads(line))
            elif line.startswith(MARK):
                job.now = line[1:]
                job.logs = job.logs[-40:] + [line[1:]]
            else:
                if found := re.search(r"（基準：(.*?)）", line):
                    job.base = next((i for i in job.items if i in self.items and self.items[i].path.name == found[1]), job.base)
                job.said = job.said[-60:] + [line.replace(str(job.room) + os.sep, "")]
        code = job.process.wait()
        with self.lock:
            if job.state == "中止":
                return
            files = sorted((f for f in job.room.rglob("*") if f.is_file() and f.suffix.lower() != ".json" and not f.name.startswith(".")), key=lambda f: (f.stem != Path(job.title).stem, f.name))
            if not files:
                job.state = "エラー"
                job.said = job.said or job.logs[-6:] or [f"処理が異常終了しました（{code}）"]
                return
            if code and not job.into:                                    # 途中で終わった仕事の絵は、出来上がりとして残さない
                job.state = "エラー"
                job.said.append(f"処理が途中で終了したため、出力は保存していません（{code}）")
                return
            self._keep(job, files)
            if code:                                                     # まとめて処理：できた絵は 1 枚ずつ完成しているので残し、できなかった物があることを知らせる
                job.state = "一部完了"
                return
            job.done, job.state = job.total, "完了"

    @staticmethod
    def _tell(job: Job, q: dict) -> None:
        if q.get("event") == "picture":
            job.done, job.total = q.get("done", job.done), max(q.get("total", 1), 1)
            if not q.get("ok"):
                job.said.append(f"{q.get('name')}：{q.get('why')}")
            elif q.get("note"):
                job.said.append((f"{q.get('name')}：" if job.into else "") + q["note"])
        elif q.get("event") == "end" and q.get("why"):
            job.said.append(q["why"])

    def _keep(self, job: Job, files: list) -> None:
        """書きかけの置き場から、保存先へ。前からある物は、上書きしない"""
        to = self.out
        if job.into:
            n, to = 2, self.out / job.into
            while to.exists():
                to, n = self.out / f"{job.into}_{n}", n + 1
        to.mkdir(parents=True, exist_ok=True)
        if not job.into and "folder" in job.command:                      # 1 枚だけの folder：仕上げ方の分かる名前に
            files = [f.rename(job.room / (Path(job.title).stem + origin.ENDING + ".png" if f.parent.name == MAPS else job.title)) for f in files]
        stem, n = Path(job.title).stem, 1

        def new(f):
            tail = f.name[len(stem):] if f.name.startswith(stem) else f.name
            for a, b in NAMES:
                tail = tail.replace(a, b)
            return stem + ("" if n == 1 else f"_{n}") + tail
        while not job.into and any((to / new(f)).exists() for f in files):
            n += 1
        for f in files:
            of, shares = job.stems.get(f.stem.lower()) or (job.items[0] if len(job.items) == 1 else None), None
            at = f.relative_to(job.room)
            if job.into and at.parts[0] == MAPS:
                at = Path(MAP_NAME, *at.parts[1:])
            if f.stem.endswith(origin.ENDING) or at.parts[0] == MAP_NAME:
                shares = origin.shares_of(f)
            end = to / (at if job.into else new(f))
            end.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(end))
            job.made.append((end.name, end, of, shares))

    # ── 知らせる ─────────────────────────────────────
    def state(self) -> dict:
        with self.lock:
            return {"version": __version__, "out": str(self.out),
                    "items": [{"id": i.id, "tab": i.tab, "name": i.name, "w": i.size[0], "h": i.size[1], "many": i.many, "grown": i.grown > 1, "film": i.path.suffix.lower() in SKY + F.FILM} for i in self.items.values()],
                    "jobs": [{"id": j.id, "tab": j.tab, "items": j.items, "title": j.title, "state": j.state, "done": j.done, "total": j.total, "now": j.now, "said": [t for t in map(formal, j.said) if t][-12:], "box": j.box, "at": j.at, "base": j.base, "wide": j.wide, "into": j.into,
                              "made": [{"name": m[0], "of": m[2], "map": m[3]} for m in j.made], "seconds": j.took or (round(time.monotonic() - j.began, 1) if j.began else 0)} for j in self.jobs.values()]}

    def save_to(self, text: str) -> None:
        to = Path(str(text).strip().strip('"')).expanduser()
        if not to.is_absolute():
            raise UiError("出力先は絶対パス（C:\\ または / で始まるパス）で指定してください")
        try:
            to.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise UiError(f"このフォルダには出力できません（{error.strerror}）") from None
        self.out = to

    def open_out(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(self.out)                                        # noqa: S606
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(self.out)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def close(self) -> None:
        with self.bell:
            self.closing = True
            for j in list(self.jobs):
                self.stop(j)
            self.bell.notify_all()
        self.worker.join(10)
        self.films.clear()
        shutil.rmtree(self.work, ignore_errors=True)


def _kill(process) -> None:
    """命令と、それが起こした物を、まとめて止める"""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            os.killpg(process.pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        process.kill()


def served(desk: Desk, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    key = secrets.token_urlsafe(24)
    page = (Path(__file__).with_name("ui.html")).read_text(encoding="utf-8")

    class Hand(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version, sys_version = "Zrebytescale", ""

        def log_message(self, *_):
            pass

        def reply(self, body: bytes, kind: str = "application/json; charset=utf-8", code: int = 200, more: dict | None = None):
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                         "Cross-Origin-Resource-Policy": "same-origin", **(more or {})}.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def say(self, q, code: int = 200):
            self.reply(json.dumps(q, ensure_ascii=False).encode(), code=code)

        def begin(self) -> tuple[str, dict] | None:
            """相手を確かめる：この計算機あての、合言葉を知っている人だけ"""
            at = self.server.server_address[1]
            url = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            told = self.headers.get("X-Key") or q.get("k", "")
            from_ = self.headers.get("Origin")
            if self.headers.get("Host") not in (f"127.0.0.1:{at}", f"localhost:{at}") or (from_ and from_ not in (f"http://127.0.0.1:{at}", f"http://localhost:{at}")) \
                    or not hmac.compare_digest(told.encode(), key.encode()):
                self.close_connection = True
                self.say({"error": "アクセスが許可されていません。起動時に開いたページからご利用ください"}, 403)
                return None
            return url.path, q

        def answer(self, work):
            try:
                work()
            except (UiError, HandError, F.SkyFileError, PF.PicFileError) as error:
                self.say({"error": str(error)}, 400)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except (ValueError, KeyError, TypeError, OSError) as error:
                self.say({"error": f"処理できませんでした（{error}）"}, 400)

        def do_GET(self):
            got = self.begin()
            if got:
                self.answer(lambda: self.get(*got))

        def get(self, path, q):
            if path == "/":
                once = secrets.token_urlsafe(12)
                self.reply(page.replace("{{key}}", key).replace("{{once}}", once).encode(), "text/html; charset=utf-8", more={
                    "Content-Security-Policy": f"default-src 'none'; img-src 'self' blob: data:; connect-src 'self'; style-src 'nonce-{once}'; script-src 'nonce-{once}'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"})
                return
            most = int(np.clip(int(q["w"]), 32, 4096)) if q.get("w") else None
            if path == "/api/state":
                self.say(desk.state())
            elif path == "/api/pic":
                i = desk.item(q["i"])
                self.reply(*(desk.frame(i, i.many // 2, most) if i.many_files else desk.show(i.path, most, i.many // 2)))
            elif path == "/api/frame":
                self.reply(*desk.frame(desk.item(q["i"]), int(q["n"]), most))
            elif path == "/api/movers":
                self.say(desk.movers(desk.item(q["i"]), int(q["n"])))
            elif path == "/api/busiest":
                self.say(desk.busiest(desk.item(q["i"])))
            elif path == "/api/tuned":
                self.reply(*desk.tuned(desk.item(q["i"]), tuple(int(float(q[n])) for n in "xywh"), q["v"]))
            elif path == "/api/look":
                self.say(desk.look(desk.item(q["i"])))
            elif path == "/api/made":
                name, where, *_ = desk.jobs[q["j"]].made[int(q["n"])]
                if not where.exists():
                    raise UiError(f"{name}：出力先にファイルが見つかりません")
                self.reply(*desk.show(where, most))
            else:
                self.say({"error": "見つかりません"}, 404)

        def do_POST(self):
            got = self.begin()
            if got:
                self.answer(lambda: self.post(*got))

        def post(self, path, q):
            long = int(self.headers.get("Content-Length") or 0)
            if path == "/api/up":
                try:
                    desk.room_for(q["name"], long)
                    to = desk.place(q["tab"], q.get("g", ""), q["name"])
                except UiError:
                    self.close_connection = True                          # 中身は受け取らない
                    raise
                with open(to, "wb") as f:
                    while long > 0:
                        part = self.rfile.read(min(long, 1 << 20))
                        if not part:
                            to.unlink(missing_ok=True)
                            raise UiError("ファイルの受信が中断されました")
                        f.write(part)
                        long -= len(part)
                try:
                    self.say({"ids": desk.add(q["tab"], to)})
                except UiError:
                    to.unlink(missing_ok=True)
                    raise
                return
            if long > TELL:
                self.close_connection = True
                raise UiError("要求のサイズが上限を超えています")
            a = json.loads(self.rfile.read(long) or b"{}")
            if path == "/api/path":
                missed = []
                self.say({"ids": desk.add(a["tab"], Path(str(a["path"]).strip().strip('"')), missed), "missed": missed})
            elif path == "/api/run":
                self.say({"job": desk.ask(a)})
            elif path == "/api/stop":
                desk.stop(a["job"])
                self.say({})
            elif path == "/api/drop":
                desk.drop(a["items"])
                self.say({})
            elif path == "/api/out":
                if "path" in a:
                    desk.save_to(a["path"])
                else:
                    desk.open_out()
                self.say({"out": str(desk.out)})
            elif path == "/api/quit":
                self.say({})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self.say({"error": "見つかりません"}, 404)

    server = ThreadingHTTPServer(("127.0.0.1", port), Hand)               # この計算機の中だけ
    server.daemon_threads = True
    (desk.work / "port").write_text(str(server.server_address[1]))
    return server, f"http://127.0.0.1:{server.server_address[1]}/?k={key}"


def run_cli(a) -> int:
    sweep()
    desk = Desk(a.out)
    try:
        server, url = served(desk, a.port)
    except OSError as error:
        desk.close()
        print(f"ui: 起動できません（{error}）")
        return 2
    print(f"画面を開きます：{url}\n終了するには、画面右上の「終了」を押すか、このウィンドウで Ctrl+C を押してください", flush=True)
    if not a.no_open:
        threading.Timer(.3, webbrowser.open, (url,)).start()
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        desk.close()
    print("終了しました")
    return 0


def arguments(p) -> None:
    p.add_argument("--out", type=Path, help="できた絵を置く所（省くと、ピクチャの中の Zrebytescale。画面でも変えられる）")
    p.add_argument("--port", type=int, default=0, help="使う番号（省くと、空いている番号）")
    p.add_argument("--no-open", action="store_true", help="ブラウザを自分では開かない（出てきた場所を、自分で開く）")


class _Marked:
    """途中の知らせ（標準エラー）の行の頭に、印を付ける"""
    def __init__(self, to):
        self.to, self.fresh = to, True

    def write(self, text: str) -> int:
        for part in text.splitlines(keepends=True):
            self.to.write((MARK if self.fresh and part.strip() else "") + part)
            self.fresh = part.endswith("\n")
        self.to.flush()
        return len(text)

    def flush(self) -> None:
        self.to.flush()


if __name__ == "__main__":                                                # 仕事 1 つ：指示のファイルを読んで、ふだんの命令として走らせる
    from .cli import main
    sys.stderr = _Marked(sys.stdout)
    sys.exit(main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))))
