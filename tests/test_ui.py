"""画面（zrebytescale ui）：自分の計算機の中だけで、合言葉のある人にだけ答え、ふだんの命令と同じ絵を書くこと。"""
import argparse
import http.client
import json
import re
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote, urlsplit

import cv2
import numpy as np
import pytest

from zrebytescale import cli, retype, ui


def drawn(seed=0, side=72):
    a = np.full((side, side, 3), (236, 214, 190), np.uint8)
    cv2.circle(a, (side // 2 + seed, side // 2), side // 4, (60, 90, 200), -1, cv2.LINE_AA)
    cv2.line(a, (6, 8 + 3 * seed), (side - 8, side - 10), (30, 26, 40), 2, cv2.LINE_AA)
    return cv2.GaussianBlur(a, (0, 0), .9)


def png(a):
    return cv2.imencode(".png", a[..., ::-1])[1].tobytes()


class Page:
    def __init__(self, out):
        self.desk = ui.Desk(out)
        self.server, url = ui.served(self.desk)
        self.port, self.key = self.server.server_address[1], urlsplit(url).query[2:]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def raw(self, way, path, body=None, head=None, key=True):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request(way, path, body, {**({"X-Key": self.key} if key else {}), **(head or {})})
        r = c.getresponse()
        got = r.status, r.read(), dict(r.getheaders())
        c.close()
        return got

    def ask(self, path, q=None):
        code, body, _ = self.raw("GET" if q is None else "POST", path, None if q is None else json.dumps(q))
        return code, json.loads(body)

    def up(self, tab, name, body):
        code, got, _ = self.raw("POST", f"/api/up?tab={tab}&g=g&name={quote(name)}", body)
        return code, json.loads(got)

    def job(self, q, wait=90):
        code, got = self.ask("/api/run", q)
        assert code == 200, got
        return self.end(got["job"], wait)

    def end(self, j, wait=90):
        until = time.monotonic() + wait
        while time.monotonic() < until:
            job = next(x for x in self.ask("/api/state")[1]["jobs"] if x["id"] == j)
            if job["state"] not in ("待機中", "処理中"):
                return job
            time.sleep(.05)
        raise AssertionError(job)


@pytest.fixture
def page(tmp_path):
    p = Page(tmp_path / "保存 先")
    yield p
    p.server.shutdown()
    p.server.server_close()
    p.desk.close()
    assert not p.desk.work.exists()                                        # 送られた写しは残らない


def test_only_this_computer_and_only_with_the_word(page):
    assert page.server.server_address[0] == "127.0.0.1"
    for path in ("/", "/api/state", "/api/state?k=x", "/?k="):
        assert page.raw("GET", path, key=False)[0] == 403
    assert page.raw("POST", "/api/run", "{}", key=False)[0] == 403
    assert page.raw("GET", "/api/state", head={"Host": "bad.example"})[0] == 403               # 名前のすり替え
    assert page.raw("GET", "/api/state", head={"Origin": "http://bad.example"})[0] == 403       # ほかのホームページから
    assert page.raw("GET", "/api/state", head={"X-Key": "合".encode().decode("latin-1")})[0] == 403
    code, body, head = page.raw("GET", f"/?k={page.key}", key=False)
    assert code == 200 and "Zrebytescale" in body.decode() and "{{" not in body.decode()
    assert "default-src 'none'" in head["Content-Security-Policy"] and head["Referrer-Policy"] == "no-referrer"
    assert not re.search(r"(src|href)=.https?:|url\(.?http|@import", body.decode())                            # 外の物を読まない


def test_names_cannot_leave_the_folder(page):
    assert ui.safe("../../etc/passwd.png") == "passwd.png" and ui.safe("C:\\a\\..\\b.png") == "b.png"
    assert ui.safe("CON.png") == "_CON.png" and ui.safe("..") == "絵" and ui.safe("a:b?.png") == "a_b_.png"
    code, got = page.up("finish", "../../../逃げる.png", png(drawn()))
    assert code == 200 and page.desk.work in page.desk.items[got["ids"][0]].path.parents
    assert page.up("finish", "a.exe", b"MZ")[0] == 400
    code, got = page.up("finish", "壊れた.png", b"not a picture")
    assert code == 400 and "読み込めません" in got["error"] and len(page.desk.items) == 1


@pytest.mark.slow
def test_the_same_picture_as_the_command(page, tmp_path):
    a = png(drawn())
    i = page.up("finish", "絵 1.png", a)[1]["ids"][0]
    job = page.job({"tab": "finish", "items": [i], "method": "kirei", "scale": "2"})
    assert job["state"] == "完了", job
    assert [m["name"] for m in job["made"]] == ["絵 1_イラスト補正2倍.png"]
    (tmp_path / "in.png").write_bytes(a)
    assert cli.main(["folder", str(tmp_path / "in.png"), "-o", str(tmp_path / "cli"), "--method", "kirei", "--scale", "2"]) == 0
    see = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), 1)              # noqa: E731
    assert np.array_equal(see(page.desk.out / "絵 1_イラスト補正2倍.png"), see(tmp_path / "cli" / "in.png"))
    assert page.raw("GET", f"/api/made?j={job['id']}&n=0")[1][:4] == b"\x89PNG"
    again = page.job({"tab": "finish", "items": [i], "method": "kirei", "scale": "2"})
    assert again["made"][0]["name"] == "絵 1_イラスト補正2倍_2.png"                # 前の絵を上書きしない


def test_many_at_once_even_with_one_name(page):
    ids = [page.up("finish", n, png(drawn(k)))[1]["ids"][0] for k, n in enumerate(("a.png", "a.png", "b.png"))]
    big = next(page.desk.items[i] for i in ids)
    assert len(ids) == 3 and big.size == (72, 72)
    cv2.imwrite(str(page.desk.work / "a.jpg"), drawn(3)[..., ::-1])
    ids += page.ask("/api/path", {"tab": "finish", "path": str(page.desk.work / "a.jpg")})[1]["ids"]      # a.png と a.jpg も、書く名前は同じ
    job = page.job({"tab": "finish", "items": ids, "method": "auto", "scale": "2"})
    assert job["state"] == "完了" and job["done"] == job["total"] == 4
    assert sorted(m["of"] for m in job["made"]) == sorted(ids) and len({m["name"] for m in job["made"]}) == 4
    assert (page.desk.out / job["into"]).is_dir()


def test_a_part_and_a_wrong_part(page):
    i = page.up("finish", "a.png", png(drawn()))[1]["ids"][0]
    job = page.job({"tab": "finish", "items": [i], "method": "auto", "scale": "3", "box": [-5, 10, 45, 30]})
    a = cv2.imdecode(np.fromfile(page.desk.out / job["made"][0]["name"], np.uint8), 1)
    assert job["box"] == [0, 10, 40, 30] and a.shape[:2] == (90, 120)
    assert page.ask("/api/run", {"tab": "finish", "items": [i], "box": [1, 1, 2, 2]})[0] == 400
    assert page.ask("/api/run", {"tab": "finish", "items": ["i999"]})[0] == 400
    assert page.ask("/api/run", {"tab": "finish", "items": [i], "scale": "-o x"})[0] == 400


@pytest.mark.slow
def test_stacking_and_what_went_wrong(page, tmp_path):
    folder = tmp_path / "連番"
    folder.mkdir()
    for k in range(4):
        (folder / f"s{k}.png").write_bytes(png(np.roll(cv2.resize(drawn(side=144), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), k % 2, 1)))
    ids = page.ask("/api/path", {"tab": "stack", "path": str(folder)})[1]["ids"]
    assert len(ids) == 4
    job = page.job({"tab": "stack", "items": ids, "how": "stack", "scale": 2})
    assert job["state"] == "完了" and job["made"][0]["name"] == "s0_合成2倍.png", job
    bad = page.job({"tab": "stack", "items": ids, "how": "sky", "scale": 2})
    assert bad["state"] == "エラー" and bad["said"] and "Traceback" not in "".join(bad["said"])   # 星が無い：わけを日本語で
    assert "--wide" not in page.desk.jobs[bad["id"]].command
    wide = page.job({"tab": "stack", "items": ids, "how": "sky", "scale": 1, "wide": True})
    assert "--wide" in page.desk.jobs[wide["id"]].command                # 出力範囲：全画像の範囲
    assert page.ask("/api/run", {"tab": "stack", "items": ids[:1]})[0] == 400
    assert page.ask("/api/path", {"tab": "stack", "path": str(tmp_path / "無い")})[0] == 400
    assert all((folder / f"s{k}.png").exists() for k in range(4))


def test_stop(page, monkeypatch):
    i = page.up("finish", "a.png", png(drawn()))[1]["ids"][0]
    go = {"tab": "finish", "items": [i], "method": "kukkiri", "scale": "8"}
    one, two = page.ask("/api/run", go)[1]["job"], page.ask("/api/run", go)[1]["job"]
    until = time.monotonic() + 20
    while page.desk.jobs[one].process is None and time.monotonic() < until:
        time.sleep(.02)
    page.ask("/api/stop", {"job": two})
    page.ask("/api/stop", {"job": one})
    assert page.end(one, 15)["state"] == page.end(two, 15)["state"] == "中止"
    assert page.desk.jobs[one].process.wait(10) != 0 and not page.desk.out.exists()                   # 書きかけを残さない


def test_a_film(page, tmp_path):
    folder = tmp_path / "動画"
    folder.mkdir()
    back = np.uint8(120 + 20 * np.sin(np.arange(160) / 9)[None, :, None] * np.ones((90, 1, 3)))
    for k in range(8):
        a = back.copy()
        cv2.rectangle(a, (4 + 12 * k, 40), (36 + 12 * k, 64), (200, 60, 50), -1)
        (folder / f"f{k:02d}.png").write_bytes(png(a))
    i = page.ask("/api/path", {"tab": "camera", "path": str(folder)})[1]["ids"][0]
    item = page.ask("/api/state")[1]["items"][0]
    assert (item["many"], item["w"], item["h"]) == (8, 160, 90)
    see = lambda n: cv2.imdecode(np.frombuffer(page.raw("GET", f"/api/frame?i={i}&n={n}")[1], np.uint8), 1)[..., ::-1]      # noqa: E731
    assert abs(int(see(5)[50, 80, 0]) - 200) < 3 and see(5).shape == (90, 160, 3)
    x, y, w, h = page.ask(f"/api/movers?i={i}&n=4")[1]["boxes"][0]
    assert abs(x + w / 2 - 68) < 8 and abs(y + h / 2 - 52) < 6
    assert page.ask("/api/run", {"tab": "finish", "items": [i]})[0] == 400


def test_a_car_split_in_two_is_one_box():
    assert ui.joined([[56, 91, 126, 69], [70, 55, 35, 28], [135, 53, 33, 14]]) == [[56, 53, 126, 107]]
    apart = [[10, 10, 60, 40], [100, 12, 60, 30], [10, 80, 50, 40]]                                    # 横に並ぶ車、離れた車は別
    assert sorted(ui.joined(apart)) == sorted(apart)


def test_the_way_out(page):
    assert page.ask("/api/out", {"path": "ここ"})[0] == 400
    to = page.desk.work.parent / (page.desk.work.name + "_out")
    try:
        assert page.ask("/api/out", {"path": f'"{to}"'})[1]["out"] == str(to)
    finally:
        to.rmdir()
    assert sys.executable and Path(ui.__file__).with_name("ui.html").exists()


def test_copies_left_by_a_closed_window_are_swept(page, tmp_path):
    for name, port in (("dead", 1), ("alive", page.port)):
        (tmp_path / (ui.HEAD + name)).mkdir()
        (tmp_path / (ui.HEAD + name) / "port").write_text(str(port))
    (tmp_path / (ui.HEAD + "unknown")).mkdir()
    (tmp_path / "ほかの物").mkdir()
    ui.sweep(tmp_path)
    assert {f.name for f in tmp_path.iterdir()} >= {ui.HEAD + "alive", ui.HEAD + "unknown", "ほかの物"} and not (tmp_path / (ui.HEAD + "dead")).exists()


def test_names_and_words_for_work(page):
    room = page.desk.work / "r"
    room.mkdir()
    for n in ("車.png", "車_1コマ.png", "車_描き直し_見やすい版.png", "車_合わない所.png"):
        (room / n).write_bytes(b"x")
    page.desk.out.mkdir(parents=True)
    (page.desk.out / "車.png").write_bytes(b"old")
    job = ui.Job("j", "camera", ["i1"], "車.png", ["camera"], room)
    page.desk._keep(job, sorted(room.iterdir()))
    assert {m[0] for m in job.made} == {"車_2.png", "車_2_処理前.png", "車_2_視認性強調_描き直し.png", "車_2_不一致マップ.png"}
    assert (page.desk.out / "車.png").read_bytes() == b"old"
    assert ui.formal("  もう一度ぼかして、元のコマと合った所：88.3 %　合わない所の地図 → a.png") == "元データとの整合率：88.3 %"
    assert ui.formal("車.png　枠 1,2,30,40　40 コマから　レンズのぼけ 0.6 px　雑音 3.4") == "対象範囲：1,2,30,40　使用フレーム：40　推定ぼけ量：0.6 px　ノイズ量：3.4"


def test_a_picture_enlarged_here_is_known_again(page, tmp_path):
    i = page.up("finish", "a.png", png(drawn()))[1]["ids"][0]
    job = page.job({"tab": "finish", "items": [i], "method": "auto", "scale": "2"})
    j = page.up("finish", "写し.png", (page.desk.out / job["made"][0]["name"]).read_bytes())[1]["ids"][0]      # 画面へ落とすと、場所は分からない。絵の中の印で分かる
    assert {q["id"]: q["grown"] for q in page.ask("/api/state")[1]["items"]} == {i: False, j: True}
    twice = page.job({"tab": "finish", "items": [i, j], "method": "auto", "scale": "2"})
    assert twice["state"] == "完了"
    assert ui.formal("もう大きくしてある絵が 1 枚ありました。元の絵から一度に大きくする方が、きれいです").startswith("拡大済みの画像が含まれています")


def test_one_broken_picture_does_not_stop_the_rest(page, tmp_path):
    folder = tmp_path / "まとめ"
    folder.mkdir()
    for name, body in (("a.png", png(drawn())), ("b.png", b"broken"), ("c.png", png(drawn(1)))):
        (folder / name).write_bytes(body)
    missed = []
    got = page.desk.add("finish", folder, missed)
    assert [page.desk.item(i).name for i in got] == ["a.png", "c.png"]
    assert missed == ["b.png：ファイルを読み込めません。壊れているか、対応していない形式です"]      # 場所や、英語の文は出さない
    with pytest.raises(ui.UiError, match="b.png"):
        page.desk.add("finish", folder / "b.png")


def test_what_is_too_big_is_refused_before_it_is_taken(page, monkeypatch):
    monkeypatch.setattr(ui, "BIG", 1000)
    code, got = page.up("finish", "大.png", b"x" * 2000)
    assert code == 400 and "上限" in got["error"] and not list((page.desk.work / "up").rglob("*.png"))
    assert page.up("finish", "空.png", b"")[0] == 400
    monkeypatch.setattr(ui, "SPARE", 1 << 60)
    code, got = page.up("stack", "a.fits", b"x" * 2000)
    assert code == 400 and "空き容量" in got["error"]


@pytest.mark.parametrize("many", (1, 2))
def test_a_job_that_ends_badly_is_not_called_done(page, monkeypatch, many):
    """途中で落ちた仕事：1 枚なら、書きかけを残さずエラー。まとめてなら、できた絵だけを残して、そう言う"""
    ids = [page.up("finish", f"{k}.png", png(drawn(k)))[1]["ids"][0] for k in range(many)]
    was = ui.subprocess.Popen
    code = "import sys, pathlib; d = pathlib.Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True); (d / '0.png').write_bytes(b'x'); print('folder: だめでした'); sys.exit(1)"
    monkeypatch.setattr(ui.subprocess, "Popen", lambda a, **k: was([sys.executable, "-c", code, str(Path(a[-1]).with_suffix(""))], **k))
    job = page.job({"tab": "finish", "items": ids, "method": "auto", "scale": "2"})
    assert (job["state"], len(job["made"])) == (("エラー", 0) if many == 1 else ("一部完了", 1)), job
    assert any("だめでした" in t for t in job["said"])


def test_no_command_words_reach_the_screen():
    """命令の側の言い方（オプションの名前・枠・コマ・絵）を、画面に出さない"""
    from zrebytescale import camrun
    shown = [ui.formal(t) for t in (
        "camera: 動く物が見つかりません。--box 左,上,幅,高さ で、物の場所を教えてください",
        "camera: 動く物は見つかりましたが、どれも追えませんでした：同じ物を写したコマが 4 コマありません",
        "camera: 物を追えたコマが 4 コマありません（枠を物に合わせるか、見本のコマを変えてください）",
        "camera: 枠が画面（160×90）からはみ出ているか、小さすぎます（12 px 以上）", "camera: 4 コマ以上いります",
        "sky: 星が 3 つ以上見つかりません（月や惑星の動画には、moon を使ってください）", "sky: 基準の写真（2 枚目）に、星が 3 つ以上見つかりません",
        "sky: つないだ空が大きすぎて、メモリに入りません（元の画素で 9000×9000）。--scale を小さくするか、写真を減らしてください",
        "moon: 8 コマ以上いります（何百コマもあると、よく戻ります）", "moon: 同じ物が写ったコマが、8 コマありません", "stack: 重ねるには、絵が 2 枚以上要ります（1 枚なら folder を使ってください）",
        "渡された、はっきりした絵とは、同じ物と確かめられなかったので、何も借りていません",
        *camrun.tell({"out": "a.png", "clear": "b.png", "off": "c.png", "box": (1, 2, 3, 4), "used": 9, "blur": .5, "noise": 2., "still": True, "worth": 1., "solid": .5, "fits": .9}, 4))]
    for t in filter(None, shown):
        t = t.split(": ", 1)[-1]
        assert not any(w in t for w in ("--", "コマ", "枠", "絵", "moon", "folder")), t


def test_a_photo_marked_sideways_is_measured_upright(page, tmp_path):
    """横向きの印のある写真：画面の大きさも、囲んだ所も、起こした後の絵で数える"""
    import io

    from PIL import Image
    flat = np.uint8(np.dstack([np.tile(np.linspace(0, 255, 120), (80, 1))] * 3))          # 左が暗く、右が明るい → 起こすと、上が暗く、下が明るい
    e, out = Image.Exif(), io.BytesIO()
    e[274] = 6
    Image.fromarray(flat).save(out, "JPEG", exif=e, quality=95)
    i = page.up("finish", "写真.jpg", out.getvalue())[1]["ids"][0]
    i = next(q for q in page.ask("/api/state")[1]["items"] if q["id"] == i)
    assert (i["w"], i["h"]) == (80, 120)
    job = page.job({"tab": "finish", "items": [i["id"]], "method": "auto", "scale": "1", "box": [10, 90, 40, 30], "text": ""})
    assert job["state"] == "完了", job
    got = cv2.imdecode(np.fromfile(next(page.desk.out.rglob("*切り抜き*.png")), np.uint8), cv2.IMREAD_COLOR)
    assert got.shape[:2] == (30, 40) and got.mean() > 180


def test_the_mode_chosen_is_used_beside_the_mended_letters(page):
    i, j = (page.up("finish", n, png(drawn(s)))[1]["ids"][0] for n, s in (("絵.png", 0), ("清書.png", 1)))
    asked = {"tab": "finish", "items": [i], "method": "kukkiri", "strength": 40, "bokeh": True, "box": [4, 4, 40, 20], "text": "A", "clear": [j]}
    told = {}
    for much in ("2", "1"):
        n = page.ask("/api/run", {**asked, "scale": much})[1]["job"]
        told[much] = page.desk.jobs[n].command
        page.ask("/api/stop", {"job": n})
        page.end(n)
    at = told["2"].index("--method")
    assert told["2"][at:at + 7] == ["--method", "kukkiri", "--strength", "40", "--bokeh", "残す", "--from"]
    assert "--method" not in told["1"] and "--from" not in told["1"]             # 等倍では、字のほかは変えない
    p = argparse.ArgumentParser()
    retype.arguments(p)
    assert p.parse_args(told["2"][1:]).strength == 40


def test_the_map_of_origins_comes_with_each_picture(page):
    a, b = (page.up("finish", n, png(drawn(s)))[1]["ids"][0] for n, s in (("a.png", 0), ("b.png", 2)))
    asked = {"tab": "finish", "method": "kirei", "scale": "2", "map": True}
    one, many = page.job({**asked, "items": [a]}), page.job({**asked, "items": [a, b]})
    for job, items in ((one, [a]), (many, [a, b])):
        assert job["state"] == "完了", job
        assert not any("由来" in t for t in job["said"])
        for i in items:
            pic, at = (next(m for m in job["made"] if m["of"] == i and bool(m["map"]) == on) for on in (False, True))
            assert abs(sum(at["map"].values()) - 1) < .01 and at["map"]["推定で補った"] > 0
    assert sorted(m["name"] for m in one["made"]) == ["a_イラスト補正2倍.png", "a_イラスト補正2倍_由来マップ.png"]
    assert len(list(page.desk.out.glob("*/由来マップ/*.png"))) == 2
    job = page.job({**asked, "items": [a], "box": [10, 10, 40, 30]})
    assert [bool(m["map"]) for m in job["made"]] == [False, True] and job["made"][1]["name"].endswith("_由来マップ.png")


@pytest.mark.parametrize("scale", ("1", "2"))
def test_the_map_tells_the_letters_that_were_typed_in(page, scale):
    a = np.full((60, 120, 3), 250, np.uint8)
    cv2.putText(a, "HELLO", (12, 38), cv2.FONT_HERSHEY_SIMPLEX, .8, (20, 20, 30), 2, cv2.LINE_AA)
    i = page.up("finish", "字.png", png(cv2.GaussianBlur(a, (0, 0), 1.)))[1]["ids"][0]
    job = page.job({"tab": "finish", "method": "kirei", "scale": scale, "map": True, "items": [i], "box": [8, 14, 96, 32], "text": "HELLO"})
    assert job["state"] == "完了" and [bool(m["map"]) for m in job["made"]] == [False, True], job
    assert .02 < job["made"][1]["map"]["教わって描いた"] < .6


def test_differences_are_mended_when_asked(page):
    a, b = (page.up("finish", n, png(drawn(s)))[1]["ids"][0] for n, s in (("a.png", 0), ("b.png", 2)))
    for more in ({"items": [a, b]}, {"items": [a], "box": [10, 10, 40, 30]}, {"items": [a], "box": [10, 10, 40, 30], "text": "あ"}):
        job = page.job({"tab": "finish", "method": "kirei", "scale": "2", "fit": True, "unshake": True, **more})
        assert job["state"] == "完了", job
        assert all((n in page.desk.jobs[job["id"]].command) == ("text" not in more) for n in ("--fit", "--unshake"))


def test_the_shake_can_be_set_by_hand_while_looking(page):
    a = np.full((300, 420, 3), 225, np.uint8)
    for x, y in ((300, 200), (316, 210), (330, 196)):                                                       # 細かい物は、右下にだけある
        cv2.circle(a, (x, y), 5, (40, 60, 150), 2, cv2.LINE_AA)
    a = cv2.filter2D(a, -1, np.full((1, 5), .2, np.float32))
    i = page.up("finish", "ぶれ.png", png(a))[1]["ids"][0]
    at = page.ask(f"/api/busiest?i={i}")[1]
    assert abs(at["x"] - 315) < 40 and abs(at["y"] - 202) < 40

    def tuned(v, box=(250, 150, 120, 100), i=i):
        code, body, head = page.raw("GET", "/api/tuned?" + "&".join(f"{k}={n}" for k, n in zip("xywh", box)) + f"&i={i}&v={quote(v)}")
        return code, cv2.imdecode(np.frombuffer(body, np.uint8), 1)[..., ::-1] if code == 200 else json.loads(body)["error"]

    code, near = tuned("5,0,2")
    assert code == 200 and near.shape == (100, 120, 3)
    from zrebytescale.shake import unshaken
    whole = unshaken(a, hand="5,0,2")[0][150:250, 250:370]
    assert np.abs(np.int16(whole) - near).mean() < 1 < np.abs(np.int16(a[150:250, 250:370]) - near).mean()           # 試しに見せる絵は、実行した時と同じ
    assert tuned("5,0,2", (-50, -50, 9000, 9000))[1].shape == (300, 420, 3)                                      # はみ出した所は、絵の中だけ
    assert tuned("500,0")[0] == 400 and "長さ,向き" in tuned("500,0")[1]
    b = page.up("finish", "透明.png", png(drawn()))[1]["ids"][0]
    for more in ({}, {"box": [250, 150, 100, 100]}):
        job = page.job({"tab": "finish", "method": "kirei", "scale": "1", "items": [i], "shake": "5,0,2", "unshake": True, **more})
        assert job["state"] == "完了" and "--shake=5,0,2" in page.desk.jobs[job["id"]].command and "--unshake" not in page.desk.jobs[job["id"]].command, job
    assert "1 件ずつ" in page.ask("/api/run", {"tab": "finish", "method": "kirei", "scale": "1", "items": [i, b], "shake": "5,0,2"})[1]["error"]
    assert page.ask("/api/run", {"tab": "finish", "method": "kirei", "scale": "1", "items": [i], "shake": "5;rm"})[0] == 400


def test_a_large_view_is_tried_at_a_smaller_size(page, monkeypatch):
    monkeypatch.setattr(ui, "TRIED", 5000)
    i = page.up("finish", "a.png", png(drawn(side=200)))[1]["ids"][0]
    body = page.raw("GET", f"/api/tuned?i={i}&x=0&y=0&w=200&h=200&v=4,0")[1]
    assert 50 < cv2.imdecode(np.frombuffer(body, np.uint8), 1).shape[0] < 80
