"""監視カメラのような粗い動画：答えの分かる自作の動画で確かめる"""
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import street as T  # noqa: E402

from zrebytescale import camera as C  # noqa: E402
from zrebytescale import seeing  # noqa: E402
from zrebytescale.cli import main  # noqa: E402

K = 2


@lru_cache
def film(still=False):
    return T.film(many=16, tall=3.5, crf=None, open_=0., **(dict(speed=(0., 0.), grow=0.) if still else {}))


def getter(frames):
    return lambda i: frames[i] if 0 <= i < len(frames) else None


@lru_cache
def done(still=False):
    s = film(still)
    return C.enlarge(getter(s.frames), s.at, s.box, K)


def truth(s):
    x, y, w, h = s.box
    f = T.FINE
    return np.float32(cv2.resize(s.truth[y * f:(y + h) * f, x * f:(x + w) * f], (w * K, h * K), interpolation=cv2.INTER_AREA))


def far(a, b):
    return float(np.sqrt(np.mean((a - b)[4:-4, 4:-4] ** 2)))


@pytest.mark.slow
def test_closer_to_the_truth_than_one_frame():
    s, m = film(), done()
    t = truth(s)
    assert m.picture.shape == t.shape == m.single.shape
    assert len(m.used) == 16 and not m.told["still"] and not m.told["curved"]
    assert far(m.picture, t) < .9 * far(m.single, t)
    assert T.read(m.picture, s.box[:2], K, s)[1] >= T.read(m.single, s.box[:2], K, s)[1]
    assert .8 <= m.worth < 2                                             # レンズのぼけ .6 px では、8 倍にしても 1〜2 倍分しか写っていない


@pytest.mark.slow
def test_tracking_is_finer_than_a_pixel():
    s, m = film(), done()
    x, y, w, h = s.box
    for i, way in zip(m.used, m.ways):
        p = np.float64([[x + w * a, y + h * b, 1] for a in (.25, .75) for b in (.3, .8)])
        q = p @ (s.place[i] @ np.linalg.inv(s.place[s.at])).T
        assert np.abs(np.stack(way(*q[:, :2].T), 1) - p[:, :2]).max() < .3


@pytest.mark.slow
def test_a_thing_that_stands_still_gains_no_detail():
    m = done(True)
    assert m.told["still"] and m.worth <= 1 and m.hold >= C.GENTLE


@pytest.mark.slow
def test_what_changed_its_shape_stays_as_in_the_chosen_frame():
    s = film()
    f = s.frames.copy()
    x, y, w, h = T.PLATE
    for i in range(len(f)):                                              # 見本のコマでだけ、番号の板が黒い
        if i == s.at:
            q = np.float32((np.float64([[x, y, 1], [x + w, y, 1], [x + w, y + h, 1], [x, y + h, 1]]) @ s.place[i].T)[:, :2])
            cv2.fillPoly(f[i], [np.int32(np.rint(q))], (20, 20, 20))
    m = C.enlarge(getter(f), s.at, s.box, K)
    mid = (s.place[s.at] @ (x + w / 2, y + h / 2, 1))[:2] - s.box[:2]
    a, b = np.int64(mid * K)
    assert m.picture[b - 2:b + 3, a - 6:a + 7].mean() < 60 and m.sure[b, a] < .5
    assert (m.sure > .5).mean() > .4


def plain_car(shade):
    """灰色の道を走る、明るさが道と同じ赤い車。shade：コマの番号 → 明るさの倍率"""
    road, red = 110., np.float32([110 + 90 / .299 * .3, 0, 0])
    red[1] = red[2] = (110 - .299 * red[0]) / .701
    rng, out = np.random.default_rng(0), []
    grain = cv2.GaussianBlur(np.float32(rng.normal(0, 60, (100 * 4, 160 * 4))), (0, 0), 6)
    for i in range(17):
        a = np.dstack([road + grain] * 3).astype(np.float32)
        x, y = int(60 * 4 + (i - 8) * 5), int(36 * 4 + (i - 8) * 2)
        a[y:y + 100, x:x + 140] = red * shade(i)
        a[y + 30:y + 50, x + 20:x + 120] = 60 * shade(i)
        a = cv2.resize(cv2.GaussianBlur(a, (0, 0), 2.4), (160, 100), interpolation=cv2.INTER_AREA)
        out.append(np.uint8(np.clip(np.rint(a + rng.normal(0, 2, a.shape)), 0, 255)))
    return np.stack(out), (55, 31, 45, 35), red


@pytest.mark.slow
def test_a_red_car_as_bright_as_the_road_does_not_turn_into_road():
    f, box, red = plain_car(lambda i: 1.)
    m = C.enlarge(getter(f), 8, box, K)
    assert np.abs(m.picture[20 * K:27 * K, 10 * K:34 * K].mean((0, 1)) - red).max() < 12
    x, y = m.ways[-1](60 + 5 / 4 * (m.used[-1] - 8), 36 + 2 / 4 * (m.used[-1] - 8))
    assert len(m.used) >= 15 and abs(x - 60) < .3 and abs(y - 36) < .3    # 道ではなく、車を追っている


def passing(n=41, at=12):
    """模様のはっきりした道を、1 コマに 8 px ずつ進んで、途中で画面から出て行く車"""
    rng, out = np.random.default_rng(1), []
    road = np.float32(np.kron(rng.integers(20, 240, (20, 32)), np.ones((20, 20))))
    for i in range(n):
        a = np.dstack([road] * 3)
        x, y = 200 + (i - at) * 32, 120 + (i - at) * 8
        for v, (l, t, w, h) in ((150, (0, 0, 144, 100)), (110, (30, 20, 60, 60)), (165, (100, 30, 30, 40))):
            a[max(y + t, 0):max(y + t + h, 0), max(x + l, 0):max(x + l + w, 0)] = v
        a = cv2.resize(cv2.GaussianBlur(a, (0, 0), 2.4), (160, 100), interpolation=cv2.INTER_AREA)
        out.append(np.uint8(np.clip(np.rint(a + rng.normal(0, 2, a.shape)), 0, 255)))
    return np.stack(out), at, (46, 26, 44, 33)


def test_the_road_is_not_mistaken_for_the_car_after_it_has_gone():
    f, at, box = passing()
    got = C.follow(getter(f), at, box, 30)
    x, y, w, h = box
    mid = np.float64([x + w / 2, y + h / 2])
    assert {at - 6, at - 3, at + 5, at + 9} <= set(got)                 # 車が写っているコマは、使う
    for i, (way, *_) in got.items():
        true = mid + np.float64([8, 2]) * (i - at)
        if 5 < true[0] < 155:
            assert np.hypot(*(np.linalg.solve(way.N[:, :2], mid - way.N[:, 2]) - true)) < 1.
        else:
            assert abs(true[0] - 80) < 80 + w / 2                       # まるごと出て行ったあとのコマは、使わない


@pytest.mark.slow
def test_a_car_going_into_the_shade_keeps_the_brightness_of_the_chosen_frame():
    f, box, red = plain_car(lambda i: 1.12 - .015 * i)
    m = C.enlarge(getter(f), 8, box, K)
    inside = np.s_[20 * K:27 * K, 10 * K:34 * K]
    assert np.abs(m.picture[inside].mean((0, 1)) - m.single[inside].mean((0, 1))).max() < 2


@pytest.mark.slow
def test_blurring_again_finds_a_planted_dot(monkeypatch):
    s, was = film(), C.Job.colour
    x, y = np.array(s.box[2:]) * K // 2 + C.ROOM * K

    def fake(self, L, seen, hold, start, which=None):
        out = was(self, L, seen, hold, start, which)
        if which is None:                                                # 仕上げの絵にだけ、写っていない点を足す
            v, u = np.mgrid[:out.shape[0], :out.shape[1]]
            out = out + np.float32(120 * np.exp(-((u - x) ** 2 + (v - y) ** 2) / (2 * (1.2 * K) ** 2)))[..., None] * np.float32([1, 0, 0])
        return out
    clean = done()
    assert C.proof.share(clean.off_map) > .97
    monkeypatch.setattr(C.Job, "colour", fake)
    m = C.enlarge(getter(s.frames), s.at, s.box, K)
    b, a = np.array(s.box[2:])[::-1] * K // 2
    w = np.s_[b - 2:b + 3, a - 2:a + 3]
    assert m.off_map[w].max() > 1 and m.sure[b, a] < .1                  # 見つけて、1 コマに戻す
    assert np.abs((m.picture - clean.picture)[w].mean()) < 4


def test_back_is_the_exact_turn_of_go():
    r = np.random.default_rng(0)
    ways = [C.Way(np.float64([[1, .02, .3], [-.02, 1, .6]])), C.Way(np.float64([[1.2, 0, -3.3], [0, 1.2, -2.1]]), np.float64([[.2, 0, .1], [0, .3, 0]]), (12, 9), 12.)]
    spans = C._spans(ways, (4, 4, 16, 14), (30, 30))
    L = C.Lens(ways, spans, 3, (-2, -2), ((14 + 12) * 3, (16 + 12) * 3), .6)
    x = np.float32(r.normal(0, 1, (*L.size, 1)))
    y = np.float32(r.normal(0, 1, (sum(L.long), 1)))
    a, b = float((L.go(x) * y).sum()), float((x * L.back(y)).sum())
    assert abs(a - b) < 1e-3 * np.linalg.norm(L.go(x)) * np.linalg.norm(y)
    assert np.allclose(L.go(np.ones_like(x)), 1, atol=1e-3)


@pytest.mark.slow
def test_finds_the_thing_that_moves():
    s = film()
    boxes = C.movers(getter(s.frames), len(s.frames), s.at)
    x, y, w, h = s.box
    a, b, c, d = boxes[0]
    over = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
    assert over > .5 * (w * h + c * d - over)
    assert C.movers(getter(np.repeat(s.frames[:1], 6, 0)), 6, 3) == []


def blurred_sign(up=1.):
    """右半分に大きな四角、左上に字。4 倍に直した絵のように、少しにじんでいる"""
    a = np.full((240, 320, 3), 150, np.uint8)
    cv2.rectangle(a, (180, 60), (290, 190), (60, 70, 90), -1)
    cv2.putText(a, "8036", (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 30), 5, cv2.LINE_AA)
    return cv2.GaussianBlur(np.float32(a), (0, 0), 3.5) * up


def test_the_easy_to_see_picture_has_firmer_edges_but_leaves_the_letters():
    a = blurred_sign()
    b = seeing.easier(a, 4)
    steep = lambda q: np.abs(np.diff(q[90:160, 160:200, 1], axis=1)).max(1).mean()                # noqa: E731
    assert steep(b) > 1.4 * steep(a)
    assert np.abs(b - a)[30:72, 20:116].mean() < 2                       # 字の形は、直した絵のまま
    flat = np.s_[205:235, 20:140]
    assert np.abs(b - a)[flat].max() < 3                                 # 昼の絵の明るさは変えない


def test_only_a_dark_picture_is_lifted():
    dark = blurred_sign(.2)
    b = seeing.easier(dark, 4)
    assert 1.4 * dark.mean() < b.mean() < 4 * dark.mean() and b.max() < 255


@pytest.mark.slow
def test_command(tmp_path, capsys):
    s = film()
    (tmp_path / "d").mkdir()
    for i, a in enumerate(s.frames):
        cv2.imwrite(str(tmp_path / "d" / f"{i}.png"), a[..., ::-1])
    box = ",".join(map(str, s.box))
    assert main(["camera", str(tmp_path / "d"), "-o", str(tmp_path / "o.png"), "--at", str(s.at), "--box", box, "--scale", str(K)]) == 0
    said = capsys.readouterr().out
    assert "16 コマから" in said and "倍まで" in said and "元のコマと合った所" in said
    assert np.abs(np.float32(cv2.imread(str(tmp_path / "o.png")))[..., ::-1] - done().picture).max() < 1
    assert (tmp_path / "o_1コマ.png").exists() and (tmp_path / "o_描き直し_見やすい版.png").exists()


@pytest.mark.slow
def test_plain_words_when_it_cannot(tmp_path, capsys):
    s = film()
    w = cv2.VideoWriter(str(tmp_path / "a.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 10, (320, 180))
    for a in np.repeat(s.frames[:1], 6, 0):
        w.write(a[..., ::-1])
    w.release()
    for more, word in ((["--at", "9s"], "--at のコマがありません"), (["--at", ".3s"], "動く物が見つかりません"), (["--box", "300,100,60,60"], "はみ出て"), (["--at", "x"], "コマの番号")):
        assert main(["camera", str(tmp_path / "a.avi"), "-o", str(tmp_path / "o.png"), *more]) == 2
        assert word in capsys.readouterr().out
    assert main(["camera", str(tmp_path / "なし.mp4"), "-o", str(tmp_path / "o.png")]) == 2
    with pytest.raises(C.CameraError):
        C.enlarge(getter(s.frames), s.at, s.box, 9)


def test_the_source_is_never_written_over(tmp_path, capsys):
    (tmp_path / "d").mkdir()
    for n in ("a.png", "b.png", "a_2.png", "a_3_1コマ.png"):
        cv2.imwrite(str(tmp_path / "d" / n), np.zeros((40, 40, 3), np.uint8)) if n.isascii() else (tmp_path / "d" / n).write_bytes((tmp_path / "d" / "a.png").read_bytes())
    was = {p: p.read_bytes() for p in (tmp_path / "d").iterdir()}
    for out in ("a.png", "新しい.png", "../d/b.png"):
        assert main(["camera", str(tmp_path / "d"), "-o", str(tmp_path / "d" / out)]) == 2
        assert "-o" in capsys.readouterr().out
    one = [str(p) for p in was]                                            # 絵を 1 枚ずつ渡した時：となりに書く絵や、2 個目・3 個目の物の絵とも、ぶつからない
    assert main(["camera", *one, "-o", str(tmp_path / "d" / "a.png")]) == 2 and "同じです" in capsys.readouterr().out
    assert {p: p.read_bytes() for p in (tmp_path / "d").iterdir()} == was
