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


def test_closer_to_the_truth_than_one_frame():
    s, m = film(), done()
    t = truth(s)
    assert m.picture.shape == t.shape == m.single.shape
    assert len(m.used) == 16 and not m.told["still"] and not m.told["curved"]
    assert far(m.picture, t) < .9 * far(m.single, t)
    assert T.read(m.picture, s.box[:2], K, s)[1] >= T.read(m.single, s.box[:2], K, s)[1]
    assert .8 <= m.worth < 2                                             # レンズのぼけ .6 px では、8 倍にしても 1〜2 倍分しか写っていない


def test_tracking_is_finer_than_a_pixel():
    s, m = film(), done()
    x, y, w, h = s.box
    for i, way in zip(m.used, m.ways):
        p = np.float64([[x + w * a, y + h * b, 1] for a in (.25, .75) for b in (.3, .8)])
        q = p @ (s.place[i] @ np.linalg.inv(s.place[s.at])).T
        assert np.abs(np.stack(way(*q[:, :2].T), 1) - p[:, :2]).max() < .3


def test_a_thing_that_stands_still_gains_no_detail():
    m = done(True)
    assert m.told["still"] and m.worth <= 1 and m.hold >= C.GENTLE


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


def test_finds_the_thing_that_moves():
    s = film()
    boxes = C.movers(getter(s.frames), len(s.frames), s.at)
    x, y, w, h = s.box
    a, b, c, d = boxes[0]
    over = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
    assert over > .5 * (w * h + c * d - over)
    assert C.movers(getter(np.repeat(s.frames[:1], 6, 0)), 6, 3) == []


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
    assert (tmp_path / "o_1コマ.png").exists()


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
