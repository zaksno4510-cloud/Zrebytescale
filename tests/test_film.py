"""連番（film）：止まっている所は 1 画素も揺れず、動いた所だけが描き変わる。素材は、ここで描いた物だけ。"""
import json

import cv2
import numpy as np
import pytest
from PIL import Image

from zrebytescale import film as F
from zrebytescale.draw import enlargefolder as EF
from zrebytescale.draw.enlargefolder import one

U = 8                                                    # 答えの絵を描く細かさ（入力の 1 px の何倍か）
OUT = dict(borderMode=cv2.BORDER_REFLECT_101, flags=cv2.INTER_CUBIC)


def scene(side=96, mouth=0, hue=0):
    """U 倍の細かさの、顔らしい物（RGB）。mouth：口の開き。hue：0 以外なら、まるで違う絵"""
    n = side * U
    a = np.full((n, n, 3), (150, 200, 232) if not hue else (70, 50, 40), np.uint8)
    p = lambda *q: tuple(int(v * n) for v in q)                                                      # noqa: E731
    if hue:
        for i in range(5):
            cv2.rectangle(a, p(.08 + .18 * i, .1 + .1 * (i % 3)), p(.2 + .18 * i, .95), (230, 40 * i, 90), -1)
            cv2.rectangle(a, p(.08 + .18 * i, .1 + .1 * (i % 3)), p(.2 + .18 * i, .95), (20, 20, 30), int(1.2 * U), cv2.LINE_AA)
        return a
    cv2.ellipse(a, p(.5, .55), p(.3, .36), 0, 0, 360, (250, 222, 205), -1, cv2.LINE_AA)
    cv2.ellipse(a, p(.5, .55), p(.3, .36), 0, 0, 360, (60, 34, 40), int(1.3 * U), cv2.LINE_AA)
    for i, t in enumerate(np.linspace(-.24, .24, 9)):
        cv2.line(a, p(.5 + t, .2), p(.5 + 1.3 * t, .42), (90, 50, 40), int((.8 + .1 * (i % 3)) * U), cv2.LINE_AA)
    for x in (.39, .61):
        cv2.ellipse(a, p(x, .55), p(.05, .07), 0, 0, 360, (70, 90, 190), -1, cv2.LINE_AA)
    cv2.ellipse(a, p(.5, .78), p(.06, .012 + .035 * mouth), 0, 0, 360, (170, 60, 70), -1, cv2.LINE_AA)
    return a


def shifted(big, dx, dy):
    """入力の px で (dx, dy) だけ動かした絵"""
    return cv2.warpAffine(np.float32(big), np.float32([[1, 0, dx * U], [0, 1, dy * U]]), big.shape[1::-1], **OUT)


def small(big, m=U):
    return cv2.resize(np.float32(big), None, fx=1 / m, fy=1 / m, interpolation=cv2.INTER_AREA)


def shot(big, noise=1.5, seed=0, blur=.8):
    """縮めた、すこしぼけて雑音の乗ったコマ（uint8 RGB）"""
    a = small(cv2.GaussianBlur(np.float32(big), (0, 0), blur * U))
    return np.uint8(np.clip(np.rint(a + np.random.default_rng(seed).normal(0, noise, a.shape)), 0, 255))


def jpeg(a, q):
    return cv2.imdecode(cv2.imencode(".jpg", a[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)[..., ::-1].copy()


def made(frames, k=2, method="auto", **how):
    got = list(F.enlarge(iter(frames), k, method, jobs=2, **how))
    return [np.asarray(a) for a, _ in got], [t for _, t in got]


def off(a, b):
    return np.abs(np.float32(a[..., :3]) - np.float32(b[..., :3])).max(2)


@pytest.fixture(scope="module")
def face():
    return scene()


@pytest.mark.slow
@pytest.mark.parametrize("method, less", (("auto", .95), ("kirei", .7)))
def test_what_stands_still_does_not_move_at_all(face, method, less):
    frames = [shot(face, seed=i) for i in range(6)]
    out, told = made(frames, method=method)
    assert all((a == out[0]).all() for a in out[1:])
    assert [t["drawn"] for t in told] == [1, 0, 0, 0, 0, 0]
    alone = [one(np.dstack([p, np.full(p.shape[:2], 255, np.uint8)]), 2, method)[0] for p in frames[:2]]
    assert off(alone[0], alone[1]).max() > 8                                     # 1 枚ずつ別々に直すと、揺れる
    truth = small(face, U // 2)
    flat = cv2.dilate(truth, np.ones((9, 9))).max(2) - cv2.erode(truth, np.ones((9, 9))).max(2) < 2
    assert off(out[0], truth)[flat].mean() < less * off(alone[0], truth)[flat].mean()                        # 続くコマの平均なので、答えにも近い


@pytest.fixture(scope="module")
def talking():
    """(口を閉じた顔, 開いた顔)。口は、絵のうちの小さな所"""
    return scene(168), scene(168, mouth=1)


@pytest.mark.slow
def test_only_the_mouth_is_drawn_again(talking):
    frames = [shot(talking[i > 2], seed=i) for i in range(6)]
    out, told = made(frames)
    assert [t["drawn"] > 0 for t in told] == [True, False, False, True, False, False]
    assert told[3]["drawn"] < .5 and {t["cut"] for t in told} == {0}
    change = off(*(small(q, U // 2) for q in talking))
    moved = cv2.dilate(np.uint8(change > 2), np.ones((89, 89))) > 0
    assert moved.mean() < .3 and (out[2] == out[3])[~moved].all()                # 口から離れた所は、1 画素も変わらない
    alone = one(np.dstack([frames[4], np.full(frames[4].shape[:2], 255, np.uint8)]), 2, "auto")[0]
    assert off(out[5], alone)[change > 60].mean() < 6 and off(out[2], alone)[change > 60].mean() > 40


@pytest.mark.slow
@pytest.mark.parametrize("k, method", ((2, "kirei"), (1.5, "auto")))
def test_a_part_drawn_alone_is_the_same_as_in_the_whole(talking, k, method):
    """枠の外側に付けた分のおかげで、継ぎ目も、濃さの違いも出ない"""
    a, b = (np.dstack([shot(q, 0), np.full((168, 168), 255, np.uint8)]) for q in talking)
    out, told = made([a, b], k, method)
    assert 0 < told[1]["drawn"] < .6
    d = off(out[1], one(b, k, method)[0])
    assert d.max() < 16 and (d >= 4).mean() < .001


@pytest.mark.slow
@pytest.mark.parametrize("method", ("auto", "kirei"))
def test_a_slow_pan_shimmers_less(face, method):
    step = (.37, .21)
    big = [shifted(face, step[0] * i, step[1] * i) for i in range(7)]
    frames = [shot(q, 2.5, i) for i, q in enumerate(big)]
    out, told = made(frames, method=method)
    alone = [one(np.dstack([p, np.full(p.shape[:2], 255, np.uint8)]), 2, method)[0] for p in frames]
    truth = [small(q, U // 2) for q in big]

    def shimmer(pics):                                                           # 動きを戻して重ねた時の、コマからコマへの変わり方
        e = [cv2.warpAffine(np.float32(p[..., :3]) - t, np.float32([[1, 0, 2 * step[0] * i], [0, 1, 2 * step[1] * i]]), t.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101,
                            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)[8:-8, 8:-8] for i, (p, t) in enumerate(zip(pics, truth))]
        return float(np.sqrt(np.mean([np.square(b - a).mean() for a, b in zip(e[1:-2], e[2:-1])])))
    assert shimmer(out) < .75 * shimmer(alone)
    assert told[3]["frames"] > 4                                                 # 前後 2 コマずつと平均した
    wrong = lambda pics: np.mean([np.square(off(p, t)).mean() for p, t in zip(pics, truth)])         # noqa: E731
    assert wrong(out) < 1.02 * wrong(alone)                                      # 前のコマに引きずられていない


def test_a_creeping_move_is_not_missed(face):
    """1 コマに 0.05 px。前のコマと比べるだけでは、いつまでも「変わっていない」に見える"""
    frames = [shot(shifted(face, .05 * i, 0), .5, i) for i in range(24)]
    last = None
    for s in F.steady(frames):
        last = s
    behind = np.abs(cv2.blur(last.pic, (3, 3)) - cv2.blur(np.float32(frames[-1]), (3, 3))).max()
    stood = np.abs(cv2.blur(np.float32(frames[0]), (3, 3)) - cv2.blur(np.float32(frames[-1]), (3, 3))).max()
    assert behind < 12 < 60 < stood


@pytest.mark.parametrize("hold, step", ((2, .15), (3, .3), (6, .2)))
def test_a_move_on_twos_is_not_taken_for_noise(face, hold, step):
    """コマ打ち（同じ絵を何コマか続けてから、少しだけ動かす）は、圧縮の描き直しに似ている"""
    frames = [shot(shifted(face, step * (i // hold), 0), .7, i) for i in range(6 * hold)]
    last = None
    for s in F.steady(frames):
        last = s
    behind, stood = (np.abs(cv2.blur(np.float32(q), (3, 3)) - cv2.blur(np.float32(frames[-1]), (3, 3))).max() for q in (last.pic, frames[0]))
    assert behind < 10 < 30 < stood


def test_two_scenes_are_two_cuts(face):
    other = scene(hue=1)
    frames = [shot(face, seed=i) for i in range(3)] + [shot(other, seed=i) for i in range(3)]
    out, told = made(frames)
    assert [t["cut"] for t in told] == [0, 0, 0, 1, 1, 1]
    assert (out[3] == made(frames[3:])[0][0]).all()                              # 前の場面に、引きずられない


@pytest.mark.slow
@pytest.mark.parametrize("method", ("auto", "kirei", "split"))
def test_one_frame_is_the_same_as_alone(face, method):
    p = np.dstack([shot(face), np.full((96, 96), 255, np.uint8)])
    out, told = made([p], method=method)
    assert (out[0] == one(p, 2, method)[0]).all()
    assert made([p, np.dstack([shot(scene(hue=1)), p[..., 3]])], method=method)[1][1]["cut"] == 1


def test_a_refresh_of_the_compression_is_not_a_change(face):
    """動画では、ときどき（I フレームで）絵ぜんたいが描き直されて、いちどに揺れる"""
    p = shot(face, 0)
    frames = [jpeg(p, 75 if i < 4 else 70) for i in range(9)]
    frames = [np.uint8(np.clip(np.int16(q) + np.random.default_rng(i).integers(-1, 2, q.shape), 0, 255)) for i, q in enumerate(frames)]
    fresh = [float(s.fresh.mean()) for s in F.steady(frames)]
    assert fresh[0] == 1 and max(fresh[1:]) < .1
    frames[4:] = [jpeg(shot(scene(mouth=1), 0), 70)] * 5                         # 描き直しと同時に、口が開いた
    fresh = [s.fresh for s in F.steady(frames)]
    assert fresh[4][70:80, 42:54].all() and fresh[4].mean() < .4


def test_few_colours_stay_few():
    def cel(x):
        a = np.full((64, 96, 4), (255, 255, 255, 0), np.uint8)
        cv2.circle(a, (30 + x, 32), 18, (230, 120, 90, 255), -1)
        cv2.circle(a, (30 + x, 32), 18, (20, 20, 30, 255), 1)
        return a
    out, told = made([cel(x) for x in (0, 0, 6, 12)])
    assert (out[0] == out[1]).all() and all(t["way"] == "色数のまま" for t in told)
    for i, x in enumerate((0, 0, 6, 12)):
        assert (out[i] == one(cel(x), 2)[0]).all()                               # 混ざった色も、前のコマの残りも無い


def test_clear_places_stay_clear_and_edges_do_not_darken(face):
    n = face.shape[0]
    y, x = np.mgrid[:n, :n]
    hole = np.float32((x - n / 2) ** 2 + (y - n / 2) ** 2 < (.42 * n) ** 2)

    def cut_out(i):
        d = .4 * i
        a, c = shifted(np.float32(face) * hole[..., None], d, 0), np.clip(cv2.warpAffine(hole, np.float32([[1, 0, d * U], [0, 1, 0]]), (n, n), flags=cv2.INTER_LINEAR), 0, 1)
        a, c = small(a), small(c)[..., None]
        rgb = np.clip(np.where(c > .004, a / np.maximum(c, .004), 0) + np.random.default_rng(i).normal(0, 1.5, a.shape), 0, 255)
        return np.uint8(np.rint(np.dstack([rgb, c * 255])))
    out, told = made([cut_out(i) for i in range(5)])
    alone = one(cut_out(2), 2, "auto")[0]
    assert told[2]["frames"] > 3
    assert (out[2][:20, :20, 3] == 0).all()
    edge = np.minimum(out[2][..., 3], alone[..., 3]) > 20
    edge &= np.minimum(out[2][..., 3], alone[..., 3]) < 235
    tint = (np.float32(out[2][..., :3]) - np.float32(alone[..., :3]))[edge]
    assert edge.sum() > 200 and abs(float(tint.mean())) < 1.5 and float(np.abs(tint).mean()) < 6            # 縁の色が、黒ずまない
    assert abs(float(np.float32(out[2][..., 3]).mean()) / float(np.float32(alone[..., 3]).mean()) - 1) < .005                # 太りも、やせもしない


def test_a_fade_keeps_its_brightness(face):
    dark = [1 - .08 * i for i in range(6)]
    out, told = made([shot(np.float32(face) * g, 1., i) for i, g in enumerate(dark)])
    for p, g in zip(out, dark):
        assert abs(float(np.float32(p[..., :3]).mean()) - float(face.mean()) * g) < .8


def test_pictures_already_made_are_gone_on_from(face):
    frames = [shot(face, seed=i) for i in range(3)] + [shot(scene(mouth=1), seed=9 + i) for i in range(3)]
    out, told = made(frames)
    asked = []

    def done(i):
        asked.append(i)
        return None if i in (1, 4) else (out[i], {**told[i], "mark": i})
    got = list(F.enlarge(iter(frames), 2, "auto", jobs=1, done=done))
    assert sorted(set(asked)) == list(range(6))
    assert all(got[i][0] is out[i] for i in (0, 2, 3, 5))                        # 作り直さない
    assert (got[1][0] == out[0]).all() and got[1][1]["drawn"] == 0               # 止まっているコマは、前の絵のまま
    assert (got[4][0] == out[3]).all()


def test_stopped_in_the_middle_it_puts_everything_back(face):
    was = cv2.getNumThreads()
    film = F.enlarge((shot(shifted(face, i, 0), seed=i) for i in range(30)), 2, "auto", jobs=2)
    next(film)
    film.close()
    assert cv2.getNumThreads() == was
    assert list(F.enlarge([], 2)) == []


@pytest.mark.slow
@pytest.mark.parametrize("w, h, k", ((33, 41, 2), (70, 50, 1), (50, 70, 2.7), (20, 24, 3)))
def test_any_size(face, w, h, k):
    p = cv2.resize(np.float32(face), (w + 12, h), interpolation=cv2.INTER_AREA)
    frames = [np.uint8(np.rint(p[:, i:i + w])) for i in (0, 0, 1, 3, 6)]
    out, told = made(frames, k)
    assert all(a.shape == (round(h * k), round(w * k), 4) for a in out)


class Folder:
    """絵のフォルダと、直した絵のフォルダ"""

    def __init__(s, at):
        s.src, s.out, s.said = at / "絵", at / "大", []
        s.src.mkdir()

    def put(s, name, pic):
        Image.fromarray(pic).save(s.src / name)

    def run(s, out=None, **how):
        got = EF.run([s.src], out or s.out, say=s.said.append, **how)
        return got, json.loads(((out or s.out) / EF.RECORD).read_text(encoding="utf-8"))["pictures"]

    def seen(s, name, out=None):
        return np.asarray(Image.open((out or s.out) / name))


@pytest.mark.slow
@pytest.mark.parametrize("method", ("auto", "kirei", "kukkiri"))
def test_an_expression_is_drawn_only_where_it_differs(method):
    """差分（口だけが違う絵）：違わない所は基準の絵と 1 画素も違わず、違う所は、まるごと描いた時と同じに見える"""
    def drawn(mouth):
        a = small(cv2.GaussianBlur(np.float32(scene(160, mouth)), (0, 0), .7 * U))
        cover = small(cv2.GaussianBlur(cv2.ellipse(np.zeros((160 * U,) * 2, np.float32), (80 * U, 84 * U), (66 * U, 70 * U), 0, 0, 360, 255, -1), (0, 0), .7 * U))
        return np.uint8(np.rint(np.dstack([a, cover])))
    base, other = drawn(0), drawn(1)
    kin = F.Kin(base, 2, method)
    got, told = kin.draw(other)
    on = np.repeat(np.repeat(cv2.dilate(np.uint8((base != other).any(-1)), np.ones((25, 25), np.uint8)), 2, 0), 2, 1) > 0
    assert 0 < told["drawn"] < .5 and got.shape == (320, 320, 4)
    assert np.array_equal(got[~on], kin.big[~on]) and off(got, kin.big)[on].max() > 50
    assert np.sqrt((off(got, one(other, 2, method)[0])[on] ** 2).mean()) < 2.5
    same, told = kin.draw(base.copy())
    assert np.array_equal(same, kin.big) and told["drawn"] == 0
    apart = np.uint8(np.clip(np.int16(base[:, ::-1]) + 9, 0, 255))
    assert np.array_equal(kin.draw(apart)[0], one(apart, 2, method)[0]), "ほとんど違う絵は、その絵だけで決める"


@pytest.fixture
def folder(tmp_path):
    return Folder(tmp_path)


@pytest.mark.slow
def test_a_numbered_folder_comes_back_still(folder, face):
    """止まっているコマは、同じ絵になる。--single なら、1 枚ずつ別々（いままでどおり）"""
    frames = [shot(face, seed=i) for i in range(4)] + [shot(scene(mouth=1), seed=9)]
    for i, p in enumerate(frames):
        folder.put(f"A_{8 + i:03d}.png", p)                                      # 桁をまたいでも、番号の順に
    folder.put("A_013.png", shot(scene(hue=1), seed=5))
    got, record = folder.run()
    names = [f"A_{i:03d}.png" for i in range(8, 14)]
    assert not got["failed"] and [r["name"] for r in got["rows"]] == names
    assert all((folder.seen(n) == folder.seen(names[0])).all() for n in names[1:4]) and (folder.seen(names[4]) != folder.seen(names[0])).any()
    assert [record[n]["cut"] for n in names] == [names[0]] * 5 + [names[5]]      # カットは、その初めの絵の名前で
    assert [record[n]["drawn"] > 0 for n in names] == [True, False, False, False, True, True]
    alone = folder.out.with_name("別")
    folder.run(alone, single=True)
    for n, p in zip(names, [*frames, shot(scene(hue=1), seed=5)]):
        assert (folder.seen(n, alone) == one(np.dstack([p, np.full(p.shape[:2], 255, np.uint8)]), 2)[0][..., :3]).all()
    assert (folder.seen(names[1], alone) != folder.seen(names[0], alone)).any()
    assert (folder.seen(names[5]) == folder.seen(names[5], alone)).all()          # ひとりきりのカットは、1 枚ずつの時と同じ


def test_a_stopped_folder_goes_on_with_the_same_drawing(folder, face):
    """途中で止まった後の続きも、前に作ったコマと同じ絵のまま"""
    for i in range(6):
        folder.put(f"c{i}.png", shot(scene(mouth=1) if i > 4 else face, seed=i))
    folder.run()
    first, was = {f"c{i}.png": folder.seen(f"c{i}.png") for i in range(6)}, (folder.out / "c0.png").stat().st_mtime_ns
    for n in ("c2.png", "c5.png"):
        (folder.out / n).unlink()
    got, record = folder.run()
    assert [bool(r.get("kept")) for r in got["rows"]] == [True, True, False, True, True, False]
    assert (folder.out / "c0.png").stat().st_mtime_ns == was
    assert (folder.seen("c2.png") == first["c0.png"]).all()
    assert off(folder.seen("c5.png"), first["c5.png"]).mean() < .5 and record["c5.png"]["cut"] == "c0.png"


def test_one_broken_frame_does_not_stop_the_row(folder, face):
    for i in range(5):
        folder.put(f"c{i}.png", shot(face, seed=i))
    (folder.src / "c2.png").write_bytes((folder.src / "c2.png").read_bytes()[:900])
    got, record = folder.run()
    assert [f["name"] for f in got["failed"]] == ["c2.png"]
    assert all((folder.seen(f"c{i}.png") == folder.seen("c0.png")).all() for i in (1, 3, 4))
    assert "c2.png" not in record and not (folder.out / "c2.png").exists()


def test_pictures_of_other_sizes_or_names_are_not_one_row(folder, face):
    folder.put("a1.png", shot(face, seed=1))
    folder.put("a2.png", shot(face, seed=2)[:80])
    folder.put("b1.png", shot(face, seed=3))
    folder.put("顔.png", shot(face, seed=4))
    got, record = folder.run()
    assert not got["failed"] and not any("cut" in q for q in record.values())
