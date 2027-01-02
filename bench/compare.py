"""Compare Zrebytescale with well-known open-source, non-AI tools on pictures whose answer is known.

公開されている（AI でない）道具との比べっこ。絵はすべて計算で描いた自作で、答えが分かっている。

The other tools are given an advantage on purpose:
  * their strength (radius, amount, iterations, threshold) is chosen per picture by looking at the answer
  * deconvolution is told the true blur, and drizzle is told the true shifts
Zrebytescale is told nothing: it runs with its default settings.

  pip install . scikit-image drizzle sep
  python bench/compare.py single  [--seeds 101 102] [--only kao telop ...]
  python bench/compare.py blurs   [--seeds 104]          [--only kao telop ...]
  python bench/compare.py frames  [--seeds 101 102]  [--only sen moji ...]
  python bench/compare.py sky     [--seeds 101 102]
  python bench/compare.py table   the-printed-lines.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import anime                                                                          # noqa: E402
import hard                                                                           # noqa: E402
import nightsky                                                                       # noqa: E402

U = hard.U
SINGLE = {"faces": ("kao",), "signs, balloons, subtitles": ("kanban", "fuki", "telop"), "thin lines, small text": ("sen", "moji"), "leaves, cloth, patterns": ("ha", "nuno", "moyo")}
HARM = {"clean": 0., "b06": .6, "b10": 1., "jpg": .7}                                 # the blur (sigma, input px)


def u8(a) -> np.ndarray:
    return np.uint8(np.clip(np.rint(a), 0, 255))


def edges(t: np.ndarray) -> np.ndarray:
    """Where the answer has edges: the steepest fifth of the picture, widened by one pixel"""
    g = cv2.cvtColor(np.float32(t), cv2.COLOR_RGB2GRAY)
    s = np.hypot(cv2.Sobel(g, -1, 1, 0), cv2.Sobel(g, -1, 0, 1))
    return cv2.dilate(np.uint8(s > max(np.percentile(s, 80), 8)), np.ones((3, 3))) > 0


def score(a, t) -> tuple:
    """(PSNR at edges, PSNR, SSIM); 8 px at the border are left out"""
    from skimage.metrics import structural_similarity
    a, t = (np.float32(u8(v))[8:-8, 8:-8] for v in (a, t))
    e = (a - t) ** 2
    db = lambda v: float(10 * np.log10(255 ** 2 / max(float(v), 1e-9)))                # noqa: E731
    return db(e[edges(t)].mean()), db(e.mean()), float(structural_similarity(a, t, channel_axis=2, data_range=255))


def best(tries, t):
    """The try nearest to the answer at the edges (an advantage only the other tools get)"""
    return max((score(a, t) for a in tries), key=lambda s: s[0])


def bell(s: float) -> np.ndarray:
    n = max(int(np.ceil(3 * s)), 1)
    k = cv2.getGaussianKernel(2 * n + 1, s)
    return k @ k.T


def sharpened(a, t):
    from skimage.filters import unsharp_mask
    return best((unsharp_mask(a / 255, r, m, channel_axis=2) * 255 for r in (.7, 1., 1.5, 2.5) for m in (0, .3, .7, 1.2, 2.)), t)


def deconvolved(a, t, s):
    """Richardson-Lucy, told the true blur (its width, or its whole shape)"""
    from skimage.restoration import richardson_lucy
    f, k = np.clip(np.float64(a) / 255, 1e-4, 1), s if isinstance(s, np.ndarray) else bell(s)
    return best((np.dstack([richardson_lucy(f[..., c], k, num_iter=n) for c in range(3)]) * 255 for n in (1, 3, 6, 12, 25)), t)


def drawn(name: str, seed: int) -> np.ndarray:
    return anime.paint(name, seed)[0] if name in anime.SCENES else hard.paint(name, seed)


def single(seeds, only) -> None:
    """One picture, enlarged 2x"""
    from zrebytescale.draw.enlargefolder import one                                    # what `zrebytescale folder --method ...` runs
    for group, names in SINGLE.items():
        for name in names:
            for seed in seeds:
                if only and name not in only:
                    continue
                big = drawn(name, seed)
                t = hard.shrink(big, U // 2)
                for harm, blur in HARM.items():
                    a = u8(hard.shrink(big, U)) if harm == "clean" else anime.spoil(big, harm, seed)
                    size = (t.shape[1], t.shape[0])
                    cubic = np.clip(cv2.resize(np.float32(a), size, interpolation=cv2.INTER_CUBIC), 0, 255)
                    rgba = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
                    got = {"OpenCV bicubic": score(cubic, t),
                           "OpenCV Lanczos-4": score(cv2.resize(np.float32(a), size, interpolation=cv2.INTER_LANCZOS4), t),
                           "bicubic + unsharp mask (scikit-image, best setting)": sharpened(cubic, t),
                           "bicubic + Richardson-Lucy (scikit-image, true blur, best setting)": deconvolved(cubic, t, 2 * np.hypot(blur, .4))}
                    for way in ("auto", "kirei", "kukkiri"):
                        got[f"Zrebytescale {way}"] = score(one(rgba, 2, way)[0][..., :3], t)
                    for who, s in got.items():
                        print("\t".join(["ROW", "single", group, harm, who, name, str(seed)] + [f"{v:.4f}" for v in s]), flush=True)


def smear(what: str, k: float) -> np.ndarray:
    """A blur that is no bell curve. disc: out of focus, radius 1.5 input px; line: camera shake, 4 input px long. k: px of the picture it is laid on, per input px"""
    n = int(np.ceil(2.5 * k))
    y, x = np.mgrid[-n:n + 1, -n:n + 1] / k
    if what == "disc":
        a = np.clip((1.5 - np.hypot(x, y)) * k + .5, 0, 1)
    else:
        u, v = x * np.cos(.45) + y * np.sin(.45), y * np.cos(.45) - x * np.sin(.45)
        a = np.clip((2 - np.abs(u)) * k + .5, 0, 1) * np.clip((.25 - np.abs(v)) * k + .5, 0, 1)
    return a / a.sum()


def blurs(seeds, only) -> None:
    """One picture, enlarged 2x, after blurs that Zrebytescale does not assume (it reads every blur as a bell curve; --unshake also reads a shake, --shake is told it)"""
    from zrebytescale.draw.enlargefolder import one
    from zrebytescale.shake import unshaken
    for group, names in SINGLE.items():
        for name in names:
            for seed in seeds if not only or name in only else ():
                big = drawn(name, seed)
                t = hard.shrink(big, U // 2)
                for what in ("disc", "line"):
                    a = np.float32(hard.shrink(cv2.filter2D(np.float32(big), -1, smear(what, U), borderType=cv2.BORDER_REFLECT_101), U))
                    a = u8(a + np.random.default_rng(seed).normal(0, 1, a.shape))
                    cubic = np.clip(cv2.resize(np.float32(a), (t.shape[1], t.shape[0]), interpolation=cv2.INTER_CUBIC), 0, 255)
                    got = {"OpenCV bicubic": score(cubic, t), "bicubic + unsharp mask (scikit-image, best setting)": sharpened(cubic, t),
                           "bicubic + Richardson-Lucy (scikit-image, true blur, best setting)": deconvolved(cubic, t, smear(what, 2))}
                    rgba = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
                    for way in ("auto", "kirei", "kukkiri"):
                        got[f"Zrebytescale {way}"] = score(one(rgba, 2, way)[0][..., :3], t)
                    got["Zrebytescale kirei --unshake"] = score(one(unshaken(rgba)[0], 2, "kirei")[0][..., :3], t)
                    if what == "line":
                        got["Zrebytescale kirei --shake (told)"] = score(one(unshaken(rgba, hand="4,26,絵")[0], 2, "kirei")[0][..., :3], t)
                    for who, s in got.items():
                        print("\t".join(["ROW", "blurs", group, what, who, name, str(seed)] + [f"{v:.4f}" for v in s]), flush=True)


def shaken(big, r, many=8, noise=2.):
    """Hand-held photos and their true shifts (input px)"""
    moves = [(0., 0.)] + [tuple(r.uniform(-1.5, 1.5, 2)) for _ in range(many - 1)]
    return [hard.shoot(hard.warp(big, hard.move(*m)), r, noise) for m in moves], moves


def drizzled(shots, moves, k=2, frac=.8, weights=None) -> np.ndarray:
    """STScI drizzle, told the true shifts. moves: 3x3 matrices, first photo -> photo"""
    from drizzle.resample import Drizzle
    h, w = shots[0].shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float64)
    out = []
    for c in range(shots[0].shape[2]):
        d = Drizzle(out_shape=(h * k, w * k), kernel="square", fillval="0")
        for i, (f, M) in enumerate(zip(shots, moves)):
            p = np.linalg.inv(M) @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
            at = ((p[:2] + .5) * k - .5).T.reshape(h, w, 2)
            d.add_image(np.float32(f[..., c]), exptime=1., pixmap=at, pixfrac=frac, in_units="cps", weight_map=None if weights is None else np.float32(weights[i]))
        out.append(d.out_img)
    return np.dstack(out)


def frames(seeds, only) -> None:
    """Eight hand-held photos -> one picture, 2x"""
    from scipy.ndimage import shift as slide
    from skimage.registration import phase_cross_correlation

    from zrebytescale.stack import redraw, stack
    for name in ("sen", "moji", "ha", "nuno", "moyo"):
        for seed in seeds if not only or name in only else ():
            big = hard.paint(name, seed)
            t = hard.shrink(big, U // 2)
            shots, moves = shaken(big, np.random.default_rng(seed))
            up = [np.clip(cv2.resize(np.float32(f), (t.shape[1], t.shape[0]), interpolation=cv2.INTER_CUBIC), 0, 255) for f in shots]
            grey = [cv2.cvtColor(np.uint8(f), cv2.COLOR_RGB2GRAY) for f in shots]
            off = [phase_cross_correlation(grey[0], g, upsample_factor=50)[0] * 2 for g in grey]
            mean = np.clip(np.mean([slide(f, (*o, 0), order=3, mode="nearest") for f, o in zip(up, off)], 0), 0, 255)
            M = [np.float64([[1, 0, m[0]], [0, 1, m[1]], [0, 0, 1]]) for m in moves]
            driz = [np.clip(drizzled(shots, M, frac=q), 0, 255) for q in (.5, .8, 1.)]
            got = {"one photo, OpenCV bicubic": score(up[0], t),
                   "align + average (scikit-image, SciPy)": score(mean, t),
                   "drizzle (STScI, true shifts, best pixfrac)": best(driz, t),
                   "drizzle + Richardson-Lucy (true shifts, best setting)": max(deconvolved(max(driz, key=lambda d: score(d, t)), t, s) for s in (.7, 1., 1.3)),
                   "Zrebytescale stack": score(stack(list(shots), 2, 0, draw=redraw(2)).picture, t)}
            for who, s in got.items():
                print("\t".join(["ROW", "frames", "-", "-", who, name, str(seed)] + [f"{v:.4f}" for v in s]), flush=True)


def sky(seeds, many=16) -> None:
    """Sixteen photos of a night sky -> star table"""
    import sep

    from zrebytescale.sky import stack
    for seed in seeds:
        s = nightsky.sky(192, seed=seed, wide=False)
        shots = [nightsky.look(s, i, seed, trail=i % 11 == 5) for i in range(many)]
        flat = [np.float32((h.photo - np.median(h.photo)) / h.clear) for h in shots]
        # outliers: compare every photo with the median of all, put back on that photo
        n = flat[0].shape[0]
        on = np.stack([cv2.warpAffine(f, h.move[:2], (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=np.nan) for f, h in zip(flat, shots)])
        mid = np.nan_to_num(np.nanmedian(on, 0))
        rough = cv2.dilate(mid, np.ones((3, 3))) - cv2.erode(mid, np.ones((3, 3)))
        ok = []
        for f, h in zip(flat, shots):
            e = f - cv2.warpAffine(mid, h.move[:2], (n, n), flags=cv2.INTER_LINEAR)
            wide = 1.4826 * np.median(np.abs(e))
            ok.append(np.abs(e) < 5 * wide + 1. * cv2.warpAffine(rough, h.move[:2], (n, n), flags=cv2.INTER_LINEAR))
        d = drizzled([f[..., None] for f in flat], [np.float64(np.vstack([h.move[:2], [0, 0, 1]])) for h in shots], weights=ok)[..., 0]
        d = np.ascontiguousarray(np.float64(np.nan_to_num(d)))
        back = sep.Background(d, bw=48, bh=48)
        tried = []
        for level in (1.5, 2, 3, 4, 5, 7, 10):
            for clean in (.3, 1., 3.):
                o = sep.extract(d - back.back(), level, err=back.globalrms, minarea=5, deblend_cont=.001, deblend_nthresh=32, clean_param=clean)
                tried.append(nightsky.judge(np.column_stack([(o["x"] + .5) / 2 - .5, (o["y"] + .5) / 2 - .5, o["flux"]]), s))
        fair = max(tried, key=lambda j: j["見つけた星"] - j["無い星"])
        clean = max((j for j in tried if j["無い星"] <= 1), key=lambda j: j["見つけた星"], default=fair)
        ours = nightsky.judge(stack(lambda i: shots[i].photo[..., None], many, 2, 0).stars, s)       # noqa: B023
        for who, j in (("drizzle + sep, threshold with most (found - false)", fair), ("drizzle + sep, threshold with at most 1 false star", clean), ("Zrebytescale sky", ours)):
            print("\t".join(["ROW", "sky", "-", "-", who, "sky", str(seed)] + [f"{float(v):.4f}" for v in j.values()]), flush=True)


def told(lines) -> None:
    """Averages of the ROW lines, as Markdown"""
    rows, first = {}, {}
    for q in (v.rstrip("\n").split("\t") for v in lines if v.startswith("ROW\t")):
        rows.setdefault(tuple(q[1:4]), {}).setdefault(q[4], []).append([float(v) for v in q[7:]])
        first.setdefault(tuple(q[1:4]), set()).add((q[5], q[6]))
    heads = {"sky": ("stars found (of 132)", "false stars", "position error (px)", "doubles split (of 6)")}
    for key, who in rows.items():
        head = heads.get(key[0], ("edge PSNR", "PSNR", "SSIM"))
        print(f"\n### {' / '.join(v for v in key if v != '-')} ({len(first[key])} pictures)\n\n| | " + " | ".join(head) + " |\n|---|" + "---|" * len(head))
        for name, v in who.items():
            print(f"| {name} | " + " | ".join(f"{x:.3f}" if h in ("SSIM", "position error (px)") else f"{x:.1f}" for h, x in zip(head, np.mean(v, 0))) + " |")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("single", "blurs", "frames", "sky", "table"))
    p.add_argument("files", nargs="*", help="table: files that hold the printed ROW lines")
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    if a.what == "table":
        told(v for f in a.files for v in Path(f).read_text().splitlines())
    elif a.what == "sky":
        sky(a.seeds)
    else:
        {"single": single, "blurs": blurs, "frames": frames}[a.what](a.seeds, a.only)


if __name__ == "__main__":
    main()
