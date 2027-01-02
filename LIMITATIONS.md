# Limitations

What Zrebytescale cannot do, and when another tool is the better choice. The full Japanese list is in [README.ja.md](README.ja.md#苦手なこと).

## Cannot be recovered by any mode

- **Detail that no input contains.** From a single picture, leaves, fabric texture, eyelashes or text that blur or shrinking has removed do not come back. Edges get crisp; missing detail stays missing.
- **Unreadable licence plates and faces.** `camera` does not make them readable. Characters about 5 px high stay unreadable, and restored characters can be misread.
- **Clipped highlights.** Pure white areas have no texture left.
- **Movement that differs from place to place.** `--unshake` undoes shake of the camera, including a camera that turned, so that every place moved differently. `--shake LENGTH,ANGLE` (or "手動" in the browser page, with a live preview) undoes a short straight shake that you set by hand; it must be the same everywhere in the picture, and a length set too long causes ripples and double lines. A person or car that moved in front of a still background is not repaired. Shake shorter than about 5 px (in a photo larger than 1000 px: at 1000 px on the long side) is usually left alone by `--unshake`, and so are some longer ones that cannot be read with certainty; small letters usually do not become readable again, even when the smear itself is gone, because their strokes had already run into each other in the photo (take several photos and use `stack`, or type the text with `letter`); ripples and faint double images can remain, most of all in phone photos. Without these options, blur is read as a bell curve, equal in all directions, and camera shake is not repaired at all; see [BENCHMARKS.md](BENCHMARKS.md#camera-shake---unshake).
- **More detail from frames that do not move.** Identical frames, or shifts of exactly one whole pixel, reduce noise only.

**`camera` results are for reference only and must not be used as evidence or for identification.** The interface says so, and so does the description stored in the files (except BMP, which cannot hold one).

**Do not use pictures from a drawing mode for measurement either** (`kirei`, `kukkiri`, `letter`, `sample`, `film`, `stack` without `--no-draw`, `--from`, or the `_描き直し_見やすい版` (redrawn, for viewing) picture of `camera`).

## "Non-generative" does not mean "changes nothing"

There is no generative AI and no learned model. The drawing modes still change the picture on purpose:

- `kirei` and `kukkiri` make lines thinner and darker than the original. Fine cloth patterns or distant leaves may turn into a tidier, different shape.
- `sample` and `letter` draw what you supplied. With `sample`, the fine detail is that of your sample, not of the photographed object, and the output file says so in its description.
- Use `auto` if the result must stay close to the input. `auto` does not remove blur that is already there.

## What the origin map (`--map`) cannot tell

- It shows where the information comes from, not how good the picture looks. A blurred input enlarged with `auto` stays blurred and is still almost entirely "information of the input".
- "Estimated" means that the input alone cannot confirm it. It does not say whether the estimate is right.
- Faint changes can be missed: in tests, an added mark 30 levels (of 255) off was found in 77 to 100 % of its area on uncompressed pictures, and in 64 to 93 % on JPEG pictures.
- It cannot tell whether the measured blur strength was right.
- `--fit` repairs only what contradicts the input. Letters or shapes that are wrong but would blur into the same input stay as they are, and on ordinary pictures the result looks almost the same as without it. In numbered sequences it covers only newly drawn parts, not parts carried over from earlier frames.
- Neither is available for `stack`, `sky`, `moon` and `camera`, which collect detail from many frames.

## By mode

**Illustrations (`auto`, `kirei`, `kukkiri`, `film`)**
- Watercolour and soft pencil drawings do not suit `kukkiri`.
- Screentone (halftone dots) is improved over interpolation, but the dots are not restored.
- Text of about 8 px under strong blur stays partly unreadable; use `letter` and type the text.
- Painted backgrounds at 4x gain only about 0.3 dB over interpolation.
- Heavily compressed video (about H.264 crf 28 and up) keeps some ripples at edges.
- Enlarging a picture that was already enlarged gives a worse result than enlarging the original once. Files enlarged by Zrebytescale carry a mark, and you are told when you enlarge one again.
- Output is 8 bits per channel.

**Night sky (`sky`)**
- Needs at least three stars. For the Moon and planets use `moon`.
- Brightness is relative to one reference photo; calibrate against known stars for magnitudes.
- Very bright stars can leave a faint ring, or false points close by, of about 1 % of their brightness.
- `--wide`: very slow brightness slopes across the whole mosaic are not determined by overlap alone. In corners covered by few photos, brightness was up to about 20 % off in one real test.
- Eighty photos of 1080×1920 took about 5–8 minutes on 4 cores.

**Moon, planets, Sun (`moon`)**
- Does not correct planetary rotation. Keep Jupiter videos within 2–3 minutes.
- Is several times slower than PlanetarySystemStacker; see [BENCHMARKS.md](BENCHMARKS.md#200-frames-of-a-planet-or-the-moon-against-planetarysystemstacker).
- In very turbulent air (telescope diameter / r0 of 5 or more) the finest detail does not come back.
- Medium-sized contrast can come out too strong: mostly within 10 % of the truth in our tests, 20 % at worst. Do not use it for photometry of the surface without checking.
- The even/odd check finds random noise, not a wrong blur estimate that affects both halves.

**Coarse video (`camera`)**
- The gain in real resolution is usually 1.05–1.15x on compressed video. What improves is noise, compression damage and contrast.
- On 21 real cars, 17 came closer to the answer, 2 stayed equal and 2 became worse (−0.5 dB at worst).
- Parts that change shape, such as walking legs, stay as in the single frame.

## Practical

- The command line, the graphical interface and the messages are in Japanese. Command and option names are plain ASCII, apart from a few option values such as `--bokeh 残す`.
- CPU only. There is no GPU version, so single pictures take seconds to minutes: Full HD to 4K took 40–134 s depending on the mode (4 cores).
- Tested on Linux (Python 3.13) and Windows (Python 3.12); needs 3.11 or newer. macOS has not been tested.

## When another tool fits better

| You want | Consider |
|---|---|
| Convincing new texture in photographs, invented by a model | A neural upscaler such as Real-ESRGAN |
| Real-time or GPU video upscaling | A GPU upscaler |
| A complete astrophotography workflow (colour calibration, stretching, plate solving) | Siril, or the pipelines built on Astropy |
| Choosing planetary frames by eye, or stacking thousands of them quickly | A dedicated planetary stacker such as PlanetarySystemStacker |

Zrebytescale **has not been measured against neural upscalers or these astrophotography programs**. What has been measured is in [BENCHMARKS.md](BENCHMARKS.md).
