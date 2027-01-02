# Zrebytescale

[![DOI](https://zenodo.org/badge/github/1507586739.svg)](https://doi.org/10.5281/zenodo.25694819)

**Image restoration, upscaling and multi-frame stacking without AI models or a GPU** — for illustrations and anime, photographs, video, and astronomical imaging.

English ・ [日本語](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/README.ja.md)

Zrebytescale is a non-generative image restoration and super-resolution tool written in Python. It measures the blur, the noise and the movement in your pictures, and calculates the picture that explains them. There is no neural network, no pretrained weights to download, and nothing is sent over the network. License: Apache-2.0.

**日本語**：AI（学習済みモデル）も GPU も使わない、計算だけの画像復元・高画質化ソフトです。アニメ絵やイラストの拡大とぼけ直し、動画のちらつかない高画質化、複数枚の写真の合成、天体写真（星・星雲・月・惑星・太陽）の重ね合わせができます。くわしくは [README.ja.md](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/README.ja.md) へ。

![Input and result: a blurred drawing, 16 photos of a night sky, and a turbulent planet video. All pictures are synthetic.](https://raw.githubusercontent.com/zaksno4510-cloud/Zrebytescale/main/docs/before_after.jpg)

*All pictures above are synthetic test pictures drawn by the scripts in `bench/`.*

## What it does

| Task | Command | Input | Draws anything new? |
|---|---|---|---|
| Upscale illustrations, faithful to the input | `folder --method auto` | pictures, a folder, a numbered sequence | redraws edges only |
| Clean up and upscale blurred anime and line art | `folder --method kirei` / `kukkiri` | same | yes, redraws lines |
| Zoom into a small part | `crop` | one picture | as the method |
| Copy lost detail from a sharp picture you own | `--from` | blurred and sharp picture | only from your picture |
| Record, pixel by pixel, what comes from the input and what was added | `--map` (with `folder`, `crop`, `letter`, `sample`) | the input and the result | draws nothing, only reports |
| Repair only the places that contradict the input | `--fit` (with `folder`, `crop`) | the input and the result | no |
| Undo camera shake before enlarging | `--unshake` (with `folder`, `crop`) | one picture or a folder | no |
| Undo a short shake, set by hand with a live preview | `--shake LENGTH,ANGLE`, or the browser page (`ui`) | one picture at a time in the page | no |
| Redraw unreadable text that you type in | `letter` | one picture and the text | only your text |
| Combine hand-held photos into one finer photo | `stack` | several photos | no, with `--no-draw` |
| Stack deep-sky photos: stars, nebulae, mosaics | `sky` | FITS, 16-bit TIFF/PNG, SER, raw Bayer | **no** |
| Stack videos of the Moon, planets and the Sun | `moon` | SER, AVI, FITS, picture folder | **no** |
| Restore a moving object in coarse video | `camera` | video | **no** (plus a separate viewing copy with redrawn outlines, labelled as such) |

"Non-generative" means that no detail is invented by a trained model. The drawing modes do make lines crisper than in the original on purpose; the measurement modes do not. See [ALGORITHMS.md](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/ALGORITHMS.md) for the difference.

## How good is it?

Compared with other open-source, non-AI tools on synthetic pictures whose answer is known. The other tools were given their best setting for every picture (in the last row: a setting tuned on other videos); Zrebytescale ran with its defaults.

| Test | Best other tool measured | Zrebytescale |
|---|---|---|
| Blurred drawings, signs and text, 2x (edge PSNR, blur 0.6 px) | 19.3 dB (sharpening) | **22.5 dB** (`kirei`) |
| 8 hand-held photos into one, 2x (edge PSNR) | 23.7 dB (drizzle + deconvolution) | **29.2 dB** (`stack`) |
| 16 photos of a night sky, 132 stars | 77 found, 2.5 false (drizzle + sep) | **86 found, 0 false** (`sky`) |
| 200 frames of a planet or the Moon (PSNR against the ideal telescope image) | 36.1 dB (PlanetarySystemStacker, sharpening tuned on other videos) | **43.5 dB** (`moon`; 42.1 dB with 0.13.0, which was tuned without these videos) |

It is not better everywhere: camera shake is repaired only when you ask for it (`--unshake`, or `--shake` for short shakes) and very strong shake stays unreadable, `auto` does not remove blur, and on JPEG-damaged leaves and cloth a well-tuned deconvolution is slightly closer.

All conditions, the losses as well as the wins, and how to repeat the measurements: [BENCHMARKS.md](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/BENCHMARKS.md).

**What it cannot do:** bring back detail that no photo contains, undo the blur of things that moved on their own, or make unreadable licence plates and faces readable. It has not been compared with neural upscalers. See [LIMITATIONS.md](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/LIMITATIONS.md).

## Install

Python 3.11 or newer, on Windows or Linux.

```bash
pip install git+https://github.com/zaksno4510-cloud/Zrebytescale
```

On Windows you can also download the repository and double-click `Zrebytescale.bat`; it prepares itself and opens the graphical interface.

The interface and messages are in Japanese; commands and option names are in ASCII.

## Use

Graphical interface in your browser (runs only on your own computer):

```bash
zrebytescale ui
```

Upscale a folder of pictures 2x, faithful to the input:

```bash
zrebytescale folder input_folder -o output_folder --scale 2
```

Clean up blurred anime or line art while upscaling:

```bash
zrebytescale folder input_folder -o output_folder --method kirei --scale 2
```

Combine several hand-held photos, adding nothing that was not photographed:

```bash
zrebytescale stack photo_folder -o result.png --scale 2 --no-draw
```

Stack deep-sky photos into a FITS file with a star table and a noise map (`--wide` builds a mosaic):

```bash
zrebytescale sky photo_folder -o sky.fits --scale 2
```

Stack a video of the Moon, a planet or the Sun:

```bash
zrebytescale moon moon.ser -o moon.fits
```

From Python (`frames`: RGB or RGBA `uint8` arrays):

```python
from zrebytescale.film import enlarge

for picture, info in enlarge(frames, 2, method="kirei"):
    ...                                   # picture: RGBA array, twice as large
```

All options are described in [README.ja.md](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/README.ja.md) (Japanese).

## Questions

**Is there an upscaler for anime and line art that does not use AI?** Yes, this is one: `folder --method kirei`. It deblurs, removes colour bleeding and JPEG dirt, and redraws lines from the picture itself.

**Does it need a GPU?** No. Full HD to 4K takes about 40 seconds (`auto`, `kirei`) on 4 CPU cores and 1.5–2.2 GB of memory.

**Can several photos be combined into one of higher resolution in Python?** Yes: `stack` for ordinary photos, `sky` for stars, `moon` for planets.

**Will it invent detail in scientific pictures?** `sky`, `moon`, `camera` and `stack --no-draw` add nothing that the photos do not determine, and report roughly how far the result can be trusted. The drawing modes are not meant for measurement.

**Can I use it commercially?** Yes, under Apache-2.0. Pictures you make remain yours.

## Documents

- [BENCHMARKS.md](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/BENCHMARKS.md) — measured results, conditions, comparison with other open-source tools
- [ALGORITHMS.md](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/ALGORITHMS.md) — how each part works
- [LIMITATIONS.md](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/LIMITATIONS.md) — what it cannot do, and when to use something else
- [CITATION.cff](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/CITATION.cff) — how to cite. DOI for all versions: [10.5281/zenodo.25694819](https://doi.org/10.5281/zenodo.25694819); for 0.13.0: [10.5281/zenodo.25694820](https://doi.org/10.5281/zenodo.25694820). The DOI identifies an archived copy; it is not a peer review
- [README.ja.md](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/README.ja.md) — full manual in Japanese（日本語の説明書）

## Disclaimer

The software is provided as is, without warranty (Apache-2.0, sections 7 and 8). Results are computed estimates and can contain errors; compare them with the original when it matters. Do not base medical, forensic or safety decisions on them alone. Please make sure that you have the right to use the pictures you process.

## License

Apache License 2.0. Included and required components are listed in [NOTICE](https://github.com/zaksno4510-cloud/Zrebytescale/blob/main/NOTICE).
