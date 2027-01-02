# Algorithms

How each part of Zrebytescale works, and which published ideas it builds on. No part uses a neural network, pretrained weights, or a database of other pictures. All code was written from the equations; no third-party source code is included (see [NOTICE](NOTICE)).

日本語の説明は [README.ja.md](README.ja.md#どうやって決めているか) にあります。

## The common idea

Every restoring part describes how the input came to be, and then looks for the picture that explains the input:

```
input = sampled( blurred( moved( unknown picture ) ) ) + noise
```

- The movement, the blur and the noise are **measured from the input itself**.
- Detail the input cannot decide is held back instead of guessed (this strength is also set from the measured noise).
- The result is blurred and shrunk again and compared with the input. Where the two disagree, the result is rejected or marked.

## Two families of modes

| | Rule | Modes |
|---|---|---|
| **Measurement modes** | Draw nothing that the photos do not contain | `sky`, `moon`, `camera`, `stack --no-draw` |
| **Drawing modes** | The result should look clean; lines may be redrawn | `auto` (closest to the input), `kirei`, `kukkiri`, `film`, `letter`, `sample`, `stack` |

`letter` draws text that **you** type. `sample` draws a shape that **you** supply. `--from` copies detail from a sharp picture that **you** supply. None of them invent content on their own.

## Single pictures

**`auto`** — The input is shrunk to half and enlarged again; for that trial the correct answer is known (it is the input). The trial decides, picture by picture, how to mix smooth interpolation with redrawn edges. The result is then corrected by iterative back-projection, so that shrinking it returns the input.

**`kirei`** (Japanese for "beautiful") — Estimates blur width, colour bleeding, chroma noise and JPEG damage from the picture. It then solves for a picture that is piecewise flat with crisp lines and that becomes the input when blurred and shrunk. Brightness and colour are forced to break at the same places, which pulls bled colour back inside the outlines. Small text is found and solved as a two-colour (paper and ink) problem.

**`kukkiri`** (Japanese for "crisp") — Starts from `kirei`, traces every readable line as centre, width, darkness and the two side colours, evens these along the line, and redraws it. The width of defocus is read edge by edge, so a background that was out of focus is deblurred by its own amount.

**`--unshake`** (`folder`, `crop`) — Camera shake, undone before the enlargement. The movement of the camera during the exposure is described by six points, equally spaced in time. Two readings are used.

- *Photos, and pictures with enough detail everywhere.* The blur is traced at up to 14 places, six times with different settings, each time without knowing the others. One movement of the camera is then fitted to all of them: either the same path everywhere, or a path that changes linearly over the picture (this covers a turning camera and the line-by-line readout of phone cameras). It is accepted only if a movement fitted to half of the places predicts the blur at the other half better than a blur that is round and equal everywhere. Light adds up before the camera applies its tone curve, so the tracing is repeated in light when the first reading is weak, and the movement is then refined until the undone picture is as clean as possible without leaving the traced shapes. The picture is undone piece by piece, each with its own path, and blended.
- *Drawings and small pictures shaken by one path.* For a candidate path the picture is deconvolved with sparse gradients; the true path leaves the fewest weak gradients (no ghosts, no ripples) while still reproducing the input when shaken again. Starting points are straight lines in all directions and curved paths traced from rough blind estimates. A path is accepted only if turning or stretching it slightly makes the result clearly worse, at the busiest place and at other places.

For the first reading, a last check looks for what the movement must have erased: at the same fineness, detail along the movement has to be much weaker than detail across it. A sharp picture with a repeating pattern (cloth) fails this check.

If neither is certain, the picture is left alone.

**`--shake LENGTH,ANGLE[,SMOOTHING][,絵]`** (`folder`, `crop`; in the browser page with a live preview) — The same repair without the reading, for short shakes that leave too little to read. The path is a straight line. The noise is assumed to be SMOOTHING times what was measured (2 if not given): more hides ripples and grain, and hides errors in length and angle, but leaves more blur. Photos are undone in light; with `絵` ("drawing"), in the numbers of the file. Large photos are not shrunk so far that the shake would become shorter than 8 px. The preview runs the same repair on the visible part only.

There is no origin map for a picture whose shake was undone, because the shaken input cannot be compared with the result.

**`--from`** — Registers a sharp picture of the same thing onto the blurred one (shift, rotation, scale, local bending), measures which blur makes them equal, matches brightness and colour, and copies detail only where the blurred sharp picture agrees with the input.

**`letter`** — Renders the text you type in many typefaces, applies the measured blur, and searches for the typeface, size, position and slant that match best. Reports the degree of match.

**`sample`** — Compares the supplied shapes in many directions, sizes and positions with a few-pixel object, measured against how much the background itself varies. Says so when the best shape is not clearly better than the others.

**`film`** (used automatically by `folder` for numbered sequences) — Decides the settings once per shot and redraws only what changed. Moving areas are followed pixel by pixel back to one reference frame, so the same detail is always taken from the same place. This is what stops flicker.

## Many photos

**`stack`** — Sub-pixel registration, then one picture is solved that explains all photos at once by conjugate gradients. Things that moved on their own are registered separately; pixels that still disagree are left out. Related work: Irani and Peleg (1991), iterative back-projection; Farsiu et al. (2004), robust multi-frame super-resolution.

**`sky`** (stars, nebulae, galaxies) —
1. Finds stars and matches star patterns between photos (shift, rotation, scale, slowly varying lens distortion).
2. Reads the star shape of every photo: a Moffat profile plus a measured remainder that varies over the field.
3. Solves the sky background, the camera's own unevenness and thin cloud for all photos together.
4. Solves the sky in Fourier space, with a small system of equations per spatial frequency, weighted by the noise of each photo.
5. Rejects satellite trails, cosmic rays and hot pixels as disagreements with the solution.
6. Writes a star table, a noise map and a coverage map.

Raw colour (Bayer) photos are solved from the measured pixels of each colour, without filling in the missing colours first. `--wide` links photos through their neighbours into one large mosaic.

**`moon`** (Moon, planets, Sun) — Registers whole frames and then small patches, undoes the local distortion and averages. The strength of the turbulence is found from how much the coarse detail varies between frames, corrected for brightness changes and for the number of independent waves in the pattern, and compared with a table computed from Kolmogorov turbulence for apertures of 1–10 r0; the shake that is left is then found from how much weaker the average is than a single frame. For an object surrounded by black sky, the result is blurred again and must match the original at the rim; if not, less blur is undone. That blur, and then the diffraction of the telescope, are divided out with a noise-dependent limit. Frames of even and odd number are processed separately to report up to which detail both halves agree.

**`camera`** (coarse video, e.g. surveillance) — Follows an object with sub-pixel accuracy (shift, rotation, scale, tilt), then solves one finer picture from all frames in linear light. Lens blur and smoothing are chosen by cross-validation: solve from half of the frames, predict the other half. Reports the real gain in resolution, which is usually small. A second, clearly separated "easy to view" picture is drawn for human eyes.

## Checks built into the output

- **Blur it again** (`moon`, `camera`): the result is blurred with the measured blur and compared with the original frames; disagreement beyond the noise is reported and mapped.
- **Origin map** (`--map`; `folder`, `crop`, `letter`, `sample`): every pixel of the result gets one of five classes, computed only from the input and the result, so the yardstick is the same for every mode. The result is blurred with several strengths and shrunk to the input size; around each place the best-fitting blur is used. What still differs beyond noise and compression is "different from the input" (2). Detail finer than the finest wave that this blur lets through (contrast below 15 %) is "estimated" (1). Pixels copied by `--from` are "borrowed" (3), typed text and samples "supplied" (4); the rest is "information of the input" (0). The file is a palette PNG whose pixel values are these numbers.
- **Repair of contradictions** (`--fit`; `folder`, `crop`): where the origin map finds the result "different from the input", strongly wrong places are first replaced by the plain deblurred picture. Then the part of the difference that exceeds the tolerance is projected back, with the blur that fits that place best, until the result blurs back into the input. All other pixels stay untouched.
- **Even and odd halves** (`moon`): the same detail must appear in two independent halves.
- **Report instead of force**: when registration, a typeface, a shape or a borrowed picture is not certain, the tool says so or does nothing.

What these checks cannot detect is listed in [LIMITATIONS.md](LIMITATIONS.md).

## Implementation

Python 3.11+, NumPy, SciPy, OpenCV and Pillow. Runs on the CPU. Large pictures are processed in tiles, and the number of tiles processed at once is reduced when memory is short.
