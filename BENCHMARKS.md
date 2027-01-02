# Benchmarks

Measured results for Zrebytescale, with the conditions and the losses as well as the wins. Each table says which version was measured.

日本語の表は [README.ja.md](README.ja.md#実力答えの分かる絵で測った値) にあります。

**How to read this page**

- *Edge PSNR*: PSNR (dB) measured only at edges, against the known answer. Higher is closer to the answer. This is where enlargement methods differ most.
- Results marked **[repeatable]** use only synthetic pictures drawn by the scripts in [`bench/`](bench); anyone can repeat them.
- Results marked **[private pictures]** or **[real photos]** used pictures that are not in this repository.
- All synthetic pictures share one limit: the same author wrote the pictures, the damage and the scoring. Real pictures behave less ideally, so read these numbers as an upper range.
- Not measured: neural upscalers (Real-ESRGAN, waifu2x and others) and astrophotography programs (Siril, DeepSkyStacker, AutoStakkert and others). No claim is made about them.

## 1. Comparison with other open-source, non-AI tools [repeatable]

Every tool gets the same input, and the known answer is used for scoring. The other tools are **given an advantage on purpose**; Zrebytescale is told nothing and runs with its default settings.

- Columns marked * use, for every single picture, the setting (radius, strength, number of iterations) that comes closest to the answer. A real user cannot do that, because the answer is unknown.
- Richardson-Lucy is also told the true blur. Drizzle is told the true shifts and the best `pixfrac`.
- Versions: OpenCV 5.1.0, scikit-image 0.26.0, drizzle 3.1.0, sep 1.4.1, PlanetarySystemStacker 0.9.9, Zrebytescale 0.13.0 development version (the measured methods are the same as in 0.12.0). `moon` was measured again with 0.14.0.
- The pictures come from drawing scripts that were also used while Zrebytescale was being developed, with other random seeds. That favours Zrebytescale; the size of the effect is unknown.

### One picture, 2x

18 pictures (9 kinds, 2 seeds): `python bench/compare.py single`. Edge PSNR in dB, higher is better, best in bold.

| Damage | Pictures | bicubic | Lanczos-4 | unsharp mask* | Richardson-Lucy* | auto | kirei | kukkiri |
|---|---|---|---|---|---|---|---|---|
| none | faces (2) | 22.8 | 22.9 | 23.2 | 23.0 | 24.3 | 25.6 | **26.3** |
| none | signs, balloons, subtitles (6) | 20.0 | 20.3 | 20.6 | 20.7 | 21.6 | 22.1 | **22.4** |
| none | thin lines, small text (4) | 18.3 | 18.6 | 19.1 | 18.9 | 19.9 | 20.8 | **20.9** |
| none | leaves, cloth, patterns (6) | 21.8 | 22.0 | 22.3 | 22.4 | **23.2** | 23.1 | 23.1 |
| blur 0.6 px | faces (2) | 19.9 | 20.0 | 22.1 | 21.9 | 20.6 | **26.0** | **26.0** |
| blur 0.6 px | signs, balloons, subtitles (6) | 16.9 | 17.0 | 19.4 | 19.5 | 17.5 | 23.2 | **23.4** |
| blur 0.6 px | thin lines, small text (4) | 15.2 | 15.3 | 17.7 | 17.2 | 15.7 | **19.8** | 19.7 |
| blur 0.6 px | leaves, cloth, patterns (6) | 18.6 | 18.7 | 21.0 | 21.3 | 19.2 | **22.6** | 22.4 |
| blur 1.0 px | faces (2) | 17.8 | 17.8 | 19.6 | 19.3 | 17.9 | 23.6 | **24.1** |
| blur 1.0 px | signs, balloons, subtitles (6) | 14.7 | 14.7 | 16.6 | 16.4 | 14.9 | 20.3 | **20.7** |
| blur 1.0 px | thin lines, small text (4) | 13.3 | 13.3 | 14.9 | 14.5 | 13.4 | 16.1 | **16.2** |
| blur 1.0 px | leaves, cloth, patterns (6) | 16.5 | 16.5 | 18.4 | 18.3 | 16.6 | **19.4** | 19.3 |
| blur 0.7 px and JPEG 55 | faces (2) | 18.6 | 18.7 | 19.8 | 19.7 | 18.8 | 21.0 | **21.5** |
| blur 0.7 px and JPEG 55 | signs, balloons, subtitles (6) | 15.6 | 15.7 | 17.0 | 17.0 | 15.7 | 17.6 | **17.8** |
| blur 0.7 px and JPEG 55 | thin lines, small text (4) | 14.2 | 14.2 | 15.5 | 15.4 | 14.3 | 16.2 | **16.4** |
| blur 0.7 px and JPEG 55 | leaves, cloth, patterns (6) | 17.1 | 17.1 | 17.8 | **17.9** | 17.1 | 17.7 | 17.6 |

SSIM of the same pictures:

| Damage | Pictures | bicubic | Lanczos-4 | unsharp mask* | Richardson-Lucy* | auto | kirei | kukkiri |
|---|---|---|---|---|---|---|---|---|
| none | faces (2) | 0.897 | 0.896 | 0.906 | 0.903 | 0.914 | 0.940 | **0.946** |
| none | signs, balloons, subtitles (6) | 0.908 | 0.907 | 0.916 | 0.914 | 0.938 | 0.948 | **0.951** |
| none | thin lines, small text (4) | 0.895 | 0.895 | 0.911 | 0.908 | 0.930 | **0.937** | **0.937** |
| none | leaves, cloth, patterns (6) | 0.866 | 0.871 | 0.886 | 0.889 | 0.898 | **0.902** | **0.902** |
| blur 0.6 px | faces (2) | 0.815 | 0.820 | 0.837 | 0.831 | 0.830 | 0.922 | **0.927** |
| blur 0.6 px | signs, balloons, subtitles (6) | 0.816 | 0.821 | 0.858 | 0.851 | 0.838 | 0.942 | **0.944** |
| blur 0.6 px | thin lines, small text (4) | 0.791 | 0.796 | 0.842 | 0.828 | 0.813 | **0.884** | 0.883 |
| blur 0.6 px | leaves, cloth, patterns (6) | 0.710 | 0.716 | 0.829 | 0.841 | 0.746 | **0.870** | 0.864 |
| blur 1.0 px | faces (2) | 0.734 | 0.733 | 0.745 | 0.737 | 0.735 | 0.860 | **0.866** |
| blur 1.0 px | signs, balloons, subtitles (6) | 0.696 | 0.696 | 0.760 | 0.742 | 0.703 | 0.894 | **0.899** |
| blur 1.0 px | thin lines, small text (4) | 0.682 | 0.682 | 0.738 | 0.721 | 0.686 | 0.794 | **0.798** |
| blur 1.0 px | leaves, cloth, patterns (6) | 0.525 | 0.524 | 0.682 | 0.685 | 0.538 | **0.733** | 0.727 |
| blur 0.7 px and JPEG 55 | faces (2) | 0.750 | 0.751 | 0.749 | 0.740 | 0.755 | 0.803 | **0.812** |
| blur 0.7 px and JPEG 55 | signs, balloons, subtitles (6) | 0.717 | 0.718 | 0.714 | 0.701 | 0.723 | 0.803 | **0.809** |
| blur 0.7 px and JPEG 55 | thin lines, small text (4) | 0.693 | 0.693 | 0.701 | 0.689 | 0.701 | 0.766 | **0.770** |
| blur 0.7 px and JPEG 55 | leaves, cloth, patterns (6) | 0.560 | 0.560 | 0.610 | **0.619** | 0.564 | 0.606 | 0.601 |

Counted picture by picture against the best of the four other methods (edge PSNR):

| Damage | auto closer | kirei closer | kukkiri closer | kirei, mean difference | kirei, worst case |
|---|---|---|---|---|---|
| none | 18 of 18 | 17 of 18 | 17 of 18 | +1.3 dB | −0.0 dB |
| blur 0.6 px | 0 of 18 | 17 of 18 | 17 of 18 | +2.5 dB | −0.3 dB |
| blur 1.0 px | 0 of 18 | 16 of 18 | 16 of 18 | +2.3 dB | −1.5 dB |
| blur 0.7 px and JPEG 55 | 0 of 18 | 11 of 18 | 11 of 18 | +0.4 dB | −0.9 dB |

What this shows:

- `kirei` and `kukkiri` are ahead on faces, signs and line art, most clearly when the input is blurred.
- **`auto` does not remove blur.** It leads on clean input, but on blurred input a well-chosen sharpening filter is 1–2 dB closer to the answer. Use `kirei` for blurred pictures.
- On leaves, cloth and patterns with JPEG damage, Richardson-Lucy with the best setting is slightly closer (17.9 against 17.7 dB).

### Blurs that are not a bell curve: a known weakness

Zrebytescale reads every blur as a bell curve (Gaussian), the same in all directions. This test uses other shapes: an out-of-focus disc (radius 1.5 input px) and camera shake along a line (4 input px). 9 pictures, `python bench/compare.py blurs`. Edge PSNR, average of all 9; Richardson-Lucy is told the exact shape, `--shake` the length and angle.

| Blur | bicubic | unsharp mask* | Richardson-Lucy* | auto | kirei | kukkiri | kirei `--unshake` | kirei `--shake` (0.18.0) |
|---|---|---|---|---|---|---|---|---|
| out of focus | 16.5 | 17.7 | **18.4** | 16.5 | 17.9 | 18.0 | 17.9 | |
| camera shake | 16.0 | 16.2 | 18.3 | 16.0 | 15.8 | 15.9 | 16.1 | **19.2** |

- Out of focus: `kirei` gains 1.5 dB over plain enlargement and is 0.5 dB behind Richardson-Lucy, which knows the true blur.
- **A shake as short as this one (4 px) is not repaired by itself.** `--unshake` (0.17.0) recognised it in 1 of the 9 pictures and left the other 8 alone; without it, `kirei` is on average 0.1 dB *worse* than plain enlargement. Set by hand (`--shake`, or the live preview of `zrebytescale ui`), it is: +3.2 dB with the right values. What small errors cost is shown below. Longer shake is the next table.

### Camera shake (`--unshake`)

Nothing but the picture is given: direction, length and curve of the shake are read from it. Edge PSNR at the same size, without enlargement. "Path known" is the same repair told the true movement: what perfect reading would give. Noise sigma 1; the pictures were not used while the method was made, except one of the five phone photos. `python bench/shake.py --seed 104`, and for the last row `--only sheet --kinds hand`, seeds 1 to 5.

| Shake | pictures | shaken | `--unshake` | path known | repaired |
|---|---|---|---|---|---|
| straight, 9 px | 10 | 16.3 | **21.2** | 23.0 | 8 |
| curved, 8 px | 10 | 17.4 | **21.8** | 25.8 | 5 |
| straight, 16 px | 10 | 14.9 | **19.1** | 20.3 | 8 |
| phone turning during the photo, about 10 px, JPEG | 5 | 14.7 | **16.5** | 19.2 | 3 |
| not shaken, sharp | 10 | 27.5 | 27.5 | | 0 |
| not shaken, blurred 2 px, JPEG | 10 | 15.9 | 15.9 | | 0 |

- "Repaired" counts the pictures in which the shake was recognised with certainty. The others are returned as they were. None of the 55 pictures became worse, and no unshaken picture was mistaken for a shaken one. One sharp picture of cloth was mistaken at first; the check that now prevents this was added because of it, so that row is not an independent test. Apart from this table, 12 more sharp pictures of cloth and patterns were all left alone.
- Shorter shakes are usually not recognised. They can be set by hand (`--shake`, 0.18.0). `python bench/shake.py --hand --seed 104`, 10 pictures per row, smoothing 2 (the default); "missed" is 20 % too long and 10 degrees off:

  | Short shake | shaken | `--shake`, right | `--shake`, missed |
  |---|---|---|---|
  | drawing, 3 px | 20.2 | **24.4** | 22.9 |
  | photo, 3 px | 18.5 | **20.0** | 19.9 |
  | drawing, 6 px | 17.1 | **21.7** | 18.5 |
  | photo, 6 px | 16.1 | **18.1** | 17.5 |

  With smoothing 1 the right values gain another 1.6 to 2.7 dB, but errors cost more: at 6 px, 7 of 10 drawings became worse than the shaken picture when missed (with smoothing 2: 1 of 10).
- Real phone photos gain less than these self-made ones: in 2 short-shake photos of a screen [private pictures], set by hand, edges became a little clearer and the screen's stripes weaker, but no letters became readable that were not readable before. A real shake is rarely a perfectly straight line, and the camera's own sharpening and noise removal have already changed the picture.
- **Small letters usually stay unreadable**, even when the smear is gone: their strokes had already run into each other.
- Tried on 7 shaken photos of a screen, taken with a phone [private pictures]: in 1 some of the lines became readable, with ghosts and ripples around them, 2 became clearer without becoming readable, 4 were left alone (short shake, or a turn around a sharp centre).

### Eight hand-held photos into one, 2x

10 sets (5 kinds, 2 seeds), shifts up to 1.5 px, noise sigma 2: `python bench/compare.py frames`

| | edge PSNR | PSNR | SSIM |
|---|---|---|---|
| one photo, OpenCV bicubic | 20.3 | 23.7 | 0.865 |
| align + average (scikit-image, SciPy) | 20.7 | 24.1 | 0.883 |
| drizzle, true shifts, best `pixfrac`* | 21.6 | 25.1 | 0.910 |
| drizzle + Richardson-Lucy, true shifts, best setting* | 23.7 | 27.1 | 0.940 |
| **Zrebytescale `stack`** | **29.2** | **32.0** | **0.972** |

`stack` with its default settings also redraws lines, which helps on these line-heavy pictures.

### Sixteen photos of a night sky

10 synthetic skies, each with 132 stars including 6 close pairs: `python bench/compare.py sky --seeds 101 102 103 104 105 106 107 108 109 110`

| | stars found | false stars | position error of bright stars | pairs separated (of 6) |
|---|---|---|---|---|
| drizzle + sep, threshold with the most correct stars* | 76.8 | 2.5 | 0.033 px | 0 |
| drizzle + sep, threshold with at most 1 false star* | 72.4 | 0.5 | 0.030 px | 0 |
| **Zrebytescale `sky`** | **86.4** | **0.0** | **0.011 px** | **4.8** |

Drizzle was made to preserve brightness while combining dithered photos, not to undo the blur of the atmosphere, so separating close pairs is not its purpose.

### 200 frames of a planet or the Moon, against PlanetarySystemStacker

PlanetarySystemStacker (PSS, GPLv3, version 0.9.9) is an established open-source program for the same task. Both programs read the same six 16-bit SER videos: three drawn planets and three areas of the Moon, 200 frames each, turbulence simulated from wavefronts (D/r0 = 3 to 6). Two of the three Moon areas overlap areas used for tuning, by about 6 %. PSNR in dB after removing shift, gain and offset, average of six:

| | against the ideal telescope image | against the true scene |
|---|---|---|
| best single frame | 30.0 | 26.9 |
| PSS, stacked, default settings, not sharpened | 33.7 | 28.4 |
| PSS + sharpening tuned on the other five videos | 36.1 | 31.4 |
| PSS + sharpening computed from the answer* | 41.2 | 34.8 |
| Zrebytescale `moon` 0.13.0, default settings | 42.1 | 34.7 |
| **Zrebytescale `moon` 0.14.0, default settings** | **43.5** | **35.3** |

- Against PSS with a sharpening chosen without the answer, `moon` was closer on 6 of 6 videos in both columns. Against PSS with the sharpening computed from the answer (which no user can do), version 0.14.0 was closer on 6 of 6 against the ideal telescope image; against the true scene it was closer on 4, equal on 1 and behind on 1 (the ringed planet, by 0.5 dB).
- Version 0.13.0 was tuned without these six videos. **Version 0.14.0 was not**: they were among the 34 videos looked at while it was tuned, so its row is somewhat favourable.
- `moon` can overstate medium-sized contrast, on the Moon by up to 20 % in these tests.
- **PSS is much faster**: about 1 second against 4–8 seconds for these videos, and under 30 seconds against 142 seconds for a real video of 2,271 frames.
- PSS was run from its command line. Its sharpening layers were reproduced by formula without the optional bilateral and noise filters. A skilled user working by eye may do better than the third row.
- The Moon areas come from NASA/GSFC/Arizona State University images (public domain) and are not in this repository. The planet videos can be written with `python bench/moonvideo.py --write FOLDER`.

## 2. Illustrations and anime

### Damaged pictures, 4x [private pictures]

*Measured with version 0.1.0. Cannot be repeated outside, because the pictures are not published; section 1 is the repeatable counterpart.*

Large pictures were shrunk to 1/4 with blur, noise, JPEG or colour damage added, then enlarged 4x. None of them were used for tuning. Edge PSNR; in brackets, the share of characters that stay legible.

| Pictures and damage | bicubic | auto | kirei | kukkiri |
|---|---|---|---|---|
| 5 signs, balloons, subtitles: strong blur | 14.6 (47 %) | 15.2 (60 %) | 19.6 (90 %) | **19.9 (89 %)** |
| Same 5: blur and JPEG | 15.3 (67 %) | 15.4 (63 %) | 17.1 (83 %) | **17.4 (82 %)** |
| 8 characters: weak blur | 23.1 | 23.6 | **26.1** | 25.7 |
| 8 characters: strong blur | 21.4 | 22.5 | **24.4** | 24.0 |
| 8 characters: colour damage | 22.0 | 22.1 | **23.5** | 23.2 |
| 8 characters: blur and JPEG | 21.7 | 21.7 | **22.6** | 22.4 |
| 4 backgrounds: weak blur | 19.8 | 20.0 | **20.8** | 20.6 |
| 4 backgrounds: strong blur | 18.9 | 19.1 | **20.1** | 19.8 |

### Undamaged pictures [private pictures]

*Measured with version 0.1.0. Cannot be repeated outside.*

| Pictures | Lanczos | auto |
|---|---|---|
| 25 painted backgrounds, 2x | 26.8 | **27.5** |
| 7 line drawings, 2x | 22.5 | **30.4** |
| 25 painted backgrounds, 4x (`crop`) | 22.2 | **22.5** |
| 7 line drawings, 4x (`crop`) | 20.3 | **27.4** |

Line drawings gain a lot; painted backgrounds gain little.

### Backgrounds that were out of focus, 2x [repeatable: `bench/depth.py`]

PSNR of the background only, average of 3 pictures.

| Defocus (sigma, input px) | bicubic | kirei | kukkiri |
|---|---|---|---|
| 1.5 | 24.6 | 24.7 | **28.1** |
| 2.6 | 21.9 | 21.9 | **23.6** |
| 4.0 | 20.0 | 20.0 | **21.1** |

Soft clouds are the opposite case: `kirei` 45.1, `kukkiri` 40.4. Things that are soft by nature should not be sharpened.

### Copying detail from a sharp picture (`--from`), 3x [repeatable: `bench/borrow.py`]

| The sharp picture differs by | bicubic | kirei | with `--from` | copied |
|---|---|---|---|---|
| nothing | 16.4 | 18.6 | **35.8** | 99 % |
| 5° rotation and scale | 16.6 | 19.2 | **32.1** | 99 % |
| evening light | 17.7 | 19.7 | **33.7** | 96 % |
| one eye closed | 16.7 | 18.7 | **28.6** | 90 % |
| the person moved | 17.5 | 21.7 | **26.1** | 72 % |
| a different person | 16.4 | 18.6 | 18.6 | 0 % |

### Is the origin map right? [repeatable: `bench/origin.py`]

Six synthetic pictures, 144 px, 2x. Ranges are over the pictures. "False alarm": share of the true answer called "different from the input". "Found": share of an added line and disc called "different", by how far (of 255) they are off.

| Input | false alarm | found: 10 off | 20 | 30 | 45 |
|---|---|---|---|---|---|
| no blur, no compression | 0.0 % | 56–94 % | 70–100 % | 95–100 % | 100 % |
| blur 1.1 px | 0–0.5 % | 55–86 % | 71–97 % | 86–100 % | 97–100 % |
| blur 1.8 px | 0–0.4 % | 45–75 % | 69–93 % | 77–96 % | 85–98 % |
| blur 0.6 px, JPEG 80 | 0–0.3 % | 7–42 % | 50–81 % | 64–93 % | 79–100 % |

Mean error of the `kirei` result against the true answer (0–255), by class of the map:

| Input | information of the input | estimated | different |
|---|---|---|---|
| no blur, no compression | 0–5 | 6–20 | almost none |
| blur 1.1 px | 2–8 | 7–28 | 18–39 (at most 0.5 % of the picture) |
| blur 1.8 px | 3–13 | 9–46 | 32 (one picture only, 3 % of it) |
| blur 0.6 px, JPEG 80 | 2–17 | 15–34 | almost none |

Repairing with `--fit`: "different" falls from 2.7 to 0.6 % on the worst picture and from at most 0.5 % to almost none on the others. The error against the true answer hardly changes (17.46 to 17.39 on the worst picture). A line and a disc added on purpose, 90 levels off, fade to 2–8 % of their strength.

Version 0.15.0 wrongly called up to about a tenth of a correct picture "different" on strongly blurred pictures and along the edges of crops; this is fixed in 0.16.0.

### Flicker in sequences, 2x [repeatable: `bench/flicker.py`]

Change of the error from frame to frame, following the motion; lower is steadier. H.264, crf 20.

| Motion | bicubic | kirei, frame by frame | kirei, as a sequence |
|---|---|---|---|
| still | 0.1 | 0.47 | **0.02** |
| mouth moves | 0.2 | 0.65 | **0.16** |
| hair sways | **4.0** | 4.5 | 4.1 |
| person walks | **4.5** | 5.3 | 4.7 |
| camera pans | **4.7** | 5.9 | **4.7** |
| camera zooms in | 4.0 | 5.8 | **3.6** |

## 3. Hand-held photos (`stack`)

Eight photos of 480 px, noise sigma 2, 2x, edge PSNR [repeatable: `bench/perspective.py` for the last three; the others are private pictures]

| Sequence | one photo, redrawn | stack |
|---|---|---|
| street line art, hand shake | 23.7 | **31.5** |
| character line art, slow rotation | 28.3 | **35.4** |
| street line art, a person walking | 24.9 | **31.1** |
| strong perspective: looking up | 26.9 | **32.3** |
| strong perspective: street | 26.1 | **30.1** |
| strong perspective: corridor | 25.6 | **28.9** |

No gain when nothing moves (18.8 → 18.9), and little when the shifts are whole pixels (26.5 → 27.3).

## 4. Night sky (`sky`)

### Synthetic sky [repeatable: `bench/nightsky.py --measure 16`]

16 photos of 192 px, star width about 3 px, with turbulence, thin cloud, cosmic rays, satellite trails and hot pixels. The answer has 132 stars, 12 of them as 6 close pairs 1–3 px apart. The same star finder was used for all three rows.

| | stars found | false stars | position error of bright stars | pairs separated |
|---|---|---|---|---|
| one photo | 54 | 4.7 | 0.027 px | 0 |
| sigma-clipped average | 78 | 44 | 0.014 px | 0 |
| **sky** | **84** | **0.3** | **0.012 px** | **5** |

### Real photos

There is no answer for real photos, so independent photos of the same field serve as the check.

- **Hubble, infrared, 8 photos around SN 1987A** (public domain): 111 stars in one photo, 459 in the stack. Of these, 336 have a counterpart within 0.1 arcsec in visible-light photos by another camera with 3x finer pixels; about 40 are expected by chance.
- **DSLR, 12 photos of 10 s**, compared with the average of 25 others: 172 of 186 stars recovered, position scatter 0.19 px, brightness scatter 4.7 % (version 0.5.0).
- **Small colour telescope, 2 × 16 photos of 10 s**, solved separately: 67 stars in both halves and 16 in only one, position scatter 0.041 px. A plain average gives 84 in both but 148 in only one, and 0.10 px (version 0.5.0).
- **Horsehead nebula, 2 × 20 photos**, stars removed, smoothed to 32 px: correlation between the halves 0.995 / 0.993 / 0.979 in red / green / blue (version 0.11.0).
- **Mosaic of 80 photos** around the Horsehead (`--wide`): all 80 used, 1080×1920 px photos became 2076×2688 px. Star brightness agrees with the telescope maker's own mosaic within 5 % in most places; it was almost 20 % off in the corner covered by the fewest photos.

## 5. Moon, planets, Sun (`moon`)

### Synthetic videos

*Measured with version 0.14.0.* Turbulence simulated from wavefronts. PSNR in dB against the original map, which was never blurred by the telescope. The banded planet is **[repeatable: `bench/moonvideo.py`]**; the lunar maps are NASA/USGS LROC WAC (public domain).

| Video | turbulence D/r0 | best single frame | aligned average | moon |
|---|---|---|---|---|
| Moon, Ptolemaeus, 100 frames | 2 | 33.7 | 34.2 | **42.1** |
| Moon, Copernicus, 200 frames | 3 | 29.5 | 30.1 | **37.8** |
| Banded planet, 200 frames | 3 | 26.5 | 26.3 | **35.6** |
| Banded planet, 200 frames | 4 | 26.6 | 26.5 | **35.0** |
| Moon, Tycho, 200 frames | 4 | 27.4 | 27.4 | **35.9** |
| Moon, Ptolemaeus, 200 frames | 5 | 28.2 | 28.7 | **34.5** |
| Moon, Copernicus, 200 frames | 6 | 29.8 | 29.7 | **35.8** |

The blur estimate was tuned on 34 synthetic videos that include these seven. On four videos made after tuning (D/r0 = 3 to 7) the average rose from 33.2 dB (0.13.0) to 34.4 dB, and from 38.7 dB to 41.0 dB against the ideal telescope image.

### Real videos

- **Sunspots, 8 cm telescope, 3 × 200 frames**: correlation with an expert's independent multi-frame blind deconvolution of the same video .90 / .97 / .99 (`--lens 0`: .95 / .99 / .996).
- **Saturn, 20 cm telescope, 2,271 colour frames**: halves of even and odd frames agree at .94 for detail at 70–80 % of the telescope's limit. Single frames fall to .4 at 50 %.

## 6. Coarse video (`camera`)

### Synthetic street videos [repeatable: `bench/street.py`]

320×180 px, 40 frames, H.264. PSNR of the vehicle, and how many of the 6 plate digits a program reads correctly.

| Video | plate height | one frame | camera |
|---|---|---|---|
| day | 9.4 px | 20.0 / 5 | **21.9 / 6** |
| dark, very noisy | 9.4 px | 16.2 / 6 | **21.2 / 6** |
| strong compression | 8.4 px | 19.0 / 2 | **19.8 / 4** |
| edge of a wide-angle lens | 8.4 px | 19.2 / 3 | **20.1 / 3** |
| approaching, turning | 6.6 px | 18.8 / 4 | **20.5 / 5** |
| far | 6.6 px | 18.8 / 2 | **20.1 / 4** |
| parked | 6.6 px | 18.9 / 2 | **19.8 / 5** |
| very far | 4.7 px | 18.4 / 1 | **19.1 / 2** |

### Real cars [real photos]

*Measured with version 0.8.1. The source video is public (see [Pictures used](#pictures-used)); the preparation script is not in this repository.*

21 cars, made coarser to 1/3 and compressed, compared with the original video: +0.5 dB on average; 17 better, 2 equal, 2 worse (best +1.3, worst −0.5). Plates and faces do not become readable.

## 7. Speed and memory

*Measured with versions 0.1.0 (single pictures), 0.2.0 (sequences), 0.3.0–0.11.0 (`sky`) and 0.6.0 (`moon`).*

4 CPU cores, no GPU.

| Task | Time | Memory |
|---|---|---|
| Full HD → 4K, `auto` | 40 s | 2.2 GB |
| Full HD → 4K, `kirei` | 46 s | 1.5 GB |
| Full HD → 4K, `kukkiri` | 134 s | 1.8 GB |
| Phone photo of 2000×1500, same size, `kirei` without / with `--unshake` (0.17.0) | 52 s / 141 s | |
| Next frame of a sequence, only the mouth moves, Full HD → 4K | 1–2 s | 2.5 GB |
| `sky`, 8 photos of 2048×1536, 2x | 53 s | 2.5 GB |
| `sky --wide`, 80 colour photos of 1080×1920 | 5–8 min | |
| `moon`, 1920×1080 mono | 0.6 s per frame | 1.6 GB |

## Pictures used

Used for measuring only; none of them are in this repository.

| Title | Author | Source | Licence |
|---|---|---|---|
| Novice Observation of Variable Star del Del | Eric Tang | [Zenodo 24330573](https://zenodo.org/records/24330573) | CC BY 4.0 |
| Seestar S50 vs Seestara S30 observational data for comparison | Markus Pössel | [Zenodo 17843622](https://zenodo.org/records/17843622) | CC BY 4.0 |
| SUTO-Solar through-turbulence open image dataset | Adam Popowicz, Valeri Orlov | [Zenodo 7064324](https://zenodo.org/records/7064324) | CC BY 4.0 |
| PCA Filtering of Tortugas Mountain Observatory 0.6m Goodrich Observations of LCROSS | Paul D. Strycker, Nancy J. Chanover | [Zenodo 7258738](https://zenodo.org/records/7258738) | CC BY 4.0 |
| Saturn, 27 September 2026: seven raw planetary videos (Celestron C8, ZWO ASI585MC Air) | Mads Dørup | [Zenodo 23046062](https://zenodo.org/records/23046062) | CC BY 4.0 |
| Street Scene Video Anomaly Detection Dataset | Michael Jones, Bharathkumar Ramachandra (MERL) | [Zenodo 10870472](https://zenodo.org/records/10870472) | CC BY-SA 4.0 |
| Digital records of Brown-headed Cowbirds removing eggs and nestlings … | Christine Ribic, Kevin Ellison | [Zenodo 10780346](https://zenodo.org/records/10780346) | CC0 |
| Hubble photos around SN 1987A | NASA/ESA | Hubble archive | public domain |
| Lunar maps (LROC WAC) | NASA/USGS | USGS | public domain |

The private illustrations and backgrounds were supplied by the author of this software and are not published.
