"""線の正本 (vecline.py, 12-13): a drawing's lines taken out, short breaks filled, cleaned, made curves with a width
at each point, drawn back and compared with the drawing in px."""
import unittest

import cv2
import numpy as np

from zrebytescale.draw import vecline as V


def _picture(gap=0, far_gap=0):
    """White RGBA 200x160: a ring (r 40; OpenCV's thickness 3 is about 5 px of ink), a straight line with a break
    of `gap` px between its ends' centres (the round ends take 5 px of it), and a line with a gap of `far_gap` px
    (two lines meant apart)."""
    im = np.full((160, 200, 3), 255, np.uint8)
    cv2.circle(im, (60, 70), 40, (30, 20, 20), 3, cv2.LINE_AA)
    cv2.line(im, (120, 30), (150 - gap // 2, 30), (30, 20, 20), 3, cv2.LINE_AA)
    cv2.line(im, (150 + (gap + 1) // 2, 30), (185, 30), (30, 20, 20), 3, cv2.LINE_AA)
    if far_gap:
        cv2.line(im, (120, 120), (150, 120), (30, 20, 20), 3, cv2.LINE_AA)
        cv2.line(im, (150 + far_gap, 120), (185, 120), (30, 20, 20), 3, cv2.LINE_AA)
    return np.dstack([im, np.full((160, 200), 255, np.uint8)])


class VecLineTest(unittest.TestCase):
    def test_a_ring_becomes_one_closed_stroke_with_its_width(self):
        vec = V.take(_picture())
        ring = [s for s in vec["strokes"] if s["closed"]]
        self.assertEqual(len(ring), 1)
        xs = np.array([p[0] for p in ring[0]["points"]])
        ys = np.array([p[1] for p in ring[0]["points"]])
        r = np.hypot(xs - 60, ys - 70)
        self.assertLess(abs(float(np.median(r)) - 40), 0.6)                  # the centre line, to a fraction of a px
        pic = _picture()
        drawn = float(((255 - pic[20:40, 60, 0].astype(float)) / (255 - 30)).sum())   # the ink across the ring
        self.assertLess(abs(float(np.median(ring[0]["width"])) - drawn), 0.6)          # its width kept
        self.assertLess(len(ring[0]["points"]), 80)                          # a curve's few points, not every pixel

    def test_a_short_break_is_filled_and_marked(self):
        vec = V.take(_picture(gap=8))
        top = [s for s in vec["strokes"] if not s["closed"] and min(p[1] for p in s["points"]) < 40]
        self.assertEqual(len(top), 1)                                        # one line again
        self.assertEqual(len(vec["filled"]), 1)                              # the place filled is written down
        x, y = vec["filled"][0]["at"]
        self.assertLess(abs(x - 150), 4)
        self.assertLess(abs(y - 30), 2)

    def test_lines_meant_apart_stay_apart(self):
        vec = V.take(_picture(far_gap=14))
        low = [s for s in vec["strokes"] if min(p[1] for p in s["points"]) > 100]
        self.assertEqual(len(low), 2)

    def test_drawn_back_it_matches_the_drawing(self):
        pic = _picture(gap=8)
        vec = V.take(pic)
        got = V.compare(pic, vec)
        self.assertLessEqual(got["off_mean_px"], 0.5)
        self.assertGreaterEqual(got["found"], 0.95)                          # the drawing's lines the curves cover
        self.assertGreaterEqual(got["true"], 0.95)                           # the curves' ink on the drawing's lines
        self.assertTrue(got["pass"])

    def test_a_cut_out_figure_without_a_drawn_edge_gets_its_outline(self):
        im = np.zeros((120, 120, 4), np.uint8)
        cv2.circle(im, (60, 60), 35, (200, 150, 120, 255), -1, cv2.LINE_AA)     # a skin-coloured disc, no line
        with_edge = V.take(im)
        without = V.take(im, outline=False)
        self.assertEqual(len(without["strokes"]), 0)
        ring = [s for s in with_edge["strokes"] if s["closed"]]
        self.assertEqual(len(ring), 1)
        r = np.hypot(*(np.array(ring[0]["points"]) - 60).T)
        self.assertLess(abs(float(np.median(r)) - 34), 2.5)                  # just inside the edge

    def test_many_short_strokes_on_a_large_picture_draw_quickly(self):
        import time
        rng = np.random.default_rng(1)
        strokes = []
        for i in range(300):
            x, y = rng.uniform(50, 1450, 2)
            strokes.append({"id": i + 1, "points": [[x, y], [x + 15, y + 5], [x + 30, y]], "width": [2, 3, 2],
                            "closed": False, "colour": [30, 20, 20], "part": None, "curve": "catmull-rom"})
        vec = {"version": V.VERSION, "size": [1500, 1500], "strokes": strokes, "filled": []}
        t = time.time()
        pic = V.draw(vec)
        self.assertLess(time.time() - t, 3.0)
        self.assertGreater(int((pic[..., 3] > 128).sum()), 300 * 60)

    def test_tidy_joins_pieces_that_go_on_drops_specks_and_keeps_corners(self):
        def st(i, pts, closed=False):
            return {"id": i, "points": pts, "width": [2.0] * len(pts), "closed": closed, "colour": [0, 0, 0],
                    "part": None, "curve": "catmull-rom"}
        vec = {"version": V.VERSION, "size": [200, 200], "filled": [], "strokes": [
            st(1, [[10, 50], [40, 50], [70, 50]]), st(2, [[77, 50], [100, 50], [130, 50]]),      # one line, 7 px apart
            st(3, [[10, 100], [60, 100]]), st(4, [[66, 104], [66, 150]]),                      # a corner: stays two
            st(5, [[150, 150], [152, 150]]),                                                   # a speck
            st(6, [[160, 20], [164, 20], [164, 24], [160, 24]], closed=True),                  # a small closed ring
            st(7, [[10, 180], [40, 180]]), st(8, [[80, 180], [47, 180]]), st(9, [[87, 180], [120, 180]])]}  # middle reversed
        got = V.tidy(vec)
        lines = got["strokes"]
        self.assertEqual(len(lines), 5)
        chain = [s for s in lines if [10, 180] in (s["points"][0], s["points"][-1])][0]
        xs = [p[0] for p in chain["points"]]
        self.assertTrue(xs == sorted(xs) or xs == sorted(xs, reverse=True))
        self.assertEqual(len(xs), 6)
        joined = [s for s in lines if s["points"][0] == [10, 50] or s["points"][-1] == [10, 50]]
        self.assertEqual(len(joined), 1)
        self.assertEqual(len(joined[0]["points"]), 6)
        self.assertEqual(got["tidy"], {"joined": 3, "dropped": 1, "bridged": 0})
        self.assertTrue(any(s["closed"] for s in lines))                                  # small rings (eyes) kept

    def _st(self, i, pts):
        return {"id": i, "points": pts, "width": [2.0] * len(pts), "closed": False, "colour": [0, 0, 0],
                "part": None, "curve": "catmull-rom"}

    def test_an_end_short_of_a_line_is_carried_onto_it_where_the_ink_goes_on(self):
        vec = {"version": V.VERSION, "size": [100, 100], "filled": [], "strokes": [
            self._st(1, [[10, 50], [50, 50], [90, 50]]),             # a line
            self._st(2, [[50, 10], [50, 30], [50, 45]])]}            # a line stopping 5 px short of it (a T)
        ink = np.zeros((100, 100), np.float32)
        ink[49:52, 10:91] = 1.0
        ink[10:50, 49:52] = 1.0                                      # the drawing goes on to the line
        got = V.tidy(vec, ink=ink)
        t = [s for s in got["strokes"] if s["points"][0] == [50, 10] or s["points"][-1] == [50, 10]][0]
        end = t["points"][-1] if t["points"][0] == [50, 10] else t["points"][0]
        self.assertLess(abs(end[1] - 50), 1.0)
        self.assertEqual(got["tidy"]["bridged"], 1)

    def test_no_ink_in_the_gap_no_bridge(self):
        vec = {"version": V.VERSION, "size": [100, 100], "filled": [], "strokes": [
            self._st(1, [[10, 50], [50, 50], [90, 50]]), self._st(2, [[50, 10], [50, 30], [50, 45]])]}
        ink = np.zeros((100, 100), np.float32)
        ink[49:52, 10:91] = 1.0
        ink[10:46, 49:52] = 1.0                                      # the drawing stops where the stroke stops
        got = V.tidy(vec, ink=ink)
        self.assertEqual(got["tidy"]["bridged"], 0)

    def test_strands_side_by_side_are_not_tied_together(self):
        vec = {"version": V.VERSION, "size": [100, 100], "filled": [], "strokes": [
            self._st(1, [[10, 40], [35, 40], [60, 40]]),             # a strand ending beside ...
            self._st(2, [[10, 44], [45, 44], [80, 44]])]}            # ... the next strand, 4 px away
        got = V.tidy(vec)
        self.assertEqual(got["tidy"]["bridged"], 0)

    def test_ridges_keep_strands_side_by_side_apart(self):
        im = np.full((120, 160, 3), 255, np.uint8)
        for k in range(4):                                                   # four strands, centres 5 px apart
            cv2.line(im, (40, 40 + 5 * k), (120, 40 + 5 * k), (40, 30, 30), 2, cv2.LINE_AA)
        pic = np.dstack([im, np.full((120, 160), 255, np.uint8)])
        vec = V.take(pic, ridge=True, outline=False)
        long = [s for s in vec["strokes"] if np.ptp([p[0] for p in s["points"]]) > 50]
        self.assertEqual(len(long), 4)
        for s in long:
            self.assertLess(float(np.median(s["width"])), 4.0)               # each its own width, not the bundle's
            ys = [p[1] for p in s["points"]]
            self.assertLess(np.ptp(ys), 1.5)



if __name__ == "__main__":
    unittest.main()
