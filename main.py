#!/usr/bin/env python3
"""Pure Python 3 stdlib-only cartoon puppy renderer (2048x2048 -> 1024x1024 PNG)."""

import math
import operator
import os
import struct
import sys
import zlib


SS_W = 2048
SS_H = 2048
OUT_W = 1024
OUT_H = 1024


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_rgb(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    if t <= 0.0:
        return c1
    if t >= 1.0:
        return c2
    return (
        int(c1[0] + (c2[0] - c1[0]) * t + 0.5),
        int(c1[1] + (c2[1] - c1[1]) * t + 0.5),
        int(c1[2] + (c2[2] - c1[2]) * t + 0.5),
    )


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if x <= edge0:
        return 0.0
    if x >= edge1:
        return 1.0
    t = (x - edge0) / (edge1 - edge0)
    return t * t * (3.0 - 2.0 * t)


def cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 24,
) -> list[tuple[float, float]]:
    pts = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        u2 = u * u
        t2 = t * t
        x = (
            u2 * u * p0[0]
            + 3.0 * u2 * t * p1[0]
            + 3.0 * u * t2 * p2[0]
            + t2 * t * p3[0]
        )
        y = (
            u2 * u * p0[1]
            + 3.0 * u2 * t * p1[1]
            + 3.0 * u * t2 * p2[1]
            + t2 * t * p3[1]
        )
        pts.append((x, y))
    return pts


def catmull_rom(
    pts: list[tuple[float, float]], samples_per_seg: int = 12, closed: bool = True
) -> list[tuple[float, float]]:
    n = len(pts)
    if n < 3:
        return list(pts)
    out: list[tuple[float, float]] = []
    seg_count = n if closed else n - 1
    for i in range(seg_count):
        if closed:
            p0 = pts[(i - 1) % n]
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            p3 = pts[(i + 2) % n]
        else:
            p0 = pts[max(0, i - 1)]
            p1 = pts[i]
            p2 = pts[min(n - 1, i + 1)]
            p3 = pts[min(n - 1, i + 2)]
        end_j = samples_per_seg if (not closed and i == seg_count - 1) else samples_per_seg - 1
        for j in range(end_j + 1):
            t = j / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    return out


def mirror_x(
    pts: list[tuple[float, float]], cx: float = 1024.0
) -> list[tuple[float, float]]:
    return [(2.0 * cx - x, y) for x, y in pts]


class Canvas:
    def __init__(self, width: int, height: int) -> None:
        self.w = width
        self.h = height
        self.buf = bytearray(width * height * 3)

    @staticmethod
    def _alpha_tables(
        color: tuple[int, int, int], alpha: float
    ) -> tuple[bytes, bytes, bytes]:
        cr, cg, cb = color
        ia = 1.0 - alpha
        tr = bytes(int(v * ia + cr * alpha + 0.5) for v in range(256))
        tg = bytes(int(v * ia + cg * alpha + 0.5) for v in range(256))
        tb = bytes(int(v * ia + cb * alpha + 0.5) for v in range(256))
        return tr, tg, tb

    def _fill_span_opaque(
        self, row_off: int, x0: int, x1: int, strip: bytes
    ) -> None:
        if x1 > x0:
            s = row_off + x0 * 3
            e = row_off + x1 * 3
            self.buf[s:e] = strip[: e - s]

    def _fill_span_alpha(
        self,
        row_off: int,
        x0: int,
        x1: int,
        tr: bytes,
        tg: bytes,
        tb: bytes,
    ) -> None:
        if x1 > x0:
            buf = self.buf
            s = row_off + x0 * 3
            e = row_off + x1 * 3
            buf[s:e:3] = bytes(buf[s:e:3]).translate(tr)
            buf[s + 1 : e : 3] = bytes(buf[s + 1 : e : 3]).translate(tg)
            buf[s + 2 : e : 3] = bytes(buf[s + 2 : e : 3]).translate(tb)

    def fill_radial_gradient(
        self,
        cx: float,
        cy: float,
        max_r: float,
        stops: list[tuple[float, tuple[int, int, int]]],
    ) -> None:
        w, h = self.w, self.h
        buf = self.buf
        max_r2 = max_r * max_r
        # Use shift = 11 (2048 px^2 per bucket) -> ~1200 entries for 2048x2048
        shift = 11
        max_dx = max(cx, w - cx)
        max_dy = max(cy, h - cy)
        lut_len = (int(max_dx * max_dx + max_dy * max_dy) >> shift) + 4
        lut: list[bytes] = []
        for idx in range(lut_len):
            r2 = (idx + 0.5) * (1 << shift)
            t = math.sqrt(r2 / max_r2)
            if t >= 1.0:
                c = stops[-1][1]
            elif t <= stops[0][0]:
                c = stops[0][1]
            else:
                c = stops[-1][1]
                for i in range(len(stops) - 1):
                    t0, c0 = stops[i]
                    t1, c1 = stops[i + 1]
                    if t <= t1:
                        u = (t - t0) / (t1 - t0)
                        c = lerp_rgb(c0, c1, u)
                        break
            lut.append(bytes(c))

        icx = int(cx)
        icy = int(cy)
        dx2 = [(x - icx) * (x - icx) for x in range(w)]
        row_bytes = w * 3
        for y in range(h):
            dy = y - icy
            dy2 = dy * dy
            row = b"".join(lut[(d + dy2) >> shift] for d in dx2)
            off = y * row_bytes
            buf[off : off + row_bytes] = row

    def draw_circle(
        self,
        cx: float,
        cy: float,
        r: float,
        color: tuple[int, int, int],
        alpha: float = 1.0,
        feather: float = 2.5,
        radial_soft: bool = False,
        rgrad: tuple[float, float, float, tuple[int, int, int], tuple[int, int, int]] | None = None,
        clip_ellipse: tuple[float, float, float, float] | None = None,
    ) -> None:
        w, h = self.w, self.h
        buf = self.buf
        half_f = feather * 0.5
        r_out = r + half_f
        r_in = max(0.0, r - half_f)
        y0 = max(0, int(math.floor(cy - r_out)))
        y1 = min(h - 1, int(math.ceil(cy + r_out)))
        if y0 > y1:
            return

        r_out2 = r_out * r_out
        r_in2 = r_in * r_in
        cr, cg, cb = color
        opaque = alpha >= 0.999
        fast_interior = (not radial_soft) and (rgrad is None) and (clip_ellipse is None)
        strip = bytes(color) * (w + 1) if (fast_interior and opaque) else b""
        if fast_interior and not opaque:
            tr, tg, tb = self._alpha_tables(color, alpha)

        inv_f = 1.0 / max(feather, 1e-6)
        inv_r_out = 1.0 / max(r_out, 1e-6)

        if rgrad is not None:
            gx, gy, gr, gc0, gc1 = rgrad
            inv_gr = 1.0 / max(gr, 1e-6)
        if clip_ellipse is not None:
            ecx, ecy, erx, ery = clip_ellipse
            inv_erx = 1.0 / erx
            inv_ery = 1.0 / ery

        row_stride = w * 3
        for y in range(y0, y1 + 1):
            dy = y - cy
            dy2 = dy * dy
            if dy2 >= r_out2:
                continue
            dx_out = math.sqrt(r_out2 - dy2)
            xa = max(0, int(math.floor(cx - dx_out)))
            xb = min(w, int(math.ceil(cx + dx_out)) + 1)
            row_off = y * row_stride

            if fast_interior and dy2 < r_in2:
                dx_in = math.sqrt(r_in2 - dy2)
                xia = max(xa, int(math.ceil(cx - dx_in)))
                xib = min(xb, int(math.floor(cx + dx_in)))
                if xib > xia:
                    if opaque:
                        self._fill_span_opaque(row_off, xia, xib, strip)
                    else:
                        self._fill_span_alpha(row_off, xia, xib, tr, tg, tb)
                    ranges = ((xa, xia), (xib, xb))
                else:
                    ranges = ((xa, xb),)
            else:
                ranges = ((xa, xb),)

            for rx0, rx1 in ranges:
                for x in range(rx0, rx1):
                    dx = x - cx
                    d = math.sqrt(dx * dx + dy2)
                    if d >= r_out:
                        continue
                    if radial_soft:
                        t = 1.0 - d * inv_r_out
                        cov = t * t * (3.0 - 2.0 * t)
                    elif d <= r_in:
                        cov = 1.0
                    else:
                        u = (r_out - d) * inv_f
                        cov = u * u * (3.0 - 2.0 * u)

                    if clip_ellipse is not None:
                        ex = (x - ecx) * inv_erx
                        ey = (y - ecy) * inv_ery
                        ed = math.sqrt(ex * ex + ey * ey)
                        if ed >= 1.015:
                            continue
                        if ed > 0.985:
                            eu = (1.015 - ed) / 0.03
                            cov *= eu * eu * (3.0 - 2.0 * eu)

                    a = cov * alpha
                    if a <= 0.001:
                        continue
                    if rgrad is not None:
                        gd = math.sqrt((x - gx) ** 2 + (y - gy) ** 2) * inv_gr
                        if gd >= 1.0:
                            pr, pg, pb = gc1
                        else:
                            pr = int(gc0[0] + (gc1[0] - gc0[0]) * gd + 0.5)
                            pg = int(gc0[1] + (gc1[1] - gc0[1]) * gd + 0.5)
                            pb = int(gc0[2] + (gc1[2] - gc0[2]) * gd + 0.5)
                    else:
                        pr, pg, pb = cr, cg, cb

                    idx = row_off + x * 3
                    if a >= 0.999:
                        buf[idx] = pr
                        buf[idx + 1] = pg
                        buf[idx + 2] = pb
                    else:
                        ia = 1.0 - a
                        buf[idx] = int(buf[idx] * ia + pr * a + 0.5)
                        buf[idx + 1] = int(buf[idx + 1] * ia + pg * a + 0.5)
                        buf[idx + 2] = int(buf[idx + 2] * ia + pb * a + 0.5)

    def draw_ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        color: tuple[int, int, int],
        angle: float = 0.0,
        alpha: float = 1.0,
        feather: float = 2.5,
        radial_soft: bool = False,
        clip_ellipse: tuple[float, float, float, float] | None = None,
    ) -> None:
        w, h = self.w, self.h
        buf = self.buf
        ca = math.cos(angle)
        sa = math.sin(angle)
        inv_rx = 1.0 / rx
        inv_ry = 1.0 / ry
        inv_rx2 = inv_rx * inv_rx
        inv_ry2 = inv_ry * inv_ry

        half_f = feather * 0.5
        # Conservative bounding box
        rx_p = rx + half_f + 2.0
        ry_p = ry + half_f + 2.0
        bx = math.sqrt((rx_p * ca) ** 2 + (ry_p * sa) ** 2)
        by = math.sqrt((rx_p * sa) ** 2 + (ry_p * ca) ** 2)
        y0 = max(0, int(math.floor(cy - by)))
        y1 = min(h - 1, int(math.ceil(cy + by)))
        if y0 > y1:
            return

        # Quadratic coefficients for u^2 + v^2 = A*dx^2 + 2*B*dx*dy + C*dy^2
        A = ca * ca * inv_rx2 + sa * sa * inv_ry2
        B = ca * sa * (inv_rx2 - inv_ry2)
        det = inv_rx2 * inv_ry2  # A*C - B^2
        inv_A = 1.0 / A

        min_r = min(rx, ry)
        R_out = 1.0 + (half_f + 1.0) / max(min_r, 1.0)
        R_out2 = R_out * R_out
        R_in = max(0.0, 1.0 - (half_f + 1.0) / max(min_r, 1.0))
        R_in2 = R_in * R_in

        cr, cg, cb = color
        opaque = alpha >= 0.999
        fast_interior = (not radial_soft) and (clip_ellipse is None) and (R_in > 0.0)
        strip = bytes(color) * (w + 1) if (fast_interior and opaque) else b""
        if fast_interior and not opaque:
            tr, tg, tb = self._alpha_tables(color, alpha)

        if clip_ellipse is not None:
            ecx, ecy, erx, ery = clip_ellipse
            inv_erx = 1.0 / erx
            inv_ery = 1.0 / ery

        inv_f = 1.0 / max(feather, 1e-6)
        row_stride = w * 3
        for y in range(y0, y1 + 1):
            dy = y - cy
            dy2 = dy * dy
            disc_out = A * R_out2 - det * dy2
            if disc_out <= 0.0:
                continue
            mid = -B * dy * inv_A
            span_out = math.sqrt(disc_out) * inv_A
            xa = max(0, int(math.floor(cx + mid - span_out)))
            xb = min(w, int(math.ceil(cx + mid + span_out)) + 1)
            row_off = y * row_stride

            if fast_interior:
                disc_in = A * R_in2 - det * dy2
                if disc_in > 0.0:
                    span_in = math.sqrt(disc_in) * inv_A
                    xia = max(xa, int(math.ceil(cx + mid - span_in)))
                    xib = min(xb, int(math.floor(cx + mid + span_in)))
                    if xib > xia:
                        if opaque:
                            self._fill_span_opaque(row_off, xia, xib, strip)
                        else:
                            self._fill_span_alpha(row_off, xia, xib, tr, tg, tb)
                        ranges = ((xa, xia), (xib, xb))
                    else:
                        ranges = ((xa, xb),)
                else:
                    ranges = ((xa, xb),)
            else:
                ranges = ((xa, xb),)

            for rx0, rx1 in ranges:
                for x in range(rx0, rx1):
                    dx = x - cx
                    u = (dx * ca + dy * sa) * inv_rx
                    v = (-dx * sa + dy * ca) * inv_ry
                    d2 = u * u + v * v
                    if radial_soft:
                        if d2 >= 1.0:
                            continue
                        d = math.sqrt(d2)
                        t = 1.0 - d
                        cov = t * t * (3.0 - 2.0 * t)
                    else:
                        if d2 < 1e-12:
                            cov = 1.0
                        else:
                            d = math.sqrt(d2)
                            # Pixel distance approximation via gradient magnitude
                            gx = u * inv_rx
                            gy = v * inv_ry
                            grad = math.sqrt(gx * gx + gy * gy) / d
                            sd = (d - 1.0) / max(grad, 1e-6)
                            if sd >= half_f:
                                continue
                            if sd <= -half_f:
                                cov = 1.0
                            else:
                                s = (half_f - sd) * inv_f
                                cov = s * s * (3.0 - 2.0 * s)

                    if clip_ellipse is not None:
                        ex = (x - ecx) * inv_erx
                        ey = (y - ecy) * inv_ery
                        ed = math.sqrt(ex * ex + ey * ey)
                        if ed >= 1.015:
                            continue
                        if ed > 0.985:
                            eu = (1.015 - ed) / 0.03
                            cov *= eu * eu * (3.0 - 2.0 * eu)

                    a = cov * alpha
                    if a <= 0.001:
                        continue
                    idx = row_off + x * 3
                    if a >= 0.999:
                        buf[idx] = cr
                        buf[idx + 1] = cg
                        buf[idx + 2] = cb
                    else:
                        ia = 1.0 - a
                        buf[idx] = int(buf[idx] * ia + cr * a + 0.5)
                        buf[idx + 1] = int(buf[idx + 1] * ia + cg * a + 0.5)
                        buf[idx + 2] = int(buf[idx + 2] * ia + cb * a + 0.5)

    def draw_polygon(
        self,
        pts: list[tuple[float, float]],
        color: tuple[int, int, int],
        alpha: float = 1.0,
        feather: float = 2.5,
        vgrad: tuple[float, tuple[int, int, int], float, tuple[int, int, int]] | None = None,
    ) -> None:
        n = len(pts)
        if n < 3:
            return
        w, h = self.w, self.h
        buf = self.buf
        half_f = feather * 0.5
        pad = half_f + 1.5
        inv_f = 1.0 / max(feather, 1e-6)

        segs = []
        min_y_all = 1e9
        max_y_all = -1e9
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            dx = x2 - x1
            dy = y2 - y1
            l2 = dx * dx + dy * dy
            if l2 < 1e-9:
                continue
            min_ex = x1 if x1 < x2 else x2
            max_ex = x2 if x1 < x2 else x1
            min_ey = y1 if y1 < y2 else y2
            max_ey = y2 if y1 < y2 else y1
            if min_ey < min_y_all:
                min_y_all = min_ey
            if max_ey > max_y_all:
                max_y_all = max_ey
            segs.append((x1, y1, x2, y2, dx, dy, 1.0 / l2, min_ex, max_ex, min_ey, max_ey))

        y0 = max(0, int(math.floor(min_y_all - pad)))
        y1 = min(h - 1, int(math.ceil(max_y_all + pad)))
        if y0 > y1:
            return

        opaque = alpha >= 0.999
        if vgrad is None:
            cr, cg, cb = color
            strip = bytes(color) * (w + 1) if opaque else b""
            if not opaque:
                tr, tg, tb = self._alpha_tables(color, alpha)
        else:
            vy0, vc0, vy1, vc1 = vgrad
            inv_vdy = 1.0 / max(vy1 - vy0, 1e-6)

        row_stride = w * 3
        for y in range(y0, y1 + 1):
            yf = y + 0.0
            if vgrad is not None:
                vt = (yf - vy0) * inv_vdy
                row_col = lerp_rgb(vc0, vc1, vt)
                cr, cg, cb = row_col
                if opaque:
                    strip = bytes(row_col) * (w + 1)
                else:
                    tr, tg, tb = self._alpha_tables(row_col, alpha)

            # Active segments near this row + scanline intersections
            xs: list[float] = []
            active = []
            b_intervals: list[tuple[int, int]] = []
            for seg in segs:
                x1, y1s, x2, y2s, dx, dy, inv_l2, min_ex, max_ex, min_ey, max_ey = seg
                if yf < min_ey - pad or yf > max_ey + pad:
                    continue
                active.append(seg)
                # Compute tight x-interval where this segment is within pad of yf
                if abs(dy) < 1e-6:
                    bx0 = max(0, int(math.floor(min_ex - pad)))
                    bx1 = min(w, int(math.ceil(max_ex + pad)) + 1)
                else:
                    # Segment x at y +/- pad clamped to segment
                    t_a = max(0.0, min(1.0, (yf - pad - y1s) / dy))
                    t_b = max(0.0, min(1.0, (yf + pad - y1s) / dy))
                    xa_s = x1 + dx * t_a
                    xb_s = x1 + dx * t_b
                    lo = xa_s if xa_s < xb_s else xb_s
                    hi = xb_s if xa_s < xb_s else xa_s
                    bx0 = max(0, int(math.floor(lo - pad)))
                    bx1 = min(w, int(math.ceil(hi + pad)) + 1)
                if bx1 > bx0:
                    b_intervals.append((bx0, bx1))

                # Exact scanline intersection (half-open rule)
                if (y1s <= yf < y2s) or (y2s <= yf < y1s):
                    ix = x1 + (yf - y1s) * dx / dy
                    xs.append(ix)

            if not active and not xs:
                continue

            xs.sort()
            # Merge boundary intervals
            merged: list[tuple[int, int]] = []
            if b_intervals:
                b_intervals.sort()
                c0, c1 = b_intervals[0]
                for b0, b1 in b_intervals[1:]:
                    if b0 <= c1:
                        if b1 > c1:
                            c1 = b1
                    else:
                        merged.append((c0, c1))
                        c0, c1 = b0, b1
                merged.append((c0, c1))

            row_off = y * row_stride

            # 1) Fast fill solid interior spans (subtracting boundary intervals)
            num_xs = len(xs)
            for k in range(0, num_xs - 1, 2):
                s0 = max(0, int(math.ceil(xs[k])))
                s1 = min(w, int(math.floor(xs[k + 1])) + 1)
                if s1 <= s0:
                    continue
                cur = s0
                for b0, b1 in merged:
                    if b1 <= cur:
                        continue
                    if b0 >= s1:
                        break
                    if b0 > cur:
                        if opaque:
                            self._fill_span_opaque(row_off, cur, b0, strip)
                        else:
                            self._fill_span_alpha(row_off, cur, b0, tr, tg, tb)
                    cur = b1 if b1 > cur else cur
                if cur < s1:
                    if opaque:
                        self._fill_span_opaque(row_off, cur, s1, strip)
                    else:
                        self._fill_span_alpha(row_off, cur, s1, tr, tg, tb)

            # 2) Soft anti-aliased boundary pixels
            for b0, b1 in merged:
                for x in range(b0, b1):
                    # Inside parity from sorted scanline intersections
                    inside = False
                    for ix in xs:
                        if x < ix:
                            break
                        inside = not inside
                    # Minimum squared distance to active segments
                    min_d2 = 1e18
                    for x1, y1s, _x2, _y2, dx, dy, inv_l2, min_ex, max_ex, _mey, _mxey in active:
                        if x < min_ex - pad or x > max_ex + pad:
                            continue
                        t = ((x - x1) * dx + (yf - y1s) * dy) * inv_l2
                        if t < 0.0:
                            t = 0.0
                        elif t > 1.0:
                            t = 1.0
                        px = x1 + dx * t - x
                        py = y1s + dy * t - yf
                        d2 = px * px + py * py
                        if d2 < min_d2:
                            min_d2 = d2
                    d = math.sqrt(min_d2)
                    sd = -d if inside else d
                    if sd >= half_f:
                        continue
                    if sd <= -half_f:
                        cov = 1.0
                    else:
                        u = (half_f - sd) * inv_f
                        cov = u * u * (3.0 - 2.0 * u)
                    a = cov * alpha
                    if a <= 0.001:
                        continue
                    idx = row_off + x * 3
                    if a >= 0.999:
                        buf[idx] = cr
                        buf[idx + 1] = cg
                        buf[idx + 2] = cb
                    else:
                        ia = 1.0 - a
                        buf[idx] = int(buf[idx] * ia + cr * a + 0.5)
                        buf[idx + 1] = int(buf[idx + 1] * ia + cg * a + 0.5)
                        buf[idx + 2] = int(buf[idx + 2] * ia + cb * a + 0.5)

    def draw_polygon_clipped(
        self,
        pts: list[tuple[float, float]],
        clip_pts: list[tuple[float, float]],
        color: tuple[int, int, int],
        alpha: float = 1.0,
        feather: float = 18.0,
        clip_feather: float = 2.5,
        vgrad: tuple[float, tuple[int, int, int], float, tuple[int, int, int]] | None = None,
    ) -> None:
        """Draw a soft-edged filled polygon strictly clipped to clip_pts."""
        if len(pts) < 3 or len(clip_pts) < 3:
            return
        w, h = self.w, self.h
        buf = self.buf
        half_f = feather * 0.5
        pad = half_f + 1.5
        inv_f = 1.0 / max(feather, 1e-6)

        c_half_f = clip_feather * 0.5
        c_pad = c_half_f + 1.5
        c_inv_f = 1.0 / max(clip_feather, 1e-6)

        def build_segs(poly: list[tuple[float, float]]):
            res = []
            lo_y = 1e9
            hi_y = -1e9
            pn = len(poly)
            for i in range(pn):
                x1, y1 = poly[i]
                x2, y2 = poly[(i + 1) % pn]
                dx = x2 - x1
                dy = y2 - y1
                l2 = dx * dx + dy * dy
                if l2 < 1e-9:
                    continue
                min_ex = x1 if x1 < x2 else x2
                max_ex = x2 if x1 < x2 else x1
                min_ey = y1 if y1 < y2 else y2
                max_ey = y2 if y1 < y2 else y1
                if min_ey < lo_y:
                    lo_y = min_ey
                if max_ey > hi_y:
                    hi_y = max_ey
                res.append((x1, y1, x2, y2, dx, dy, 1.0 / l2, min_ex, max_ex, min_ey, max_ey))
            return res, lo_y, hi_y

        segs, min_y_p, max_y_p = build_segs(pts)
        csegs, min_y_c, max_y_c = build_segs(clip_pts)

        y0 = max(0, int(math.floor(max(min_y_p - pad, min_y_c - c_pad))))
        y1 = min(h - 1, int(math.ceil(min(max_y_p + pad, max_y_c + c_pad))))
        if y0 > y1:
            return

        opaque = alpha >= 0.999
        if vgrad is None:
            cr, cg, cb = color
            strip = bytes(color) * (w + 1) if opaque else b""
            if not opaque:
                tr, tg, tb = self._alpha_tables(color, alpha)
        else:
            vy0, vc0, vy1, vc1 = vgrad
            inv_vdy = 1.0 / max(vy1 - vy0, 1e-6)

        def scan_row(seg_list, yf: float, sp: float):
            xs: list[float] = []
            act = []
            b_int: list[tuple[int, int]] = []
            for seg in seg_list:
                x1, y1s, _x2, y2s, dx, dy, _inv_l2, min_ex, max_ex, min_ey, max_ey = seg
                if yf < min_ey - sp or yf > max_ey + sp:
                    continue
                act.append(seg)
                if abs(dy) < 1e-6:
                    bx0 = max(0, int(math.floor(min_ex - sp)))
                    bx1 = min(w, int(math.ceil(max_ex + sp)) + 1)
                else:
                    t_a = max(0.0, min(1.0, (yf - sp - y1s) / dy))
                    t_b = max(0.0, min(1.0, (yf + sp - y1s) / dy))
                    xa_s = x1 + dx * t_a
                    xb_s = x1 + dx * t_b
                    lo = xa_s if xa_s < xb_s else xb_s
                    hi = xb_s if xa_s < xb_s else xa_s
                    bx0 = max(0, int(math.floor(lo - sp)))
                    bx1 = min(w, int(math.ceil(hi + sp)) + 1)
                if bx1 > bx0:
                    b_int.append((bx0, bx1))
                if (y1s <= yf < y2s) or (y2s <= yf < y1s):
                    xs.append(x1 + (yf - y1s) * dx / dy)
            xs.sort()
            return xs, act, b_int

        def merge_intervals(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
            if not iv:
                return []
            iv.sort()
            out: list[tuple[int, int]] = []
            c0, c1 = iv[0]
            for b0, b1 in iv[1:]:
                if b0 <= c1:
                    if b1 > c1:
                        c1 = b1
                else:
                    out.append((c0, c1))
                    c0, c1 = b0, b1
            out.append((c0, c1))
            return out

        def point_cov(x: int, yf: float, xs: list[float], act, sp: float, hf: float, invf: float) -> float:
            inside = False
            for ix in xs:
                if x < ix:
                    break
                inside = not inside
            min_d2 = 1e18
            for x1, y1s, _x2, _y2, dx, dy, inv_l2, min_ex, max_ex, _mey, _mxey in act:
                if x < min_ex - sp or x > max_ex + sp:
                    continue
                t = ((x - x1) * dx + (yf - y1s) * dy) * inv_l2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                px = x1 + dx * t - x
                py = y1s + dy * t - yf
                d2 = px * px + py * py
                if d2 < min_d2:
                    min_d2 = d2
            if min_d2 >= 1e17:
                return 1.0 if inside else 0.0
            d = math.sqrt(min_d2)
            sd = -d if inside else d
            if sd >= hf:
                return 0.0
            if sd <= -hf:
                return 1.0
            u = (hf - sd) * invf
            return u * u * (3.0 - 2.0 * u)

        row_stride = w * 3
        for y in range(y0, y1 + 1):
            yf = float(y)
            cxs, cact, cb_int = scan_row(csegs, yf, c_pad)
            if not cact and not cxs:
                continue
            pxs, pact, pb_int = scan_row(segs, yf, pad)
            if not pact and not pxs:
                continue

            if vgrad is not None:
                vt = (yf - vy0) * inv_vdy
                row_col = lerp_rgb(vc0, vc1, vt)
                cr, cg, cb = row_col
                if opaque:
                    strip = bytes(row_col) * (w + 1)
                else:
                    tr, tg, tb = self._alpha_tables(row_col, alpha)

            # Determine clip active x-span (union of clip interior and clip boundary)
            clip_spans: list[tuple[int, int]] = []
            for k in range(0, len(cxs) - 1, 2):
                s0 = max(0, int(math.floor(cxs[k] - c_pad)))
                s1 = min(w, int(math.ceil(cxs[k + 1] + c_pad)) + 1)
                if s1 > s0:
                    clip_spans.append((s0, s1))
            clip_spans.extend(cb_int)
            clip_union = merge_intervals(clip_spans)
            if not clip_union:
                continue

            merged_b = merge_intervals(pb_int + cb_int)
            row_off = y * row_stride

            # 1) Fast fill solid interior spans (inside BOTH pts and clip_pts, outside boundaries)
            for k in range(0, len(pxs) - 1, 2):
                p0 = max(0, int(math.ceil(pxs[k])))
                p1 = min(w, int(math.floor(pxs[k + 1])) + 1)
                if p1 <= p0:
                    continue
                for ck in range(0, len(cxs) - 1, 2):
                    c0 = max(p0, int(math.ceil(cxs[ck])))
                    c1 = min(p1, int(math.floor(cxs[ck + 1])) + 1)
                    if c1 <= c0:
                        continue
                    cur = c0
                    for b0, b1 in merged_b:
                        if b1 <= cur:
                            continue
                        if b0 >= c1:
                            break
                        if b0 > cur:
                            if opaque:
                                self._fill_span_opaque(row_off, cur, b0, strip)
                            else:
                                self._fill_span_alpha(row_off, cur, b0, tr, tg, tb)
                        cur = b1 if b1 > cur else cur
                    if cur < c1:
                        if opaque:
                            self._fill_span_opaque(row_off, cur, c1, strip)
                        else:
                            self._fill_span_alpha(row_off, cur, c1, tr, tg, tb)

            # 2) Soft boundary pixels intersected with clip_union
            for b0, b1 in merged_b:
                for u0, u1 in clip_union:
                    x_lo = b0 if b0 > u0 else u0
                    x_hi = b1 if b1 < u1 else u1
                    if x_hi <= x_lo:
                        continue
                    for x in range(x_lo, x_hi):
                        ccov = point_cov(x, yf, cxs, cact, c_pad, c_half_f, c_inv_f)
                        if ccov <= 0.001:
                            continue
                        pcov = point_cov(x, yf, pxs, pact, pad, half_f, inv_f)
                        if pcov <= 0.001:
                            continue
                        a = pcov * ccov * alpha
                        if a <= 0.001:
                            continue
                        idx = row_off + x * 3
                        if a >= 0.999:
                            buf[idx] = cr
                            buf[idx + 1] = cg
                            buf[idx + 2] = cb
                        else:
                            ia = 1.0 - a
                            buf[idx] = int(buf[idx] * ia + cr * a + 0.5)
                            buf[idx + 1] = int(buf[idx + 1] * ia + cg * a + 0.5)
                            buf[idx + 2] = int(buf[idx + 2] * ia + cb * a + 0.5)

    def draw_polyline(
        self,
        pts: list[tuple[float, float]],
        width: float | list[float],
        color: tuple[int, int, int],
        alpha: float = 1.0,
        feather: float = 2.5,
        closed: bool = False,
    ) -> None:
        n = len(pts)
        if n < 2:
            return
        w, h = self.w, self.h
        buf = self.buf
        half_f = feather * 0.5
        inv_f = 1.0 / max(feather, 1e-6)
        cr, cg, cb = color

        if isinstance(width, (int, float)):
            radii = [float(width) * 0.5] * n
        else:
            radii = [float(v) * 0.5 for v in width]

        segs = []
        min_y_all = 1e9
        max_y_all = -1e9
        seg_count = n if closed else n - 1
        for i in range(seg_count):
            j = (i + 1) % n
            x1, y1 = pts[i]
            x2, y2 = pts[j]
            r1 = radii[i]
            r2 = radii[j]
            rmax = (r1 if r1 > r2 else r2) + half_f + 1.0
            dx = x2 - x1
            dy = y2 - y1
            l2 = dx * dx + dy * dy
            inv_l2 = 1.0 / l2 if l2 > 1e-9 else 0.0
            min_ex = (x1 if x1 < x2 else x2) - rmax
            max_ex = (x2 if x1 < x2 else x1) + rmax
            min_ey = (y1 if y1 < y2 else y2) - rmax
            max_ey = (y2 if y1 < y2 else y1) + rmax
            if min_ey < min_y_all:
                min_y_all = min_ey
            if max_ey > max_y_all:
                max_y_all = max_ey
            segs.append((x1, y1, dx, dy, inv_l2, r1, r2 - r1, min_ex, max_ex, min_ey, max_ey))

        y0 = max(0, int(math.floor(min_y_all)))
        y1 = min(h - 1, int(math.ceil(max_y_all)))
        if y0 > y1:
            return

        row_stride = w * 3
        for y in range(y0, y1 + 1):
            yf = float(y)
            active = []
            intervals: list[tuple[int, int]] = []
            for seg in segs:
                if yf < seg[9] or yf > seg[10]:
                    continue
                active.append(seg)
                bx0 = max(0, int(math.floor(seg[7])))
                bx1 = min(w, int(math.ceil(seg[8])) + 1)
                if bx1 > bx0:
                    intervals.append((bx0, bx1))
            if not intervals:
                continue
            intervals.sort()
            merged: list[tuple[int, int]] = []
            c0, c1 = intervals[0]
            for b0, b1 in intervals[1:]:
                if b0 <= c1:
                    if b1 > c1:
                        c1 = b1
                else:
                    merged.append((c0, c1))
                    c0, c1 = b0, b1
            merged.append((c0, c1))

            row_off = y * row_stride
            for b0, b1 in merged:
                for x in range(b0, b1):
                    min_sd = 1e9
                    for x1, y1s, dx, dy, inv_l2, r1, dr, min_ex, max_ex, _mey, _mxey in active:
                        if x < min_ex or x > max_ex:
                            continue
                        if inv_l2 > 0.0:
                            t = ((x - x1) * dx + (yf - y1s) * dy) * inv_l2
                            if t < 0.0:
                                t = 0.0
                            elif t > 1.0:
                                t = 1.0
                        else:
                            t = 0.0
                        px = x1 + dx * t - x
                        py = y1s + dy * t - yf
                        sd = math.sqrt(px * px + py * py) - (r1 + dr * t)
                        if sd < min_sd:
                            min_sd = sd
                    if min_sd >= half_f:
                        continue
                    if min_sd <= -half_f:
                        cov = 1.0
                    else:
                        u = (half_f - min_sd) * inv_f
                        cov = u * u * (3.0 - 2.0 * u)
                    a = cov * alpha
                    if a <= 0.001:
                        continue
                    idx = row_off + x * 3
                    if a >= 0.999:
                        buf[idx] = cr
                        buf[idx + 1] = cg
                        buf[idx + 2] = cb
                    else:
                        ia = 1.0 - a
                        buf[idx] = int(buf[idx] * ia + cr * a + 0.5)
                        buf[idx + 1] = int(buf[idx + 1] * ia + cg * a + 0.5)
                        buf[idx + 2] = int(buf[idx + 2] * ia + cb * a + 0.5)


def make_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def downscale_and_write_png(canvas: Canvas, out_path: str) -> None:
    """2x2 box average 2048x2048 -> 1024x1024 and write valid RGB PNG."""
    src_w = canvas.w
    dst_w = src_w // 2
    dst_h = canvas.h // 2
    buf = canvas.buf
    src_stride = src_w * 3

    add = operator.add
    lut = bytes((v + 2) >> 2 for v in range(1021))
    lut_get = lut.__getitem__

    scanlines = bytearray(dst_h * (1 + dst_w * 3))
    dst_row_len = 1 + dst_w * 3
    row_buf = bytearray(dst_row_len)
    row_buf[0] = 0  # PNG filter type 0 (None)

    for y in range(dst_h):
        off0 = (2 * y) * src_stride
        off1 = off0 + src_stride
        r0 = buf[off0 : off0 + src_stride]
        r1 = buf[off1 : off1 + src_stride]
        # Sum vertically in C
        vsum = list(map(add, r0, r1))
        # Sum horizontally per RGB channel and divide by 4 via LUT in C
        row_buf[1::3] = bytes(map(lut_get, map(add, vsum[0::6], vsum[3::6])))
        row_buf[2::3] = bytes(map(lut_get, map(add, vsum[1::6], vsum[4::6])))
        row_buf[3::3] = bytes(map(lut_get, map(add, vsum[2::6], vsum[5::6])))
        dst_off = y * dst_row_len
        scanlines[dst_off : dst_off + dst_row_len] = row_buf

    ihdr = struct.pack(">IIBBBBB", dst_w, dst_h, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(scanlines), level=6)

    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + make_chunk(b"IHDR", ihdr)
        + make_chunk(b"IDAT", compressed)
        + make_chunk(b"IEND", b"")
    )

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(png_bytes)


def build_puppy_scene(c: Canvas) -> None:
    cx = 1024.0

    # Palette (German Shepherd puppy: rich tan + soft velvety black markings)
    tan_main = hex_rgb("#D88E43")
    tan_light = hex_rgb("#E9A962")
    tan_shadow = hex_rgb("#B56C2A")
    tan_chest = hex_rgb("#E39E54")
    tan_chest_shade = hex_rgb("#CC833A")
    tan_muzzle = hex_rgb("#E5A45C")
    tan_muzzle_shade = hex_rgb("#D38D44")
    tan_brow = hex_rgb("#E8A257")
    gsd_black = hex_rgb("#262221")
    gsd_black_top = hex_rgb("#312C2A")
    gsd_black_deep = hex_rgb("#1B1817")
    gsd_black_sheen = hex_rgb("#48403D")
    outline = hex_rgb("#181311")
    eye_dark = hex_rgb("#2C180F")
    eye_iris = hex_rgb("#6E3E22")
    eye_pupil = hex_rgb("#180C07")
    nose_black = hex_rgb("#151110")
    nose_sheen = hex_rgb("#423634")
    tongue_pink = hex_rgb("#F4879C")
    tongue_deep = hex_rgb("#DC647D")
    tongue_light = hex_rgb("#FBB2C0")
    tongue_line = hex_rgb("#7C3141")
    blush_pink = hex_rgb("#F48395")
    collar_red = hex_rgb("#DC343A")
    collar_hi = hex_rgb("#F25B5E")
    collar_lo = hex_rgb("#A62026")
    collar_out = hex_rgb("#6B1A1D")
    gold_hi = hex_rgb("#FDE580")
    gold_mid = hex_rgb("#EBB02D")
    gold_lo = hex_rgb("#C08016")
    gold_out = hex_rgb("#754B12")
    white = (255, 255, 255)

    # ------------------------------------------------------------------
    # 1. Warm cream-to-peach radial gradient background
    # ------------------------------------------------------------------
    c.fill_radial_gradient(
        cx,
        880.0,
        1560.0,
        [
            (0.0, hex_rgb("#FFF8E8")),
            (0.42, hex_rgb("#FDE4C3")),
            (0.76, hex_rgb("#F7C298")),
            (1.0, hex_rgb("#EEA67D")),
        ],
    )

    # ------------------------------------------------------------------
    # 2. Large translucent pale bokeh circles
    # ------------------------------------------------------------------
    bokeh_list = [
        (250, 310, 200, hex_rgb("#FFFDF5"), 0.22, 46),
        (1785, 285, 230, hex_rgb("#FFF9EC"), 0.20, 52),
        (150, 860, 165, hex_rgb("#FFF7E6"), 0.18, 38),
        (1890, 910, 185, hex_rgb("#FFFDF5"), 0.20, 42),
        (515, 205, 118, white, 0.25, 26),
        (1515, 195, 132, hex_rgb("#FFFDF4"), 0.23, 30),
        (345, 1290, 150, hex_rgb("#FFF8E8"), 0.19, 34),
        (1710, 1255, 145, hex_rgb("#FFF8E8"), 0.21, 32),
        (610, 435, 76, white, 0.22, 18),
        (1430, 455, 88, white, 0.21, 20),
        (165, 1475, 95, hex_rgb("#FFF9EC"), 0.18, 22),
        (1895, 1440, 108, hex_rgb("#FFF9EC"), 0.18, 24),
    ]
    for bx, by, br, bcol, balpha, bfeather in bokeh_list:
        c.draw_circle(bx, by, br, bcol, alpha=balpha, feather=bfeather)
        # Subtle inner soft sheen on larger bokeh circles
        if br >= 130:
            c.draw_circle(bx, by, br * 0.72, white, alpha=balpha * 0.35, feather=bfeather * 1.2, radial_soft=True)

    # ------------------------------------------------------------------
    # 3. Soft green grass band along the bottom
    # ------------------------------------------------------------------
    # Back gentle rolling meadow band
    back_grass = []
    for i in range(49):
        x = (i / 48.0) * SS_W
        y = 1588.0 - 24.0 * math.sin(x * math.pi / 1024.0 + 0.5) - 12.0 * math.cos(x * math.pi / 680.0)
        back_grass.append((x, y))
    back_grass.extend([(SS_W + 10.0, SS_H + 10.0), (-10.0, SS_H + 10.0)])
    c.draw_polygon(
        back_grass,
        hex_rgb("#A2D480"),
        feather=4.0,
        vgrad=(1555.0, hex_rgb("#AEDB8A"), 1780.0, hex_rgb("#7FB864")),
    )

    # Main foreground soft green grass band
    front_grass = []
    for i in range(49):
        x = (i / 48.0) * SS_W
        y = 1648.0 + 16.0 * math.sin(x * math.pi / 960.0 - 0.8) + 8.0 * math.cos(x * math.pi / 520.0)
        front_grass.append((x, y))
    front_grass.extend([(SS_W + 10.0, SS_H + 10.0), (-10.0, SS_H + 10.0)])
    c.draw_polygon(
        front_grass,
        hex_rgb("#88C76A"),
        feather=4.0,
        vgrad=(1625.0, hex_rgb("#90CE70"), 2048.0, hex_rgb("#5C9C4A")),
    )

    # A few soft subtle grass tufts & tiny meadow wildflowers for charm
    tufts = [
        (210, 1745, -18, -62, hex_rgb("#70B158")),
        (225, 1748, 8, -74, hex_rgb("#79BA60")),
        (240, 1746, 26, -54, hex_rgb("#6AA852")),
        (430, 1695, -14, -48, hex_rgb("#74B65B")),
        (444, 1696, 12, -56, hex_rgb("#7EBF64")),
        (1610, 1700, -16, -54, hex_rgb("#74B65B")),
        (1624, 1702, 10, -62, hex_rgb("#7EBF64")),
        (1815, 1755, -22, -58, hex_rgb("#6BA953")),
        (1830, 1758, 4, -72, hex_rgb("#78B95F")),
        (1846, 1755, 24, -52, hex_rgb("#6BA953")),
    ]
    for tx, ty, dx_t, dy_t, tcol in tufts:
        pts_t = cubic_bezier(
            (tx, ty),
            (tx + dx_t * 0.25, ty + dy_t * 0.45),
            (tx + dx_t * 0.65, ty + dy_t * 0.82),
            (tx + dx_t, ty + dy_t),
            steps=10,
        )
        widths_t = [lerp(13.0, 2.5, i / (len(pts_t) - 1)) for i in range(len(pts_t))]
        c.draw_polyline(pts_t, widths_t, tcol, alpha=0.72, feather=2.5)

    # Tiny delicate daisy accents on grass sides
    daisies = [(335, 1790, 12), (1710, 1815, 13), (510, 1885, 10), (1535, 1895, 11)]
    for dx_f, dy_f, r_f in daisies:
        for k in range(5):
            ang = k * (2.0 * math.pi / 5.0)
            c.draw_circle(
                dx_f + math.cos(ang) * r_f * 0.9,
                dy_f + math.sin(ang) * r_f * 0.9,
                r_f * 0.65,
                hex_rgb("#FFFDF4"),
                alpha=0.82,
                feather=2.5,
            )
        c.draw_circle(dx_f, dy_f, r_f * 0.52, hex_rgb("#F7CE5B"), alpha=0.9, feather=2.0)

    # Soft ground contact shadow under the sitting puppy
    c.draw_ellipse(cx, 1746.0, 410.0, 74.0, hex_rgb("#35632D"), alpha=0.30, radial_soft=True)
    c.draw_ellipse(cx, 1742.0, 295.0, 44.0, hex_rgb("#2C5425"), alpha=0.25, radial_soft=True)

    # ------------------------------------------------------------------
    # 4. Small curled tail on viewer's right side (behind body)
    # ------------------------------------------------------------------
    tail_spine = catmull_rom(
        [
            (1228.0, 1618.0),
            (1345.0, 1600.0),
            (1442.0, 1528.0),
            (1474.0, 1428.0),
            (1432.0, 1362.0),
            (1366.0, 1378.0),
        ],
        samples_per_seg=10,
        closed=False,
    )
    tail_n = len(tail_spine)
    tail_w_inner = []
    tail_w_outer = []
    for i in range(tail_n):
        t = i / (tail_n - 1)
        # Fluffy base & mid-curve tapering softly to a cute curled tip
        w_val = 84.0 + 20.0 * math.sin(t * math.pi * 0.78) - 48.0 * (t * t)
        tail_w_inner.append(w_val)
        tail_w_outer.append(w_val + 20.0)

    c.draw_polyline(tail_spine, tail_w_outer, outline, feather=2.8)
    c.draw_polyline(tail_spine, tail_w_inner, tan_main, feather=2.5)
    # Classic German Shepherd black dorsal fur flowing smoothly from the saddle along the upper tail
    c.draw_polyline(
        [(x - 2.0, y - 9.0) for x, y in tail_spine],
        [v * 0.64 for v in tail_w_inner],
        gsd_black,
        alpha=0.92,
        feather=14.0,
    )
    # Soft warm underside shadow on lower tan edge of tail
    c.draw_polyline(
        [(x + 4.0, y + 12.0) for x, y in tail_spine[: int(tail_n * 0.65)]],
        [v * 0.44 for v in tail_w_inner[: int(tail_n * 0.65)]],
        tan_shadow,
        alpha=0.32,
        feather=12.0,
    )
    c.draw_circle(1372.0, 1376.0, 22.0, gsd_black_sheen, alpha=0.35, radial_soft=True)

    # ------------------------------------------------------------------
    # 5. Seated body, black saddle over the back & rich tan chest/haunches
    # ------------------------------------------------------------------
    body_ctrl = [
        (852.0, 1288.0),
        (788.0, 1408.0),
        (736.0, 1546.0),
        (752.0, 1672.0),
        (850.0, 1732.0),
        (1024.0, 1736.0),
        (1198.0, 1732.0),
        (1296.0, 1672.0),
        (1312.0, 1546.0),
        (1260.0, 1408.0),
        (1196.0, 1288.0),
        (1024.0, 1268.0),
    ]
    body_poly = catmull_rom(body_ctrl, samples_per_seg=10, closed=True)
    c.draw_polyline(body_poly, 20.0, outline, closed=True, feather=2.8)
    c.draw_polygon(
        body_poly,
        tan_main,
        feather=2.5,
        vgrad=(1310.0, tan_main, 1740.0, hex_rgb("#C97E36")),
    )

    # Black saddle draping over the back, shoulders & outer flanks (clipped to body_poly)
    left_saddle_ctrl = [
        (680.0, 1260.0),
        (884.0, 1268.0),
        (896.0, 1365.0),
        (868.0, 1475.0),
        (840.0, 1572.0),
        (792.0, 1632.0),
        (680.0, 1638.0),
    ]
    right_saddle_ctrl = mirror_x(left_saddle_ctrl, cx)
    for saddle_ctrl in (left_saddle_ctrl, right_saddle_ctrl):
        saddle_poly = catmull_rom(saddle_ctrl, samples_per_seg=10, closed=True)
        c.draw_polygon_clipped(
            saddle_poly,
            body_poly,
            gsd_black,
            feather=22.0,
            clip_feather=2.5,
            vgrad=(1290.0, gsd_black_top, 1640.0, gsd_black_deep),
        )
    # Soft glossy sheen along upper black saddle shoulders
    for side in (-1, 1):
        c.draw_ellipse(
            cx + side * 220.0,
            1455.0,
            34.0,
            78.0,
            gsd_black_sheen,
            angle=side * -0.22,
            alpha=0.28,
            radial_soft=True,
        )

    # Subtle cute sitting haunch curves on left & right sides
    for side in (-1, 1):
        hx = cx + side * 246.0
        c.draw_ellipse(hx, 1618.0, 62.0, 92.0, tan_shadow, angle=side * 0.25, alpha=0.20, radial_soft=True)
        # Gentle subtle haunch crease line
        crease = cubic_bezier(
            (cx + side * 224.0, 1560.0),
            (cx + side * 194.0, 1605.0),
            (cx + side * 190.0, 1662.0),
            (cx + side * 206.0, 1702.0),
            steps=14,
        )
        c.draw_polyline(crease, 7.5, hex_rgb("#6E3E18"), alpha=0.58, feather=2.5)

    # Rich warm tan chest / belly patch nestled neatly between legs
    belly_ctrl = [
        (1024.0, 1348.0),
        (930.0, 1392.0),
        (898.0, 1502.0),
        (924.0, 1640.0),
        (1024.0, 1690.0),
        (1124.0, 1640.0),
        (1150.0, 1502.0),
        (1118.0, 1392.0),
    ]
    belly_poly = catmull_rom(belly_ctrl, samples_per_seg=10, closed=True)
    c.draw_polygon(
        belly_poly,
        tan_chest,
        feather=10.0,
        vgrad=(1365.0, tan_chest, 1692.0, tan_chest_shade),
    )

    # Soft shadow cast by the big head onto the upper chest
    c.draw_ellipse(cx, 1364.0, 215.0, 58.0, hex_rgb("#7D491C"), alpha=0.24, radial_soft=True)

    # ------------------------------------------------------------------
    # 6. Two tiny front paws at the bottom with little toe lines (rich tan legs)
    # ------------------------------------------------------------------
    for side in (-1, 1):
        px = cx + side * 114.0  # 910 and 1138
        # Gently tapered short front leg flowing seamlessly from chest shoulder into rounded paw
        outer_x = px + side * 52.0
        inner_x = px - side * 44.0
        leg_ctrl = [
            (px + side * 66.0, 1525.0),
            (outer_x, 1626.0),
            (px + side * 68.0, 1702.0),
            (px + side * 40.0, 1749.0),
            (px, 1756.0),
            (px - side * 40.0, 1749.0),
            (px - side * 66.0, 1702.0),
            (inner_x, 1626.0),
            (px - side * 36.0, 1546.0),
            (px + side * 16.0, 1516.0),
        ]
        leg_poly = catmull_rom(leg_ctrl, samples_per_seg=8, closed=True)

        # Clean outline around the lower leg & cute rounded paw (leaving upper shoulder open to blend!)
        paw_outline_pts = catmull_rom(
            [
                (outer_x + side * 4.0, 1572.0),
                (outer_x, 1635.0),
                (px + side * 68.0, 1702.0),
                (px + side * 40.0, 1750.0),
                (px, 1758.0),
                (px - side * 40.0, 1750.0),
                (px - side * 66.0, 1702.0),
                (inner_x, 1635.0),
                (inner_x + side * 4.0, 1576.0),
            ],
            samples_per_seg=8,
            closed=False,
        )
        c.draw_polyline(paw_outline_pts, 18.0, outline, feather=2.6)
        c.draw_polygon(
            leg_poly,
            tan_main,
            feather=2.5,
            vgrad=(1520.0, tan_main, 1758.0, hex_rgb("#E5A158")),
        )
        # Soft feather blend at top of front leg so it merges seamlessly into the rich tan chest
        c.draw_ellipse(px + side * 22.0, 1542.0, 56.0, 44.0, tan_main, alpha=0.85, radial_soft=True)
        # Soft warm tan highlight on cute rounded paw top
        c.draw_ellipse(px, 1700.0, 52.0, 34.0, tan_light, alpha=0.45, radial_soft=True)

        # Two little curved toe lines on each paw (3 adorable tiny toes!)
        for toe_off in (-22.0, 22.0):
            tx = px + toe_off
            bend = -4.0 if toe_off < 0 else 4.0
            toe_curve = cubic_bezier(
                (tx, 1706.0),
                (tx + bend, 1722.0),
                (tx + bend * 0.8, 1738.0),
                (tx + bend * 0.2, 1751.0),
                steps=10,
            )
            c.draw_polyline(toe_curve, [5.5, 6.5, 7.0, 7.2, 7.2, 7.0, 6.8, 6.5, 6.0, 5.5, 5.0], outline, feather=2.0)

    # ------------------------------------------------------------------
    # 7. Thin red collar with a small round gold tag
    # ------------------------------------------------------------------
    collar_spine = cubic_bezier(
        (820.0, 1304.0),
        (930.0, 1384.0),
        (1118.0, 1384.0),
        (1228.0, 1304.0),
        steps=28,
    )
    c.draw_polyline(collar_spine, 58.0, collar_out, feather=2.6)
    c.draw_polyline(collar_spine, 42.0, collar_red, feather=2.4)
    # Top highlight & bottom shadow along the collar band
    c.draw_polyline([(x, y - 9.0) for x, y in collar_spine[2:-2]], 10.0, collar_hi, alpha=0.65, feather=3.0)
    c.draw_polyline([(x, y + 11.0) for x, y in collar_spine[2:-2]], 12.0, collar_lo, alpha=0.55, feather=3.5)

    # Small gold jump ring & round gold tag
    c.draw_circle(cx, 1392.0, 16.0, gold_out, feather=2.2)
    c.draw_circle(cx, 1392.0, 10.5, gold_mid, feather=2.0)
    c.draw_circle(cx, 1392.0, 4.5, collar_out, feather=1.8)

    tag_cy = 1444.0
    tag_r = 44.0
    # Subtle drop shadow behind tag
    c.draw_circle(cx + 3.0, tag_cy + 8.0, tag_r + 6.0, hex_rgb("#966530"), alpha=0.22, radial_soft=True)
    # Tag outer rim + metallic gold radial gradient
    c.draw_circle(cx, tag_cy, tag_r + 7.5, gold_out, feather=2.4)
    c.draw_circle(
        cx,
        tag_cy,
        tag_r,
        gold_mid,
        feather=2.2,
        rgrad=(cx - 14.0, tag_cy - 16.0, tag_r * 1.65, gold_hi, gold_lo),
    )
    # Inner embossed ring on tag
    ring_pts = [
        (cx + math.cos(i * 2.0 * math.pi / 36.0) * (tag_r - 9.5), tag_cy + math.sin(i * 2.0 * math.pi / 36.0) * (tag_r - 9.5))
        for i in range(36)
    ]
    c.draw_polyline(ring_pts, 3.2, hex_rgb("#C98A1A"), alpha=0.65, feather=1.6, closed=True)
    # Specular gleam on gold tag
    c.draw_ellipse(cx - 15.0, tag_cy - 15.0, 12.0, 6.5, white, angle=-0.55, alpha=0.82, feather=2.5)
    c.draw_circle(cx - 4.0, tag_cy - 22.0, 3.8, white, alpha=0.75, feather=1.5)

    # ------------------------------------------------------------------
    # 8. Very large round head: rich tan cheeks/lower face + black top of head
    # ------------------------------------------------------------------
    head_ctrl = [
        (1024.0, 444.0),   # crown
        (790.0, 476.0),    # upper left temple
        (600.0, 636.0),    # left upper side
        (536.0, 882.0),    # left mid side
        (560.0, 1112.0),   # chubby left cheek
        (736.0, 1288.0),   # lower left jaw
        (1024.0, 1338.0),  # chin
        (1312.0, 1288.0),  # lower right jaw
        (1488.0, 1112.0),  # chubby right cheek
        (1512.0, 882.0),   # right mid side
        (1448.0, 636.0),   # right upper side
        (1258.0, 476.0),   # upper right temple
    ]
    head_poly = catmull_rom(head_ctrl, samples_per_seg=12, closed=True)

    # Cute fluffy little fur tuft at very top of crown (black fur matching top of head)
    tuft1 = catmull_rom(
        [(986.0, 456.0), (998.0, 404.0), (1034.0, 386.0), (1046.0, 416.0), (1064.0, 454.0)],
        samples_per_seg=8,
        closed=True,
    )
    tuft2 = catmull_rom(
        [(1026.0, 456.0), (1054.0, 412.0), (1092.0, 408.0), (1094.0, 436.0), (1088.0, 464.0)],
        samples_per_seg=8,
        closed=True,
    )

    # Outline of tufts + head first, then unified fills so tufts merge cleanly
    c.draw_polyline(tuft1, 18.0, outline, closed=True, feather=2.6)
    c.draw_polyline(tuft2, 18.0, outline, closed=True, feather=2.6)
    c.draw_polyline(head_poly, 20.0, outline, closed=True, feather=2.8)

    c.draw_polygon(tuft1, gsd_black_top, feather=2.4)
    c.draw_polygon(tuft2, gsd_black_top, feather=2.4)
    c.draw_polygon(
        head_poly,
        tan_main,
        feather=2.5,
        vgrad=(460.0, hex_rgb("#E29B50"), 1340.0, hex_rgb("#CC8038")),
    )
    # Soft warm tan cheek glow & gentle lower jaw depth
    c.draw_ellipse(cx, 1288.0, 310.0, 72.0, tan_shadow, alpha=0.22, radial_soft=True)

    # Black-and-tan German Shepherd cap on top of head (clipped cleanly inside head_poly):
    # - Black center panel on top of head framing both tan eyebrow spots
    # - Rich tan on both sides of the cap sweeping smoothly down toward the cheeks
    # - ONE smooth, continuous rounded bowl arc along the front edge (no spike, points, or zigzag)
    cap_rx = 298.0
    cap_ry = 112.0
    cap_arc_y = 716.0
    cap_right_side = cubic_bezier(
        (cx + 258.0, 400.0),
        (cx + 278.0, 500.0),
        (cx + cap_rx, 610.0),
        (cx + cap_rx, cap_arc_y),
        steps=20,
    )
    cap_front_arc = [
        (
            cx + cap_rx * math.cos(math.pi * i / 48.0),
            cap_arc_y + cap_ry * math.sin(math.pi * i / 48.0),
        )
        for i in range(1, 49)
    ]
    cap_left_side = cubic_bezier(
        (cx - cap_rx, cap_arc_y),
        (cx - cap_rx, 610.0),
        (cx - 278.0, 500.0),
        (cx - 258.0, 400.0),
        steps=20,
    )
    head_cap_poly = [(cx, 385.0)] + cap_right_side + cap_front_arc + cap_left_side[1:]
    c.draw_polygon_clipped(
        head_cap_poly,
        head_poly,
        gsd_black,
        feather=34.0,
        clip_feather=2.5,
        vgrad=(444.0, gsd_black_top, 860.0, gsd_black_deep),
    )
    # Soft silky sheen on the black center panel
    c.draw_ellipse(cx, 580.0, 185.0, 102.0, gsd_black_sheen, alpha=0.28, radial_soft=True)

    # ------------------------------------------------------------------
    # 9. Long floppy ears in plush black on both sides of head
    # ------------------------------------------------------------------
    left_ear_ctrl = [
        (638.0, 622.0),   # rounded upper-inner fold on temple
        (560.0, 616.0),   # plush top arch of ear
        (466.0, 718.0),   # upper outer curve
        (376.0, 932.0),   # outer upper-mid
        (344.0, 1148.0),  # outer wide sweep
        (382.0, 1308.0),  # lower outer lobe
        (466.0, 1362.0),  # rounded bottom tip
        (556.0, 1286.0),  # lower inner curve
        (574.0, 1085.0),  # inner edge hugging cheek
        (596.0, 845.0),   # upper inner fold
        (648.0, 692.0),   # soft attachment curve
    ]
    right_ear_ctrl = mirror_x(left_ear_ctrl, cx)

    for ear_ctrl, side in ((left_ear_ctrl, -1), (right_ear_ctrl, 1)):
        ear_poly = catmull_rom(ear_ctrl, samples_per_seg=12, closed=True)
        # Soft drop shadow cast by floppy ear onto side of head
        shadow_poly = [(x - side * 14.0, y + 16.0) for x, y in ear_poly]
        c.draw_polygon(shadow_poly, hex_rgb("#4A2B12"), alpha=0.20, feather=18.0)

        # Clean outline & plush black fur fill
        c.draw_polyline(ear_poly, 20.0, outline, closed=True, feather=2.8)
        c.draw_polygon(
            ear_poly,
            gsd_black,
            feather=2.5,
            vgrad=(635.0, gsd_black_top, 1360.0, gsd_black_deep),
        )
        # Soft silky sheen along upper-outer ear curve
        c.draw_ellipse(
            cx + side * 565.0,
            885.0,
            58.0,
            155.0,
            gsd_black_sheen,
            angle=side * 0.24,
            alpha=0.38,
            radial_soft=True,
        )
        # Subtle inner-fold shading for plush 3D thickness
        c.draw_ellipse(
            cx + side * 498.0,
            1155.0,
            48.0,
            140.0,
            hex_rgb("#121010"),
            angle=side * -0.06,
            alpha=0.32,
            radial_soft=True,
        )

    # ------------------------------------------------------------------
    # 10. Rich tan lower muzzle + black mask over the top of the muzzle
    # ------------------------------------------------------------------
    muzzle_ctrl = [
        (1024.0, 1006.0),  # upper bridge between eyes
        (916.0, 1034.0),
        (838.0, 1112.0),   # left muzzle cheek
        (868.0, 1212.0),
        (1024.0, 1252.0),  # soft rounded bottom chin of muzzle
        (1180.0, 1212.0),
        (1210.0, 1112.0),  # right muzzle cheek
        (1132.0, 1034.0),
    ]
    muzzle_poly = catmull_rom(muzzle_ctrl, samples_per_seg=10, closed=True)
    c.draw_polygon(
        muzzle_poly,
        tan_muzzle,
        feather=10.0,
        vgrad=(1010.0, tan_muzzle, 1252.0, tan_muzzle_shade),
    )

    # Black mask over the top of the muzzle (smooth rounded arch clipped cleanly to muzzle_poly)
    mask_ctrl = [
        (835.0, 975.0),
        (1024.0, 965.0),
        (1213.0, 975.0),
        (1210.0, 1082.0),
        (1148.0, 1120.0),
        (1024.0, 1134.0),
        (900.0, 1120.0),
        (838.0, 1082.0),
    ]
    mask_poly = catmull_rom(mask_ctrl, samples_per_seg=10, closed=True)
    c.draw_polygon_clipped(
        mask_poly,
        muzzle_poly,
        gsd_black,
        feather=22.0,
        clip_feather=10.0,
        vgrad=(1006.0, gsd_black_top, 1135.0, gsd_black),
    )

    # ------------------------------------------------------------------
    # 11. Soft pink blush ellipses on both cheeks
    # ------------------------------------------------------------------
    c.draw_ellipse(682.0, 1084.0, 94.0, 52.0, blush_pink, angle=-0.14, alpha=0.58, radial_soft=True)
    c.draw_ellipse(1366.0, 1084.0, 94.0, 52.0, blush_pink, angle=0.14, alpha=0.58, radial_soft=True)

    # ------------------------------------------------------------------
    # 12. HUGE round dark-brown eyes with two white highlight dots each
    #     + small tan eyebrow spots above each eye
    # ------------------------------------------------------------------
    eye_y = 934.0
    eye_rx = 114.0
    eye_ry = 122.0
    for side in (-1, 1):
        ex = cx + side * 218.0  # 806 and 1242
        # Iconic small tan German Shepherd eyebrow spots above each eye (in the black forehead)
        c.draw_ellipse(
            ex + side * 8.0,
            754.0,
            40.0,
            20.0,
            tan_brow,
            angle=side * -0.26,
            alpha=0.96,
            feather=5.0,
        )

        # Subtle warm soft rim right around the eye
        c.draw_ellipse(ex, eye_y, eye_rx + 5.0, eye_ry + 5.0, hex_rgb("#482816"), alpha=0.45, feather=4.0)
        # Main dark-brown glossy eye base
        c.draw_ellipse(ex, eye_y, eye_rx, eye_ry, eye_dark, feather=2.4)
        # Warm chestnut lower-iris glow clipped strictly inside the eye ellipse
        c.draw_ellipse(
            ex,
            eye_y + 44.0,
            eye_rx * 0.88,
            eye_ry * 0.70,
            eye_iris,
            alpha=0.80,
            radial_soft=True,
            clip_ellipse=(ex, eye_y, eye_rx - 3.0, eye_ry - 3.0),
        )
        # Deep dark pupil slightly upper-centered for maximum soulful sparkle
        c.draw_ellipse(
            ex,
            eye_y - 8.0,
            eye_rx * 0.60,
            eye_ry * 0.62,
            eye_pupil,
            alpha=0.82,
            feather=8.0,
        )
        # TWO crisp white highlight dots per eye
        # 1) Big upper-left sparkle
        c.draw_circle(ex - 42.0, eye_y - 46.0, 35.0, white, alpha=0.98, feather=2.2)
        # 2) Smaller lower-right sparkle
        c.draw_circle(ex + 42.0, eye_y + 46.0, 17.5, white, alpha=0.95, feather=2.0)

    # ------------------------------------------------------------------
    # 13. Small pink tongue blep sticking out under the muzzle
    # ------------------------------------------------------------------
    tongue_ctrl = [
        (980.0, 1170.0),
        (974.0, 1230.0),
        (994.0, 1274.0),
        (1024.0, 1284.0),
        (1054.0, 1274.0),
        (1074.0, 1230.0),
        (1068.0, 1170.0),
        (1024.0, 1162.0),
    ]
    tongue_poly = catmull_rom(tongue_ctrl, samples_per_seg=10, closed=True)
    c.draw_polyline(tongue_poly, 14.0, tongue_line, closed=True, feather=2.4)
    c.draw_polygon(
        tongue_poly,
        tongue_pink,
        feather=2.2,
        vgrad=(1170.0, tongue_deep, 1280.0, tongue_pink),
    )
    # Soft light pink highlight near tip + subtle center crease on tongue
    c.draw_ellipse(1012.0, 1252.0, 22.0, 12.0, tongue_light, angle=-0.2, alpha=0.65, radial_soft=True)
    c.draw_polyline([(1024.0, 1184.0), (1024.0, 1232.0)], [6.0, 3.0], hex_rgb("#C9516B"), alpha=0.65, feather=2.2)

    # ------------------------------------------------------------------
    # 14. Cute 'w' mouth line & subtle whisker freckles
    # ------------------------------------------------------------------
    mouth_col = hex_rgb("#2A1810")
    # Short vertical philtrum below nose
    c.draw_polyline([(cx, 1104.0), (cx, 1152.0)], 11.0, mouth_col, feather=2.2)
    # Left smile curve
    left_mouth = cubic_bezier(
        (cx, 1150.0),
        (1002.0, 1196.0),
        (956.0, 1196.0),
        (932.0, 1164.0),
        steps=20,
    )
    right_mouth = mirror_x(left_mouth, cx)
    c.draw_polyline(left_mouth, 11.0, mouth_col, feather=2.2)
    c.draw_polyline(right_mouth, 11.0, mouth_col, feather=2.2)

    # Delicate tiny freckle dots on both sides of the tan lower muzzle
    freckle_col = hex_rgb("#9E622B")
    for side in (-1, 1):
        for fx, fy in ((118.0, 1136.0), (144.0, 1154.0), (112.0, 1162.0)):
            c.draw_circle(cx + side * fx, fy, 5.2, freckle_col, alpha=0.55, feather=2.0)

    # ------------------------------------------------------------------
    # 15. Small shiny black nose with a tiny white highlight
    # ------------------------------------------------------------------
    nose_ctrl = [
        (1024.0, 1028.0),
        (974.0, 1034.0),
        (962.0, 1064.0),
        (986.0, 1096.0),
        (1024.0, 1108.0),
        (1062.0, 1096.0),
        (1086.0, 1064.0),
        (1074.0, 1034.0),
    ]
    nose_poly = catmull_rom(nose_ctrl, samples_per_seg=10, closed=True)
    # Subtle soft rim so glossy nose reads clearly against the black muzzle mask
    c.draw_polyline(nose_poly, 6.0, hex_rgb("#100D0C"), closed=True, feather=2.2)
    c.draw_polygon(
        nose_poly,
        nose_black,
        feather=2.4,
        vgrad=(1028.0, nose_sheen, 1108.0, hex_rgb("#0E0B0B")),
    )
    # Subtle glossy sheen across top of nose + tiny crisp white highlight
    c.draw_ellipse(1018.0, 1052.0, 38.0, 16.0, hex_rgb("#5A4D49"), alpha=0.52, radial_soft=True)
    c.draw_ellipse(1002.0, 1051.0, 17.0, 9.5, white, angle=-0.30, alpha=0.96, feather=2.0)
    c.draw_circle(1026.0, 1047.0, 4.5, white, alpha=0.85, feather=1.5)


def main() -> int:
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    out_path = os.path.join(out_dir, "entry.png")

    canvas = Canvas(SS_W, SS_H)
    build_puppy_scene(canvas)
    downscale_and_write_png(canvas, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
