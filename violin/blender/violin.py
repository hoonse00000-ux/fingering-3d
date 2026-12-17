"""Procedural violin (full size 4/4) and bow.

Frame ("neck frame", metres): x runs along the fingerboard from the nut (x = 0) toward the bridge
(x = SCALE), z is normal to the fingerboard (its centre line is z = 0), y runs across the strings with
the E string at +y and the G string at -y. The body is built in its own frame (x_b from the neck end of
the body, z_b = 0 at the rib tops) and set at the neck angle ALPHA."""
import math
import numpy as np
import bmesh
import bpy
from mathutils import Vector, Matrix
from mathutils.geometry import tessellate_polygon
from geom import V, to_object, finish

TAU = 2 * math.pi
SCALE = 0.328                       # vibrating string length, nut to bridge
FB_LEN = 0.270                      # fingerboard length
NECK_LEN = 0.130                    # nut to the body's top edge
BODY_LEN = 0.356
ALPHA = math.radians(8.5)           # neck angle (fingerboard plane vs. the rib plane)
CAMBER_R = 0.042                    # fingerboard camber radius
STRINGS = ['G', 'D', 'A', 'E']
OPEN_MIDI = {'G': 55, 'D': 62, 'A': 69, 'E': 76}
STR_R = {'G': 0.00040, 'D': 0.00037, 'A': 0.00033, 'E': 0.00014}
NUT_Y = {'G': -0.0081, 'D': -0.0027, 'A': 0.0027, 'E': 0.0081}
BRIDGE_Y = {'G': -0.0170, 'D': -0.00567, 'A': 0.00567, 'E': 0.0170}
GAP_BRIDGE = {'G': 0.0069, 'D': 0.0063, 'A': 0.0058, 'E': 0.0051}   # string bottom above the fingerboard plane at the bridge
ARCH_H = 0.0125                     # top arching above the plate edge
EDGE_T = 0.0036                     # plate edge thickness
RIB_H = 0.0305
OVERHANG = 0.0026


# ------------------------------------------------------------------ frames
def n2b():
    """neck frame -> body frame"""
    pj = V(0.0, 0.0, 0.0118)        # fingerboard top at the body's top edge (overstand + board)
    return Matrix.Translation(pj) @ Matrix.Rotation(-ALPHA, 4, 'Y') @ Matrix.Translation(V(-NECK_LEN, 0, 0))


B2N = None


def b2n():
    global B2N
    if B2N is None:
        B2N = n2b().inverted()
    return B2N


# ------------------------------------------------------------------ fingerboard & strings
def fb_width(x):
    return 0.0240 + (0.0420 - 0.0240) * (x / FB_LEN)


def fb_z(x, y):
    """top of the fingerboard (cambered), neck frame"""
    return -(CAMBER_R - np.sqrt(np.maximum(CAMBER_R ** 2 - np.asarray(y) ** 2, 1e-12)))


def string_y(s, x):
    return NUT_Y[s] + (BRIDGE_Y[s] - NUT_Y[s]) * (x / SCALE)


def string_z(s, x):
    """centre of the string at rest"""
    z0 = float(fb_z(0.0, NUT_Y[s])) + 0.0005 + STR_R[s]
    z1 = float(fb_z(SCALE, BRIDGE_Y[s])) + GAP_BRIDGE[s] + STR_R[s]
    return z0 + (z1 - z0) * (x / SCALE)


def string_pt(s, x):
    return V(x, string_y(s, x), string_z(s, x))


def stop_x(semis):
    """distance of a stopped note from the nut"""
    return SCALE * (1.0 - 2.0 ** (-semis / 12.0))


def press_point(s, semis, back=0.0045):
    """where the fingertip pad presses: just behind the stop (toward the nut), string pushed onto the board"""
    x = stop_x(semis) - back
    y = string_y(s, x)
    return V(x, y, float(fb_z(x, y)) + 2 * STR_R[s]), fb_normal(x, y)


def fb_normal(x, y):
    n = V(0.0, -y, math.sqrt(max(1e-12, CAMBER_R ** 2 - y * y)))
    return n.normalized()


# ------------------------------------------------------------------ body outline
def _catmull(pts, n=8, closed=False):
    P = [np.array(p, float) for p in pts]
    out = []
    m = len(P)
    rng = range(m) if closed else range(m - 1)
    for i in rng:
        p0 = P[i - 1] if (closed or i > 0) else P[i]
        p1, p2 = P[i], P[(i + 1) % m]
        p3 = P[(i + 2) % m] if (closed or i + 2 < m) else P[(i + 1) % m]
        for k in range(n):
            t = k / n
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(P[-1])
    return out


def half_outline():
    """(x, y) mm of the +y half, from the neck end (x 0) round to the tail end (x 356), corners kept sharp"""
    # the corners project as points toward the waist (upper tip at x 134, lower tip at x 198.5)
    upper = [(0, 0), (0.8, 10), (3.2, 21), (7.5, 32), (14, 43), (23, 54), (35, 64), (50, 73), (66, 79.5),
             (82, 82.5), (96, 82), (107, 79.2), (116, 76), (123.5, 73.4), (129.5, 71.6), (134, 70.4)]
    cbout = [(134, 70.4), (131.2, 67.6), (130.6, 63.8), (134.5, 59.6), (143, 56.6), (154, 55.1), (166, 54.7),
             (178, 55.3), (188.5, 57.6), (195.5, 61.4), (199.2, 66.0), (198.5, 71.4)]
    lower = [(198.5, 71.4), (203.5, 74.0), (210.5, 77.8), (219, 83.2), (229, 89.5), (243, 96.5), (259, 101.6), (276, 104.2),
             (293, 104), (309, 100.6), (323, 93.6), (335, 82.6), (344.5, 67.5), (350.6, 50), (354.2, 31),
             (355.7, 15), (356, 0)]
    out = []
    for seg, n in ((upper, 6), (cbout, 6), (lower, 6)):
        pts = _catmull(seg, n)
        if out:
            pts = pts[1:]
        out.extend(pts)
    return np.array(out) / 1000.0


def full_outline():
    h = half_outline()
    mirror = h[::-1][1:-1] * np.array([1, -1])
    return np.vstack([h, mirror])          # closed loop, counter-clockwise seen from +z? (x down the body, +y first)


def offset_poly(P, d):
    """offset a closed polygon by d (positive = outward for a CCW loop)"""
    n = len(P)
    out = np.zeros_like(P)
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    sgn = 1.0 if area > 0 else -1.0
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        t1 = (b - a) / max(1e-12, np.linalg.norm(b - a))
        t2 = (c - b) / max(1e-12, np.linalg.norm(c - b))
        n1 = np.array([t1[1], -t1[0]]) * sgn
        n2 = np.array([t2[1], -t2[0]]) * sgn
        m = n1 + n2
        m = m / max(1e-12, np.linalg.norm(m))
        k = max(0.4, float(np.dot(m, n1)))
        out[i] = b + m * d / k
    return out


def dist_to_poly(Q, P):
    """distance of points Q (N,2) to the closed polyline P (M,2)"""
    A = P
    B = np.roll(P, -1, axis=0)
    AB = B - A
    L2 = np.maximum(np.sum(AB * AB, axis=1), 1e-14)
    best = np.full(len(Q), 1e9)
    for i0 in range(0, len(Q), 4000):
        q = Q[i0:i0 + 4000]
        AQ = q[:, None, :] - A[None, :, :]
        t = np.clip(np.sum(AQ * AB[None], axis=2) / L2[None], 0, 1)
        C = A[None] + t[..., None] * AB[None]
        d = np.sqrt(np.min(np.sum((q[:, None, :] - C) ** 2, axis=2), axis=1))
        best[i0:i0 + 4000] = d
    return best


OUTLINE = None


def outline():
    global OUTLINE
    if OUTLINE is None:
        OUTLINE = full_outline()
    return OUTLINE


def arch(Q, depth=ARCH_H, lam=0.0205):
    """height of the arching above the plate edge for body-frame points Q (N,2): a long flat-ish crown that
    falls to the edge, with a shallow channel (recurve) just inside the purfling"""
    d = dist_to_poly(Q, outline())
    x = Q[:, 0] / BODY_LEN
    longi = np.clip(np.sin(np.pi * np.clip(x, 0, 1)), 0, 1) ** 0.35
    h = depth * (1.0 - np.exp(-(d / lam) ** 1.35)) * (0.82 + 0.18 * longi)
    chan = 0.00055 * np.exp(-((d - 0.0068) / 0.0032) ** 2)
    edge = 0.0009 * np.clip(1 - d / 0.004, 0, 1) ** 2     # rounded edge
    return h - chan - edge


# ------------------------------------------------------------------ meshes
def _plate_rings(P, c, rs):
    return [np.array(c)[None, :] + (P - np.array(c)[None, :]) * r for r in rs]


def plate(bm, P, z_of, up=True, center=(0.178, 0.0), nr=34):
    """surface over outline P: radial rings toward a centre, z from z_of(Q) (N,)->(N,)"""
    rs = list(1.0 - (1.0 - np.linspace(0, 1, nr)) ** 1.6)[::-1]       # 1 .. 0, dense at the edge
    rs = [r for r in rs if r > 0.012] + [0.0]
    rings = []
    for r in rs[:-1]:
        Q = np.array(center)[None, :] + (P - np.array(center)[None, :]) * r
        z = z_of(Q)
        rings.append([bm.verts.new((q[0], q[1], zz)) for q, zz in zip(Q, z)])
    cz = z_of(np.array([center]))[0]
    cv = bm.verts.new((center[0], center[1], cz))
    n = len(P)
    for i in range(len(rings) - 1):
        A, B = rings[i], rings[i + 1]
        for j in range(n):
            f = (A[j], A[(j + 1) % n], B[(j + 1) % n], B[j])
            bm.faces.new(f if up else f[::-1])
    last = rings[-1]
    for j in range(n):
        f = (last[j], last[(j + 1) % n], cv)
        bm.faces.new(f if up else f[::-1])
    return rings[0]


def band(bm, loopA, loopB, flip=False):
    n = len(loopA)
    for j in range(n):
        f = (loopA[j], loopA[(j + 1) % n], loopB[(j + 1) % n], loopB[j])
        bm.faces.new(f[::-1] if flip else f)


def loop_verts(bm, P, z):
    if np.isscalar(z):
        z = np.full(len(P), z)
    return [bm.verts.new((p[0], p[1], zz)) for p, zz in zip(P, z)]


def xform(obj, M):
    obj.data.transform(M)
    obj.data.update()


def smooth_poly(P, it=8, k=0.5):
    Q = P.copy()
    for _ in range(it):
        Q = Q + k * (0.5 * (np.roll(Q, 1, 0) + np.roll(Q, -1, 0)) - Q)
    return Q


def rib_line():
    return offset_poly(smooth_poly(outline(), 10), -OVERHANG)


def body(M, coll):
    P = outline()
    Pr = rib_line()                                # rib line (corners rounded)
    top_z = lambda Q: EDGE_T + arch(Q)
    # ---- top plate (spruce)
    bm = bmesh.new()
    rim = plate(bm, P, top_z, True)
    r1 = loop_verts(bm, P, EDGE_T * 0.45)
    r2 = loop_verts(bm, offset_poly(smooth_poly(P, 4), -0.0007), 0.0)
    r3 = loop_verts(bm, Pr, 0.0)
    band(bm, rim, r1, flip=True)
    band(bm, r1, r2, flip=True)
    band(bm, r2, r3, flip=True)
    top = to_object('Top', bm, M['varnish_top'], coll)
    # ---- ribs (maple)
    bm = bmesh.new()
    a = loop_verts(bm, Pr, 0.0)
    b = loop_verts(bm, Pr, -RIB_H)
    band(bm, a, b)
    ribs = to_object('Ribs', bm, M['varnish'], coll)
    # ---- back plate (flamed maple), arching downward
    bm = bmesh.new()
    back_z = lambda Q: -RIB_H - EDGE_T - arch(Q, depth=0.0118)
    rim = plate(bm, P, back_z, False)
    r1 = loop_verts(bm, P, -RIB_H - EDGE_T * 0.45)
    r2 = loop_verts(bm, offset_poly(smooth_poly(P, 4), -0.0007), -RIB_H)
    r3 = loop_verts(bm, Pr, -RIB_H)
    band(bm, rim, r1)
    band(bm, r1, r2)
    band(bm, r2, r3)
    back = to_object('Back', bm, M['varnish'], coll)
    # ---- purfling (black-white-black strip just inside the edge), top and back
    for nm, zf, sgn in (('PurflingTop', top_z, 1), ('PurflingBack', back_z, -1)):
        bm = bmesh.new()
        A = offset_poly(smooth_poly(P, 3), -0.0040)
        B = offset_poly(smooth_poly(P, 3), -0.0052)
        za = zf(A) + sgn * 0.00012
        zb = zf(B) + sgn * 0.00012
        la, lb = loop_verts(bm, A, za), loop_verts(bm, B, zb)
        band(bm, la, lb, flip=(sgn < 0))
        to_object(nm, bm, M['purfling'], coll)
    # ---- f-holes
    fholes(M, coll, top_z)
    # ---- inside (dark) so the f-holes look into a box
    bm = bmesh.new()
    a = loop_verts(bm, offset_poly(Pr, -0.002), -0.001)
    b = loop_verts(bm, offset_poly(Pr, -0.002), -RIB_H + 0.001)
    band(bm, a, b, flip=True)
    plate(bm, offset_poly(Pr, -0.002), lambda Q: np.full(len(Q), -RIB_H + 0.0015), True)
    to_object('Inside', bm, M['inside'], coll)
    # ---- neck heel button on the back, saddle, end button
    bm = bmesh.new()
    for i in range(33):
        pass
    objs = [o for o in coll.objects]
    return objs


def fholes(M, coll, top_z):
    """the two f-holes: eyes + S stem + the wing notches at the bridge line"""
    bm = bmesh.new()
    for sg in (1, -1):
        ue, le = np.array([0.1595, 0.0212]), np.array([0.2318, 0.0402])
        shapes = []
        shapes.append(_circle(ue, 0.0032, 24))
        shapes.append(_circle(le, 0.0040, 24))
        # stem: cubic from the upper eye to the lower eye, S-shaped
        c0, c1, c2, c3 = ue + [0.002, -0.001], ue + [0.031, -0.003], le + [-0.031, 0.004], le + [-0.002, 0.0012]
        ts = np.linspace(0, 1, 40)
        cen = ((1 - ts) ** 3)[:, None] * c0 + (3 * (1 - ts) ** 2 * ts)[:, None] * c1 + (3 * (1 - ts) * ts ** 2)[:, None] * c2 + (ts ** 3)[:, None] * c3
        tan = np.gradient(cen, axis=0)
        tan /= np.linalg.norm(tan, axis=1)[:, None]
        nor = np.stack([-tan[:, 1], tan[:, 0]], 1)
        w = 0.0013 + 0.0024 * np.sin(np.pi * ts) ** 0.8
        left, right = cen + nor * w[:, None], cen - nor * w[:, None]
        shapes.append(np.vstack([left, right[::-1]]))
        # notches (nicks) at the middle, pointing out on both sides
        m = 20
        for side in (1, -1):
            p = cen[m] + nor[m] * side * w[m] * 0.8
            q = cen[m] + nor[m] * side * (w[m] + 0.0028)
            shapes.append(np.array([p - tan[m] * 0.0011, q, p + tan[m] * 0.0011]))
        for sh in shapes:
            sh = sh * np.array([1, sg])
            if sg < 0:
                sh = sh[::-1]
            z = top_z(sh) + 0.00018
            vs = [bm.verts.new((p[0], p[1], zz)) for p, zz in zip(sh, z)]
            tris = tessellate_polygon([[Vector((p[0], p[1], 0)) for p in sh]])
            for t in tris:
                try:
                    bm.faces.new([vs[t[0]], vs[t[1]], vs[t[2]]])
                except ValueError:
                    pass
    o = to_object('FHoles', bm, M['inside'], coll, smooth=False)
    for p in o.data.polygons:
        if p.normal.z < 0:
            p.flip()
    return o


def _circle(c, r, n):
    a = np.linspace(0, TAU, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def loft(bm, sections, close_ends=True, flip=False):
    """sections: list of lists of Vector (same count, closed loops)"""
    rings = [[bm.verts.new(p) for p in s] for s in sections]
    n = len(sections[0])
    for i in range(len(rings) - 1):
        A, B = rings[i], rings[i + 1]
        for j in range(n):
            f = (A[j], A[(j + 1) % n], B[(j + 1) % n], B[j])
            bm.faces.new(f[::-1] if flip else f)
    if close_ends:
        for R_, fl in ((rings[0], not flip), (rings[-1], flip)):
            c = bm.verts.new(sum((v.co for v in R_), Vector()) / len(R_))
            for j in range(n):
                f = (R_[j], R_[(j + 1) % n], c)
                bm.faces.new(f[::-1] if fl else f)
    return rings


def fingerboard(M, coll):
    bm = bmesh.new()
    secs = []
    for x in np.linspace(0.0, FB_LEN, 46):
        w = fb_width(x) / 2
        thick = 0.0052 + 0.0010 * (x / FB_LEN)
        ys = np.linspace(-w, w, 15)
        top = [V(x, y, float(fb_z(x, y))) for y in ys]
        # side faces drop straight, rounded a little at the top corner
        sec = top + [V(x, w, float(fb_z(x, w)) - thick), V(x, -w, float(fb_z(x, -w)) - thick)]
        secs.append(sec[::-1])
    loft(bm, secs, True, flip=False)
    o = to_object('Fingerboard', bm, M['ebony'], coll, sharp_deg=50)
    return o


def neck(M, coll):
    """neck below the fingerboard, from the nut to the heel, and its heel down onto the body"""
    bm = bmesh.new()
    secs = []
    xs = np.linspace(-0.004, NECK_LEN + 0.004, 36)
    for x in xs:
        w = fb_width(max(0.0, x)) / 2 - 0.0004
        zt = float(fb_z(x, w)) - 0.0052
        depth = 0.0128 + 0.0016 * (x / NECK_LEN)
        # the heel: from 100 mm on the neck deepens down to the body edge
        u = max(0.0, (x - 0.100) / (NECK_LEN - 0.100))
        depth += 0.022 * u ** 1.6
        sec = []
        for a in np.linspace(0, math.pi, 17):
            yy = w * math.cos(a)
            zz = zt - depth * math.sin(a) ** 0.85
            sec.append(V(x, yy, zz))
        secs.append(sec)
    loft(bm, secs, True)
    return to_object('Neck', bm, M['neck'], coll)


def nut(M, coll):
    bm = bmesh.new()
    secs = []
    for x in (-0.0058, 0.0):
        w = fb_width(0.0) / 2
        ys = np.linspace(-w, w, 13)
        top = [V(x, y, float(fb_z(0, y)) + 0.0011) for y in ys]
        sec = top + [V(x, w, float(fb_z(0, w)) - 0.0052), V(x, -w, float(fb_z(0, -w)) - 0.0052)]
        secs.append(sec[::-1])
    loft(bm, secs, True)
    return to_object('Nut', bm, M['ebony'], coll, sharp_deg=45)


def pegbox_scroll(M, coll):
    """pegbox (open U channel) tilting down from the nut, and the scroll volute at its end"""
    objs = []
    tilt = math.radians(14)
    d = V(-math.cos(tilt), 0, -math.sin(tilt))         # pegbox axis (toward the scroll)
    up = V(-math.sin(tilt), 0, math.cos(tilt))
    o0 = V(-0.0058, 0, -0.0005)
    L = 0.066
    bm = bmesh.new()
    # outer walls + floor as a loft of a U section with thickness
    secs = []
    for t in np.linspace(0, 1, 18):
        c = o0 + d * (L * t)
        W = 0.0118 - 0.0016 * t           # half outer width
        H = 0.0215 + 0.004 * t             # height
        wt = 0.0032
        pts2 = [(W, 0.0), (W, -H + 0.004), (W - 0.003, -H), (-W + 0.003, -H), (-W, -H + 0.004), (-W, 0.0),
                (-W + wt, 0.0), (-W + wt, -H + wt + 0.002), (W - wt, -H + wt + 0.002), (W - wt, 0.0)]
        secs.append([c + V(0, y, 0) + up * z for y, z in pts2])
    loft(bm, secs, True, flip=True)
    objs.append(to_object('Pegbox', bm, M['varnish'], coll, sharp_deg=60))
    # scroll: a swept spiral band (outer turn rising from the pegbox, curling forward, down and in),
    # wider than the pegbox and narrowing toward the eye, with the fluting on its outer face
    bm = bmesh.new()
    end = o0 + d * L
    R0, k = 0.0215, 0.17
    cen = end + d * 0.0125 + up * (-0.0105)
    secs = []
    nT = 150
    th0 = math.radians(128)
    span = 2.55 * math.pi
    for i in range(nT):
        t = i / (nT - 1)
        th = th0 - t * span
        r = R0 * math.exp(-k * (th0 - th))
        U = (d * math.cos(th) + up * math.sin(th))
        pos = cen + U * r
        thick = r * (1 - math.exp(-k * 2 * math.pi)) * (0.97 if t < 0.62 else 0.97 + 0.03 * (t - 0.62) / 0.38)
        W = 0.0205 * (0.40 + 0.60 * (r / R0) ** 0.8)
        if t < 0.12:                         # blend out of the pegbox width at the start
            W = 0.0114 + (W - 0.0114) * (t / 0.12)
        ring = []
        for (yy, rr) in ((W, 0.0), (W * 0.985, -thick * 0.12), (W * 0.95, -thick * 0.85), (W * 0.9, -thick),
                         (-W * 0.9, -thick), (-W * 0.95, -thick * 0.85), (-W * 0.985, -thick * 0.12), (-W, 0.0),
                         (-W * 0.72, 0.0010), (-W * 0.42, -0.0010), (W * 0.42, -0.0010), (W * 0.72, 0.0010)):
            ring.append(pos + V(0, yy, 0) + U * rr)
        secs.append(ring)
    loft(bm, secs, True)
    objs.append(to_object('Scroll', bm, M['varnish'], coll))
    # pegs: two each side, through the pegbox, thumb-pieces outside
    pegx = [0.014, 0.027, 0.040, 0.053]
    for i, px in enumerate(pegx):
        side = 1 if i % 2 == 0 else -1
        c = o0 + d * px + up * (-0.010 - 0.001 * i)
        bm = bmesh.new()
        sec = []
        for k, (yy, rr) in enumerate(((0.012, 0.0028), (-0.013, 0.0036), (-0.018, 0.0040), (-0.019, 0.0050),
                                       (-0.021, 0.0045), (-0.0215, 0.0070), (-0.0335, 0.0098), (-0.042, 0.0085),
                                       (-0.0445, 0.004), (-0.045, 0.0))):
            sec.append((yy * -side, rr))
        rings = []
        for yy, rr in sec:
            a = np.linspace(0, TAU, 20, endpoint=False)
            flat = 0.42 if abs(yy) > 0.024 else 1.0        # the thumb piece is flat
            rings.append([bm.verts.new(c + V(0, yy, 0) + d * (rr * math.cos(t)) + up * (rr * flat * math.sin(t))) for t in a])
        for j in range(len(rings) - 1):
            band(bm, rings[j], rings[j + 1], flip=(side > 0))
        ce = bm.verts.new(c + V(0, sec[0][0], 0))
        for j in range(20):
            f = (rings[0][j], rings[0][(j + 1) % 20], ce)
            bm.faces.new(f if side > 0 else f[::-1])
        objs.append(to_object(f'Peg{i}', bm, M['ebony'], coll))
    return objs


def top_zb(xb, y):
    Q = np.stack([np.atleast_1d(xb).astype(float), np.atleast_1d(y).astype(float)], 1)
    return EDGE_T + arch(Q)


def to_body(p):
    return n2b() @ V(p)


def to_neck(p):
    return b2n() @ V(p)


def bridge_xb():
    """body-frame x of the bridge (its middle), found where the neck-frame string crossing x = SCALE lands"""
    return to_body((SCALE, 0.0, string_z('D', SCALE)))[0]


def _thick_poly(bm, loops3_front, loops3_back):
    """front/back faces of a planar shape with holes (first loop outer) + walls"""
    flat = [[Vector((p[1], p[2], 0)) for p in L] for L in loops3_front]
    tris = tessellate_polygon(flat)
    allf = [p for L in loops3_front for p in L]
    allb = [p for L in loops3_back for p in L]
    vf = [bm.verts.new(p) for p in allf]
    vb = [bm.verts.new(p) for p in allb]
    for t in tris:
        try:
            bm.faces.new([vf[t[0]], vf[t[1]], vf[t[2]]])
            bm.faces.new([vb[t[2]], vb[t[1]], vb[t[0]]])
        except ValueError:
            pass
    o = 0
    for L in loops3_front:
        n = len(L)
        for j in range(n):
            a, c = o + j, o + (j + 1) % n
            try:
                bm.faces.new([vf[a], vb[a], vb[c], vf[c]])
            except ValueError:
                pass
        o += n


def bridge(M, coll):
    """maple bridge: feet on the arching, legs, waist with the ear notches, heart and kidney cut-outs,
    the top arc through the four strings. Built upright in the body frame, then set at the neck angle."""
    xb = bridge_xb()
    # string bottoms over the bridge, in the body frame (z_b), at their y
    tops = []
    for s_ in STRINGS:
        pb = to_body(string_pt(s_, SCALE) - V(0, 0, STR_R[s_]))
        tops.append((pb[1] * 1000, pb[2] * 1000))
    ty = np.array([t[0] for t in tops])
    tz = np.array([t[1] for t in tops])
    cf = np.polyfit(ty, tz, 2)
    ztop = lambda y: float(np.polyval(cf, y)) + 0.35          # grooves: strings sink 0.35 mm
    zf0 = float(top_zb(xb, 0.0)[0]) * 1000
    foot = lambda y: float(top_zb(xb, y / 1000.0)[0]) * 1000
    half = [(0.0, 5.6), (3.0, 5.3), (6.0, 4.3), (8.4, 2.6), (9.9, 0.9), (10.4, 0.0), (20.3, 0.0), (20.6, 1.3),
            (19.3, 2.1), (17.7, 4.6), (16.8, 8.0), (16.4, 11.6), (16.5, 14.0), (17.7, 15.8), (19.1, 16.3),
            (18.7, 17.5), (16.6, 18.0), (16.3, 19.4), (17.6, 21.8), (19.8, 25.0), (20.8, 28.2)]

    def absz(y, h, i):
        if i <= 7:                       # feet region follows the arching
            return foot(y) + h
        return zf0 + h
    right = [(y, absz(y, h, i)) for i, (y, h) in enumerate(half)]
    # top arc from the right top corner to the left one
    arc = [(y, ztop(y)) for y in np.linspace(20.0, -20.0, 33)]
    left = [(-y, z) for (y, z) in right[::-1]]
    outer = right + arc[1:-1] + left
    holes = []
    # heart
    hc = (0.0, zf0 + 15.0)
    heart = []
    for a in np.linspace(0, TAU, 28, endpoint=False):
        rr = 2.3 * (1 - 0.35 * math.sin(a)) if math.sin(a) < 0 else 2.3
        heart.append((hc[0] + rr * math.cos(a) * (1.0 + 0.25 * max(0, math.sin(a))), hc[1] + rr * math.sin(a) * (1.35 if math.sin(a) < 0 else 1.0)))
    holes.append(heart)
    for sg in (1, -1):
        kid = []
        c = (sg * 8.4, zf0 + 10.4)
        for a in np.linspace(0, TAU, 24, endpoint=False):
            ex, ez = 3.3 * math.cos(a), 1.5 * math.sin(a)
            ang = math.radians(-22 * sg)
            kid.append((c[0] + ex * math.cos(ang) - ez * math.sin(ang), c[1] + ex * math.sin(ang) + ez * math.cos(ang)))
        holes.append(kid[::-1] if sg < 0 else kid)
    loops = [outer] + holes

    def thick(z):
        u = min(1.0, max(0.0, (z - zf0) / 30.0))
        return (4.2 - 2.9 * u) / 1000.0
    fr = [[V(xb - thick(z) * 0.5, y / 1000, z / 1000) for y, z in L] for L in loops]
    bk = [[V(xb + thick(z) * 0.5, y / 1000, z / 1000) for y, z in L] for L in loops]
    bm = bmesh.new()
    _thick_poly(bm, fr, bk)
    o = to_object('Bridge', bm, M['bridge'], coll, sharp_deg=40)
    xform(o, b2n())
    return o


def tailpiece_etc(M, coll):
    """tailpiece with its fret and E fine tuner, tail gut, saddle, end button and chin rest (body frame)"""
    objs = []
    xb0, xb1 = bridge_xb() + 0.055, 0.3505
    bm = bmesh.new()
    secs = []
    for t in np.linspace(0, 1, 26):
        x = xb0 + (xb1 - xb0) * t
        w = (0.0205 - 0.0085 * t ** 1.2) if t < 0.92 else (0.0205 - 0.0085 * 0.92 ** 1.2) * math.sqrt(max(0.0, 1 - ((t - 0.92) / 0.08) ** 2)) + 0.0005
        lift = 0.0095 - 0.0060 * t
        base = float(top_zb(x, 0.0)[0]) + lift
        h = 0.0052 - 0.0010 * t
        sec = []
        for a in np.linspace(0, math.pi, 13):
            sec.append(V(x, w * math.cos(a), base + h * 0.25 + h * 0.75 * math.sin(a) ** 0.6))
        sec += [V(x, -w, base), V(x, w, base)]
        secs.append(sec)
    loft(bm, secs, True)
    objs.append(to_object('Tailpiece', bm, M['ebony'], coll))
    # fret (raised bar at the string end)
    bm = bmesh.new()
    zfr = float(top_zb(xb0, 0)[0]) + 0.0095 + 0.0052
    secs = [[V(xb0 + 0.0005 + dx, y, zfr + dz) for (dx, dz) in ((0, 0), (0.0022, 0.0016), (0.0044, 0))] for y in np.linspace(-0.0195, 0.0195, 9)]
    # transpose into loft over y
    sec2 = []
    for y in (-0.0198, 0.0198):
        sec2.append([V(xb0 + 0.0004, y, zfr - 0.001), V(xb0 + 0.0004, y, zfr + 0.0008), V(xb0 + 0.0024, y, zfr + 0.0019),
                     V(xb0 + 0.0046, y, zfr + 0.0008), V(xb0 + 0.0046, y, zfr - 0.001)])
    loft(bm, sec2, True)
    objs.append(to_object('TailFret', bm, M['ebony'], coll, smooth=False))
    # fine tuner on the E string
    bm = bmesh.new()
    ft = V(xb0 + 0.012, 0.0118, zfr - 0.0005)
    from geom import capsule
    capsule(bm, ft + V(-0.002, 0, 0.0005), ft + V(0.009, 0, 0.0005), 0.0024, 0.0024, segs=14, cap_rings=3)
    capsule(bm, ft + V(0.006, 0, 0.0005), ft + V(0.006, 0, 0.0085), 0.0013, 0.0016, segs=14, cap_rings=3)
    capsule(bm, ft + V(0.006, 0, 0.0085), ft + V(0.006, 0, 0.0095), 0.0032, 0.0032, segs=18, cap_rings=3)
    objs.append(to_object('FineTuner', bm, M['metal'], coll))
    # saddle (on the edge at the tail) and end button
    bm = bmesh.new()
    zs = float(top_zb(0.352, 0)[0])
    secs = []
    for y in (-0.0115, 0.0115):
        secs.append([V(0.3485, y, zs - 0.001), V(0.3485, y, zs + 0.0035), V(0.3535, y, zs + 0.0035), V(0.3560, y, zs + 0.0005), V(0.3560, y, zs - 0.001)])
    loft(bm, secs, True)
    objs.append(to_object('Saddle', bm, M['ebony'], coll, sharp_deg=40))
    bm = bmesh.new()
    zc = -RIB_H / 2
    rings = []
    prof = [(0.3555, 0.0068), (0.3585, 0.0068), (0.3605, 0.0060), (0.3615, 0.0035), (0.3640, 0.0034), (0.3655, 0.0042),
            (0.3690, 0.0045), (0.3720, 0.0036), (0.3735, 0.0)]
    for x, r in prof:
        rings.append([bm.verts.new(V(x, r * math.cos(a), zc + r * math.sin(a))) for a in np.linspace(0, TAU, 22, endpoint=False)])
    for j in range(len(rings) - 1):
        band(bm, rings[j], rings[j + 1], flip=True)
    objs.append(to_object('EndButton', bm, M['ebony'], coll))
    # tail gut from the tailpiece end over the saddle round the end button
    bm = bmesh.new()
    path = [V(xb1 - 0.004, 0, float(top_zb(xb1, 0)[0]) + 0.0045), V(0.3515, 0, zs + 0.0042), V(0.3545, 0, zs + 0.0038),
            V(0.3575, 0, zs + 0.0005), V(0.3602, 0, zc + 0.006), V(0.3618, 0, zc)]
    for sgn in (1, -1):
        for i in range(len(path) - 1):
            capsule(bm, path[i] + V(0, 0.0022 * sgn, 0), path[i + 1] + V(0, 0.0026 * sgn, 0), 0.0009, 0.0009, segs=10, cap_rings=2)
    objs.append(to_object('TailGut', bm, M['gut'], coll))
    # chin rest: an ebony cup over the lower bout on the G side of the tailpiece
    bm = bmesh.new()
    cx, cy = 0.318, -0.040
    secs = []
    for a in np.linspace(0, TAU, 40, endpoint=False):
        pass
    rings = []
    shape = lambda a: (0.034 * math.cos(a), 0.024 * math.sin(a) * (1 - 0.18 * math.cos(a)))
    levels = [(1.00, 0.0060), (1.02, 0.0105), (1.04, 0.0160), (1.00, 0.0182), (0.93, 0.0188), (0.86, 0.0180),
              (0.76, 0.0170), (0.62, 0.0162), (0.46, 0.0157), (0.30, 0.0154), (0.15, 0.0153), (0.02, 0.0153)]
    for sc_, hz in levels:
        ring = []
        for a in np.linspace(0, TAU, 40, endpoint=False):
            dx, dy = shape(a)
            x, y = cx + dx * sc_, cy + dy * sc_
            ring.append(bm.verts.new(V(x, y, float(top_zb(cx + dx, cy + dy)[0]) + hz)))
        rings.append(ring)
    for j in range(len(rings) - 1):
        band(bm, rings[j], rings[j + 1], flip=True)
    objs.append(to_object('ChinRest', bm, M['ebony'], coll))
    # chin rest feet + barrels (clamps over the edge)
    bm = bmesh.new()
    for fy in (-0.022, -0.058):
        p0 = V(0.345 if fy > -0.03 else 0.338, fy, float(top_zb(0.342, fy)[0]) + 0.0005)
        capsule(bm, p0, p0 + V(0, 0, 0.0065), 0.0045, 0.0045, segs=16, cap_rings=2)
    objs_cr = to_object('ChinRestFeet', bm, M['ebony'], coll)
    objs.append(objs_cr)
    for o in objs:
        xform(o, b2n())
    return objs


def strings(M, coll):
    """speaking lengths (nut to bridge, 160 segments: the web viewer bends the stopped string) plus the
    after-lengths to the tailpiece and the runs from the nut into the pegbox"""
    from geom import capsule
    objs = []
    mats = {'G': M['string_g'], 'D': M['string'], 'A': M['string'], 'E': M['string_e']}
    xb0 = bridge_xb() + 0.055
    zfr = float(top_zb(xb0, 0)[0]) + 0.0095 + 0.0052
    tp_y = {'G': -0.0150, 'D': -0.0050, 'A': 0.0050, 'E': 0.0118}
    peg_of = {'A': 0, 'D': 1, 'E': 2, 'G': 3}
    tilt = math.radians(14)
    d = V(-math.cos(tilt), 0, -math.sin(tilt))
    up = V(-math.sin(tilt), 0, math.cos(tilt))
    o0 = V(-0.0058, 0, -0.0005)
    pegx = [0.014, 0.027, 0.040, 0.053]
    for s_ in STRINGS:
        r = STR_R[s_] * (1.0 if s_ != 'E' else 1.6)
        bm = bmesh.new()
        nseg, nr = 160, 8
        rings = []
        for i in range(nseg + 1):
            x = SCALE * i / nseg
            c = string_pt(s_, x)
            rings.append([bm.verts.new(c + V(0, r * math.cos(a), r * math.sin(a))) for a in np.linspace(0, TAU, nr, endpoint=False)])
        for j in range(nseg):
            band(bm, rings[j], rings[j + 1], flip=True)
        o = to_object('Str_' + s_, bm, mats[s_], coll)
        objs.append(o)
        # after-length: bridge -> tailpiece (fine tuner hook for E)
        bm = bmesh.new()
        end_b = V(xb0 + (0.0135 if s_ == 'E' else 0.003), tp_y[s_], zfr + (0.0012 if s_ == 'E' else 0.0004))
        end_n = to_neck(end_b)
        capsule(bm, string_pt(s_, SCALE), end_n, r, r, segs=8, cap_rings=1)
        # head: nut -> peg
        i = peg_of[s_]
        side = 1 if i % 2 == 0 else -1
        pc = o0 + d * pegx[i] + up * (-0.010 - 0.001 * i) + V(0, 0.002 * side, 0)
        n0 = string_pt(s_, 0.0)
        capsule(bm, n0, n0 + V(-0.008, 0, -0.0012), r, r, segs=8, cap_rings=1)
        capsule(bm, n0 + V(-0.008, 0, -0.0012), pc + up * 0.0030, r, r, segs=8, cap_rings=1)
        objs.append(to_object('StrRest_' + s_, bm, mats[s_], coll))
    return objs


def build_violin(M, coll):
    objs = []
    bcoll = coll
    body_objs = body(M, bcoll)
    T = b2n()
    for o in body_objs:
        xform(o, T)
    objs += body_objs
    objs.append(fingerboard(M, coll))
    objs.append(neck(M, coll))
    objs.append(nut(M, coll))
    objs += pegbox_scroll(M, coll)
    objs.append(bridge(M, coll))
    objs += tailpiece_etc(M, coll)
    objs += strings(M, coll)
    return objs


# ------------------------------------------------------------------ bow (bow frame: x from the frog end of the
# stick toward the tip, hair ribbon at z = 0 facing -z, stick above it in +z, y across)
BOW_HAIR = (0.030, 0.712)          # hair from the frog's ferrule to the tip
BOW_LEN = 0.730


_CAMBER = np.array([(0.0, 18.5), (0.045, 18.3), (0.10, 14.6), (0.18, 9.6), (0.27, 6.9), (0.36, 6.1), (0.46, 6.0),
                    (0.56, 6.6), (0.64, 8.4), (0.69, 11.4), (0.715, 15.5), (0.735, 20.0)])
_CX = np.linspace(0, 0.735, 300)
_CZ = np.convolve(np.pad(np.interp(_CX, _CAMBER[:, 0], _CAMBER[:, 1]), 6, mode='edge'), np.ones(13) / 13, 'valid')


def stick_center(x):
    """centre line of the stick above the hair: on the frog, then the camber down toward the hair and up to the head"""
    return V(x, 0.0, float(np.interp(x, _CX, _CZ)) / 1000.0)


def stick_r(x):
    u = x / BOW_LEN
    return 0.00430 - 0.00160 * u ** 0.85


def build_bow(M, coll):
    from geom import capsule
    objs = []
    # stick (round, octagonal flats suggested by 8-segment smoothing off)
    bm = bmesh.new()
    rings = []
    xs = list(np.linspace(-0.012, BOW_LEN - 0.012, 120))
    for x in xs:
        c = stick_center(max(0.0, x)) if x >= 0 else stick_center(0.0) + V(x, 0, 0)
        r = stick_r(max(0.0, x))
        rings.append([bm.verts.new(c + V(0, r * math.cos(a), r * math.sin(a))) for a in np.linspace(0, TAU, 16, endpoint=False)])
    for j in range(len(rings) - 1):
        band(bm, rings[j], rings[j + 1], flip=True)
    # close both ends, so the tube is a solid and its normals can be made to face outward
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])
    objs.append(to_object('BowStick', bm, M['stick'], coll))
    # head: a tall block at the tip with the ivory plate on its face
    bm = bmesh.new()
    x0 = BOW_LEN - 0.024
    secs = []
    for t in np.linspace(0, 1, 10):
        x = x0 + 0.022 * t
        top = stick_center(x).z + stick_r(x) * 0.9
        bot = -0.0012 + 0.0045 * (1 - t) ** 2
        w = 0.0032 - 0.0006 * t
        secs.append([V(x, w, bot), V(x, w, top), V(x, -w, top), V(x, -w, bot)])
    loft(bm, secs, True)
    objs.append(to_object('BowHead', bm, M['stick'], coll, sharp_deg=50))
    bm = bmesh.new()
    xt = BOW_LEN - 0.0015
    secs = [[V(xt, 0.0033, -0.0014), V(xt, 0.0033, stick_center(xt).z + 0.004), V(xt, -0.0033, stick_center(xt).z + 0.004), V(xt, -0.0033, -0.0014)],
            [V(xt + 0.0013, 0.0033, -0.0014), V(xt + 0.0013, 0.0033, stick_center(xt).z + 0.004), V(xt + 0.0013, -0.0033, stick_center(xt).z + 0.004), V(xt + 0.0013, -0.0033, -0.0014)]]
    loft(bm, secs, True)
    objs.append(to_object('BowTip', bm, M['tipplate'], coll, smooth=False))
    # hair ribbon
    bm = bmesh.new()
    a0, a1 = BOW_HAIR
    w = 0.0052
    v = [bm.verts.new(p) for p in (V(a0, -w, -0.0004), V(a1, -w, -0.0004), V(a1, w, -0.0004), V(a0, w, -0.0004),
                                   V(a0, -w, 0.0004), V(a1, -w, 0.0004), V(a1, w, 0.0004), V(a0, w, 0.0004))]
    for f in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (2, 6, 7, 3), (1, 5, 6, 2), (3, 7, 4, 0)):
        bm.faces.new([v[i] for i in f])
    objs.append(to_object('BowHair', bm, M['hair'], coll, smooth=False))
    # frog: ebony block between stick and hair, rounded heel, silver ferrule round the hair, pearl eye
    bm = bmesh.new()
    secs = []
    for t in np.linspace(0, 1, 20):
        x = -0.002 + 0.040 * t
        ztop = stick_center(max(x, 0)).z - stick_r(max(x, 0)) * 0.6
        heel = math.sin(math.pi * 0.5 * min(1.0, t / 0.28))
        zbot = -0.0040 + 0.0040 * (t ** 3) - (1 - heel) * 0.0
        zbot = -0.0025 - 0.0045 * heel * (1 - t) ** 0.4
        hw = 0.0066 * (0.75 + 0.25 * heel)
        sec = [V(x, hw * 0.75, ztop), V(x, hw, ztop - 0.004), V(x, hw, zbot + 0.003), V(x, hw * 0.8, zbot),
               V(x, -hw * 0.8, zbot), V(x, -hw, zbot + 0.003), V(x, -hw, ztop - 0.004), V(x, -hw * 0.75, ztop)]
        secs.append(sec)
    loft(bm, secs, True)
    objs.append(to_object('BowFrog', bm, M['ebony'], coll))
    bm = bmesh.new()
    for sg in (1, -1):
        c = V(0.016, sg * 0.0067, 0.0072)
        rings = [[bm.verts.new(c + V(0.0026 * math.cos(a), 0, 0.0026 * math.sin(a)) + V(0, sg * dy, 0)) for a in np.linspace(0, TAU, 18, endpoint=False)] for dy in (0.0, 0.0004)]
        band(bm, rings[0], rings[1], flip=sg < 0)
        cc = bm.verts.new(c + V(0, sg * 0.0004, 0))
        for j in range(18):
            f = (rings[1][j], rings[1][(j + 1) % 18], cc)
            bm.faces.new(f if sg > 0 else f[::-1])
    objs.append(to_object('BowEye', bm, M['pearl'], coll))
    bm = bmesh.new()
    rings = []
    for x, sc_ in ((0.0365, 1.0), (0.0405, 1.0)):
        rings.append([bm.verts.new(V(x, 0.0068 * math.cos(a), -0.0012 + 0.0042 * math.sin(a))) for a in np.linspace(0, TAU, 20, endpoint=False)])
    band(bm, rings[0], rings[1], flip=True)
    objs.append(to_object('BowFerrule', bm, M['metal'], coll))
    # screw button at the end of the stick
    bm = bmesh.new()
    c0 = stick_center(0.0)
    rings = []
    for x, r in ((-0.012, 0.0040), (-0.016, 0.0042), (-0.024, 0.0042), (-0.028, 0.0036), (-0.029, 0.0)):
        rings.append([bm.verts.new(c0 + V(x, r * math.cos(a), r * math.sin(a))) for a in np.linspace(0, TAU, 18, endpoint=False)])
    for j in range(len(rings) - 1):
        band(bm, rings[j], rings[j + 1])
    objs.append(to_object('BowButton', bm, M['metal'], coll))
    # thumb grip (leather) and the wire lapping in front of the frog
    for nm, x0_, x1_, mat, dr in (('BowGrip', 0.040, 0.058, 'grip', 0.0006), ('BowLapping', 0.058, 0.118, 'wrap', 0.0003)):
        bm = bmesh.new()
        rings = []
        for x in np.linspace(x0_, x1_, 12):
            c = stick_center(x)
            r = stick_r(x) + dr
            rings.append([bm.verts.new(c + V(0, r * math.cos(a), r * math.sin(a))) for a in np.linspace(0, TAU, 16, endpoint=False)])
        for j in range(len(rings) - 1):
            band(bm, rings[j], rings[j + 1], flip=True)
        objs.append(to_object(nm, bm, M[mat], coll))
    return objs


def bow_pose(s, contact=0.37):
    """bow placement (matrix bow frame -> neck frame) for bowing string s: the hair crosses the string at the
    sounding point (25 mm from the bridge), square to it, tilted so it clears the neighbouring strings; the
    point `contact` (fraction of the hair) sits on the string."""
    ys = {k: BRIDGE_Y[k] for k in STRINGS}
    xs = SCALE - 0.025
    pts = {k: (string_y(k, xs), string_z(k, xs)) for k in STRINGS}
    i = STRINGS.index(s)
    sl = []
    for j in (i - 1, i + 1):
        if 0 <= j < 4:
            a, b = pts[STRINGS[min(i, j)]], pts[STRINGS[max(i, j)]]
            sl.append(math.atan2(b[1] - a[1], b[0] - a[0]))
    ang = sum(sl) / len(sl)
    if len(sl) == 1:                     # outer string: tilt a little further out
        ang += -0.10 if i == 0 else 0.10
    # bow axis along -y (frog on the E side), hair under... hair faces the string (-z of the bow frame = down)
    ax = V(0, -math.cos(ang), -math.sin(ang))      # bow x
    zb = V(0, -math.sin(ang), math.cos(ang))        # bow z (from hair to stick)
    if zb.z < 0:
        zb = -zb
    yb = zb.cross(ax)
    R = Matrix((ax, yb, zb)).transposed()
    hx = BOW_HAIR[0] + (BOW_HAIR[1] - BOW_HAIR[0]) * contact
    p = V(xs, pts[s][0], pts[s][1]) + zb * (STR_R[s] + 0.0004)
    T = p - R @ V(hx, 0, 0)
    return Matrix.Translation(T) @ R.to_4x4(), math.degrees(ang)
