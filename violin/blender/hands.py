import os
"""Procedural, rigged human hands that sit on the flute and solve finger poses.

Each finger is a planar 3-link chain (MCP, PIP, DIP; DIP coupled to PIP).
For every key a finger can press we solve a "down" pose (pad on the key) and
an "up" pose (hovering above it); the bind/rest pose of the mesh is "up"."""
import math, os
import numpy as np
import bmesh
import bpy
from mathutils import Vector, Matrix, Quaternion
from geom import V, capsule, sphere, ellipse_loft, lathe, to_object, finish, frame_from

FINGERS = ['index', 'middle', 'ring', 'pinky']
LEN = {'index': (0.041, 0.025, 0.021), 'middle': (0.046, 0.029, 0.022),
       'ring': (0.043, 0.028, 0.022), 'pinky': (0.036, 0.022, 0.020)}
RAD = {'index': (0.0094, 0.0084, 0.0076, 0.0071), 'middle': (0.0097, 0.0087, 0.0078, 0.0073),
       'ring': (0.0091, 0.0082, 0.0074, 0.0069), 'pinky': (0.0083, 0.0074, 0.0067, 0.0063)}
MCP_LOCAL = {'index': (-0.025, 0.087, 0.001), 'middle': (-0.005, 0.091, 0.002),
             'ring': (0.0145, 0.087, 0.000), 'pinky': (0.0315, 0.077, -0.004)}
THUMB_LEN = (0.047, 0.033, 0.028)
THUMB_RAD = (0.0160, 0.0112, 0.0100, 0.0088)
CMC_LOCAL = (-0.020, 0.022, -0.014)
FLAT = 0.86
UP_LIFT = 0.009
# player's shoulders (sleeves end there): head turned left over the lip plate, shoulder line ~25 deg off the tube
SHOULDER = {'L': (-0.40, -0.06, -0.18), 'R': (-0.06, -0.22, -0.18)}


# ---------------------------------------------------------------- solver
# obstacle model: set by the instrument build. ENV_FN(wx, wy, wz, exclude) -> outer radius of the instrument
# (about the x axis of the frame the hands are solved in) at those points; dd = hypot(wy, wz) is compared to it.
SLIM = 0.86          # finger thickness factor applied to the generic hand mesh
ENV_FN = None
PRESS_PART = {}


def envelope(wx, wy, wz, exclude=None):
    return ENV_FN(wx, wy, wz, exclude)


LAST = {}
COUPS = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)     # DIP/PIP coupling values tried for the fingers


def solve_chain(K, u, v, Ls, coup, T, pad_r, pad_f=0.6, rng1=(-35, 100), rng2=(0, 118),
                prefer=(30.0, 50.0), lam=3e-7, radii=None, nrm=None, w_pen=6.0, w_nrm=1.5e-6,
                hull=None, excl=None, shape=None, skip0=False, rc=0.006, tol=0.0002, along=(0.45, 0.75),
                w_along=1.5e-4, coups=None, slack=(0.0, 0.0)):
    """Planar chain from K in plane (u, v). Angles flex from u toward v.
    hull: per phalanx (N, 2) skin points (along, palmar) from the hand mesh -> the real skin is kept off the
          flute (envelope table, the pressed part `excl` left out) and, with `nrm`, the skin of the distal
          phalanx is put on the key: its lowest point touches the plane through T with normal nrm, centred on T,
          on the pad (`along` = range of the contact along the distal phalanx).
    Without hull: the old pad-point model with capsule radii.
    shape: (mcp_min, mcp_max, pip_min, pip_max) deg -> soft natural range of the finger.
    Returns (t1, t2, t3, error, points[K, P1, P2, Tip]); LAST holds contact details."""
    L1, L2, L3 = Ls
    d = T - K
    ta, tb = d.dot(u), d.dot(v)
    Kn, un, vn = np.array(K[:]), np.array(u[:]), np.array(v[:])
    if nrm is not None:
        n2 = np.array([float(np.dot(nrm, un)), float(np.dot(nrm, vn))])
        n2len = float(np.linalg.norm(n2))
        n2 = n2 / max(1e-9, n2len)
        t2d = np.array([-n2[1], n2[0]])
    use_hull = hull is not None and nrm is not None
    tau = 0.00025
    if use_hull:
        a_tip = float(np.max(hull[2][:, 0]))      # skin length of the distal phalanx (from the DIP joint)

    def fk(t1, t2):
        p1 = t1
        p2 = t1 + t2
        p3 = t1 + t2 + coup * t2
        x = L1 * np.cos(p1) + L2 * np.cos(p2) + pad_f * L3 * np.cos(p3) - pad_r * np.sin(p3)
        y = L1 * np.sin(p1) + L2 * np.sin(p2) + pad_f * L3 * np.sin(p3) + pad_r * np.cos(p3)
        return x, y

    def phalanges(t1, t2):
        coup = CP[0]
        p1, p2 = t1, t1 + t2
        p3 = p2 + coup * t2
        j1x, j1y = L1 * np.cos(p1), L1 * np.sin(p1)
        j2x, j2y = j1x + L2 * np.cos(p2), j1y + L2 * np.sin(p2)
        out = []
        for (jx, jy, ph), H in zip(((0.0 * t1, 0.0 * t1, p1), (j1x, j1y, p2), (j2x, j2y, p3)), hull):
            c, s_ = np.cos(ph)[..., None], np.sin(ph)[..., None]
            a, q = H[:, 0], H[:, 1]
            out.append((jx[..., None] + a * c - q * s_, jy[..., None] + a * s_ + q * c))
        return out, p3

    def contact(px, py):
        h = (px - ta) * n2[0] + (py - tb) * n2[1]
        m = np.min(h, axis=-1, keepdims=True)
        w = np.exp(-(h - m) / tau)
        w = w / np.sum(w, axis=-1, keepdims=True)
        hmin = m[..., 0] - tau * np.log(np.sum(np.exp(-(h - m) / tau), axis=-1))
        lat = np.sum(w * ((px - ta) * t2d[0] + (py - tb) * t2d[1]), axis=-1)
        return hmin, lat, w

    def cost(t1, t2):
        coup = CP[0]
        p1, p2 = t1, t1 + t2
        p3 = p2 + coup * t2
        l1, l2 = lam if isinstance(lam, tuple) else (lam, lam)
        reg = l1 * (t1 - math.radians(prefer[0])) ** 2 + l2 * (t2 - math.radians(prefer[1])) ** 2
        reg = reg + 2e-6 * (coup - 0.62) ** 2 * (coups is not None)
        if use_hull:
            ph, p3 = phalanges(t1, t2)
            hmin, lat, w = contact(*ph[2])
            e = np.maximum(0, np.abs(hmin) - slack[0]) ** 2 + np.maximum(0, np.abs(lat) - slack[1]) ** 2
            sfr = np.sum(w * hull[2][:, 0], axis=-1) / a_tip
            tot = e + reg + w_along * (np.maximum(0, along[0] - sfr) ** 2 + np.maximum(0, sfr - along[1]) ** 2)
            # the middle phalanx must not dip below the key plane over the key either
            hx, hy = ph[1]
            hh = (hx - ta) * n2[0] + (hy - tb) * n2[1]
            ll = np.abs((hx - ta) * t2d[0] + (hy - tb) * t2d[1])
            tot = tot + w_pen * np.sum(np.where(ll < rc, np.maximum(0, -hh), 0.0) ** 2, axis=-1)
            pen = 0.0 * t1
            for i in range(3):
                if skip0 and i == 0:
                    continue
                if hull[i].shape[0] < 3:
                    continue
                px, py = ph[i]
                wx = Kn[0] + un[0] * px + vn[0] * py
                wy = Kn[1] + un[1] * px + vn[1] * py
                wz = Kn[2] + un[2] * px + vn[2] * py
                dd = np.sqrt(wy * wy + wz * wz)
                pen = pen + np.sum(np.maximum(0.0, envelope(wx, wy, wz, excl) - tol - dd) ** 2, axis=-1)
            tot = tot + w_pen * pen
        else:
            x, y = fk(t1, t2)
            e = (x - ta) ** 2 + (y - tb) ** 2
            tot = e + reg
            if radii is not None:
                j = [(0.0 * t1, 0.0 * t1)]
                j.append((L1 * np.cos(p1), L1 * np.sin(p1)))
                j.append((j[1][0] + L2 * np.cos(p2), j[1][1] + L2 * np.sin(p2)))
                j.append((j[2][0] + L3 * np.cos(p3), j[2][1] + L3 * np.sin(p3)))
                pen = 0.0 * t1
                for i in range(3):
                    for s_ in ((0.0, 0.25, 0.5, 0.75, 1.0) if i < 2 else (0.0, 0.2, 0.4)):
                        a = j[i][0] + (j[i + 1][0] - j[i][0]) * s_
                        b = j[i][1] + (j[i + 1][1] - j[i][1]) * s_
                        wx = Kn[0] + un[0] * a + vn[0] * b
                        wy = Kn[1] + un[1] * a + vn[1] * b
                        wz = Kn[2] + un[2] * a + vn[2] * b
                        dd = np.sqrt(wy * wy + wz * wz)
                        pen = pen + np.maximum(0.0, envelope(wx, wy, wz, excl) + radii[i] - dd) ** 2
                tot = tot + w_pen * pen
        if nrm is not None:
            al = -(-np.sin(p3) * n2[0] + np.cos(p3) * n2[1])
            tot = tot + w_nrm * (1.0 - al)
        if shape is not None:
            r = np.radians
            tot = tot + 2e-5 * (np.maximum(0, r(shape[0]) - t1) ** 2 + np.maximum(0, t1 - r(shape[1])) ** 2 +
                                np.maximum(0, r(shape[2]) - t2) ** 2 + np.maximum(0, t2 - r(shape[3])) ** 2)
        return tot, e

    a1 = np.radians(np.arange(rng1[0], rng1[1] + 0.01, 2.0))
    a2 = np.radians(np.arange(rng2[0], rng2[1] + 0.01, 2.0))
    T1, T2 = np.meshgrid(a1, a2, indexing='ij')
    CP = [coup]
    best = None
    for cp in (coups if coups is not None else (coup,)):
        CP[0] = cp
        c, _ = cost(T1, T2)
        i, j = np.unravel_index(np.argmin(c), c.shape)
        b1, b2 = T1[i, j], T2[i, j]
        for step in (0.4, 0.1, 0.02, 0.005):
            f1 = b1 + np.radians(np.arange(-6, 6.01, 1) * step)
            f2 = b2 + np.radians(np.arange(-6, 6.01, 1) * step)
            G1, G2 = np.meshgrid(f1, f2, indexing='ij')
            c, _ = cost(G1, G2)
            i, j = np.unravel_index(np.argmin(c), c.shape)
            b1, b2 = G1[i, j], G2[i, j]
        cv = float(c[i, j])
        if best is None or cv < best[0]:
            best = (cv, cp, b1, b2)
    _, coup, b1, b2 = best
    CP[0] = coup
    _, err = cost(b1, b2)
    t1, t2 = float(b1), float(b2)
    t3 = coup * t2
    LAST.clear()
    if use_hull:
        ph, _ = phalanges(np.array(t1), np.array(t2))
        hmin, lat, w = contact(*ph[2])
        LAST.update(gap=float(hmin), lat=float(lat), along=float(np.sum(w * hull[2][:, 0]) / a_tip))
        LAST['n2'] = n2len
        for i in range(3):
            if (skip0 and i == 0) or hull[i].shape[0] < 3:
                continue
            px, py = ph[i]
            wx = Kn[0] + un[0] * px + vn[0] * py
            wy = Kn[1] + un[1] * px + vn[1] * py
            wz = Kn[2] + un[2] * px + vn[2] * py
            cl = np.sqrt(wy * wy + wz * wz) - envelope(wx, wy, wz, excl)
            LAST['cl%d' % i] = float(np.min(cl))
    e = lambda a: u * math.cos(a) + v * math.sin(a)
    P1 = K + e(t1) * L1
    P2 = P1 + e(t1 + t2) * L2
    Tip = P2 + e(t1 + t2 + t3) * L3
    return t1, t2, t3, math.sqrt(float(err)), [K.copy(), P1, P2, Tip]


def _hull2d(P):
    """Convex outline of 2-D points (monotone chain), densified so no edge is longer than 2 mm."""
    P = np.unique(np.round(P, 6), axis=0)
    if len(P) < 4:
        return P
    pts = sorted(map(tuple, P))

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) -
                                   (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, hi = half(pts), half(pts[::-1])
    ring = lo[:-1] + hi[:-1]
    out = []
    for a, b in zip(ring, ring[1:] + ring[:1]):
        a, b = np.array(a), np.array(b)
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.002)))
        for t in range(k):
            out.append(a + (b - a) * t / k)
    return np.array(out)


def plane_frame(K, T, bend, base_dir):
    """Plane through K containing T-K and `bend`; u = base_dir in plane, v toward bend."""
    h = (T - K).cross(bend)
    if h.length < 1e-9:
        h = (T - K).orthogonal()
    h.normalize()
    u = base_dir - h * base_dir.dot(h)
    u.normalize()
    b = bend - h * bend.dot(h)
    v = b - u * b.dot(u)
    if v.length < 1e-6:
        v = h.cross(u)
    v.normalize()
    if v.dot(bend) < 0:
        v = -v
    return h, u, v


def plane_frame_anat(K, T, axis, bend, base_dir):
    """Flexion plane through K containing T-K, tilted as little as possible from the anatomical one (normal =
    the knuckle line `axis`): a finger reaches sideways by abducting at the knuckle, not by rolling its whole
    curl plane, which the palm-normal plane does when the target lies almost straight under the palm."""
    t = (T - K).normalized()
    h = axis - t * axis.dot(t)
    if h.length < 1e-6:
        return plane_frame(K, T, bend, base_dir)
    h.normalize()
    u = base_dir - h * base_dir.dot(h)
    u.normalize()
    b = bend - h * bend.dot(h)
    v = b - u * b.dot(u)
    if v.length < 1e-6:
        v = h.cross(u)
    v.normalize()
    if v.dot(bend) < 0:
        v = -v
    return h, u, v


ANAT_PLANE = True


def project_to_plane(p, K, h):
    return p - h * (p - K).dot(h)


# ---------------------------------------------------------------- hand
class Hand:
    def __init__(self, side, F, P, anchor_world, forearm_dir, scale=1.0):
        self.side = side
        self.m = -1.0 if side == 'L' else 1.0
        self.s = scale
        F = V(F).normalized()
        P = V(P)
        P = (P - F * P.dot(F)).normalized()
        ex, ey, ez = P.cross(F), F, -P
        self.R = Matrix((ex, ey, ez)).transposed()
        self.F, self.P = F, P
        self.t = V(0, 0, 0)
        self.t = V(anchor_world) - self.w(MCP_LOCAL['index'])
        self.A = V(forearm_dir).normalized()
        self.W = self.w((0.0, 0.0, 0.0))
        self.mcp = {f: self.w(MCP_LOCAL[f]) for f in FINGERS}
        self.cmc = self.w(CMC_LOCAL)
        self.fingers = {}     # name -> dict(states={state: [K,P1,P2,Tip]}, h=..., bones=[...])
        self.report = []

    def w(self, p):
        p = V(p) * self.s
        return self.t + self.R @ V(self.m * p.x, p.y, p.z)

    def wdir(self, d):
        d = V(d)
        return (self.R @ V(self.m * d.x, d.y, d.z)).normalized()

    # ------------------------------------------------ fingers
    def solve_finger(self, f, targets, rest_state, pad_extra=0.0):
        """targets: {state: (pad_target, plane_key)}; plane taken from plane_key's target."""
        K = self.mcp[f]
        Ls = tuple(l * self.s for l in LEN[f])
        pad_r = RAD[f][3] * self.s * 0.92 + pad_extra
        base = (K - self.W).normalized()
        planes = {}
        out = {}
        for st, (T, pk) in targets.items():
            if pk not in planes:
                planes[pk] = plane_frame(K, targets[pk][0], self.P, base)
            h, u, v = planes[pk]
            Tp = project_to_plane(T, K, h)
            t1, t2, t3, err, pts = solve_chain(K, u, v, Ls, 0.72, Tp, pad_r)
            out[st] = dict(pts=pts, h=h, u=u, v=v, ang=(t1, t2, t3), err=err)
            self.report.append(f"{self.side} {f:6s} {st:5s} err={err*1000:5.2f}mm ang=({math.degrees(t1):5.1f},"
                               f"{math.degrees(t2):5.1f},{math.degrees(t3):5.1f})")
        self.fingers[f] = dict(states=out, rest=rest_state, radii=RAD[f])

    def solve_thumb(self, T_down, T_up, bend, meta_dir_local, static=False):
        """Thumb: 3-link chain from CMC for the down pose; up pose keeps the metacarpal."""
        K = self.cmc
        Ls = tuple(l * self.s for l in THUMB_LEN)
        pad_r = THUMB_RAD[3] * self.s * 0.92
        base = self.wdir(meta_dir_local)
        h, u, v = plane_frame(K, T_down, V(bend), base)
        t1, t2, t3, err, pts = solve_chain(K, u, v, Ls, 0.95, project_to_plane(T_down, K, h), pad_r,
                                           rng1=(-40, 70), rng2=(-15, 70), prefer=(10.0, 25.0))
        states = {'down': dict(pts=pts, h=h, u=u, v=v, ang=(t1, t2, t3), err=err)}
        self.report.append(f"{self.side} thumb  down  err={err*1000:5.2f}mm ang=({math.degrees(t1):5.1f},"
                           f"{math.degrees(t2):5.1f},{math.degrees(t3):5.1f})")
        if not static:
            # up: keep metacarpal, solve the remaining 2 links from MCP as a chain whose first link is fixed
            Km = pts[1]
            u2 = (pts[1] - pts[0]).normalized()
            v2 = h.cross(u2)
            if v2.dot(v) < 0:
                v2 = -v2
            Tp = project_to_plane(T_up, K, h)
            # 2-link: emulate with L1 = 0
            t1b, t2b, t3b, errb, ptsb = solve_chain(Km, u2, v2, (1e-6, Ls[1], Ls[2]), 0.95, Tp, pad_r,
                                                    rng1=(-1, 1), rng2=(-25, 70), prefer=(0.0, 15.0))
            # ptsb[1] == Km (zero first link); rebuild [CMC, MCP, IP, Tip]
            states['up'] = dict(pts=[pts[0], Km, ptsb[2], ptsb[3]], h=h, u=u, v=v, ang=(t1, t2b, t3b), err=errb)
            self.report.append(f"{self.side} thumb  up    err={errb*1000:5.2f}mm")
        self.thumb = dict(states=states, rest='up' if not static else 'down')

    # ------------------------------------------------ mesh
    def build_mesh(self, M, coll, voxel=0.00105):
        s = self.s
        bm = bmesh.new()
        # palm: loft of rounded sections (canonical right-hand local coords)
        secs = [  # y, cx, half-width, dorsal, palmar
            (-0.006, 0.002, 0.0245, 0.0115, 0.0130),
            (0.012, 0.003, 0.0290, 0.0125, 0.0160),
            (0.030, 0.004, 0.0340, 0.0128, 0.0172),
            (0.048, 0.004, 0.0372, 0.0120, 0.0160),
            (0.064, 0.004, 0.0385, 0.0110, 0.0138),
            (0.077, 0.0045, 0.0380, 0.0100, 0.0115),
            (0.086, 0.005, 0.0352, 0.0088, 0.0092),
        ]
        NS = 36
        rings = []
        for (y, cx, a, zt, zb) in secs:
            ring = []
            for j in range(NS):
                t = math.tau * j / NS
                c, sn = math.cos(t), math.sin(t)
                ex = 2 / 2.7
                x = cx + a * math.copysign(abs(c) ** ex, c)
                arch = 1.0 - 0.28 * (min(1.0, abs(x - cx) / a)) ** 2
                z = (zt * arch if sn > 0 else -zb) * abs(sn) ** ex
                # hypothenar bulge on the pinky side, palmar
                if sn < 0 and x - cx > 0.012 and y < 0.07:
                    z -= 0.0035 * math.exp(-((y - 0.035) / 0.022) ** 2)
                ring.append(bm.verts.new(self.w((x, y, z))))
            rings.append(ring)
        for i in range(len(rings) - 1):
            for j in range(NS):
                j2 = (j + 1) % NS
                bm.faces.new((rings[i][j], rings[i][j2], rings[i + 1][j2], rings[i + 1][j]))
        bm.faces.new(rings[0][::-1])
        bm.faces.new(rings[-1])
        # MCP knuckles
        for f in FINGERS:
            fd = self.fingers[f]
            st = fd['states'][fd['rest']]
            rk = RAD[f][0] * s
            sphere(bm, self.mcp[f], rk * 1.02, segs=18, rings=9)
            sphere(bm, self.mcp[f] + self.seg_dorsal(st, 0) * rk * 0.38, rk * 0.72, segs=16, rings=8)

        # forearm (elliptic loft) along A
        A = self.A
        wdir = self.R @ V(1, 0, 0)
        cs, ea, eb, ra, rb = [], [], [], [], []
        for d_, a_, b_ in [(-0.004, 0.0255, 0.0160), (0.03, 0.0285, 0.0190), (0.08, 0.0325, 0.0235),
                           (0.15, 0.0350, 0.0270), (0.21, 0.0360, 0.0285)]:
            c = self.W + A * (d_ * s)
            ax, e1, e2 = frame_from(A, wdir)
            cs.append(c); ea.append(e1); eb.append(e2); ra.append(a_ * s); rb.append(b_ * s)
        ellipse_loft(bm, cs, ea, eb, ra, rb, segs=28)

        # thenar + thumb
        th = self.thumb['states'][self.thumb['rest']]['pts']
        hT = self.thumb['states'][self.thumb['rest']]['h']
        r = [x * s for x in THUMB_RAD]
        capsule(bm, th[0], th[1], r[0], r[1], wdir=hT, flat=0.9, segs=22, cap_rings=6)
        capsule(bm, th[1], th[2], r[1], r[2], wdir=hT, flat=FLAT, segs=22, cap_rings=6)
        capsule(bm, th[2], th[3] - (th[3] - th[2]).normalized() * r[3] * 0.85, r[2], r[3], wdir=hT, flat=0.80,
                segs=22, cap_rings=6)
        # fingers
        for f in FINGERS:
            fd = self.fingers[f]
            st = fd['states'][fd['rest']]
            p, h = st['pts'], st['h']
            rr = [x * s for x in fd['radii']]
            for k in (0, 1):
                mid = (p[k] + p[k + 1]) / 2
                rm = (rr[k] + rr[k + 1]) / 2 * 0.93
                capsule(bm, p[k], mid, rr[k], rm, wdir=h, flat=FLAT, segs=22, cap_rings=6)
                capsule(bm, mid, p[k + 1], rm, rr[k + 1], wdir=h, flat=FLAT, segs=22, cap_rings=6)
            tip_in = p[3] - (p[3] - p[2]).normalized() * rr[3] * 0.85
            capsule(bm, p[2], tip_in, rr[2], rr[3], wdir=h, flat=0.80, segs=22, cap_rings=6)
            # knuckle bumps (dorsal)
            for k, rk in ((1, rr[1] * 0.93), (2, rr[2] * 0.9)):
                dn = (self.seg_dorsal(st, k - 1) + self.seg_dorsal(st, k)).normalized()
                sphere(bm, p[k] + dn * rk * 0.12, rk, segs=18, rings=9)

        tmp = to_object(f'{self.side}_hand_tmp', bm, M['skin'], coll, smooth=False)
        rm = tmp.modifiers.new('remesh', 'REMESH')
        rm.mode = 'VOXEL'
        rm.voxel_size = voxel * s
        rm.adaptivity = 0.0
        sm = tmp.modifiers.new('smooth', 'SMOOTH')
        sm.factor = 0.5
        sm.iterations = 3
        dc = tmp.modifiers.new('dec', 'DECIMATE')
        dc.ratio = 0.26
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg))
        bpy.data.objects.remove(tmp)
        me.name = f'{self.side}_hand_mesh'
        me.materials.clear()
        me.materials.append(M['skin'])
        me.materials.append(M['nail'])
        # nails
        bm = bmesh.new()
        bm.from_mesh(me)
        for f in list(FINGERS) + ['thumb']:
            if f == 'thumb':
                st = self.thumb['states'][self.thumb['rest']]
                rr = THUMB_RAD[3] * s
                L3 = THUMB_LEN[2] * s
            else:
                st = self.fingers[f]['states'][self.fingers[f]['rest']]
                rr = RAD[f][3] * s
                L3 = LEN[f][2] * s
            self._nail(bm, st, rr, L3)
        bm.to_mesh(me)
        bm.free()
        self._tint(me)
        obj = bpy.data.objects.new(f'{self.side}_Hand', me)
        coll.objects.link(obj)
        me.shade_smooth()
        self.obj = obj
        self._sleeve(M, coll)
        return obj

    @staticmethod
    def palmar(sd, d):
        h, u, v = sd['h'], sd['u'], sd['v']
        s0 = 1.0 if h.cross(u).dot(v) > 0 else -1.0
        return (h.cross(d) * s0).normalized()

    def seg_dorsal(self, sd, k):
        p = sd['pts']
        d = (p[k + 1] - p[k]).normalized()
        return -self.palmar(sd, d)

    def _nail(self, bm, sd, rr, L3):
        p, h = sd['pts'], sd['h']
        d = (p[3] - p[2]).normalized()
        dors = -self.palmar(sd, d)
        e1 = h - d * h.dot(d)
        e1.normalize()
        rows, cols = 9, 11
        verts_top, verts_bot = [], []
        for i in range(rows):
            s_ = 0.30 + 0.62 * i / (rows - 1)
            c = p[2] + d * (L3 * s_ - rr * 0.10)
            taper = 1.0 if s_ < 0.82 else max(0.25, 1 - (s_ - 0.82) / 0.12 * 0.75)
            rt, rb = [], []
            for j in range(cols):
                a = math.radians(-58 + 116 * j / (cols - 1)) * taper
                dirv = dors * math.cos(a) + e1 * math.sin(a)
                rad = rr * (1.0 if s_ < 0.86 else 0.97)
                fl = 0.80
                er = 1.0 / math.sqrt((math.cos(a) / (rad * fl)) ** 2 + (math.sin(a) / rad) ** 2)
                rt.append(bm.verts.new(c + dirv * (er + 0.0005)))
                rb.append(bm.verts.new(c + dirv * (er - 0.0007)))
            verts_top.append(rt)
            verts_bot.append(rb)
        for i in range(rows - 1):
            for j in range(cols - 1):
                for grid, flip in ((verts_top, False), (verts_bot, True)):
                    q = (grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j])
                    fc = bm.faces.new(q[::-1] if flip else q)
                    fc.material_index = 1
        # side walls
        border = [(i, 0) for i in range(rows)] + [(rows - 1, j) for j in range(cols)] + \
                 [(i, cols - 1) for i in reversed(range(rows))] + [(0, j) for j in reversed(range(cols))]
        for (a, b), (c_, d_) in zip(border, border[1:] + border[:1]):
            if (a, b) == (c_, d_):
                continue
            try:
                fc = bm.faces.new((verts_top[a][b], verts_top[c_][d_], verts_bot[c_][d_], verts_bot[a][b]))
                fc.material_index = 1
            except ValueError:
                pass

    def _tint(self, me):
        """Per-vertex skin tint: warmer knuckles and fingertips, faint creases on the palm side."""
        co = np.array([v.co[:] for v in me.vertices])
        nrm = np.array([v.normal[:] for v in me.vertices])
        col = np.ones((len(co), 3))
        red = np.zeros(len(co))
        crease = np.zeros(len(co))
        chains = [self.fingers[f]['states'][self.fingers[f]['rest']] for f in FINGERS]
        chains.append(self.thumb['states'][self.thumb['rest']])
        for sd in chains:
            p = [np.array(x[:]) for x in sd['pts']]
            tip = p[3]
            red += 0.55 * np.exp(-np.linalg.norm(co - tip, axis=1) / 0.010)
            for k in (1, 2):
                d = np.linalg.norm(co - p[k], axis=1)
                red += 0.35 * np.exp(-(d / 0.0085) ** 2)
                # crease: thin band across the joint on the palmar side
                ax = p[k + 1] - p[k - 1]
                ax /= np.linalg.norm(ax)
                along = (co - p[k]) @ ax
                palm = -np.array(self.palmar(sd, Vector(ax.tolist()))[:])
                side = nrm @ palm      # >0 dorsal-facing
                band = np.exp(-(along / 0.0011) ** 2) * (d < 0.013) * np.clip(-side, 0, 1)
                crease += band
        for f in FINGERS:   # MCP knuckles
            d = np.linalg.norm(co - np.array(self.mcp[f][:]), axis=1)
            red += 0.25 * np.exp(-(d / 0.010) ** 2)
        red = np.clip(red, 0, 1)
        warm = np.array([1.10, 0.84, 0.80])
        col = col * (1 - red[:, None]) + warm[None, :] * red[:, None]
        cr = np.clip(crease, 0, 1)[:, None] * 0.35
        col = col * (1 - cr) + np.array([0.72, 0.55, 0.52])[None, :] * cr
        # nails stay neutral
        nail = np.zeros(len(co), bool)
        for poly in me.polygons:
            if poly.material_index == 1:
                nail[list(poly.vertices)] = True
        col[nail] = 1.0
        col = np.clip(col, 0, 1)
        attr = me.color_attributes.new('SkinTint', 'FLOAT_COLOR', 'POINT')
        flat = np.concatenate([col, np.ones((len(co), 1))], axis=1).ravel()
        attr.data.foreach_set('color', flat)
        me.color_attributes.active_color = attr
        me.color_attributes.render_color_index = me.color_attributes.find('SkinTint')

    def _sleeve(self, M, coll):
        s = self.s
        A = self.A
        ax, e1, e2 = frame_from(A, self.R @ V(1, 0, 0))
        bm = bmesh.new()
        prof = [(0.070, 0.0405), (0.073, 0.0430), (0.300, 0.0520), (0.300, 0.0490), (0.074, 0.0395)]
        lathe(bm, [(h * s, r * s) for h, r in prof], self.W, ax, e1, e2, segs=40)
        o = to_object(f'{self.side}_Sleeve', bm, M['sleeve'], coll, sharp_deg=70)
        # squash to an elliptic section like the forearm
        self.sleeve = o

    # ------------------------------------------------ armature + weights
    def build_rig(self, coll):
        pre = self.side + '_'
        arm = bpy.data.armatures.new(pre + 'Rig')
        ao = bpy.data.objects.new(pre + 'Rig', arm)
        coll.objects.link(ao)
        bpy.context.view_layer.objects.active = ao
        for o in bpy.context.view_layer.objects:
            o.select_set(False)
        ao.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        eb = arm.edit_bones
        bones = {}

        def nb(name, head, tail, parent=None, connect=False, z=None):
            b = eb.new(pre + name)
            b.head, b.tail = head, tail
            if parent:
                b.parent = bones[parent]
                b.use_connect = connect
            if z is not None:
                b.align_roll(z)
            bones[name] = b
            return b

        nb('forearm', self.W + self.A * 0.20 * self.s, self.W.copy(), z=-self.P)
        nb('hand', self.W.copy(), self.mcp['middle'].copy(), 'forearm', True, z=-self.P)
        seg = {}
        th = self.thumb['states'][self.thumb['rest']]
        tp = th['pts']
        names = ['thumb_1', 'thumb_2', 'thumb_3']
        for i, n in enumerate(names):
            nb(n, tp[i], tp[i + 1], 'hand' if i == 0 else names[i - 1], i > 0, z=self.seg_dorsal(th, i))
        d = (tp[3] - tp[2]).normalized()
        nb('thumb_tip', tp[3], tp[3] + d * 0.008, 'thumb_3', True)
        seg[pre + 'thumb_1'] = [(tp[0], tp[1])]
        seg[pre + 'thumb_2'] = [(tp[1], tp[2])]
        seg[pre + 'thumb_3'] = [(tp[2], tp[3])]
        for f in FINGERS:
            fd = self.fingers[f]
            st = fd['states'][fd['rest']]
            p = st['pts']
            names = [f + '_1', f + '_2', f + '_3']
            for i, n in enumerate(names):
                nb(n, p[i], p[i + 1], 'hand' if i == 0 else names[i - 1], i > 0, z=self.seg_dorsal(st, i))
            d = (p[3] - p[2]).normalized()
            nb(f + '_tip', p[3], p[3] + d * 0.008, f + '_3', True)
            for i in range(3):
                seg[pre + names[i]] = [(p[i], p[i + 1])]
        seg[pre + 'hand'] = [(self.W, self.mcp[f]) for f in FINGERS] + [(self.W, self.cmc)]
        seg[pre + 'forearm'] = [(self.W + self.A * 0.25, self.W + self.A * 0.012)]
        bpy.ops.object.mode_set(mode='OBJECT')
        self.rig = ao
        self.segments = seg

        # adjacency for weight blending
        adj = {pre + 'forearm': [pre + 'hand'], pre + 'hand': [pre + 'forearm', pre + 'thumb_1'] + [pre + f + '_1' for f in FINGERS]}
        for chain in [['thumb_1', 'thumb_2', 'thumb_3']] + [[f + '_1', f + '_2', f + '_3'] for f in FINGERS]:
            for i, n in enumerate(chain):
                lst = [pre + ('hand' if i == 0 else chain[i - 1])]
                if i < 2:
                    lst.append(pre + chain[i + 1])
                adj[pre + n] = lst
        self._weights(adj)
        mod = self.obj.modifiers.new('Armature', 'ARMATURE')
        mod.object = ao
        self.obj.parent = ao
        self.sleeve.parent = ao
        return ao

    def _weights(self, adj, sigma=0.0028):
        me = self.obj.data
        co = np.array([v.co[:] for v in me.vertices])
        names = list(self.segments.keys())
        D = np.full((len(co), len(names)), 1e9)
        for bi, n in enumerate(names):
            for a, b in self.segments[n]:
                a, b = np.array(a[:]), np.array(b[:])
                ab = b - a
                t = np.clip(((co - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
                d = np.linalg.norm(co - (a + t[:, None] * ab), axis=1)
                D[:, bi] = np.minimum(D[:, bi], d)
        # nails belong to distal bones
        mat_idx = np.array([0] * len(co))
        for p in me.polygons:
            if p.material_index == 1:
                for vi in p.vertices:
                    mat_idx[vi] = 1
        idx = {n: i for i, n in enumerate(names)}
        groups = {n: self.obj.vertex_groups.new(name=n) for n in names}
        best = np.argmin(D, axis=1)
        for vi in range(len(co)):
            b = names[best[vi]]
            if mat_idx[vi] == 1:
                groups[b].add([vi], 1.0, 'REPLACE')
                continue
            d0 = D[vi, best[vi]]
            ws = {b: 1.0}
            for nn in adj.get(b, []):
                dd = D[vi, idx[nn]] - d0
                if dd < 4 * sigma:
                    ws[nn] = math.exp(-dd / sigma)
            tot = sum(ws.values())
            for nn, wv in ws.items():
                groups[nn].add([vi], wv / tot, 'REPLACE')

    # ------------------------------------------------ pose data
    def pose_data(self):
        """Per animated chain: bone names, joint positions per state, basis quats per state."""
        pre = self.side + '_'
        out = {}
        arm = self.rig.data
        chains = {f: (self.fingers[f], [f + '_1', f + '_2', f + '_3', f + '_tip']) for f in FINGERS}
        if 'up' in self.thumb['states']:
            chains['thumb'] = (self.thumb, ['thumb_1', 'thumb_2', 'thumb_3', 'thumb_tip'])
        for f, (fd, bn) in chains.items():
            entry = dict(bones=[pre + b for b in bn], states={}, quats={})
            for st, sd in fd['states'].items():
                entry['states'][st] = [list(map(float, p)) for p in sd['pts']]
                entry['quats'][st] = self._basis_quats([pre + b for b in bn[:3]], sd['pts'])
            out[f] = entry
        return out

    def _basis_quats(self, bnames, pts):
        arm = self.rig.data
        res = []
        posed_prev = None
        rest_prev = None
        for i, bn in enumerate(bnames):
            b = arm.bones[bn]
            Mr = b.matrix_local.copy()
            rest_dir = (b.tail_local - b.head_local).normalized()
            new_dir = (V(pts[i + 1]) - V(pts[i])).normalized()
            D = rest_dir.rotation_difference(new_dir)
            Rp = D.to_matrix() @ Mr.to_3x3()
            Mp = Matrix.Translation(V(pts[i])) @ Rp.to_4x4()
            if i == 0:
                parent_rest = b.parent.matrix_local.copy()
                parent_posed = parent_rest
            else:
                parent_rest, parent_posed = rest_prev, posed_prev
            basis = (parent_posed @ parent_rest.inverted() @ Mr).inverted() @ Mp
            q = basis.to_quaternion()
            res.append([q.w, q.x, q.y, q.z])
            rest_prev, posed_prev = Mr, Mp
        return res


# ====================================================================== XR hand
XR_FINGERS = {'index': 'index-finger', 'middle': 'middle-finger', 'ring': 'ring-finger', 'pinky': 'pinky-finger'}
ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets')


class XRHand(Hand):
    """Realistic hand mesh (WebXR generic-hand, MIT) re-rigged and posed by the planar finger IK."""

    def __init__(self, side, F, P, anchor_world, scale=1.04):
        self.side, self.s = side, scale
        self.report = []
        # ---- import the source hand
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=os.path.join(ASSETS, 'left.glb' if side == 'L' else 'right.glb'))
        new = [o for o in bpy.data.objects if o not in before]
        self.src_arm = next(o for o in new if o.type == 'ARMATURE')
        self.src_mesh = next(o for o in new if o.type == 'MESH' and o.vertex_groups)
        for o in new:
            if o not in (self.src_arm, self.src_mesh):
                bpy.data.objects.remove(o)
        self.J0 = {b.name: self.src_arm.matrix_world @ b.head_local for b in self.src_arm.data.bones}
        self._slim(SLIM)
        self.place(F, P, anchor_world)

    def _slim(self, k):
        """Thin the fingers (the generic hand has thick, sausage-like fingers): every finger vertex moves toward its
        bone axis by the factor k, blended by its skin weights so the knuckles stay smooth."""
        if k >= 0.999:
            return
        me, mw = self.src_mesh.data, self.src_mesh.matrix_world
        mi = mw.inverted()
        vg = {g.index: g.name for g in self.src_mesh.vertex_groups}
        nxt = {}
        for x in list(XR_FINGERS.values()) + ['thumb']:
            ch = ([x + '-metacarpal', x + '-phalanx-proximal', x + '-phalanx-distal', x + '-tip'] if x == 'thumb' else
                  [x + '-phalanx-proximal', x + '-phalanx-intermediate', x + '-phalanx-distal', x + '-tip'])
            for i in range(1 if x == 'thumb' else 0, 3):
                nxt[ch[i]] = (self.J0[ch[i]], self.J0[ch[i + 1]])
            a, b = self.J0[ch[2]], self.J0[ch[3]]
            nxt[ch[3]] = (b, b + (b - a) * 0.6)
        for v in me.vertices:
            p = mw @ v.co
            acc, wsum = Vector((0, 0, 0)), 0.0
            for g in v.groups:
                n = vg[g.group]
                if n in nxt and g.weight > 0:
                    a, b = nxt[n]
                    ab = b - a
                    t = max(0.0, min(1.0, (p - a).dot(ab) / max(1e-12, ab.dot(ab))))
                    c = a + ab * t
                    acc += (c + (p - c) * k) * g.weight
                    wsum += g.weight
            tot = sum(g.weight for g in v.groups) or 1.0
            if wsum > 0:
                q = acc / tot + p * ((tot - wsum) / tot)
                v.co = mi @ q
        me.update()

    def place(self, F, P, anchor_world):
        """Orient the hand so its knuckle direction is F and palm normal P, index knuckle at anchor_world."""
        side, scale, J0 = self.side, self.s, self.J0
        # ---- source frame
        W0, M0 = J0['wrist'], J0['middle-finger-phalanx-proximal']
        I0, K0 = J0['index-finger-phalanx-proximal'], J0['pinky-finger-phalanx-proximal']
        F0 = (M0 - W0).normalized()
        S0 = (K0 - I0)
        S0 = (S0 - F0 * S0.dot(F0)).normalized()
        P0 = F0.cross(S0) if side == 'R' else S0.cross(F0)
        # make sure P0 points to the palm side (thumb tip lies palmar of the knuckle plane)
        if (J0['thumb-tip'] - W0).dot(P0) < 0:
            P0 = -P0
        F = V(F).normalized()
        P = V(P)
        P = (P - F * P.dot(F)).normalized()
        S = P.cross(F) if side == 'R' else F.cross(P)
        A_t = Matrix((S, F, P)).transposed()
        A_s = Matrix((S0, F0, P0)).transposed()
        Rm = A_t @ A_s.transposed()
        if Rm.determinant() < 0:      # handedness mismatch: flip the palm normal source
            P0 = -P0
            A_s = Matrix((S0, F0, P0)).transposed()
            Rm = A_t @ A_s.transposed()
        self.R, self.F, self.P = Rm, F, P
        t = V(anchor_world) - Rm @ (I0 * scale)
        self.M = Matrix.Translation(t) @ Rm.to_4x4() @ Matrix.Diagonal((scale, scale, scale, 1.0))
        self.J = {k: self.M @ v for k, v in J0.items()}
        self.W = self.J['wrist']
        self.mcp = {f: self.J[x + '-phalanx-proximal'] for f, x in XR_FINGERS.items()}
        self.cmc = self.J['thumb-metacarpal']
        self.P0w = P.copy()
        self.fingers = {}
        self.report = []
        # finger radii from the mesh (pad offset + collision radii); a rigid placement keeps them
        if not hasattr(self, 'seg_r'):
            self._measure_radii()
            self._measure_hulls()

    def shift(self, d):
        """translate the solved hand (placement, joints, every solved state) by d"""
        d = V(d)
        self.M = Matrix.Translation(d) @ self.M
        self.J = {k: v + d for k, v in self.J.items()}
        self.W = self.J['wrist']
        self.mcp = {f: p + d for f, p in self.mcp.items()}
        self.cmc = self.cmc + d
        for fd in list(self.fingers.values()) + [self.thumb]:
            for sd in fd['states'].values():
                sd['pts'] = [p + d for p in sd['pts']]

    def _measure_radii(self):
        me = self.src_mesh.data
        mw = self.M @ self.src_mesh.matrix_world
        vg = {g.index: g.name for g in self.src_mesh.vertex_groups}
        co = np.array([(mw @ v.co)[:] for v in me.vertices])
        best = {}
        for v in me.vertices:
            if v.groups:
                g = max(v.groups, key=lambda g: g.weight)
                best.setdefault(vg[g.group], []).append(v.index)
        self.tip_r, self.seg_r = {}, {}

        def med_r(bone, a, b):
            ids = best.get(bone, [])
            if not ids:
                return 0.0075
            a, b = np.array(a[:]), np.array(b[:])
            p = co[ids]
            ab = b - a
            tt = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
            return float(np.median(np.linalg.norm(p - (a + tt[:, None] * ab), axis=1)))
        for f, x in list(XR_FINGERS.items()) + [('thumb', 'thumb')]:
            ch = (['thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip'] if f == 'thumb'
                  else [x + '-phalanx-proximal', x + '-phalanx-intermediate', x + '-phalanx-distal', x + '-tip'])
            self.seg_r[f] = tuple(med_r(ch[i], self.J[ch[i]], self.J[ch[i + 1]]) for i in range(3))
            self.tip_r[f] = self.seg_r[f][2]

    def _chain_names(self, f):
        if f == 'thumb':
            return ['thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip']
        x = XR_FINGERS[f]
        return [x + '-phalanx-proximal', x + '-phalanx-intermediate', x + '-phalanx-distal', x + '-tip']

    def _measure_hulls(self):
        """Per finger and phalanx: the skin as 2-D points (along the bone, toward the palm) in the frame the
        bake maps onto the solve plane (see build_mesh), reduced to the convex outline. Also the static palm
        skin (metacarpal / wrist vertices) in world space for the current placement."""
        me = self.src_mesh.data
        mw = self.M @ self.src_mesh.matrix_world
        vg = {g.index: g.name for g in self.src_mesh.vertex_groups}
        co = np.array([(mw @ v.co)[:] for v in me.vertices])
        dom = np.array([vg[max(v.groups, key=lambda g: g.weight).group] if v.groups else '' for v in me.vertices])
        P0w = self.P
        self.hull = {}
        J = self.J
        for f in list(XR_FINGERS) + ['thumb']:
            names = self._chain_names(f)
            hs = []
            for i in range(3):
                d0 = (J[names[i + 1]] - J[names[i]]).normalized()
                if f == 'thumb':
                    n = (J['thumb-phalanx-proximal'] - J['thumb-metacarpal']).cross(J['thumb-tip'] - J['thumb-phalanx-proximal'])
                    h0 = n.normalized() if n.length > 1e-7 else d0.cross(P0w).normalized()
                    if h0.cross(d0).dot(P0w) < 0:
                        h0 = -h0
                    h0 = (h0 - d0 * h0.dot(d0)).normalized()
                else:
                    h0 = d0.cross(P0w).normalized()
                cax = d0.cross(h0)
                grp = [names[i]] + ([names[3]] if i == 2 else [])
                m = np.isin(dom, grp)
                rel = co[m] - np.array(J[names[i]][:])
                pts = np.stack([rel @ np.array(d0[:]), -(rel @ np.array(cax[:]))], axis=1)
                hs.append(_hull2d(pts))
            self.hull[f] = hs
        self._palm_local = co[np.isin(dom, [n for n in set(dom) if 'metacarpal' in n and 'thumb' not in n] + ['wrist'])]
        self._palm_M = self.M.copy()

    def palm_points(self):
        """Palm skin in world space for the current placement."""
        A = np.array(self.M) @ np.linalg.inv(np.array(self._palm_M))
        p = self._palm_local
        return p @ A[:3, :3].T + A[:3, 3]

    def chain_world(self, f, sd):
        """World skin points of the three phalanges of a solved state (list of (N,3))."""
        h = self.hull[f]
        pts, u, v = sd['pts'], np.array(sd['u'][:]), np.array(sd['v'][:])
        out = []
        for i in range(3):
            d = pts[i + 1] - pts[i]
            d = np.array(d[:]) / max(1e-9, d.length)
            pal = np.cross(np.cross(u, v), d)        # +perp in the plane (toward v)
            out.append(np.array(pts[i][:]) + np.outer(h[i][:, 0], d) + np.outer(h[i][:, 1], pal))
        return out

    def lengths(self, names):
        return tuple((self.J[names[i + 1]] - self.J[names[i]]).length for i in range(3))

    def solve_finger(self, f, targets, rest_state, pad_extra=0.0, normals=None, prefer=(30.0, 50.0), excl=None,
                     shape=(0.0, 65.0, 15.0, 85.0), hover_opt=None, along=(0.45, 0.75), rng=None):
        """targets {state: (pad_target, plane_key)}; normals {state: pressed-surface normal};
        excl {state: key part pressed (left out of the obstacle map)}."""
        x = XR_FINGERS[f]
        names = [x + '-phalanx-proximal', x + '-phalanx-intermediate', x + '-phalanx-distal', x + '-tip']
        K = self.mcp[f]
        Ls = self.lengths(names)
        pad_r = self.tip_r[f] * 0.95 + pad_extra
        base = (K - self.J[x + '-metacarpal']).normalized()
        radii = tuple(r * 0.92 for r in self.seg_r[f])
        planes, out = {}, {}
        # pressed states first: a lifted finger keeps the curl of its pressed state (PIP and DIP) and is raised
        # at the knuckle only, as a player's fingers hover over their keys
        order = sorted(targets, key=lambda s_: s_.startswith('up'))
        axis = (self.mcp['pinky'] - self.mcp['index']).normalized()
        for st in order:
            T, pk = targets[st]
            if pk not in planes:
                planes[pk] = (plane_frame_anat(K, targets[pk][0], axis, self.P, base) if ANAT_PLANE
                              else plane_frame(K, targets[pk][0], self.P, base))
            h, u, v = planes[pk]
            n = None if not normals or st not in normals else np.array(normals[st][:])
            ex = excl.get(st) if isinstance(excl, dict) else excl
            hover = st.startswith('up')
            ref = None
            if hover:
                ref = next((out[s_] for s_ in out if targets[s_][1] == pk), None) or next(iter(out.values()), None)
            if ref is not None:
                hv = hover_opt or {}
                d1, d2 = math.degrees(ref['ang'][0]), math.degrees(ref['ang'][1])
                cp = ref['ang'][2] / max(1e-6, ref['ang'][1])
                # least change from the pressed pose that clears the key: mostly at the knuckle (MCP), the
                # middle joint opening a little only where the knuckle alone would swing the tip sideways
                t1, t2, t3, err, pts = solve_chain(K, u, v, Ls, cp, project_to_plane(T, K, h), pad_r, pad_f=0.55,
                                                   rng1=(d1 - 40.0, d1 + 10.0),
                                                   rng2=(max(15.0, d2 - hv.get('open', 12.0)), d2 + hv.get('close', 24.0)),
                                                   radii=radii, nrm=n, prefer=(d1 - 6.0, d2 - hv.get('popen', 0.0)),
                                                   lam=(1e-6, 4e-6), hull=self.hull[f], excl=ex, shape=None, coups=(cp,),
                                                   slack=hv.get('slack', (0.0045, 0.005)), along=(0.0, 1.0), w_nrm=0.0)
            else:
                t1, t2, t3, err, pts = solve_chain(K, u, v, Ls, 0.72, project_to_plane(T, K, h), pad_r, pad_f=0.55,
                                                   radii=radii, nrm=n, prefer=(30.0, 58.0) if hover else prefer,
                                                   lam=5e-6 if hover else 3e-7, hull=self.hull[f], excl=ex,
                                                   shape=shape, coups=COUPS,
                                                   slack=(0.0055, 0.005) if hover else (0.0, 0.0),
                                                   along=(0.35, 0.85) if hover else along,
                                                   **({'rng1': rng[0], 'rng2': rng[1]} if rng else {}))
            out[st] = dict(pts=pts, h=h, u=u, v=v, ang=(t1, t2, t3), err=err, contact=dict(LAST))
            c = LAST
            self.report.append(f"{self.side} {f:6s} {st:5s} err={err*1000:5.2f}mm ang=({math.degrees(t1):5.1f},"
                               f"{math.degrees(t2):5.1f},{math.degrees(t3):5.1f})"
                               + (f" gap={c['gap']*1000:5.2f} lat={c['lat']*1000:5.2f} along={c['along']:.2f} n2={c['n2']:.2f} cl="
                                  + ','.join('%.1f' % (c.get('cl%d' % i, 9) * 1000) for i in range(3)) if c else ''))
        self.fingers[f] = dict(states=out, rest=rest_state, names=names)

    def solve_thumb(self, T_down, T_up, bend, static=False, prefer=(10.0, 25.0), nrm=None, rng1=(-50, 70),
                    plane_rest=False, excl=None, coup=0.95, rng2=(-20, 75), shape=None, along=(0.40, 0.80), extra=None, excl_x=None):
        """coup: IP/MCP flexion ratio; rng2: MCP range (deg); shape: soft (cmc_min, cmc_max, mcp_min, mcp_max)."""
        names = ['thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip']
        K = self.cmc
        Ls = self.lengths(names)
        pad_r = self.tip_r['thumb'] * 0.95
        base = (self.J['thumb-phalanx-proximal'] - K).normalized()
        if plane_rest:
            # plane through the rest metacarpal and the target: the metacarpal only swings within it,
            # so the thenar keeps its shape; `bend` only picks the curl side
            h = (T_down - K).cross(base).normalized()
            u = base.copy()
            v = h.cross(u).normalized()
            if v.dot(V(bend)) < 0:
                v, h = -v, -h
        else:
            h, u, v = plane_frame(K, T_down, V(bend), base)
        # the metacarpal sits inside the palm: only the two phalanges are kept off the tube
        radii = (0.0, self.seg_r['thumb'][1] * 0.9, self.seg_r['thumb'][2] * 0.9)
        n = None if nrm is None else np.array(nrm[:])
        t1, t2, t3, err, pts = solve_chain(K, u, v, Ls, coup, project_to_plane(T_down, K, h), pad_r, pad_f=0.5,
                                           rng1=rng1, rng2=rng2, prefer=prefer, radii=radii, nrm=n, shape=shape,
                                           hull=self.hull['thumb'], excl=excl, skip0=True, along=along)
        states = {'down': dict(pts=pts, h=h, u=u, v=v, ang=(t1, t2, t3), err=err, contact=dict(LAST))}
        if os.environ.get('THDBG'):
            print('THDBG', self.side, 'K', tuple(round(x, 4) for x in K), 'T', tuple(round(x, 4) for x in T_down),
                  'pts', [tuple(round(x, 4) for x in p_) for p_ in pts], 'L', [round(l, 4) for l in Ls], 'base', tuple(round(x, 3) for x in base))
        c = LAST
        self.report.append(f"{self.side} thumb  down  err={err*1000:5.2f}mm ang=({math.degrees(t1):5.1f},"
                           f"{math.degrees(t2):5.1f},{math.degrees(t3):5.1f})"
                           + (f" gap={c['gap']*1000:5.2f} lat={c['lat']*1000:5.2f} along={c['along']:.2f} n2={c['n2']:.2f} cl="
                              + ','.join('%.1f' % (c.get('cl%d' % i, 9) * 1000) for i in range(3)) if c else ''))
        if not static:
            Km = pts[1]
            u2 = (pts[1] - pts[0]).normalized()
            # lifted thumb: the whole thumb swings off the key at its base joint (CMC), keeping the shape it
            # presses with, so the pad leaves the key straight instead of sliding along the tube
            q = (T_down - K).rotation_difference(T_up - K)
            ptsu = [K + q @ (p_ - K) for p_ in pts]
            sw = math.degrees(q.angle)
            states['up'] = dict(pts=ptsu, h=q @ h, u=q @ u, v=q @ v, ang=(t1, t2, t3), err=0.0)
            self.report.append(f"{self.side} thumb  up    swing={sw:4.1f}deg pad moved={(q @ (T_down - K) - (T_down - K)).length*1000:4.1f}mm")
            # other keys under the same thumb (the B-flat lever): the pressing shape swung about the CMC onto them
            for st, tgt in (extra or {}).items():
                # swing the pressing plane onto the other key, then solve the chain there
                q2 = (T_down - K).rotation_difference(tgt - K)
                h2, u2_, v2 = q2 @ h, q2 @ u, q2 @ v
                s1, s2, s3, e2, p2 = solve_chain(K, u2_, v2, Ls, coup, project_to_plane(tgt, K, h2), pad_r, pad_f=0.5,
                                                 rng1=rng1, rng2=rng2, prefer=prefer, radii=radii, nrm=n, shape=shape,
                                                 hull=self.hull['thumb'], excl=excl_x.get(st, excl) if excl_x else excl,
                                                 skip0=True, along=along)
                states[st] = dict(pts=p2, h=h2, u=u2_, v=v2, ang=(s1, s2, s3), err=e2)
                self.report.append(f"{self.side} thumb  {st:5s} err={e2*1000:5.2f}mm ang=({math.degrees(s1):5.1f},"
                                   f"{math.degrees(s2):5.1f},{math.degrees(s3):5.1f})")
        self.thumb = dict(states=states, rest='up' if not static else 'down', names=names)

    # ------------------------------------------------------------ helpers
    def _chains(self):
        """(names, state dict) for every posable chain in its rest state."""
        out = []
        for f in FINGERS:
            fd = self.fingers[f]
            out.append((fd['names'], fd['states'][fd['rest']]))
        out.append((self.thumb['names'], self.thumb['states'][self.thumb['rest']]))
        return out

    def _make_arm(self, name, coll, J, rolls):
        pre = self.side + '_'
        arm = bpy.data.armatures.new(name)
        ao = bpy.data.objects.new(name, arm)
        coll.objects.link(ao)
        bpy.context.view_layer.objects.active = ao
        for o in bpy.context.view_layer.objects:
            o.select_set(False)
        ao.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        eb = arm.edit_bones
        bones = {}
        wr = eb.new(pre + 'wrist')
        wr.head, wr.tail = J['wrist'], J['middle-finger-metacarpal'] + (J['middle-finger-phalanx-proximal'] - J['middle-finger-metacarpal']) * 0.5
        wr.align_roll(-self.P)
        bones['wrist'] = wr
        chains = [['thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip']]
        for x in XR_FINGERS.values():
            chains.append([x + '-metacarpal', x + '-phalanx-proximal', x + '-phalanx-intermediate', x + '-phalanx-distal', x + '-tip'])
        for ch in chains:
            for i, n in enumerate(ch):
                b = eb.new(pre + n)
                b.head = J[n]
                if i + 1 < len(ch):
                    b.tail = J[ch[i + 1]]
                else:
                    b.tail = J[n] + (J[n] - J[ch[i - 1]]).normalized() * 0.008
                b.parent = bones['wrist'] if i == 0 else bones[ch[i - 1]]
                b.use_connect = False
                b.align_roll(rolls.get(n, -self.P))
                bones[n] = b
        bpy.ops.object.mode_set(mode='OBJECT')
        return ao

    def build_mesh(self, M, coll, voxel=None):
        pre = self.side + '_'
        # 1) source mesh into world placement, groups renamed with side prefix
        me0 = self.src_mesh.data.copy()
        me0.transform(self.M @ self.src_mesh.matrix_world)
        tmp = bpy.data.objects.new(pre + 'xr_tmp', me0)
        coll.objects.link(tmp)
        if len(tmp.vertex_groups) == len(self.src_mesh.vertex_groups):
            for g in tmp.vertex_groups:
                g.name = pre + g.name
        else:
            for g in self.src_mesh.vertex_groups:
                tmp.vertex_groups.new(name=pre + g.name)
            for v in self.src_mesh.data.vertices:
                for g in v.groups:
                    tmp.vertex_groups[g.group].add([v.index], g.weight, 'REPLACE')
        bpy.data.objects.remove(self.src_mesh)
        bpy.data.objects.remove(self.src_arm)
        # 2) rest-configuration armature (source pose) and the "rest state" pose on it
        arm0 = self._make_arm(pre + 'xr_rest', coll, self.J, {})
        P0w = self.P
        newJ = dict(self.J)
        posed_dirs = {}
        for names, sd in self._chains():
            pts = sd['pts']
            hu = sd['u'].cross(sd['v']).normalized()
            for i in range(3):
                newJ[names[i + 1]] = pts[i + 1].copy()
            for i in range(3):
                d0 = (self.J[names[i + 1]] - self.J[names[i]]).normalized()
                if names[0].startswith('thumb'):
                    c = self.J
                    n = (c['thumb-phalanx-proximal'] - c['thumb-metacarpal']).cross(c['thumb-tip'] - c['thumb-phalanx-proximal'])
                    h0 = n.normalized() if n.length > 1e-7 else d0.cross(P0w).normalized()
                    if h0.cross(d0).dot(P0w) < 0:
                        h0 = -h0
                    h0 = (h0 - d0 * h0.dot(d0)).normalized()
                else:
                    h0 = d0.cross(P0w).normalized()
                d1 = (pts[i + 1] - pts[i]).normalized()
                h1 = (hu - d1 * hu.dot(d1)).normalized()
                Rs = Matrix((d0, h0, d0.cross(h0))).transposed()
                Rt = Matrix((d1, h1, d1.cross(h1))).transposed()
                posed_dirs[names[i]] = Rt @ Rs.transposed()
        # tip bones keep their parent's rotation
        self._pose_with(arm0, posed_dirs, newJ)
        mod = tmp.modifiers.new('arm', 'ARMATURE')
        mod.object = arm0
        mod.use_deform_preserve_volume = True
        sub = tmp.modifiers.new('sub', 'SUBSURF')
        sub.levels = 1
        sub.render_levels = 1
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        me.name = pre + 'hand_mesh'
        group_names = [g.name for g in tmp.vertex_groups]
        bpy.data.objects.remove(tmp)
        bpy.data.objects.remove(arm0)
        self.Jup = newJ
        obj = bpy.data.objects.new(pre + 'Hand', me)
        coll.objects.link(obj)
        for gname in group_names:
            if gname not in obj.vertex_groups:
                obj.vertex_groups.new(name=gname)
        me.materials.clear()
        me.materials.append(M['skin'])
        me.shade_smooth()
        self.obj = obj
        self._tint_xr(me)
        self._sleeve_xr(M, coll)
        return obj

    def _pose_with(self, ao, rot, newJ):
        """Pose armature `ao` so each bone in `rot` gets armature-space rotation delta and head newJ."""
        pre = self.side + '_'
        order = []
        def walk(b):
            order.append(b)
            for c in b.children:
                walk(c)
        for b in ao.data.bones:
            if b.parent is None:
                walk(b)
        posed = {}
        for b in order:
            n = b.name[len(pre):]
            Mr = b.matrix_local.copy()
            if n in rot:
                D = rot[n]
            elif b.parent is not None and b.parent.name in posed and n.endswith('-tip'):
                D = posed[b.parent.name][1]
            else:
                D = Matrix.Identity(3)
            head = newJ.get(n, b.head_local)
            Mp = Matrix.Translation(head) @ (D @ Mr.to_3x3()).to_4x4()
            posed[b.name] = (Mp, D)
            if b.parent is None:
                basis = Mr.inverted() @ Mp
            else:
                pM = posed[b.parent.name][0]
                basis = (pM @ b.parent.matrix_local.inverted() @ Mr).inverted() @ Mp
            pb = ao.pose.bones[b.name]
            pb.rotation_mode = 'QUATERNION'
            pb.rotation_quaternion = basis.to_quaternion()
            pb.location = basis.to_translation()
        bpy.context.view_layer.update()

    def _tint_xr(self, me):
        co = np.array([v.co[:] for v in me.vertices])
        nrm = np.array([v.normal[:] for v in me.vertices])
        red = np.zeros(len(co))
        nail = np.zeros(len(co))
        for names, sd in self._chains():
            p = [np.array(x[:]) for x in sd['pts']]
            red += 0.5 * np.exp(-np.linalg.norm(co - p[3], axis=1) / 0.009)
            for k in (1, 2):
                red += 0.28 * np.exp(-(np.linalg.norm(co - p[k], axis=1) / 0.008) ** 2)
            d = p[3] - p[2]
            L = np.linalg.norm(d)
            d = d / L
            dors = -np.array(self.palmar(sd, Vector(d.tolist()))[:])
            along = (co - p[2]) @ d / L
            radial = co - p[2] - np.outer((co - p[2]) @ d, d)
            dist = np.linalg.norm(radial, axis=1)
            cosang = (radial @ dors) / np.maximum(dist, 1e-9)
            m = (along > 0.42) & (along < 1.08) & (cosang > 0.55) & (dist < 0.0125)
            nail = np.maximum(nail, m * np.clip((cosang - 0.55) / 0.2, 0, 1))
        for f in FINGERS:
            red += 0.22 * np.exp(-(np.linalg.norm(co - np.array(self.mcp[f][:]), axis=1) / 0.010) ** 2)
        red = np.clip(red, 0, 1)
        col = np.ones((len(co), 3))
        col = col * (1 - red[:, None]) + np.array([1.10, 0.83, 0.79])[None, :] * red[:, None]
        nl = np.clip(nail, 0, 1)[:, None] * 0.75
        col = col * (1 - nl) + np.array([1.22, 1.00, 1.00])[None, :] * nl
        col = np.clip(col, 0, 1.3)
        attr = me.color_attributes.new('SkinTint', 'FLOAT_COLOR', 'POINT')
        attr.data.foreach_set('color', np.concatenate([col, np.ones((len(co), 1))], axis=1).ravel())
        me.color_attributes.active_color = attr
        me.color_attributes.render_color_index = me.color_attributes.find('SkinTint')

    def _sleeve_xr(self, M, coll):
        """Sleeve from the wrist cuff: it leaves the hand along -F, bends (wrist) into the forearm direction A,
        runs to the elbow and bends again into the upper arm, which ends rounded at the player's shoulder."""
        F, P = self.F, self.P
        S = P.cross(F)
        A = getattr(self, 'A', -F)
        t0 = -F
        q_w = t0.rotation_difference(A)
        Lb, Le, Lbe = 0.075, 0.255, 0.11          # wrist bend length, elbow (path length), elbow bend length
        c0 = self.W - F * 0.004

        def sstep(u):
            u = min(1.0, max(0.0, u))
            return u * u * (3 - 2 * u)

        def walk(h_end, q_e):
            hs = np.arange(0.0, h_end + 1e-9, 0.002)
            cs, qs, c = [], [], c0.copy()
            for i, h in enumerate(hs):
                q = Quaternion().slerp(q_w, sstep(h / Lb))
                q = Quaternion().slerp(q_e, sstep((h - (Le - Lbe / 2)) / Lbe)) @ q
                if i:
                    c = c + (q @ t0) * (h - hs[i - 1])
                cs.append(c.copy())
                qs.append(q)
            return hs, cs, qs
        hs, cs, qs = walk(Le, Quaternion())
        E = cs[-1]
        Sh = V(SHOULDER[self.side])
        q_e = A.rotation_difference((Sh - E).normalized())
        Lend = Le + (Sh - E).length + 0.04
        hs, cs, qs = walk(Lend, q_e)
        self.elbow, self.shoulder = E, Sh

        def at(h):
            j = min(len(hs) - 1, max(0, int(round(h / 0.002))))
            return cs[j], qs[j]
        # the upper arm is about 15% thicker than the forearm near the elbow
        ctrl = [(0.0, 1.06), (0.03, 1.08), (0.06, 1.10), (0.10, 1.13), (0.20, 1.22), (Le, 1.27), (Le + 0.10, 1.44),
                (Lend, 1.47)]
        kf = lambda h: float(np.interp(h, [a for a, _ in ctrl], [b for _, b in ctrl]))
        rcap = 0.034
        prof = [(0.20, 1.10, 0), (0.10, 1.05, 0), (0.06, 1.02, 0), (0.03, 1.00, 0), (0.003, 0.97, 0), (-0.004, 1.00, 0)]
        prof += [(h, kf(h), 0) for h in np.arange(0.0, Lend - rcap, 0.006)]
        for a in np.linspace(0.0, math.pi / 2, 9)[:-1]:
            prof.append((Lend - rcap + rcap * math.sin(a), kf(Lend) * math.cos(a), 1))
        bm = bmesh.new()
        rings = []
        for h, k, cap in prof:
            if h < 0:
                cc, q = c0 - t0 * h, Quaternion()
            else:
                cc, q = at(h)
            Sq, Pq = q @ S, q @ P
            # forearm cross-section: wider across (radius-ulna) than through, rounder toward the elbow
            ks = 0.0365 * k
            kp = 0.0285 * k * (1.0 + 0.12 * min(1.0, max(0.0, h) / 0.3))
            if h > Le:                                   # upper arm: round
                w = sstep((h - Le) / 0.08)
                ks, kp = ks * (1 - w) + 0.5 * (ks + kp) * w, kp * (1 - w) + 0.5 * (ks + kp) * w
            rings.append([bm.verts.new(cc + Sq * (ks * math.cos(a)) + Pq * (kp * math.sin(a)))
                          for a in [math.tau * j / 40 for j in range(40)]])
        for i in range(len(rings) - 1):
            Ar, Br = rings[i], rings[i + 1]
            for j in range(40):
                bm.faces.new((Ar[j], Ar[(j + 1) % 40], Br[(j + 1) % 40], Br[j]))
        ce, qe = at(Lend)
        tip = bm.verts.new(ce)
        for j in range(40):
            bm.faces.new((rings[-1][j], rings[-1][(j + 1) % 40], tip))
        self.sleeve = to_object(self.side + '_Sleeve', bm, M['sleeve'], coll, sharp_deg=80)
        # there is no torso: the upper arm fades out (vertex alpha) on its way to the shoulder instead of ending
        # in a cap floating in the air
        me = self.sleeve.data
        co = np.array([v.co[:] for v in me.vertices])
        C = np.array([c[:] for c in cs])
        hv = np.asarray(hs)[(((co[:, None, :] - C[None, :, :]) ** 2).sum(-1)).argmin(1)]
        f0, f1 = Le + 0.05, max(Le + 0.10, Lend - 0.07)
        u = np.clip((hv - f0) / (f1 - f0), 0.0, 1.0)
        fade = 1.0 - u * u * (3 - 2 * u)
        attr = me.color_attributes.new('SleeveFade', 'FLOAT_COLOR', 'POINT')
        attr.data.foreach_set('color', np.concatenate([np.ones((len(co), 3)), fade[:, None]], axis=1).ravel())
        me.color_attributes.active_color = attr
        me.color_attributes.render_color_index = me.color_attributes.find('SleeveFade')

    def build_rig(self, coll):
        pre = self.side + '_'
        rolls = {}
        for names, sd in self._chains():
            for i in range(3):
                rolls[names[i]] = -self.palmar(sd, (sd['pts'][i + 1] - sd['pts'][i]).normalized())
        ao = self._make_arm(pre + 'Rig', coll, self.Jup, rolls)
        mod = self.obj.modifiers.new('Armature', 'ARMATURE')
        mod.object = ao
        self.obj.parent = ao
        self.sleeve.parent = ao
        self.rig = ao
        return ao

    def pose_data(self):
        pre = self.side + '_'
        out = {}
        chains = {f: (self.fingers[f], self.fingers[f]['names']) for f in FINGERS}
        if 'up' in self.thumb['states']:
            chains['thumb'] = (self.thumb, self.thumb['names'])
        for f, (fd, bn) in chains.items():
            entry = dict(bones=[pre + b for b in bn], states={}, quats={})
            for st, sd in fd['states'].items():
                entry['states'][st] = [list(map(float, p)) for p in sd['pts']]
                entry['quats'][st] = self._basis_quats([pre + b for b in bn[:3]], sd['pts'])
            out[f] = entry
        return out
