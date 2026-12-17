"""Obstacle model of the violin neck for the hand solver.

The hands are solved in the "hand frame" = neck frame shifted up by ZA, so that the neck's long axis
(through the middle of the neck section) is the x axis; envelope() returns the outer radius of the
fingerboard + neck + strings + nut + pegbox about that axis on an (x, angle) table."""
import math
import numpy as np
import violin as VI

ZA = 0.0095                         # neck-frame z of the axis (below the fingerboard top)
X0, DX, NX = -0.075, 0.0005, 561    # x grid: -75 mm .. 205 mm
_T = {}


def _inside(x, Y, Z, excl):
    """neck-frame inside test for points (Y, Z) arrays at one x"""
    m = np.zeros(Y.shape, bool)
    if 0.0 <= x <= VI.FB_LEN:
        w = VI.fb_width(x) / 2
        top = VI.fb_z(x, np.clip(Y, -w, w))
        th = 0.0052 + 0.0010 * x / VI.FB_LEN
        m |= (np.abs(Y) <= w) & (Z <= top) & (Z >= top - th)
    if -0.004 <= x <= VI.NECK_LEN + 0.004:
        w = VI.fb_width(max(0.0, x)) / 2 - 0.0004
        zt = float(VI.fb_z(x, w)) - 0.0052
        depth = 0.0128 + 0.0016 * (x / VI.NECK_LEN)
        u = max(0.0, (x - 0.100) / (VI.NECK_LEN - 0.100))
        depth += 0.022 * u ** 1.6
        m |= (Z <= zt + 0.0002) & ((Y / w) ** 2 + ((zt - Z) / depth) ** 2 <= 1.0)
    if -0.0060 <= x <= 0.0:
        m |= (np.abs(Y) <= 0.012) & (Z <= VI.fb_z(0, np.clip(Y, -0.012, 0.012)) + 0.0011) & (Z >= -0.007)
    if -0.075 <= x < -0.0058:
        t = (-0.0058 - x) / 0.066
        m |= (np.abs(Y) <= 0.0118 - 0.0016 * t) & (Z <= -0.0005 + (x + 0.0058) * math.tan(math.radians(14))) & \
             (Z >= -0.0235 + (x + 0.0058) * math.tan(math.radians(14)))
    if 0.0 <= x <= VI.SCALE:
        for s in VI.STRINGS:
            if excl == s:
                continue
            ys, zs = VI.string_y(s, x), VI.string_z(s, x)
            m |= (Y - ys) ** 2 + (Z - zs) ** 2 <= (VI.STR_R[s] + 0.0004) ** 2
    return m


def table(excl=None):
    if excl in _T:
        return _T[excl]
    th = np.radians(np.arange(-180, 181))
    r = np.arange(0.0, 0.050, 0.0001)
    R_, TH = np.meshgrid(r, th, indexing='ij')
    Y = R_ * np.sin(TH)
    Z = R_ * np.cos(TH) - ZA          # neck-frame z of the sample
    E = np.zeros((NX, len(th)), np.float32)
    for i in range(NX):
        x = X0 + DX * i
        m = _inside(x, Y, Z, excl)
        # outer radius = the farthest inside sample along each ray
        idx = np.where(m.any(axis=0), m.shape[0] - 1 - np.argmax(m[::-1], axis=0), -1)
        E[i] = np.where(idx >= 0, r[np.maximum(idx, 0)] + 0.00005, 0.0)
    _T[excl] = E
    return E


def envelope(wx, wy, wz, excl=None):
    E = table(excl)
    ix = np.clip(np.rint((np.asarray(wx) - X0) / DX), 0, NX - 1).astype(np.int32)
    it = np.rint(np.degrees(np.arctan2(wy, wz))).astype(np.int32) + 180
    return E[ix, it]


def to_hand(p):
    """neck frame -> hand frame"""
    from mathutils import Vector
    return Vector((p[0], p[1], p[2] + ZA))
