"""Boehm concert flute (C foot, open-hole) built procedurally.
World frame: flute axis = +X (head at -X), keys on top (+Z), player side = -Y."""
import math
import numpy as np
import bmesh
import bpy
from mathutils import Vector, Matrix
from geom import V, lathe, capsule, sphere, cyl_x, to_object, frame_from, TAU, ellipse_loft

R = 0.0095            # tube outer radius
CH = 0.0022           # tone-hole chimney height above tube
X_CROWN, X_EMB, X_BODY0, X_BODY1, X_FOOT1 = -0.363, -0.315, -0.165, 0.165, 0.284
EMB_ANG = -15.0       # embouchure rotated slightly toward the player

ROD_R = 0.0125        # distance of rod axes from the tube axis
SLEEVE_R = 0.0019
RIB_T = 0.00045       # thickness of the soldered rib plates under the posts
WIRE_R = 0.00024      # needle-spring wire radius


def head_r(x):
    """Outer radius of the (slightly conical) head joint at x."""
    xh0, xh1 = X_CROWN + 0.0200, X_BODY0 + 0.004
    t = min(1.0, max(0.0, (x - xh0) / (xh1 - xh0)))
    return 0.0091 + 0.0004 * (1 - (1 - t) ** 2)
RODS = {              # name: (angle deg, x0, x1, posts)
    # as on the reference flute: the mechanism runs on the player's side, below the row of cups, opposite the
    # G# teardrop; the trill rod further round, the thumb rod underneath
    'main':  (-60.0, -0.082, 0.157, [-0.082, -0.011, 0.060, 0.157]),
    'trill': (-82.0, -0.132, 0.140, [-0.132, 0.020, 0.140]),
    'thumb': (-150.0, -0.061, -0.016, [-0.061, -0.016]),   # under the tube; the thumb keys face the player
    # foot joint: the rod on the player's side; D# cup above it, C# and C cups facing down toward the player
    'cfoot': (-10.0, 0.168, 0.262, [0.168, 0.205, 0.262]),
}


def radial(a_deg):
    a = math.radians(a_deg)
    return V(0, math.sin(a), math.cos(a))


def rod_pos(name, x):
    a = RODS[name][0]
    return V(x, 0, 0) + radial(a) * ROD_R


def arm_path(nm, x, ang, kind, size, rod):
    """Centre line of a foot touchpiece arm: from the lever's foot-ward end straight along the tube to its own
    station ARM_X, one rounded bend, then a collar around the tube (constant x) up to the rod.
    Returns a list of Vectors (lever end -> rod)."""
    L = size[0]
    lift = TOUCH_LIFT_N.get(nm, TOUCH_LIFT[kind])
    xw = ARM_X.get(nm, x)
    xe = x + (L / 2 - 0.001 if xw > x else 0.0)
    a_rod = RODS[rod][0]
    r_in = R + lift - 0.0006
    pol = []
    for t in np.linspace(0.0, 1.0, 60):                     # straight run along the tube
        pol.append((xe + (xw - xe) * t, ang, r_in))
    for t in np.linspace(0.0, 1.0, 90)[1:]:                 # collar up to the rod
        u = t * t * (3 - 2 * t)
        # trill levers arch over the main rod on their way to the trill rod
        bulge = 0.0030 * math.sin(math.pi * t) if rod == 'trill' else 0.0
        pol.append((xw, ang + (a_rod - ang) * t, r_in + (ROD_R - r_in) * u + bulge))
    P = np.array([[px, pr * math.sin(math.radians(pa)), pr * math.cos(math.radians(pa))] for px, pa, pr in pol])
    # resample by arc length, then round the corner (bend radius ~2.5 mm), ends kept
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    sl = np.linspace(0.0, d[-1], max(24, int(d[-1] / 0.0004)))
    P = np.stack([np.interp(sl, d, P[:, i]) for i in range(3)], axis=1)
    w = max(2, int(0.0045 / max(1e-6, sl[1] - sl[0])))       # bend radius ~4-5 mm
    for _ in range(3):
        Q = P.copy()
        for i in range(1, len(P) - 1):
            a, b = max(0, i - w), min(len(P), i + w + 1)
            Q[i] = P[a:b].mean(axis=0)
        P = Q
    return [V(*p) for p in P[::2]] + ([V(*P[-1])] if (len(P) - 1) % 2 else [])


# ---------------------------------------------------------------- key table
# cups: name, x, angle, cup radius, open-hole?, rod, normally ('open'|'closed'), drivers
CUPS = [
    ('trD',   -0.125, -128.0, 0.0056, False, 'trill', 'closed', ['Tr1']),   # opened by the D trill lever
    ('trDs',  -0.108, -128.0, 0.0056, False, 'trill', 'closed', ['Tr2']),   # opened by the D# trill lever
    ('Cs',    -0.079,   0.0, 0.0064, False, 'main',  'open',   ['L1']),    # C# key: closes with the C key (L1)
    ('L1',    -0.045,   0.0, 0.0086, False, 'main',  'open',   ['L1']),
    # thumb B cup, under the tube at the head end of the thumb levers: closed by the B lever and the B-flat lever
    ('ThC',   -0.055, -132.0, 0.0066, False, 'thumb', 'open',   ['T', 'Tb']),
    # B-flat cup (touchless, top row): Briccialdi lever, 1-and-1 clutch (R1), B-flat side lever and the A key (L2)
    ('Bc',    -0.022,   0.0, 0.0086, False, 'main',  'open',   ['Tb', 'R1', 'L2', 'BbS']),
    ('L2',     0.000,   0.0, 0.0086, True,  'main',  'open',   ['L2']),
    ('L3',     0.024,  16.0, 0.0086, True,  'main',  'open',   ['L3']),         # offset G (nudged to the far side)
    ('Gs',     0.048,  16.0, 0.0086, False, 'main',  'open',   ['L3']),         # duplicate G# key: closes with G
    ('Gd',     0.048, -135.0, 0.0072, False, 'trill', 'closed', ['Gs']),        # G# key on the back, opened by the teardrop
    ('Gc',     0.072,   0.0, 0.0086, False, 'main',  'open',   ['R1', 'R2', 'R3']),
    ('R1',     0.096,   0.0, 0.0086, True,  'main',  'open',   ['R1']),
    ('R2',     0.121,   0.0, 0.0086, True,  'main',  'open',   ['R2']),
    ('R3',     0.152,   0.0, 0.0086, True,  'main',  'open',   ['R3']),
    ('Eb',     0.187,  22.0, 0.0080, False, 'cfoot', 'closed', ['Eb']),     # D# cup on top of the foot
    ('CsF',    0.217, -85.0, 0.0084, False, 'cfoot', 'open',  ['Cs', 'C']),  # C# / C cups facing the player, down
    ('CF',     0.248, -85.0, 0.0084, False, 'cfoot', 'open',  ['C']),
]
# touchpieces (levers/paddles/rollers): name, x, angle, kind, size, rod, drivers
TOUCHES = [
    ('GsLever', 0.0280, 74.0, 'paddle', (0.016, 0.0120), 'trill', ['Gs']),  # teardrop standing out on the far side
    ('ThB',    -0.030, -145.0, 'paddle', (0.016, 0.0105), 'thumb', ['T', 'Tb']),   # on the back; goes down with the B-flat lever too, toward the player
    ('ThBb',   -0.040, -126.0, 'paddle', (0.012, 0.0055), 'thumb', ['Tb']),   # Briccialdi lever: above, head-ward
    ('BbSide',  0.084, -38.0, 'paddle', (0.0065, 0.0045), 'main',  ['BbS']),  # B-flat side lever (right index)
    ('TrL1',    0.109, -26.0, 'paddle', (0.0085, 0.0042), 'trill', ['Tr1']),   # D trill (right middle finger)
    ('TrL2',    0.136, -26.0, 'paddle', (0.0085, 0.0042), 'trill', ['Tr2']),   # D# trill (right ring finger)
    # pinky cluster right at the joint, on the player side: D# lever on top, C# and C rollers below
    ('EbTouch', 0.170, -56.0, 'paddle', (0.020, 0.0085), 'cfoot', ['Eb']),
    ('CsRoll',  0.172, -86.0, 'roller', (0.0105, 0.0029), 'cfoot', ['Cs']),
    ('CRoll',   0.172, -105.0, 'roller', (0.0105, 0.0029), 'cfoot', ['C']),
]
CUP_TOP = 0.0042      # cup top height above chimney top (closed)
TOUCH_LIFT = {'paddle': 0.0042, 'roller': 0.0030}
TOUCH_LIFT_N = {'GsLever': 0.0125, 'TrL1': 0.0062, 'TrL2': 0.0062}   # trill levers stand above the cup rims       # the teardrop stands well out from the tube
TOUCH_TILT = {'GsLever': -58.0}          # its face turned toward the top (deg about the flute axis)


def touch_geom(nm, x, ang, kind, size):
    """(centre, face normal, touch point on top) of a touchpiece."""
    n = radial(ang)
    c = V(x, 0, 0) + n * (R + TOUCH_LIFT_N.get(nm, TOUCH_LIFT[kind]))
    nf = radial(ang + TOUCH_TILT.get(nm, 0.0))
    top = c + nf * (size[1] / 2 * 0.28) if kind == 'paddle' else c + nf * size[1]
    return c, nf, top    # rollers sit just below the D# lever's surface
# x at which a foot-joint lever's arm meets its sleeve on the rod: the arms climb the tube as staggered
# diagonal straps (D# shortest, C longest) instead of parallel rings
ARM_X = {'EbTouch': 0.176, 'CsRoll': 0.180, 'CRoll': 0.176, 'GsLever': 0.036}   # arm stations, clear of the D# cup (x 0.228+)
# arm cross-section (half-thickness off the tube, half-width): a broad flat D# lever, slimmer roller arms
ARM_SEC = {'EbTouch': (0.0008, 0.0022), 'CsRoll': (0.0011, 0.0013), 'CRoll': (0.0011, 0.0013)}


def build_flute(mats, coll):
    M = mats
    meta = {'keys': [], 'touch_points': {}}
    X, Y, Z = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)

    # ------------------------------------------------ tubes (lathe along X)
    def tube(name, prof, mat=M['silver'], segs=96):
        bm = bmesh.new()
        lathe(bm, prof, V(0, 0, 0), X, Z, Y, segs=segs)
        return to_object(name, bm, mat, coll, sharp_deg=50)

    # crown
    crown = [(X_CROWN, 0), (X_CROWN, 0.0025), (X_CROWN + 0.0004, 0.0052), (X_CROWN + 0.0014, 0.0078),
             (X_CROWN + 0.0030, 0.0096), (X_CROWN + 0.0048, 0.0103), (X_CROWN + 0.0072, 0.0103),
             (X_CROWN + 0.0078, 0.0099), (X_CROWN + 0.0084, 0.0102), (X_CROWN + 0.0104, 0.0102),
             (X_CROWN + 0.0110, 0.0098), (X_CROWN + 0.0170, 0.0098), (X_CROWN + 0.0176, 0.0101),
             (X_CROWN + 0.0196, 0.0101), (X_CROWN + 0.0200, 0.0096), (X_CROWN + 0.0200, 0)]
    tube('Crown', crown)
    xh0 = X_CROWN + 0.0200
    head = [(xh0, 0)]
    for i in range(13):
        x = xh0 + (X_BODY0 + 0.004 - xh0) * i / 12
        t = i / 12
        head.append((x, 0.0091 + 0.0004 * (1 - (1 - t) ** 2)))
    head.append((X_BODY0 + 0.004, 0))
    tube('HeadJoint', head)
    # body with socket ferrule and tenon ring
    body = [(X_BODY0, 0), (X_BODY0, 0.0099), (X_BODY0 + 0.0006, 0.0102), (X_BODY0 + 0.0122, 0.0102),
            (X_BODY0 + 0.0128, 0.0100), (X_BODY0 + 0.0136, 0.0100), (X_BODY0 + 0.0140, 0.0102),
            (X_BODY0 + 0.0162, 0.0102), (X_BODY0 + 0.0170, R), (X_BODY1 - 0.0050, R),
            (X_BODY1 - 0.0046, 0.0098), (X_BODY1, 0.0098), (X_BODY1, 0)]
    tube('Body', body)
    foot = [(X_BODY1, 0), (X_BODY1, 0.0100), (X_BODY1 + 0.0006, 0.0102), (X_BODY1 + 0.0140, 0.0102),
            (X_BODY1 + 0.0146, 0.0100), (X_BODY1 + 0.0152, 0.0102), (X_BODY1 + 0.0166, 0.0102),
            (X_BODY1 + 0.0174, R), (X_FOOT1 - 0.0070, R), (X_FOOT1 - 0.0064, 0.0099),
            (X_FOOT1 - 0.0006, 0.0099), (X_FOOT1, 0.0096), (X_FOOT1, 0.0088), (X_FOOT1 - 0.030, 0.0088),
            (X_FOOT1 - 0.030, 0)]
    tube('FootJoint', foot)
    bm = bmesh.new()
    lathe(bm, [(X_FOOT1 - 0.012, 0), (X_FOOT1 - 0.012, 0.0087), (X_FOOT1 - 0.0125, 0.0087), (X_FOOT1 - 0.0125, 0)],
          V(0, 0, 0), X, Z, Y, segs=48)
    to_object('FootBore', bm, M['dark'], coll)

    # ------------------------------------------------ lip plate + riser
    build_lip_plate(M, coll)

    # ------------------------------------------------ rods, sleeves, posts
    bm_rod = bmesh.new()
    bm_post = bmesh.new()
    bm_wire = bmesh.new()
    post_x = {}
    for name, (ang, x0, x1, posts) in RODS.items():
        p = rod_pos(name, 0)
        cyl_x(bm_rod, x0, x1, p.y, p.z, SLEEVE_R, segs=20)
        n = radial(ang)
        ax_, r1_, r2_ = frame_from(n, X)
        post_x[name] = posts
        for xp in posts:
            top = rod_pos(name, xp)
            # rib plate soldered to the tube: a short curved strap with capped ends
            half = 0.0022 / R
            prof = [(xp - 0.0042, R - 0.0002), (xp - 0.0042, R + RIB_T), (xp + 0.0042, R + RIB_T), (xp + 0.0042, R - 0.0002)]
            a_c = math.radians(ang)
            vs = lathe(bm_post, prof, V(0, 0, 0), X, Z, Y, segs=10, a0=a_c - half, a1=a_c + half)
            na = 11
            for j in (0, na - 1):
                try:
                    bm_post.faces.new([vs[i * na + j] for i in range(4)])
                except ValueError:
                    pass
            # turned post: flared foot, slim stem, collar under the ball
            base = V(xp, 0, 0) + n * (R + RIB_T)
            hgt = (top - base).length
            # (posts on a flute are short: the hinge tube runs only ~3 mm above the tube surface)
            lathe(bm_post, [(-0.0009, 0), (-0.0009, 0.0029), (0.0001, 0.0028), (0.00035, 0.0023),
                            (max(0.0006, hgt - 0.0017), 0.0017), (hgt - 0.0008, 0.0017), (hgt - 0.0008, 0)],
                  base, ax_, r1_, r2_, segs=20)
            sphere(bm_post, top, 0.0023, segs=20, rings=10)
            # rod end screw head on the outer posts
            if xp in (x0, x1):
                sgn = -1 if xp == x0 else 1
                lathe(bm_post, [(0, 0), (0, 0.0013), (0.0006, 0.0013), (0.0008, 0.0009), (0.0008, 0)],
                      top + X * sgn * 0.0022, X * sgn, Z, Y, segs=16)
    # needle springs: thin wires from a post to a hook on each key's sleeve, below the rod
    for nm, x, ang, rc, oh, rod, normally, drv in CUPS:
        if rod not in ('main', 'trill', 'cfoot', 'offg'):
            continue
        a_r = RODS[rod][0]
        ps = post_x[rod]
        xp = min(ps, key=lambda q: abs(q - x))
        if abs(xp - x) < 0.003:
            continue
        lean = -1 if a_r > 0 else 1                 # run the wire on the tube side of the rod
        off = radial(a_r) * (ROD_R - 0.0021) + radial(a_r + lean * 90) * 0.0006
        p0 = V(xp, 0, 0) + off
        p1 = V(x - math.copysign(0.004, x - xp), 0, 0) + off
        capsule(bm_wire, p0, p1, WIRE_R, WIRE_R, wdir=Z, segs=8, cap_rings=2)
        # spring catch on the key sleeve
        hook = rod_pos(rod, p1.x) + (off - radial(a_r) * ROD_R) * 0.55
        capsule(bm_wire, p1, hook, WIRE_R * 1.5, WIRE_R * 1.5, wdir=X, segs=8, cap_rings=2)
    to_object('Rods', bm_rod, M['steel'], coll, sharp_deg=45)
    to_object('Posts', bm_post, M['silver'], coll, sharp_deg=60)
    to_object('Springs', bm_wire, M['spring'], coll)

    # ------------------------------------------------ chimneys (static)
    bm_ch = bmesh.new()
    bm_dark = bmesh.new()
    for nm, x, ang, rc, oh, rod, normally, drv in CUPS:
        n = radial(ang)
        o = V(x, 0, 0) + n * (R + CH)
        ax, r1, r2 = frame_from(n, X)
        ro, ri = rc - 0.0013, rc - 0.0019
        lathe(bm_ch, [(-CH - 0.0016, ro), (-0.0005, ro), (-0.0002, ro - 0.0001), (0, ro - 0.0003),
                      (0, ri + 0.0002), (-0.0002, ri), (-CH - 0.0016, ri)], o, ax, r1, r2, segs=48)
        lathe(bm_dark, [(-CH - 0.0012, 0), (-CH - 0.0012, ri), (-CH - 0.0013, ri), (-CH - 0.0013, 0)], o, ax, r1, r2, segs=32)
    to_object('ToneHoles', bm_ch, M['silver'], coll, sharp_deg=50)
    to_object('ToneHoleDark', bm_dark, M['dark'], coll)

    # ------------------------------------------------ moving cups
    for nm, x, ang, rc, oh, rod, normally, drv in CUPS:
        n = radial(ang)
        o = V(x, 0, 0) + n * (R + CH)
        ax, r1, r2 = frame_from(n, X)
        piv = rod_pos(rod, x)
        bm = bmesh.new()
        # cup body (mat 0 silver), pad (mat 1), hole interior (mat 2)
        T = CUP_TOP
        if oh:   # French open-hole cup: thin skirt, crisp shoulder, flat top dipping to a raised grommet ring
            prof = [(0.0011, rc - 0.0002), (0.0013, rc), (T - 0.0008, rc), (T - 0.00035, rc - 0.00018),
                    (T - 0.00005, rc - 0.0007), (T + 0.0001, rc - 0.0017), (T + 0.00002, 0.0060),
                    (T + 0.0001, 0.0051), (T + 0.00045, 0.00475), (T + 0.0006, 0.0044), (T + 0.00045, 0.0040),
                    (T + 0.0001, 0.0037), (0.0003, 0.0037), (0.0003, rc - 0.0005)]
        else:    # plain cup with a gently domed top
            prof = [(0.0011, rc - 0.0002), (0.0013, rc), (T - 0.0008, rc), (T - 0.00035, rc - 0.00018),
                    (T - 0.00005, rc - 0.0007), (T + 0.0001, rc - 0.0019), (T + 0.00028, 0.5 * rc),
                    (T + 0.00034, 0.0), (0.0003, 0.0), (0.0003, rc - 0.0005)]
        lathe(bm, prof, o, ax, r1, r2, segs=56)
        nv = len(bm.verts)
        # cream pad, its edge visible under the skirt
        pr_in = 0.0039 if oh else 0.0
        padp = [(0.0, pr_in), (0.0, rc - 0.0005), (0.0011, rc - 0.0005), (0.0011, pr_in)]
        pad_vs = lathe(bm, padp, o, ax, r1, r2, segs=48)
        bm.verts.ensure_lookup_table()
        pad_set = set(pad_vs)
        hole_vs = []
        if oh:   # looking down the perforation into the bore
            hole_vs = lathe(bm, [(0.0004, 0), (0.0004, 0.0037), (0.00045, 0.0037), (0.00045, 0)], o, ax, r1, r2, segs=24)
        # arm from cup edge toward the rod
        c_mid = o + n * 0.0024
        d = piv - c_mid
        d = (d - n * d.dot(n)).normalized()
        a0 = c_mid + d * (rc - 0.0010) + n * 0.0004
        sweep = abs(RODS[rod][0] - ang)
        if sweep > 50:   # far round: bend the arm around the tube instead of cutting through it
            # curved arm hugging the tube surface from the cup rim round to the rod
            a_c = math.degrees(math.atan2(a0.y, a0.z))
            r_c = math.hypot(a0.y, a0.z)
            pts = [a0]
            for t in np.linspace(0.0, 1.0, 9)[1:]:
                aa = math.radians(a_c + (RODS[rod][0] - a_c) * t)
                rr = (r_c + (ROD_R - r_c) * t) - 0.0012 * math.sin(math.pi * t)
                pts.append(V(x, 0, 0) + V(0, math.sin(aa), math.cos(aa)) * max(R + 0.0021, rr))
            for pa, pb in zip(pts[:-1], pts[1:]):
                capsule(bm, pa, pb, 0.0014, 0.0014, wdir=X, flat=0.62, segs=14, cap_rings=2)
        else:
            capsule(bm, a0, piv, 0.0016, 0.0014, wdir=X, flat=0.62, segs=16, cap_rings=3)
        if oh:  # French pointed arm lying on the cup top, reaching for the ring
            capsule(bm, o + n * (T - 0.0001) + d * (rc - 0.0006), o + n * (T + 0.0003) + d * 0.0051,
                    0.0011, 0.00045, wdir=n.cross(d), flat=0.42, segs=14, cap_rings=3)
        finish_cup(bm, pad_set, set(hole_vs))
        obj = to_object('key_' + nm, bm, coll=coll, sharp_deg=55, origin=piv,
                        mats=[M['silver'], M['pad'], M['dark']])
        top_closed = o + n * (CUP_TOP + (0.0006 if oh else 0.00034))
        # opening / closing angle about +X through pivot
        lever = (top_closed - piv)
        lever_len = math.hypot(lever.y, lever.z)
        open_ang = 0.0027 / lever_len           # ~3.2 mm pad clearance when open
        s = inward_sign(top_closed, piv, n)
        if normally == 'open':
            rest, act = -s * open_ang, 0.0
        else:
            rest, act = 0.0, -s * open_ang
        obj.rotation_euler.x = rest
        meta['keys'].append(dict(obj=obj.name, rest=rest, act=act, drivers=drv))
        if drv:
            for dname in drv:
                if dname in ('L1', 'L2', 'L3', 'R1', 'R2', 'R3') and dname == nm:
                    meta['touch_points'][dname] = dict(p=list(top_closed), n=list(n), piv=list(piv), rest=rest, act=act)

    # ------------------------------------------------ touchpieces
    for nm, x, ang, kind, size, rod, drv in TOUCHES:
        c, n, top = touch_geom(nm, x, ang, kind, size)
        piv = rod_pos(rod, x)
        bm = bmesh.new()
        t1 = X
        t2 = n.cross(X)
        if kind == 'paddle':
            L, W = size
            if nm == 'GsLever':   # teardrop: round head toward the head joint, tapering tail
                capsule(bm, c - t1 * (L / 2 - W / 2), c + t1 * (L / 2 - W * 0.22), W / 2, W * 0.22, wdir=t2,
                        flat=0.30, segs=24, cap_rings=6)
            else:                 # slightly dished paddle: flattened capsule
                capsule(bm, c - t1 * (L / 2 - W / 2), c + t1 * (L / 2 - W / 2), W / 2, W / 2, wdir=t2, flat=0.28,
                        segs=24, cap_rings=6)
        else:
            L, rr = size
            capsule(bm, c - t1 * (L / 2), c + t1 * (L / 2), rr, rr, wdir=t2, segs=20, cap_rings=2)
            # roller bracket
            capsule(bm, c - t1 * (L / 2 + 0.0008) - n * 0.0012, c + t1 * (L / 2 + 0.0008) - n * 0.0012,
                    0.0011, 0.0011, wdir=t2, flat=0.6, segs=12, cap_rings=2)
        # arm to the rod: straight when close, otherwise wrapped around the tube at a safe radius
        a0 = c - n * 0.0006
        if nm in TOUCH_TILT:           # the arm leaves from under the tilted face, along the radial line
            a0 = V(x, 0, 0) + radial(ang) * (R + TOUCH_LIFT_N.get(nm, TOUCH_LIFT[kind]) - 0.0006)
        a_rod = RODS[rod][0]
        sweep = a_rod - ang
        if abs(sweep) < 30:
            capsule(bm, a0, piv, 0.0016, 0.0016, wdir=X, flat=0.7, segs=14, cap_rings=3)
        else:
            xw = ARM_X.get(nm, x)
            piv = rod_pos(rod, xw)
            cs = arm_path(nm, x, ang, kind, size, rod)
            if (cs[0] - a0).length > 1e-5:
                capsule(bm, a0, cs[0], 0.0015, 0.0015, wdir=X, flat=0.75, segs=12, cap_rings=2)
            k = len(cs) - 1
            ea, eb = [], []
            for i in range(k + 1):
                tg = (cs[min(k, i + 1)] - cs[max(0, i - 1)]).normalized()
                nr = V(0, cs[i].y, cs[i].z).normalized()
                nr = (nr - tg * nr.dot(tg)).normalized()
                ea.append(nr)
                eb.append(tg.cross(nr).normalized())
            ra, rb = ARM_SEC.get(nm, (0.0009, 0.0018))
            tap = [1.0 - 0.22 * i / k for i in range(k + 1)]          # tapering toward the rod
            ellipse_loft(bm, cs, ea, eb, [ra * t for t in tap], [rb * t for t in tap], segs=16, cap=True)
            sphere(bm, cs[0], max(ra, rb) * 0.9, segs=14, rings=7)
            sphere(bm, piv, 0.0021, segs=14, rings=7)
        obj = to_object('key_' + nm, bm, M['silver'], coll, sharp_deg=60, origin=piv)
        ang_mag = 0.11 if kind == 'paddle' else 0.10
        s = inward_sign(top, piv, n)
        rest, act = 0.0, s * ang_mag
        meta['keys'].append(dict(obj=obj.name, rest=rest, act=act, drivers=drv))
        if drv:
            meta['touch_points'][drv[0]] = dict(p=list(top), n=list(n), piv=list(piv), rest=rest, act=act)
    return meta


def finish_cup(bm, pad_set, hole_set):
    for f in bm.faces:
        if all(v in pad_set for v in f.verts):
            f.material_index = 1
        elif hole_set and all(v in hole_set for v in f.verts):
            f.material_index = 2


def inward_sign(p, piv, n):
    """Sign of rotation about +X that moves point p toward the tube axis."""
    rel = p - piv
    vel = V(0, -rel.z, rel.y)        # d/dθ of rotation about +X
    inward = -V(0, n.y, n.z)
    return 1.0 if vel.dot(inward) > 0 else -1.0


def rotate_about_x(p, piv, ang):
    rel = V(p) - V(piv)
    c, s = math.cos(ang), math.sin(ang)
    return V(piv) + V(rel.x, rel.y * c - rel.z * s, rel.y * s + rel.z * c)


def build_lip_plate(M, coll):
    """Lip plate on a riser with an oval embouchure hole."""
    phi_e = math.radians(EMB_ANG)
    Rp = R + 0.0046           # plate top radius at the hole
    th = 0.0011
    hole_a, hole_b = 0.0060, 0.0050          # along axis, around
    out_a = 0.0195
    out_near, out_far = 0.0160, 0.0120
    NA, NT = 72, 9

    def outer(psi):
        c, s = math.cos(psi), math.sin(psi)
        b = out_near if s < 0 else out_far
        # superellipse (exponent 3.2)
        e = 3.2
        r = 1.0 / ((abs(c) / out_a) ** e + (abs(s) / b) ** e) ** (1 / e)
        return r * c, r * s

    def to3d(u, s, rad):
        phi = phi_e + s / Rp          # negative s = toward player (more negative angle)
        return V(X_EMB + u, rad * math.sin(phi), rad * math.cos(phi))

    bm = bmesh.new()
    top, bot = [], []
    for i in range(NA):
        psi = TAU * i / NA
        hu, hs = hole_a * math.cos(psi), hole_b * math.sin(psi)
        ou, os_ = outer(psi)
        rt, rb = [], []
        for k in range(NT + 1):
            t = k / NT
            u, s = hu + (ou - hu) * t, hs + (os_ - hs) * t
            dist = math.hypot(u, s) / 0.02
            sag = 0.0016 * min(1.0, dist) ** 2        # plate curls down toward its rim
            rt.append(bm.verts.new(to3d(u, s, Rp - sag)))
            rb.append(bm.verts.new(to3d(u, s, Rp - sag - th * (1 - 0.35 * t))))
        top.append(rt)
        bot.append(rb)
    for i in range(NA):
        i2 = (i + 1) % NA
        for k in range(NT):
            bm.faces.new((top[i][k], top[i2][k], top[i2][k + 1], top[i][k + 1]))
            bm.faces.new((bot[i][k + 1], bot[i2][k + 1], bot[i2][k], bot[i][k]))
        bm.faces.new((top[i][NT], top[i2][NT], bot[i2][NT], bot[i][NT]))
    # hole wall down into the tube, riser outer wall
    rh = head_r(X_EMB)
    wall_bot, riser_top, riser_bot = [], [], []
    for i in range(NA):
        psi = TAU * i / NA
        hu, hs = hole_a * math.cos(psi), hole_b * math.sin(psi)
        wall_bot.append(bm.verts.new(to3d(hu * 0.97, hs * 0.97, rh - 0.0003)))
        ru, rs = (hole_a + 0.0016) * math.cos(psi), (hole_b + 0.0016) * math.sin(psi)
        riser_top.append(bm.verts.new(to3d(ru * 1.25, rs * 1.25, Rp - th - 0.0002)))
        riser_bot.append(bm.verts.new(to3d(ru * 1.45, rs * 1.45, rh - 0.0004)))
    for i in range(NA):
        i2 = (i + 1) % NA
        bm.faces.new((top[i][0], wall_bot[i], wall_bot[i2], top[i2][0]))
        bm.faces.new((bot[i][0], bot[i2][0], riser_top[i2], riser_top[i]))
        bm.faces.new((riser_top[i], riser_top[i2], riser_bot[i2], riser_bot[i]))
        bm.faces.new((wall_bot[i], riser_bot[i], riser_bot[i2], wall_bot[i2]))
    to_object('LipPlate', bm, M['silver'], coll, sharp_deg=70)
    # dark bore seen through the embouchure hole: a patch that follows the tube's curve
    bm = bmesh.new()
    NR, NS = 5, 48
    rings = []
    for k in range(NR):
        sc = 1.0 - k / NR
        rings.append([bm.verts.new(to3d(hole_a * sc * math.cos(TAU * i / NS), hole_b * sc * math.sin(TAU * i / NS),
                                        rh + 0.00008)) for i in range(NS)])
    ctr = bm.verts.new(to3d(0, 0, rh + 0.00008))
    for k in range(NR - 1):
        for i in range(NS):
            i2 = (i + 1) % NS
            bm.faces.new((rings[k][i], rings[k][i2], rings[k + 1][i2], rings[k + 1][i]))
    for i in range(NS):
        bm.faces.new((rings[-1][i], rings[-1][(i + 1) % NS], ctr))
    to_object('EmbouchureHole', bm, M['dark'], coll)
