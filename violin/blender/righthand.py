"""Right hand holding the bow (static bow hold), solved in the "grip frame": the bow frame shifted down so the
stick's axis over the frog is the x axis. Thumb bent under the stick at the front of the frog, middle and
ring fingers draped over the far side onto the frog, index over the stick on the lapping, pinky curved on top."""
import math
import numpy as np
from mathutils import Vector, Quaternion
from geom import V
import hands
import violin as VI

Z0 = 0.0183                                   # bow-frame height of the stick axis over the frog
X0, DX, NX = -0.040, 0.0005, 361              # -40 .. 140 mm
_T = {}


def _inside(x, Y, Z):
    m = np.zeros(Y.shape, bool)
    xs = min(max(x, 0.0), VI.BOW_LEN)
    if -0.029 <= x <= 0.140:
        c = VI.stick_center(xs).z - Z0 if x >= 0 else 0.0
        r = (VI.stick_r(xs) if x >= 0 else 0.0042) + (0.0006 if 0.040 <= x <= 0.118 else 0.0)
        m |= Y ** 2 + (Z - c) ** 2 <= r ** 2
    if -0.002 <= x <= 0.038:                    # frog block
        zt = VI.stick_center(max(x, 0)).z - Z0
        m |= (np.abs(Y) <= 0.0068) & (Z <= zt) & (Z >= -Z0 - 0.0068)
    if 0.036 <= x <= 0.041:                     # ferrule
        m |= (np.abs(Y) <= 0.0070) & (Z <= -Z0 + 0.003) & (Z >= -Z0 - 0.0055)
    return m


def table():
    if 'E' in _T:
        return _T['E']
    th = np.radians(np.arange(-180, 181))
    r = np.arange(0.0, 0.032, 0.0001)
    R_, TH = np.meshgrid(r, th, indexing='ij')
    Y, Z = R_ * np.sin(TH), R_ * np.cos(TH)
    E = np.zeros((NX, len(th)), np.float32)
    for i in range(NX):
        m = _inside(X0 + DX * i, Y, Z)
        idx = np.where(m.any(axis=0), m.shape[0] - 1 - np.argmax(m[::-1], axis=0), -1)
        E[i] = np.where(idx >= 0, r[np.maximum(idx, 0)] + 0.00005, 0.0)
    _T['E'] = E
    return E


def envelope(wx, wy, wz, excl=None):
    E = table()
    ix = np.clip(np.rint((np.asarray(wx) - X0) / DX), 0, NX - 1).astype(np.int32)
    it = np.rint(np.degrees(np.arctan2(wy, wz))).astype(np.int32) + 180
    return E[ix, it]


def g(x):
    """bow frame -> grip frame"""
    return V(x[0], x[1], x[2] - Z0)


def targets(prm):
    """Franco-Belgian bow hold (grip frame, x from the frog end of the stick toward the tip):
    thumb bent, its tip under the stick at the front corner of the frog; middle finger opposite it, the pad on
    the far side of the ferrule; ring finger beside it on the frog over the eye; pinky curved, its tip on top
    of the stick over the back of the frog; index on the far side of the lapping, touching at its last crease.
    Spacing along the stick follows the finger widths, so the fingers lie side by side without crowding."""
    sx = lambda x: VI.stick_center(x).z - Z0
    T = {
        'middle': (V(prm.get('mx', 0.040), -0.0072, -0.0075), V(0, -1, 0), (0.45, 0.80)),
        'ring': (V(prm.get('rx', 0.0215), -0.0072, -0.0085), V(0, -1, 0), (0.45, 0.80)),
        'pinky': (V(prm.get('px', 0.0035), 0.0, sx(0.0035) + VI.stick_r(0.0035) + 0.0004), V(0, 0, 1), (0.55, 0.92)),
        'index': (V(prm.get('ix', 0.064), -0.0052, sx(0.064) - 0.0010), V(0, -0.98, 0.2).normalized(), (0.12, 0.42)),
    }
    # the bent thumb's tip touches the stick on the player's side of its underside, against the front of the frog
    xt = prm.get('tx', 0.043)
    an = math.radians(prm.get('tang', 45.0))
    tn = V(0, math.sin(an), -math.cos(an))
    thumb = (V(xt, 0, sx(xt)) + tn * VI.stick_r(xt), tn)
    return T, thumb


def solve_R(H, prm):
    T, (tt, tn) = targets(prm)
    for f, (p, n, al) in T.items():
        H.solve_finger(f, {'grip': (p, 'grip')}, 'grip', normals={'grip': n}, excl=None,
                       along=al, shape=(0.0, 85.0, 15.0, 95.0), prefer=(45.0, 60.0))
    H.solve_thumb(tt, tt, bend=prm.get('tb', (0, 0, 1)), static=True, nrm=tn, plane_rest=False, coup=prm.get('tcoup', 0.9),
                  rng2=tuple(prm.get('trng2', (-10, 70))), shape=(-60, 60, 10, 60), along=tuple(prm.get('talong', (0.55, 0.95))), rng1=(-60, 70))


def _segd(a, b, c, d):
    """closest distance between segments ab and cd"""
    a, b, c, d = (np.array(x[:]) for x in (a, b, c, d))
    u, v, w = b - a, d - c, a - c
    A, B, C, D_, E = u @ u, u @ v, v @ v, u @ w, v @ w
    den = A * C - B * B
    sN, sD, tN, tD = 0.0, den, 0.0, den
    if den < 1e-12:
        sN, sD, tN, tD = 0.0, 1.0, E, C
    else:
        sN, tN = B * E - C * D_, A * E - B * D_
        if sN < 0: sN, tN, tD = 0.0, E, C
        elif sN > sD: sN, tN, tD = sD, E + B, C
    if tN < 0:
        tN = 0.0
        sN, sD = (0.0, sD) if -D_ < 0 else ((sD, sD) if -D_ > A else (-D_, A))
    elif tN > tD:
        tN = tD
        sN, sD = (0.0, sD) if (-D_ + B) < 0 else ((sD, sD) if (-D_ + B) > A else (-D_ + B, A))
    sc = 0.0 if abs(sN) < 1e-12 else sN / sD
    tc = 0.0 if abs(tN) < 1e-12 else tN / tD
    return float(np.linalg.norm(w + sc * u - tc * v))


def finger_overlap(H, st_of, pairs=(('index', 'middle'), ('middle', 'ring'), ('ring', 'pinky')), margin=0.0004):
    """worst skin overlap (m) between neighbouring fingers, from the joint chains and the measured segment radii"""
    out = {}
    for a, b in pairs:
        pa, pb = H.fingers[a]['states'][st_of[a]]['pts'], H.fingers[b]['states'][st_of[b]]['pts']
        w = 0.0
        for i in range(3):
            for j in range(3):
                d = _segd(pa[i], pa[i + 1], pb[j], pb[j + 1])
                w = max(w, H.seg_r[a][i] + H.seg_r[b][j] + margin - d)
        out[a + '-' + b] = w
    return out


def score(H, prm, verbose=False):
    s, notes = 0.0, []
    chains = {f: H.fingers[f]['states'] for f in hands.FINGERS}
    chains['thumb'] = H.thumb['states']
    for f, sts in chains.items():
        for st, sd in sts.items():
            e = sd['err'] * 1000
            s += (2.0 if f == 'index' else 12.0 if f == 'thumb' else 4.0) * e ** 2
            c = sd.get('contact', {})
            for i in range(3):
                cl = c.get('cl%d' % i, 1.0) * 1000
                if cl < -0.25:
                    s += 25.0 * (cl + 0.25) ** 2
            t1, t2, t3 = (math.degrees(a) for a in sd['ang'])
            if f != 'thumb':
                s += 0.02 * (max(0, -t1) ** 2 + max(0, t1 - 80) ** 2 + max(0, 30 - t2) ** 2 + max(0, t2 - 95) ** 2
                             + max(0, 5 - t3) ** 2 + max(0, t3 - 65) ** 2)
            if verbose:
                notes.append(f"R {f:6s} err={e:4.1f} along={c.get('along', 0):.2f} cl=" +
                             ','.join('%.1f' % (c.get('cl%d' % i, 9) * 1000) for i in range(3)) + f" ang=({t1:5.1f},{t2:5.1f},{t3:5.1f})")
    ov = finger_overlap(H, {f: 'grip' for f in hands.FINGERS})
    for k, w in ov.items():
        s += 60.0 * max(0.0, w * 1000) ** 2
    if verbose:
        notes.append('R overlap ' + ' '.join(f'{k}={w * 1000:.1f}' for k, w in ov.items()))
    pp = H.palm_points()
    pc = (np.sqrt(pp[:, 1] ** 2 + pp[:, 2] ** 2) - envelope(pp[:, 0], pp[:, 1], pp[:, 2])) * 1000
    s += 25.0 * np.sum(np.minimum(0, pc - 2.0) ** 2) / 20.0
    if verbose:
        notes.append(f'R palm clearance min={float(pc.min()):.1f}mm')
    return s, notes


def fit(H, F0, P0, a0, prm, iters=120, log=print):
    F0, P0 = V(F0).normalized(), V(P0)
    P0 = (P0 - F0 * P0.dot(F0)).normalized()

    def place(x):
        rv = V(x[3:6])
        q = Quaternion(rv.normalized(), rv.length) if rv.length > 1e-9 else Quaternion()
        H.place(q @ F0, q @ P0, V(a0) + V(x[:3]))

    def ev(x):
        place(x)
        solve_R(H, prm)
        return score(H, prm)[0]
    x = [0.0] * 6
    best = ev(x)
    log('start', round(best, 1))
    step = [0.004, 0.004, 0.004, 0.08, 0.08, 0.08]
    for it in range(iters):
        i = it % 6
        improved = False
        for sgn in (1, -1):
            y = list(x)
            y[i] += sgn * step[i]
            v = ev(y)
            if v < best:
                best, x, improved = v, y, True
                break
        if not improved and i == 5:
            step = [s_ * 0.7 for s_ in step]
        if it % 12 == 11:
            log('it', it, round(best, 1))
        if max(step[:3]) < 0.0004:
            break
    place(x)
    solve_R(H, prm)
    return x, best
