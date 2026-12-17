"""Left hand on the violin neck (first position): targets, solve and score. Shared by the pose fit and the build."""
import math
import numpy as np
from mathutils import Vector, Quaternion
from geom import V
import hands
import violin as VI
import neckenv as EV
import fingering as FG

hands.ENV_FN = EV.envelope
H_ = EV.to_hand
LIFT = 0.0075
HOVER = {1: 1.6, 2: 3.6, 3: 5.6, 4: 7.4}   # semitones above the open string
# rest of the left arm (hand frame): elbow under the violin, shoulder at the player's collarbone
FOREARM = V(0.42, -0.12, -0.90).normalized()
SHOULDER = (0.52, -0.06, -0.12)
hands.SHOULDER['L'] = SHOULDER


def thumb_target(prm):
    x = prm.get('tx', 0.040)
    w = VI.fb_width(x) / 2 - 0.0004
    zt = float(VI.fb_z(x, w)) - 0.0052
    z = zt - prm.get('tz', 0.0035)
    depth = 0.0128 + 0.0016 * (x / VI.NECK_LEN)
    yy = w * math.sqrt(max(0.0, 1 - ((zt - z) / depth) ** 2))
    p = V(x, -yy - 0.0002, z)
    n = V(0, -1.0, -0.25).normalized()
    return H_(p), n


def finger_targets(f):
    """{state: (target, plane_key)}, normals, excl for finger number f (1..4)"""
    tg, nr, ex = {}, {}, {}
    for s in FG.STRINGS:
        for semis in FG.PRESS_STATES[f]:
            st = f'{s}{semis}'
            p, n = VI.press_point(s, semis)
            tg[st] = (H_(p), st)
            nr[st] = n
            ex[st] = s
        # hover over the first-position frame, spread evenly (~25-30 mm between tips) so that a lifted finger
        # never crowds its neighbour; the plane comes from the nearest press state of that finger
        lo = HOVER[f]
        p, n = VI.press_point(s, lo)
        pk = min(FG.PRESS_STATES[f], key=lambda k: abs(k - lo))
        tg['up' + s] = (H_(p) + n * LIFT, f'{s}{pk}')
        nr['up' + s] = n
        ex['up' + s] = None
    return tg, nr, ex


def solve_L(H, prm):
    for f in (1, 2, 3, 4):
        tg, nr, ex = finger_targets(f)
        H.solve_finger(FG.FINGER_NAME[f], tg, 'upD', normals=nr, excl=ex, along=prm.get('along', (0.60, 0.86)),
                       shape=prm.get('shape', (5.0, 75.0, 30.0, 100.0)), prefer=prm.get('prefer', (35.0, 65.0)))
    T, n = thumb_target(prm)
    H.solve_thumb(T, T, bend=prm.get('tb', (0, 0, 1)), static=True, nrm=n, plane_rest=prm.get('prest', False),
                  coup=prm.get('tcoup', 0.5), rng2=tuple(prm.get('trng2', (-15, 45))), shape=tuple(prm.get('tshape', (-60, 60, -10, 35))),
                  along=tuple(prm.get('talong', (0.35, 0.85))), rng1=tuple(prm.get('trng', (-60, 70))))


def score(H, prm, verbose=False):
    s, notes = 0.0, []
    chains = {f: H.fingers[f]['states'] for f in hands.FINGERS}
    chains['thumb'] = H.thumb['states']
    for f, sts in chains.items():
        for st, sd in sts.items():
            e = sd['err'] * 1000
            hover = st.startswith('up')
            s += (1.0 if hover else 4.0) * e ** 2
            c = sd.get('contact', {})
            for i in range(3):
                cl = c.get('cl%d' % i, 1.0) * 1000
                if cl < -0.25:
                    s += 25.0 * (cl + 0.25) ** 2
            al = c.get('along', 0.7)
            lo, hi = (0.35, 0.85) if (hover or f == 'thumb') else (0.58, 0.88)
            s += 600.0 * (max(0, lo - al) ** 2 + max(0, al - hi) ** 2)
            t1, t2, t3 = (math.degrees(a) for a in sd['ang'])
            if f != 'thumb':
                s += 0.02 * (max(0, -t1 + 0) ** 2 + max(0, t1 - 75) ** 2 + max(0, 30 - t2) ** 2 + max(0, t2 - 100) ** 2 + max(0, t3 - 70) ** 2)
            if verbose:
                notes.append(f"{f:6s} {st:4s} err={e:4.1f} along={al:.2f} cl=" +
                             ','.join('%.1f' % (c.get('cl%d' % i, 9) * 1000) for i in range(3)) + f" ang=({t1:5.1f},{t2:5.1f},{t3:5.1f})")
    # neighbouring fingers must not run into each other: all lifted, and each finger pressing with the rest lifted
    import righthand as RH
    worst = {}
    for s_ in ('D', 'A'):
        combos = [{f: 'up' + s_ for f in hands.FINGERS}]
        for k, f in FG.FINGER_NAME.items():
            for semis in FG.PRESS_STATES[k]:
                c_ = {g: 'up' + s_ for g in hands.FINGERS}
                c_[f] = f'{s_}{semis}'
                combos.append(c_)
        for c_ in combos:
            for kk, w in RH.finger_overlap(H, c_).items():
                s += prm.get('wov', 30.0) * max(0.0, w * 1000) ** 2
                worst[kk] = max(worst.get(kk, 0.0), w * 1000)
    if verbose:
        notes.append('overlap worst ' + ' '.join(f'{k}={v:.1f}' for k, v in worst.items()))
    pp = H.palm_points()
    pc = (np.sqrt(pp[:, 1] ** 2 + pp[:, 2] ** 2) - EV.envelope(pp[:, 0], pp[:, 1], pp[:, 2])) * 1000
    pmin = float(pc.min())
    s += 25.0 * np.sum(np.minimum(0, pc + 0.3) ** 2) / 20.0
    # the neck rests on the base of the index finger: its proximal phalanx (pressing) just touches the neck side
    ic = np.mean([H.fingers['index']['states'][st]['contact'].get('cl0', 0) * 1000 for st in ('D1', 'A1')])
    s += prm.get('wsup', 1.0) * max(0.0, ic - 1.0) ** 2
    bend = math.degrees((-H.F).angle(FOREARM))
    s += 0.05 * max(0, bend - 30) ** 2
    if verbose:
        notes.append(f'palm clearance min={pmin:.1f}mm index-base={ic:.1f}mm wrist bend={bend:.1f}')
    return s, notes


def fit(H, F0, P0, a0, prm, iters=150, log=print):
    F0, P0 = V(F0).normalized(), V(P0)
    P0 = (P0 - F0 * P0.dot(F0)).normalized()

    def place(x):
        rv = V(x[3:6])
        q = Quaternion(rv.normalized(), rv.length) if rv.length > 1e-9 else Quaternion()
        H.place(q @ F0, q @ P0, V(a0) + V(x[:3]))

    def ev(x):
        place(x)
        solve_L(H, prm)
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
    solve_L(H, prm)
    return x, best
