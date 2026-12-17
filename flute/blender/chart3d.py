"""Fingering chart in the classic diagram style (head joint at left, foot box at right).
Shapes are defined once in 2D (SVG-like coords, y down, viewBox 0 0 1160 250) and used
for both the 3D chart in Blender and the SVG chart of the web viewer."""
import math, json, os
import bmesh
import bpy
from mathutils import Vector, Matrix

STROKE = 6.0


def circle(cx, cy, r, n=56):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def ellipse(cx, cy, rx, ry, n=40):
    return [(cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)]


def rrect(x0, y0, x1, y1, r, rr=None, n=8):
    """Rounded rect; rr = (tl, tr, br, bl) radii."""
    tl, tr, br, bl = rr or (r, r, r, r)
    pts = []
    for (cx, cy, rad, a0) in ((x1 - tr, y0 + tr, tr, -90), (x1 - br, y1 - br, br, 0),
                              (x0 + bl, y1 - bl, bl, 90), (x0 + tl, y0 + tl, tl, 180)):
        if rad <= 0:
            pts.append((cx, cy))
            continue
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    return pts


def thumb_bb():
    pts = [(356, 149), (252, 149)]
    for i in range(1, 17):
        a = math.radians(-90 - 180 * i / 16)
        pts.append((252 + 27 * math.cos(a), 176 - 27 * math.sin(a)))
    pts += [(268, 203), (268, 165), (356, 165)]
    return pts


def gs_lever():
    pts = []
    # curved bar "‿" from x 600 to 656
    top, bot = [], []
    for i in range(13):
        t = i / 12
        x = 600 + 56 * t
        y = 184 - 10 * max(0, t - 0.7) / 0.3
        top.append((x, y - 6))
        bot.append((x, y + 6))
    return top + bot[::-1]


def gs_key():
    """The G-sharp key touch: a round head above the tube with its stem running down into it,
    one closed outline so the whole protruding hook fills when the key is pressed."""
    cx, cy, rx, ry = 582, 56, 30, 24
    x_in, x_out, y_end = 600, 612, 140          # stem edges (x_out = the head's rightmost point)
    a_in = math.degrees(math.acos((x_in - cx) / rx))   # where the stem's inner edge meets the head
    pts = [(x_out, y_end), (x_out, cy)]
    n = 44
    for i in range(1, n):
        a = math.radians(-(360 - a_in) * i / n)       # over the top, round the left, back under
        pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    pts.append((x_in, cy + ry * math.sin(math.radians(a_in))))
    pts.append((x_in, y_end))
    return pts


# fillable elements: id -> list of polygons
FILL = {
    'L1': [circle(178, 155, 27)],
    'Tb': [rrect(228, 150, 356, 199, 0, rr=(25, 7, 7, 25))],
    'T': [rrect(268, 164, 350, 207, 0, rr=(7, 7, 15, 15))],
    'L2': [circle(422, 155, 46)],
    'L3': [circle(530, 155, 46)],
    'Gs': [gs_key()],
    'R1': [circle(707, 155, 46)],
    'Tr1': [ellipse(764, 180, 8, 21)],
    'R2': [circle(822, 155, 46)],
    'Tr2': [ellipse(880, 180, 8, 21)],
    'R3': [circle(937, 155, 46)],
    'Eb': [rrect(1018, 132, 1058, 192, 16, rr=(18, 4, 16, 18)), rrect(1044, 112, 1058, 140, 3)],
    'Cs': [rrect(1068, 118, 1132, 155, 0, rr=(15, 15, 0, 0))],
    'C': [rrect(1068, 155, 1132, 192, 0, rr=(0, 0, 15, 15))],
}
# static strokes: (polyline, closed)
STATIC = [
    ([(4, 110), (100, 110)], False), ([(4, 136), (100, 136)], False),
    ([(4, 164), (100, 164)], False), ([(4, 190), (100, 190)], False),
    ([(100, 95), (1000, 95), (1000, 215), (100, 215)], True),
    ([(1000, 92), (1152, 92), (1152, 218), (1000, 218)], True),
    (gs_lever(), True),            # the bar below the tube is part of the drawing, not the key
]
THICK = [([(100, 92), (100, 218)], 14.0)]
LABELS = {'L1': '1', 'T': 'T', 'L2': '2', 'L3': '3', 'Gs': 'G♯', 'R1': '1', 'R2': '2', 'R3': '3',
          'Eb': 'E♭', 'Cs': 'C♯', 'C': 'C'}


def export_web(path):
    def fmt(poly):
        return [[round(x, 1), round(y, 1)] for x, y in poly]
    d = dict(fill={k: [fmt(p) for p in v] for k, v in FILL.items()},
             static=[dict(pts=fmt(p), closed=c) for p, c in STATIC],
             thick=[dict(pts=fmt(p), w=w) for p, w in THICK])
    with open(path, 'w') as f:
        json.dump(d, f)


# ---------------------------------------------------------------- Blender
def ribbon(bm, pts, closed, w, z):
    n = len(pts)
    P = [Vector((x, y)) for x, y in pts]
    left, right = [], []
    for i in range(n):
        a = P[i - 1] if (closed or i > 0) else None
        b = P[(i + 1) % n] if (closed or i < n - 1) else None
        if a is None:
            d = (b - P[i]).normalized()
            nrm = Vector((-d.y, d.x))
            m = 1.0
        elif b is None:
            d = (P[i] - a).normalized()
            nrm = Vector((-d.y, d.x))
            m = 1.0
        else:
            d1 = (P[i] - a).normalized()
            d2 = (b - P[i]).normalized()
            n1, n2 = Vector((-d1.y, d1.x)), Vector((-d2.y, d2.x))
            nrm = (n1 + n2)
            if nrm.length < 1e-6:
                nrm = n1
            nrm.normalize()
            m = 1.0 / max(0.35, nrm.dot(n1))
        left.append(bm.verts.new((P[i].x + nrm.x * w / 2 * m, P[i].y + nrm.y * w / 2 * m, z)))
        right.append(bm.verts.new((P[i].x - nrm.x * w / 2 * m, P[i].y - nrm.y * w / 2 * m, z)))
    segs = n if closed else n - 1
    for i in range(segs):
        j = (i + 1) % n
        bm.faces.new((left[i], right[i], right[j], left[j]))


def build_chart(M, coll, width=0.36):
    s = width / 1160.0
    root = bpy.data.objects.new('FingeringChart', None)
    root.empty_display_size = 0.02
    coll.objects.link(root)
    # chart local: x right, y down (we flip y), z toward viewer
    to_local = Matrix.Diagonal((s, -s, s, 1.0)) @ Matrix.Translation((-580, -155, 0))

    def mk(name, bm, mat):
        for v in bm.verts:
            v.co = to_local @ v.co
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        for f in bm.faces:
            if f.normal.z < 0:
                f.normal_flip()
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        o = bpy.data.objects.new(name, me)
        coll.objects.link(o)
        o.parent = root
        me.materials.append(mat)
        return o

    # no backing card: the diagram is drawn straight onto the backdrop
    # static strokes
    bm = bmesh.new()
    for pts, closed in STATIC:
        ribbon(bm, pts, closed, STROKE, 0.6)
    for pts, w in THICK:
        ribbon(bm, pts, False, w, 0.6)
    mk('chart_lines', bm, M['ink'])
    fills = {}
    for i, (k, polys) in enumerate(FILL.items()):
        lift = 2.0 * i        # later keys sit above earlier ones (the thumb key overlaps the B-flat lever)
        bm = bmesh.new()
        for p in polys:
            ribbon(bm, p, True, STROKE, 0.8 + lift)
        mk(f'chart_outline_{k}', bm, M['ink'])
        bm = bmesh.new()
        for p in polys:
            bm.faces.new([bm.verts.new((x, y, 0.3 + lift)) for x, y in p])
        o = mk(f'chart_fill_{k}', bm, M['paper'])
        fills[k] = o.name
    root['fills'] = json.dumps(fills)
    return root
