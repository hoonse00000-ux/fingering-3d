"""Small mesh-building helpers on top of bmesh (Blender 5.x)."""
import math
import bmesh
import bpy
from mathutils import Vector, Matrix

TAU = math.tau


def V(*a):
    return Vector(a[0] if len(a) == 1 else a)


def lathe(bm, prof, o, ax, r1, r2, segs=48, a0=0.0, a1=TAU, closed_loop=True):
    """Revolve a closed profile [(h, r), ...] about axis `ax` through `o`.
    Point = o + h*ax + r*(cos(a)*r1 + sin(a)*r2). Returns the new verts."""
    o, ax, r1, r2 = V(o), V(ax).normalized(), V(r1).normalized(), V(r2).normalized()
    full = abs((a1 - a0) - TAU) < 1e-9
    n_a = segs if full else segs + 1
    rings = []
    for h, r in prof:
        ring = []
        for j in range(n_a):
            a = a0 + (a1 - a0) * j / segs
            ring.append(bm.verts.new(o + ax * h + (r1 * math.cos(a) + r2 * math.sin(a)) * r))
        rings.append(ring)
    n = len(rings)
    last = n if closed_loop else n - 1
    for i in range(last):
        A, B = rings[i], rings[(i + 1) % n]
        for j in range(segs):
            j2 = (j + 1) % n_a
            try:
                bm.faces.new((A[j], A[j2], B[j2], B[j]))
            except ValueError:
                pass
    return [v for r in rings for v in r]


def finish(bm, merge=1e-7):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge)
    # drop degenerate faces left by poles
    bad = [f for f in bm.faces if f.calc_area() < 1e-14]
    if bad:
        bmesh.ops.delete(bm, geom=bad, context='FACES')
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


def to_object(name, bm, mat=None, coll=None, smooth=True, sharp_deg=None, origin=None, mats=None):
    finish(bm)
    me = bpy.data.meshes.new(name)
    if origin is not None:
        o = V(origin)
        for v in bm.verts:
            v.co -= o
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(obj)
    if origin is not None:
        obj.location = V(origin)
    if mats:
        for m in mats:
            me.materials.append(m)
    elif mat:
        me.materials.append(mat)
    if smooth:
        me.shade_smooth()
        if sharp_deg is not None:
            me.set_sharp_from_angle(angle=math.radians(sharp_deg))
    return obj


def frame_from(ax, ref):
    """Orthonormal (ax, r1, r2) with r1 close to ref."""
    ax = V(ax).normalized()
    ref = V(ref)
    r1 = (ref - ax * ref.dot(ax))
    if r1.length < 1e-9:
        r1 = ax.orthogonal()
    r1.normalize()
    r2 = ax.cross(r1)
    return ax, r1, r2


def capsule(bm, p0, p1, r0, r1, wdir=None, flat=1.0, segs=20, cap_rings=6, mat_index=0):
    """Tapered capsule with elliptic section (width along wdir, height = width*flat)."""
    p0, p1 = V(p0), V(p1)
    d = p1 - p0
    L = d.length
    ax = d / L if L > 1e-9 else V(0, 0, 1)
    ax, e1, e2 = frame_from(ax, wdir if wdir is not None else ax.orthogonal())
    rings = []
    # cap at p0 (south), cylinder, cap at p1 (north)
    lat = []
    for k in range(cap_rings + 1):
        phi = -math.pi / 2 + (math.pi / 2) * k / cap_rings
        lat.append((p0, r0, phi))
    for k in range(cap_rings + 1):
        phi = (math.pi / 2) * k / cap_rings
        lat.append((p1, r1, phi))
    for c, r, phi in lat:
        cc = c + ax * (r * math.sin(phi))
        s = math.cos(phi)
        if s < 1e-6:
            rings.append([bm.verts.new(cc)])
            continue
        ring = []
        for j in range(segs):
            a = TAU * j / segs
            ring.append(bm.verts.new(cc + e1 * (r * s * math.cos(a)) + e2 * (r * flat * s * math.sin(a))))
        rings.append(ring)
    for i in range(len(rings) - 1):
        A, B = rings[i], rings[i + 1]
        if len(A) == 1 and len(B) == 1:
            continue
        for j in range(segs):
            j2 = (j + 1) % segs
            if len(A) == 1:
                f = (A[0], B[j2], B[j])
            elif len(B) == 1:
                f = (A[j], A[j2], B[0])
            else:
                f = (A[j], A[j2], B[j2], B[j])
            try:
                face = bm.faces.new(f)
                face.material_index = mat_index
            except ValueError:
                pass


def sphere(bm, c, r, segs=24, rings=12, scale=(1, 1, 1), mat_index=0):
    c = V(c)
    prof = [(-r * math.cos(math.pi * k / rings), r * math.sin(math.pi * k / rings)) for k in range(rings + 1)]
    vs = lathe(bm, prof, V(0, 0, 0), V(0, 0, 1), V(1, 0, 0), V(0, 1, 0), segs=segs, closed_loop=False)
    for v in vs:
        v.co = c + V(v.co.x * scale[0], v.co.y * scale[1], v.co.z * scale[2])
    return vs


def cyl_x(bm, x0, x1, y, z, r, segs=24, round_ends=True):
    """Cylinder along world X centred on (y, z)."""
    if round_ends:
        capsule(bm, (x0 + r, y, z), (x1 - r, y, z), r, r, wdir=V(0, 0, 1), segs=segs, cap_rings=4)
    else:
        lathe(bm, [(x0, 0), (x0, r), (x1, r), (x1, 0)], V(0, y, z), V(1, 0, 0), V(0, 0, 1), V(0, 1, 0), segs=segs)


def ellipse_loft(bm, centers, axes_a, axes_b, radii_a, radii_b, segs=32, cap=True):
    """Loft of ellipses: centers[i], local axes a/b, radii. Optional flat caps."""
    rings = []
    for c, ea, eb, ra, rb in zip(centers, axes_a, axes_b, radii_a, radii_b):
        rings.append([bm.verts.new(V(c) + V(ea) * (ra * math.cos(TAU * j / segs)) + V(eb) * (rb * math.sin(TAU * j / segs)))
                      for j in range(segs)])
    for i in range(len(rings) - 1):
        A, B = rings[i], rings[i + 1]
        for j in range(segs):
            j2 = (j + 1) % segs
            bm.faces.new((A[j], A[j2], B[j2], B[j]))
    if cap:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
    return rings
