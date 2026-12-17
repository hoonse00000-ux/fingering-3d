"""quick look at the violin geometry: .venv/bin/python blender/vtest.py OUTPREFIX"""
import sys, os, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy
from mathutils import Vector
import importlib
import violin as VI
import materials as MT

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
coll = bpy.data.collections.new('Violin'); sc.collection.children.link(coll)
M = MT.make_materials()
VI.build_violin(M, coll)
if '--bow' in sys.argv:
    Mb, ang = VI.bow_pose(os.environ.get('BOWS', 'D'))
    print('bow angle', ang)
    for o in VI.build_bow(M, coll):
        o.matrix_world = Mb
MT.setup_world(sc)
sc.render.engine = 'CYCLES'; sc.cycles.samples = 24; sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = 1000, 600
def cam(name, loc, tgt, lens=40):
    cd = bpy.data.cameras.new(name); cd.lens = lens; cd.clip_start = 0.005
    co = bpy.data.objects.new(name, cd); sc.collection.objects.link(co); co.location = loc
    co.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); return co
views = {
    'top': ((0.20, 0.0, 0.95), (0.20, 0, 0), 35),
    'side': ((0.20, -0.90, 0.05), (0.20, 0, -0.01), 35),
    'q': ((-0.25, -0.45, 0.35), (0.12, 0, 0), 35),
    'scroll': ((-0.20, -0.18, 0.12), (-0.07, 0, -0.01), 40),
    'body': ((0.45, -0.35, 0.40), (0.33, 0, 0.0), 30),
    'bowv': ((0.62, 0.05, 0.30), (0.30, 0.10, 0.0), 35),
    'frog': ((0.38, 0.50, 0.10), (0.30, 0.30, 0.02), 30),
}
want = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else list(views)
pre = want[0]
for n in want[1:]:
    l, t, lens = views[n]
    sc.camera = cam('C' + n, l, t, lens)
    sc.render.filepath = f'{pre}_{n}.png'
    bpy.ops.render.render(write_still=True)
