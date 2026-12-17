"""Build the violin + bow + rigged hands scene; export GLB (web) and .blend.
Run:  .venv/bin/python blender/build.py [--quick] [--export] [--save] [--render NAME...]"""
import sys, os, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy
from mathutils import Vector, Matrix
from geom import V
import violin as VI
import materials as MT
import fingering as FG
import hands
import neckenv as EV
import lefthand as LHm
import righthand as RHm

OUT = os.path.join(os.path.dirname(HERE), 'out')
os.makedirs(OUT, exist_ok=True)
ARGS = sys.argv[1:]
QUICK = '--quick' in ARGS
POSE = json.load(open(os.path.join(HERE, 'pose.json')))
DEFAULT_STRING = 'D'


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    colls = {}
    for n in ('Violin', 'Bow', 'Hands'):
        c = bpy.data.collections.new(n)
        scene.collection.children.link(c)
        colls[n] = c
    M = MT.make_materials()
    VI.build_violin(M, colls['Violin'])
    data = dict(hands={}, rest={})

    # ---------------- left hand on the neck (first position)
    pl = POSE['L']
    hands.ENV_FN = EV.envelope
    LH = hands.XRHand('L', F=pl['F'], P=pl['P'], anchor_world=pl['a'])
    LH.A = LHm.FOREARM
    LHm.solve_L(LH, pl.get('prm', {}))
    LH.shift(V(0, 0, -EV.ZA))                     # hand frame -> neck frame
    hands.SHOULDER['L'] = tuple(V(LHm.SHOULDER) - V(0, 0, EV.ZA))
    # ---------------- right hand holding the bow (bow frame), then bow + hand set on the default string
    pr = POSE['R']
    hands.ENV_FN = RHm.envelope
    RH = hands.XRHand('R', F=pr['F'], P=pr['P'], anchor_world=pr['a'])
    RHm.solve_R(RH, pr.get('prm', {}))
    RH.shift(V(0, 0, RHm.Z0))                      # grip frame -> bow frame
    Mb, _ = VI.bow_pose(DEFAULT_STRING)
    Mi = Mb.inverted()
    RH.A = (Mi.to_3x3() @ V(0.30, 0.55, -0.78).normalized()).normalized()
    hands.SHOULDER['R'] = tuple(Mi @ V(0.56, 0.24, -0.16))
    print('\n'.join(LH.report + RH.report))
    for H in (LH, RH):
        H.build_mesh(M, colls['Hands'], voxel=None)
        H.build_rig(colls['Hands'])
    data['hands']['L'] = LH.pose_data()
    data['rest']['L'] = {f: LH.fingers[f]['rest'] for f in hands.FINGERS}
    bow_objs = VI.build_bow(M, colls['Bow'])
    rig = bpy.data.objects.new('BowRig', None)
    colls['Bow'].objects.link(rig)
    for o in bow_objs + [RH.rig]:
        o.parent = rig
    rig.matrix_world = Mb
    # ---------------- data for the viewer
    data['strings'] = {s: dict(nut=list(VI.string_pt(s, 0.0)), bridge=list(VI.string_pt(s, VI.SCALE)), r=VI.STR_R[s],
                               fb_nut=float(VI.fb_z(0.0, VI.NUT_Y[s])), fb_end=float(VI.fb_z(VI.FB_LEN, VI.string_y(s, VI.FB_LEN))))
                       for s in VI.STRINGS}
    # where each stopped string meets the fingerboard (centre of the string), for bending Str_<s> in the viewer
    data['press'] = {s: {str(k): [float(v) for v in (VI.press_point(s, k)[0] - VI.fb_normal(VI.press_point(s, k)[0].x, VI.press_point(s, k)[0].y) * VI.STR_R[s])]
                         for k in range(1, 8)} for s in VI.STRINGS}
    data['scale'] = VI.SCALE
    data['fb_len'] = VI.FB_LEN
    data['bow'] = {}
    for s in VI.STRINGS:
        Mx, ang = VI.bow_pose(s)
        data['bow'][s] = [list(r) for r in Mx]
    data['bow_hair'] = list(VI.BOW_HAIR)
    data['notes'] = FG.NOTES
    data['fingerings'] = FG.FINGERINGS
    data['alts'] = FG.ALTS
    scene['violin_data'] = json.dumps(data)
    MT.setup_world(scene, quick=QUICK)
    cams = {
        'player': add_camera(scene, 'Cam_Player', (0.62, -0.10, 0.30), (0.10, 0.0, -0.01), 32),
        'top': add_camera(scene, 'Cam_Top', (0.18, -0.02, 0.85), (0.18, 0.0, 0.0), 40),
        'lh': add_camera(scene, 'Cam_LH', (0.05, -0.20, 0.14), (0.05, 0.0, -0.01), 45),
        'lhE': add_camera(scene, 'Cam_LH_E', (0.06, 0.20, 0.12), (0.05, 0.0, -0.01), 45),
        'bow': add_camera(scene, 'Cam_Bow', (0.55, 0.35, 0.25), (0.30, 0.15, 0.02), 35),
    }
    scene.camera = cams['player']
    want = []
    if '--render' in ARGS:
        i = ARGS.index('--render')
        want = [a for a in ARGS[i + 1:] if not a.startswith('--')]
    for n in want:
        scene.camera = cams[n]
        scene.render.resolution_x, scene.render.resolution_y = (1280, 720)
        scene.render.resolution_percentage = 50 if QUICK else 100
        scene.render.filepath = os.path.join(OUT, f'render_{n}.png')
        bpy.ops.render.render(write_still=True)
    if '--export' in ARGS:
        export_glb(colls)
    if '--save' in ARGS:
        import blender_ui
        blender_ui.install(scene)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'violin_fingering.blend'), compress=True)
        print('saved .blend')


def add_camera(scene, name, loc, target, lens=50):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.clip_start = 0.01
    co = bpy.data.objects.new(name, cd)
    co.location = loc
    scene.collection.objects.link(co)
    co.rotation_euler = (V(target) - V(loc)).normalized().to_track_quat('-Z', 'Y').to_euler()
    return co


def export_glb(colls):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for cn in ('Violin', 'Bow', 'Hands'):
        for o in colls[cn].all_objects:
            o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, 'violin.glb'), export_format='GLB', use_selection=True,
                              export_extras=True, export_yup=True, export_apply=False, export_skins=True,
                              export_animations=False, export_materials='EXPORT', export_cameras=False,
                              export_lights=False, export_normals=True, export_texcoords=False,
                              export_vertex_color='ACTIVE')
    print('exported glb', os.path.getsize(os.path.join(OUT, 'violin.glb')) // 1024, 'KB')


if __name__ == '__main__':
    main()
