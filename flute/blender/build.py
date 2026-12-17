"""Build the realistic flute + rigged hands scene, export GLB + .blend + renders.
Run:  .venv/bin/python blender/build.py [--quick] [--no-hands] [--render NAME...]"""
import sys, os, math, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy
from mathutils import Vector, Matrix
from geom import V
import flute as FL
from flute import build_flute, rotate_about_x, radial, R
from hands import Hand, XRHand, UP_LIFT, PRESS_PART
import fingering as FG
import chart3d

OUT = os.path.join(os.path.dirname(HERE), 'out')
os.makedirs(OUT, exist_ok=True)
ARGS = sys.argv[1:]
QUICK = '--quick' in ARGS


def make_materials():
    def mat(name, color, metallic=0.0, rough=0.5, **kw):
        m = bpy.data.materials.new(name)
        if m.node_tree is None:
            m.use_nodes = True
        b = m.node_tree.nodes.get('Principled BSDF')
        b.inputs['Base Color'].default_value = (*color, 1.0)
        b.inputs['Metallic'].default_value = metallic
        b.inputs['Roughness'].default_value = rough
        for k, v in kw.items():
            b.inputs[k].default_value = v
        m.diffuse_color = (*color, 1.0)
        m.metallic = metallic
        m.roughness = rough
        return m
    M = {
        'silver': mat('Silver', (0.95, 0.94, 0.92), 1.0, 0.07),
        'steel': mat('SteelRod', (0.84, 0.84, 0.86), 1.0, 0.12),
        'spring': mat('Spring', (0.78, 0.76, 0.72), 1.0, 0.28),
        'pad': mat('Pad', (0.86, 0.80, 0.66), 0.0, 0.62),
        'dark': mat('Bore', (0.030, 0.031, 0.035), 0.7, 0.55),     # hole floors / bore: dark, dull metal
        'skin': mat('Skin', (0.56, 0.33, 0.235), 0.0, 0.5,
                    **{'Subsurface Weight': 0.22, 'Subsurface Scale': 0.004,
                       'Subsurface Radius': (1.0, 0.35, 0.18)}),
        'nail': mat('Nail', (0.86, 0.62, 0.56), 0.0, 0.22, **{'Coat Weight': 0.6, 'Coat Roughness': 0.15}),
        'sleeve': mat('Sleeve', (0.0035, 0.0045, 0.007), 0.0, 1.0, **{'Specular IOR Level': 0.15}),
        # chalk-white diagram lines (self-lit so they read the same in any light); open keys are see-through
        'ink': mat('ChartInk', (0.0, 0.0, 0.0), 0.0, 1.0, **{'Specular IOR Level': 0.0,
                   'Emission Color': (0.86, 0.89, 0.94, 1.0), 'Emission Strength': 3.2}),
        'paper': mat('ChartPaper', (0.0, 0.0, 0.0), 0.0, 1.0, **{'Alpha': 0.0, 'Specular IOR Level': 0.0}),
        'accent': mat('ChartAccent', (0.85, 0.30, 0.08), 0.0, 0.5),
    }
    # skin & nail base colour multiplied by the per-vertex tint
    for key in ('skin',):
        nt = M[key].node_tree
        attr = nt.nodes.new('ShaderNodeVertexColor')
        attr.layer_name = 'SkinTint'
        mix = nt.nodes.new('ShaderNodeMix')
        mix.data_type = 'RGBA'
        mix.blend_type = 'MULTIPLY'
        mix.inputs['Factor'].default_value = 1.0
        b = nt.nodes.get('Principled BSDF')
        mix.inputs[6].default_value = b.inputs['Base Color'].default_value
        nt.links.new(attr.outputs['Color'], mix.inputs[7])
        nt.links.new(mix.outputs[2], b.inputs['Base Color'])
    # sleeve alpha from its vertex attribute (the upper arm fades out toward the shoulder)
    sl = M['sleeve']
    at = sl.node_tree.nodes.new('ShaderNodeAttribute')
    at.attribute_name = 'SleeveFade'
    sl.node_tree.links.new(at.outputs['Alpha'], sl.node_tree.nodes.get('Principled BSDF').inputs['Alpha'])
    return M


def setup_world_render(scene):
    w = bpy.data.worlds.new('Studio')
    scene.world = w
    if w.node_tree is None:
        w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes.get('Background')
    env = nt.nodes.new('ShaderNodeTexEnvironment')
    hdri = os.path.join(bpy.utils.system_resource('DATAFILES'), 'studiolights', 'world', 'interior.exr')
    env.image = bpy.data.images.load(hdri)
    nt.links.new(env.outputs['Color'], bg.inputs['Color'])
    bg.inputs['Strength'].default_value = 0.55
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 24 if QUICK else 160
    scene.cycles.use_denoising = True
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    # key light + rim light
    for name, loc, energy, size in [('Key', (0.25, -0.55, 0.75), 22.0, 0.5), ('Rim', (-0.45, 0.6, 0.35), 14.0, 0.6),
                                    ('Fill', (0.6, -0.2, -0.2), 4.0, 0.8)]:
        ld = bpy.data.lights.new(name, 'AREA')
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        scene.collection.objects.link(lo)
        d = (V(0.0, 0, 0) - V(loc)).normalized()
        lo.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    # backdrop
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=6.0)
    me = bpy.data.meshes.new('Backdrop')
    bm.to_mesh(me)
    ob = bpy.data.objects.new('Backdrop', me)
    ob.location = (0, 0, -2.2)
    scene.collection.objects.link(ob)
    m = bpy.data.materials.new('BackdropMat')
    if m.node_tree is None:
        m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (0.0035, 0.0055, 0.012, 1)   # deep navy studio floor
    b.inputs['Roughness'].default_value = 0.9
    b.inputs['Specular IOR Level'].default_value = 0.2
    me.materials.append(m)
    ob.hide_select = True


def add_camera(scene, name, loc, target, lens=50):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.clip_start = 0.01
    co = bpy.data.objects.new(name, cd)
    co.location = loc
    scene.collection.objects.link(co)
    d = (V(target) - V(loc)).normalized()
    co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return co


def render(scene, cam, path, res=(1280, 720)):
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.resolution_percentage = 50 if QUICK else 100
    scene.render.filepath = path
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(f'rendered {path} in {time.time() - t:.1f}s')


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    colls = {}
    for n in ('Flute', 'Hands', 'Chart'):
        c = bpy.data.collections.new(n)
        scene.collection.children.link(c)
        colls[n] = c
    M = make_materials()
    meta = build_flute(M, colls['Flute'])
    tp = meta['touch_points']

    def pressed(k):
        d = tp[k]
        return rotate_about_x(V(d['p']), V(d['piv']), d['act']) + V(d['n']) * 0.0002

    def lifted(k):
        d = tp[k]
        return rotate_about_x(V(d['p']), V(d['piv']), d['rest']) + V(d['n']) * UP_LIFT

    def nrm(k, st='act'):
        d = tp[k]
        return rotate_about_x(V(d['n']), V((0, 0, 0)), d[st])

    def NS(k):
        return {'down': nrm(k), 'up': nrm(k, 'rest')}

    # mesh calibration: measured offset of the skin contact from the key centre (meshcheck), per finger state;
    # the solve target is moved the other way so the deformed skin lands centred
    cal_path = os.path.join(HERE, 'contact_cal.json')
    CAL = json.load(open(cal_path)) if os.path.exists(cal_path) else {}

    def on(side, f, st, k):
        p = pressed(k)
        c = CAL.get(f'{side}.{f}.{st}')
        if c:
            n = nrm(k)
            t = V(1, 0, 0).cross(n).normalized()
            p = p - V(1, 0, 0) * c[0] - t * c[1] - n * (c[2] if len(c) > 2 else 0.0)
        return p

    def forearm(F, A0, max_deg):
        """Forearm direction (wrist -> elbow): toward A0, but with the wrist bent at most max_deg."""
        t0, A0 = -V(F).normalized(), V(A0).normalized()
        ang = math.degrees(t0.angle(A0))
        if ang <= max_deg:
            return A0
        return t0.slerp(A0, max_deg / ang).normalized()

    data = dict(keys=meta['keys'], hands={})
    if '--no-hands' not in ARGS:
        # Left hand: palm toward the player, the flute resting on the base of the index finger,
        # fingers arching over from the far side, thumb under the tube on the B key.
        # Placement found with a posture fit (reach, no tube penetration, pads facing the keys, wrist bend).
        PZ = json.loads(os.environ.get('POSE_JSON', '{}'))      # optional overrides while tuning
        pl, pr = PZ.get('L', {}), PZ.get('R', {})
        LH = XRHand('L', F=pl.get('F', (-0.3388, -0.0969, 0.9359)), P=pl.get('P', (0.407, -0.9119, 0.0529)),
                    anchor_world=pl.get('a', (-0.0379, 0.0389, -0.0277)))
        LH.A = forearm(LH.F, pl.get('A', (-0.55, -0.45, -0.70)), 38.0)   # forearm: down, toward the player, out to the left
        for f, k in (('index', 'L1'), ('middle', 'L2'), ('ring', 'L3'), ('pinky', 'Gs')):
            # the idle left pinky hovers clear of the G# lever (out toward the audience and up), not on its stem
            # the pinky takes the foot-ward end of the G# lever so its finger runs parallel to the ring finger
            gx = V(pl.get('gsx', 0.0075), 0, 0) if f == 'pinky' else V(0, 0, 0)
            up = lifted(k) + (V(0.0, 0.003, 0.004) if f == 'pinky' else V(0, 0, 0)) + gx
            # the pinky reaches that point by opening its middle joint (not by curling under the lever)
            hv = None
            LH.solve_finger(f, {'down': (on('L', f, 'down', k) + gx, 'down'), 'up': (up, 'down')}, 'up', normals=NS(k),
                            excl=PRESS_PART.get(k, k), hover_opt=hv)
        tB = on('L', 'thumb', 'down', 'T') + V(pl.get('tdx', 0.0), 0, 0)
        # left thumb: straight and pointing up on the player's side of the tube, the B key under the first crease
        # of the last segment (not a hooked "7" thumb on its tip)
        # lifted: straight off the key and slightly toward the foot, clear of the thumb B-flat lever
        LH.solve_thumb(tB, tB + nrm('T', 'rest') * 0.012 + V(0.003, 0, 0), bend=pl.get('tb', (0.0, 1.0, 0.0)), nrm=nrm('T'),
                       rng1=tuple(pl.get('trng', (-60, 60))), plane_rest=pl.get('prest', True), excl='ThB',
                       coup=0.5, rng2=(-10, 28), shape=(-70, 70, -5, 20), along=(0.0, 0.40),
                       extra={'Bb': on('L', 'thumb', 'Bb', 'Tb') + V(pl.get('tdx', 0.0), 0, 0)}, excl_x={'Bb': ('ThBb', 'ThB', 'ThC')})
        # Right hand: palm toward the floor/audience, hand leaning forward over the tube with the knuckles on the
        # player's side, fingers arching onto the keys, thumb under the tube below the first finger.
        RH = XRHand('R', F=pr.get('F', (-0.1458, 0.3095, 0.9397)), P=pr.get('P', (0.0215, 0.9506, -0.3098)),
                    anchor_world=pr.get('a', (0.1103, -0.0617, -0.0095)))
        RH.A = forearm(RH.F, pr.get('A', (0.55, -0.65, -0.52)), 50.0)   # forearm: down, toward the player, out to the right
        for f, k, tk in (('index', 'R1', None), ('middle', 'R2', 'Tr1'), ('ring', 'R3', 'Tr2')):
            rx = V(pr.get('rgx', -0.003), 0, 0) if f == 'ring' else V(0, 0, 0)   # ring toward the head side of R3
            tg = {'down': (on('R', f, 'down', k) + rx, 'down'), 'up': (lifted(k) + rx, 'down')}
            ns, ex = NS(k), k
            if f == 'index':   # with the D trill lever down (middle finger) the index takes the head-side edge of R1
                tg['dn'] = (on('R', f, 'down', k) + V(pr.get('dnx', -0.0035), 0, 0), 'down')
            if tk:   # the trill lever on the player's side of its key, pressed by the same finger
                st = 'tr' + tk[-1]
                tg[st] = (on('R', f, st, tk) + V(pr.get('trx', 0.0042), 0, 0), st)   # foot-ward half of the lever, clear of the finger before
                ns = dict(ns, **{st: nrm(tk)})
                ex = {'down': k, 'up': k, st: PRESS_PART.get(tk, tk)}
            RH.solve_finger(f, tg, 'up', normals=ns, excl=ex)
        # the pinky works the foot-ward half of its levers, keeping a gap to the ring finger
        pk, pkr = V(pr.get('pkx', 0.006), 0, 0), V(pr.get('pkr', 0.004), 0, 0)
        RH.solve_finger('pinky', {'up': (lifted('Eb') + pk, 'Eb'), 'Eb': (on('R', 'pinky', 'Eb', 'Eb') + pk, 'Eb'),
                                  'Cs': (on('R', 'pinky', 'Cs', 'Cs') + pkr, 'Cs'), 'C': (on('R', 'pinky', 'C', 'C') + pkr, 'C')}, 'up',
                        normals={'up': nrm('Eb', 'rest'), 'Eb': nrm('Eb'), 'Cs': nrm('Cs'), 'C': nrm('C')},
                        excl={'up': 'EbTouch', 'Eb': 'EbTouch', 'Cs': 'CsRoll', 'C': 'CRoll'})
        if os.environ.get('PKDBG'):
            for f in ('middle', 'ring', 'pinky'):
                for st, d in RH.fingers[f]['states'].items():
                    print('PKDBG', f, st, ' '.join('(%.1f,%.1f,%.1f)' % tuple(1000 * c for c in p_) for p_ in d['pts']))
        # the thumb, nearly straight, comes up under the tube below R1-R2 and props it with the pad of its tip
        sup = V(pr.get('tx', 0.106), 0, 0) + radial(pr.get('ta', 168.0)) * (R + 0.0018)   # skin resting on the tube
        # right thumb: nearly straight under the tube, the side of its pad propping the flute up (not hooked)
        RH.solve_thumb(sup, sup, bend=pr.get('tb', (0.0, 0.0, 1.0)), static=True, nrm=radial(pr.get('ta', 168.0)),
                       plane_rest=pr.get('prest', False), coup=pr.get('tcoup', 0.5), rng2=tuple(pr.get('trng2', (-10, 35))),
                       shape=tuple(pr.get('tshape', (-70, 70, -5, 30))), along=tuple(pr.get('talong', (0.35, 0.85))),
                       rng1=tuple(pr.get('trng', (-70, 70))))
        print('\n'.join(LH.report + RH.report))
        for H in (LH, RH):
            H.build_mesh(M, colls['Hands'], voxel=0.0016 if QUICK else 0.00105)
            H.build_rig(colls['Hands'])
            data['hands'][H.side] = H.pose_data()
    data['notes'] = FG.NOTES
    data['fingerings'] = FG.FINGERINGS
    data['finger_of'] = FG.FINGER_OF
    scene['flute_data'] = json.dumps(data)

    chart3d.build_chart(M, colls['Chart'])
    chart3d.export_web(os.path.join(os.path.dirname(HERE), 'web', 'chart_shapes.json'))

    # cameras
    cams = {
        'player': add_camera(scene, 'Cam_Player', (0.035, -0.42, 0.36), (0.035, 0.0, -0.02), 42),
        'front': add_camera(scene, 'Cam_Front', (-0.02, 0.50, 0.20), (0.02, 0.0, -0.01), 45),
        'lh': add_camera(scene, 'Cam_LH', (-0.05, -0.20, 0.17), (-0.02, 0.0, 0.0), 50),
        'rh': add_camera(scene, 'Cam_RH', (0.15, -0.20, 0.17), (0.12, 0.0, 0.0), 50),
        'lhf': add_camera(scene, 'Cam_LH_front', (-0.03, 0.22, 0.10), (-0.02, 0.0, -0.01), 50),
        'flute': add_camera(scene, 'Cam_Flute', (0.0, -0.75, 0.42), (0.0, 0.0, -0.02), 50),
        'bottom': add_camera(scene, 'Cam_Bottom', (-0.02, -0.13, -0.22), (-0.03, 0.0, 0.0), 45),
        'top': add_camera(scene, 'Cam_Top', (0.0, -0.335, 0.926), (0.0, 0.0, 0.0), 50),
        'sider': add_camera(scene, 'Cam_SideR', (0.45, -0.02, 0.03), (0.12, 0.0, 0.0), 40),
        'sidel': add_camera(scene, 'Cam_SideL', (-0.42, 0.01, 0.03), (-0.02, 0.0, -0.02), 40),
    }
    chart = bpy.data.objects['FingeringChart']
    # player's-eye shot: the whole flute across the frame, lifted by lens shift so the diagram fits below
    cams['top'].data.shift_y = -0.1125
    chart.parent = cams['top']
    chart.location = (0.0, -0.0624, -0.30)
    chart.scale = (0.48, 0.48, 0.48)
    setup_world_render(scene)
    scene.camera = cams['player']

    want = []
    if '--render' in ARGS:
        i = ARGS.index('--render')
        want = [a for a in ARGS[i + 1:] if not a.startswith('--')]
    for n in want:
        render(scene, cams[n], os.path.join(OUT, f'render_{n}.png'))

    if '--export' in ARGS:
        export_glb(colls)
    if '--save' in ARGS:
        import blender_ui
        blender_ui.install(scene)
        # open on the player's-eye camera that carries the chart, showing D4 like the reference image
        scene.camera = cams['top']
        ui = {'__name__': '__main__'}
        exec(compile(bpy.data.texts['flute_fingering_ui.py'].as_string(), 'flute_fingering_ui.py', 'exec'), ui)
        ui['_apply']('D4', animate=False)
        ui['_state']['anim']()
        for scr in bpy.data.screens:
            for area in scr.areas:
                if area.type == 'VIEW_3D':
                    for sp in area.spaces:
                        if sp.type == 'VIEW_3D':
                            sp.region_3d.view_perspective = 'CAMERA'
                            sp.shading.type = 'MATERIAL'
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'flute_fingering.blend'), compress=True)
        print('saved .blend')


def export_glb(colls):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for cn in ('Flute', 'Hands'):
        for o in colls[cn].all_objects:
            o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, 'flute.glb'), export_format='GLB', use_selection=True,
                              export_extras=True, export_yup=True, export_apply=False, export_skins=True,
                              export_animations=False, export_materials='EXPORT', export_cameras=False,
                              export_lights=False, export_normals=True, export_texcoords=False,
                              export_vertex_color='ACTIVE')
    print('exported glb', os.path.getsize(os.path.join(OUT, 'flute.glb')) // 1024, 'KB')


if __name__ == '__main__':
    main()
