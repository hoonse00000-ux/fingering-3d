"""Materials for the violin scene (Blender side; the web viewer adds its own grain textures)."""
import os
import bpy
from geom import V


def _mat(name, color, metallic=0.0, rough=0.5, **kw):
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


def _grain(m, scale, dark, axis='X', flame=False):
    """procedural grain multiplied into the base colour (object coordinates)"""
    nt = m.node_tree
    b = nt.nodes.get('Principled BSDF')
    tc = nt.nodes.new('ShaderNodeTexCoord')
    wave = nt.nodes.new('ShaderNodeTexWave')
    wave.wave_type = 'BANDS'
    wave.bands_direction = 'Y' if axis == 'X' else 'X'
    wave.inputs['Scale'].default_value = scale
    wave.inputs['Distortion'].default_value = 6.0 if not flame else 2.0
    wave.inputs['Detail'].default_value = 3.0
    nt.links.new(tc.outputs['Object'], wave.inputs['Vector'])
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color = (dark, dark, dark, 1)
    ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    nt.links.new(wave.outputs['Fac'], ramp.inputs['Fac'])
    mix = nt.nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs['Factor'].default_value = 1.0
    mix.inputs[6].default_value = b.inputs['Base Color'].default_value
    nt.links.new(ramp.outputs['Color'], mix.inputs[7])
    nt.links.new(mix.outputs[2], b.inputs['Base Color'])


def make_materials():
    coat = {'Coat Weight': 0.05, 'Coat Roughness': 0.45, 'Coat IOR': 1.5, 'Specular IOR Level': 0.35}   # matte oil varnish
    M = {
        'varnish_top': _mat('VarnishTop', (0.105, 0.030, 0.0065), 0.0, 0.68, **coat),
        'varnish': _mat('VarnishMaple', (0.088, 0.024, 0.0055), 0.0, 0.66, **coat),
        'neck': _mat('NeckMaple', (0.20, 0.075, 0.024), 0.0, 0.62, **{'Specular IOR Level': 0.4}),
        'ebony': _mat('Ebony', (0.012, 0.010, 0.009), 0.0, 0.55),
        'purfling': _mat('Purfling', (0.018, 0.012, 0.008), 0.0, 0.5),
        'inside': _mat('Inside', (0.020, 0.010, 0.005), 0.0, 0.9),
        'bridge': _mat('BridgeMaple', (0.62, 0.42, 0.24), 0.0, 0.6),
        'string_g': _mat('StringG', (0.80, 0.80, 0.82), 1.0, 0.25),
        'string': _mat('String', (0.86, 0.86, 0.88), 1.0, 0.22),
        'string_e': _mat('StringE', (0.95, 0.90, 0.75), 1.0, 0.15),
        'metal': _mat('Nickel', (0.88, 0.87, 0.85), 1.0, 0.12),
        'gut': _mat('Tailgut', (0.05, 0.05, 0.05), 0.0, 0.5),
        'hair': _mat('BowHair', (0.92, 0.89, 0.80), 0.0, 0.7),
        'stick': _mat('Pernambuco', (0.20, 0.050, 0.018), 0.0, 0.5),
        'pearl': _mat('Pearl', (0.85, 0.86, 0.88), 0.0, 0.2, **{'Coat Weight': 1.0}),
        'tipplate': _mat('TipPlate', (0.90, 0.88, 0.83), 0.0, 0.3),
        'wrap': _mat('Wrap', (0.70, 0.70, 0.72), 1.0, 0.3),
        'grip': _mat('Grip', (0.10, 0.07, 0.05), 0.0, 0.7),
        'skin': _mat('Skin', (0.56, 0.33, 0.235), 0.0, 0.5, **{'Subsurface Weight': 0.22, 'Subsurface Scale': 0.004,
                                                               'Subsurface Radius': (1.0, 0.35, 0.18)}),
        'nail': _mat('Nail', (0.86, 0.62, 0.56), 0.0, 0.22, **{'Coat Weight': 0.6, 'Coat Roughness': 0.15}),
        'sleeve': _mat('Sleeve', (0.0035, 0.0045, 0.007), 0.0, 1.0, **{'Specular IOR Level': 0.15}),
    }
    _grain(M['varnish_top'], 260.0, 0.72, 'X')
    _grain(M['varnish'], 60.0, 0.78, 'Y', flame=True)
    _grain(M['neck'], 80.0, 0.85, 'Y', flame=True)
    # skin tint from the per-vertex colour, sleeve alpha from its vertex attribute (as in the flute scene)
    nt = M['skin'].node_tree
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
    sl = M['sleeve']
    at = sl.node_tree.nodes.new('ShaderNodeAttribute')
    at.attribute_name = 'SleeveFade'
    sl.node_tree.links.new(at.outputs['Alpha'], sl.node_tree.nodes.get('Principled BSDF').inputs['Alpha'])
    return M


def setup_world(scene, quick=True):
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
    scene.cycles.samples = 24 if quick else 160
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    for name, loc, energy, size in [('Key', (0.45, -0.55, 0.85), 30.0, 0.6), ('Rim', (-0.45, 0.6, 0.35), 16.0, 0.6),
                                    ('Fill', (0.6, -0.2, -0.2), 5.0, 0.8)]:
        ld = bpy.data.lights.new(name, 'AREA')
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        scene.collection.objects.link(lo)
        d = (V(0.2, 0, 0) - V(loc)).normalized()
        lo.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=6.0)
    me = bpy.data.meshes.new('Backdrop')
    bm.to_mesh(me)
    ob = bpy.data.objects.new('Backdrop', me)
    ob.location = (0, 0, -0.6)
    scene.collection.objects.link(ob)
    m = _mat('BackdropMat', (0.0035, 0.0055, 0.012), 0.0, 0.9)
    me.materials.append(m)
