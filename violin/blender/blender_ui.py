"""Installs the in-Blender note panel (3D Viewport > Sidebar > 'Violin')."""
import bpy

UI_SCRIPT = r'''
# Violin fingering panel - 3D Viewport > Sidebar (N) > "Violin" tab.
# Click a note: the left hand stops the string (the string bends onto the fingerboard) and the bow moves to that string.
import bpy, json, math, time
from mathutils import Quaternion, Matrix, Vector

ANIM_TIME = 0.30
_state = {"anim": None}
SOL = {"C": "도", "D": "레", "E": "미", "F": "파", "G": "솔", "A": "라", "B": "시"}


def _data():
    return json.loads(bpy.context.scene["violin_data"])


def _label(nid):
    l = nid[0]
    acc = "♯" if "#" in nid else ("♭" if "b" in nid[1:] else "")
    return SOL[l] + acc + " " + nid


def _targets(D, note, alt=0):
    f = D["fingerings"][note] if not alt else D["alts"][note][alt - 1][1]
    s, semis, fn = f["string"], f["semis"], f["finger"]
    names = {1: "index", 2: "middle", 3: "ring", 4: "pinky"}
    tgt = {}
    for k, ch in names.items():
        tgt[ch] = "up" + s
    if fn:
        tgt[names[fn]] = s + str(semis)
    return s, semis, tgt


def _bend(D, s, semis):
    """bend the stopped string onto the fingerboard (others straight)"""
    for k, st in D["strings"].items():
        ob = bpy.data.objects.get("Str_" + k)
        if ob is None:
            continue
        me = ob.data
        if "rest" not in ob:
            ob["rest"] = [c for v in me.vertices for c in v.co]
        rest = ob["rest"]
        n0, b0 = Vector(st["nut"]), Vector(st["bridge"])
        L = D["scale"]
        xp = zp = None
        if k == s and semis > 0:
            xp, _, zp = D["press"][k][str(semis)]
        for i, v in enumerate(me.vertices):
            x, y, z = rest[3 * i], rest[3 * i + 1], rest[3 * i + 2]
            dz = 0.0
            if xp is not None:
                zr = n0.z + (b0.z - n0.z) * (x / L)
                if x <= xp:
                    znew = n0.z + (zp - n0.z) * (x / xp)
                else:
                    znew = zp + (b0.z - zp) * ((x - xp) / (L - xp))
                dz = znew - zr
            v.co = (x, y, z + dz)
        me.update()


def _apply(note, animate=True, alt=0):
    D = _data()
    s, semis, tgt = _targets(D, note, alt)
    start = []
    rig = bpy.data.objects.get("L_Rig")
    for ch, st in tgt.items():
        e = D["hands"]["L"][ch]
        for bn, q in zip(e["bones"][:3], e["quats"][st]):
            pb = rig.pose.bones[bn]
            pb.rotation_mode = "QUATERNION"
            start.append((pb, Quaternion(pb.rotation_quaternion), Quaternion(q)))
    bow = bpy.data.objects.get("BowRig")
    m0 = bow.matrix_world.copy()
    m1 = Matrix(D["bow"][s])
    _bend(D, s, semis)
    bpy.context.scene["violin_note"] = note
    _tone(D, note)
    t0 = time.time()

    def step():
        t = min(1.0, (time.time() - t0) / ANIM_TIME) if animate else 1.0
        e = t * t * (3 - 2 * t)
        for pb, a, b in start:
            pb.rotation_quaternion = a.slerp(b, e)
        l0, r0, _ = m0.decompose()
        l1, r1, _ = m1.decompose()
        bow.matrix_world = Matrix.Translation(l0.lerp(l1, e)) @ r0.slerp(r1, e).to_matrix().to_4x4()
        for area in bpy.context.screen.areas if bpy.context.screen else []:
            area.tag_redraw()
        return None if t >= 1.0 else 0.016
    if _state["anim"] and bpy.app.timers.is_registered(_state["anim"]):
        bpy.app.timers.unregister(_state["anim"])
    _state["anim"] = step
    bpy.app.timers.register(step, first_interval=0.0)


def _tone(D, note):
    if not bpy.context.scene.get("violin_sound", True):
        return
    try:
        import aud, os
        midi = next(x for x in D["notes"] if x["id"] == note)["midi"]
        # real recordings (VSCO 2 CE solo violin, CC0) in audio/violin/ beside the .blend
        adir = bpy.path.abspath("//audio/violin")
        meta = json.load(open(os.path.join(adir, "samples.json")))
        base = min((int(k) for k in meta), key=lambda k: abs(k - midi))
        cents = meta[str(base)].get("cents", 0.0)
        snd = aud.Sound(os.path.join(adir, meta[str(base)]["file"]))
        snd = snd.pitch(2 ** ((midi - base - cents / 100.0) / 12.0)).limit(0, 1.8).fadeout(1.4, 0.4)
        _state["dev"] = _state.get("dev") or aud.Device()
        _state["dev"].play(snd)
    except Exception as ex:
        print("tone:", ex)


class VIOLIN_OT_play(bpy.types.Operator):
    bl_idname = "violin.play_note"
    bl_label = "Play note"
    bl_description = "Show the fingering of this note"
    note: bpy.props.StringProperty()
    alt: bpy.props.IntProperty(default=0)

    def execute(self, context):
        _apply(self.note, alt=self.alt)
        return {"FINISHED"}


class VIOLIN_PT_panel(bpy.types.Panel):
    bl_label = "바이올린 운지 (1포지션)"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Violin"

    def draw(self, context):
        D = _data()
        lay = self.layout
        cur = context.scene.get("violin_note", "D4")
        lay.label(text="현재: " + _label(cur))
        for s, lo, hi in (("G", 55, 62), ("D", 62, 69), ("A", 69, 76), ("E", 76, 84)):
            lay.label(text=s + "현")
            g = lay.grid_flow(columns=4, even_columns=True, align=True)
            for n in D["notes"]:
                if lo <= n["midi"] < hi:
                    op = g.operator("violin.play_note", text=_label(n["id"]), depress=(n["id"] == cur))
                    op.note = n["id"]
        if cur in D["alts"]:
            op = lay.operator("violin.play_note", text="다른 운지: " + D["alts"][cur][0][0])
            op.note = cur
            op.alt = 1
        lay.prop(context.scene, '["violin_sound"]', text="소리")


def register():
    for c in (VIOLIN_OT_play, VIOLIN_PT_panel):
        try:
            bpy.utils.unregister_class(c)
        except Exception:
            pass
        bpy.utils.register_class(c)


register()
'''


def install(scene):
    t = bpy.data.texts.get('violin_fingering_ui.py') or bpy.data.texts.new('violin_fingering_ui.py')
    t.from_string(UI_SCRIPT)
    t.use_module = True
    scene['violin_sound'] = True
    ns = {'__name__': '__main__'}
    exec(compile(UI_SCRIPT, 'violin_fingering_ui.py', 'exec'), ns)
    ns['_apply']('D4', animate=False)
    ns['_state']['anim']()
