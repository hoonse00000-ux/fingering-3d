"""Installs the in-Blender note panel (3D Viewport > Sidebar > 'Flute')."""
import bpy

UI_SCRIPT = r'''
# Flute fingering panel — 3D Viewport > Sidebar (N) > "Flute" tab.
# Click a note: the hands press the keys, the key cups move, and the chart under the flute updates.
import bpy, json, math, time
from mathutils import Quaternion

ANIM_TIME = 0.28
_state = {"anim": None}



def _name(n):
    """'도 (C4)', or for a black key both names: '도♯/레♭ (C♯4/D♭4)'."""
    if n["black"]:
        return f'{n["sharp_sol"]}/{n["flat_sol"]} ({n["sharp"]}{n["octave"]}/{n["flat"]}{n["octave"]})'
    return f'{n["sol"]} ({n["letter"]}{n["octave"]})'

def _data():
    return json.loads(bpy.context.scene["flute_data"])


def _note_targets(D, note):
    keys = set(D["fingerings"][note])
    tgt = {}   # (side, chain) -> state
    for side, chains in D["hands"].items():
        for ch, e in chains.items():
            st = "up"
            tgt[(side, ch)] = st
    for k in keys:
        side, ch, st = D["finger_of"][k]
        if (side, ch) in tgt:
            tgt[(side, ch)] = st
    if "Tr1" in keys and "R1" in keys and "dn" in D["hands"]["R"]["index"]["states"]:
        tgt[("R", "index")] = "dn"
    return keys, tgt


def _apply(note, animate=True):
    scene = bpy.context.scene
    D = _data()
    keys, tgt = _note_targets(D, note)
    start = []
    for (side, ch), st in tgt.items():
        rig = bpy.data.objects.get(side + "_Rig")
        if rig is None:
            continue
        e = D["hands"][side][ch]
        for bn, q in zip(e["bones"][:3], e["quats"][st]):
            pb = rig.pose.bones[bn]
            pb.rotation_mode = "QUATERNION"
            start.append((pb, Quaternion(pb.rotation_quaternion), Quaternion(q)))
    rots = []
    for k in D["keys"]:
        ob = bpy.data.objects.get(k["obj"])
        if ob is None:
            continue
        on = any(d in keys for d in k["drivers"])
        rots.append((ob, ob.rotation_euler.x, k["act"] if on else k["rest"]))
    # chart
    root = bpy.data.objects.get("FingeringChart")
    if root is not None:
        ink, paper = bpy.data.materials.get("ChartInk"), bpy.data.materials.get("ChartPaper")
        for kid, oname in json.loads(root["fills"]).items():
            o = bpy.data.objects.get(oname)
            if o:
                o.data.materials[0] = ink if kid in keys else paper
    scene["flute_note"] = note
    lab = bpy.data.objects.get("NoteLabel")
    if lab is not None:
        n = next(x for x in D["notes"] if x["id"] == note)
        lab.data.body = _name(n)
    _play_tone(D, note)
    t0 = time.time()

    def step():
        t = min(1.0, (time.time() - t0) / ANIM_TIME) if animate else 1.0
        e = t * t * (3 - 2 * t)
        for pb, a, b in start:
            pb.rotation_quaternion = a.slerp(b, e)
        for ob, a, b in rots:
            ob.rotation_euler.x = a + (b - a) * e
        for area in bpy.context.screen.areas if bpy.context.screen else []:
            area.tag_redraw()
        return None if t >= 1.0 else 0.016
    if _state["anim"] and bpy.app.timers.is_registered(_state["anim"]):
        bpy.app.timers.unregister(_state["anim"])
    _state["anim"] = step
    bpy.app.timers.register(step, first_interval=0.0)


def _play_tone(D, note):
    if not bpy.context.scene.get("flute_sound", True):
        return
    try:
        import aud
        midi = next(x for x in D["notes"] if x["id"] == note)["midi"]
        f = 440.0 * 2 ** ((midi - 69) / 12)
        snd = aud.Sound.sine(f).volume(0.55)
        for h, a in ((2, 0.18), (3, 0.07), (4, 0.025)):
            snd = snd.mix(aud.Sound.sine(f * h).volume(a))
        snd = snd.limit(0, 0.9).fadein(0, 0.06).fadeout(0.7, 0.2).volume(0.35)
        _state["dev"] = _state.get("dev") or aud.Device()
        _state["dev"].play(snd)
    except Exception as ex:
        print("tone:", ex)


class FLUTE_OT_play(bpy.types.Operator):
    bl_idname = "flute.play_note"
    bl_label = "Play note"
    bl_description = "Show the fingering of this note"
    note: bpy.props.StringProperty()

    def execute(self, context):
        _apply(self.note)
        return {"FINISHED"}


class FLUTE_PT_panel(bpy.types.Panel):
    bl_label = "플루트 운지 (Flute fingering)"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Flute"

    def draw(self, context):
        lay = self.layout
        D = _data()
        cur = context.scene.get("flute_note", "D4")
        n = next((x for x in D["notes"] if x["id"] == cur), None)
        if n:
            box = lay.box()
            box.label(text=_name(n), icon="SOUND")
            box.label(text="누른 키: " + ", ".join(D["fingerings"][cur]))
        for octv, title in ((4, "1옥타브 (C4–B4)"), (5, "2옥타브 (C5–B5)"), (6, "3옥타브 (C6–C7)")):
            lay.label(text=title)
            row = lay.row(align=True)
            for x in D["notes"]:
                if (x["octave"] == octv or (octv == 6 and x["octave"] == 7)) and not x["black"]:
                    op = row.operator("flute.play_note", text=f'{x["sol"]} {x["letter"]}{x["octave"]}',
                                      depress=(x["id"] == cur))
                    op.note = x["id"]
            row = lay.row(align=True)
            for x in D["notes"]:
                if x["octave"] == octv and x["black"]:
                    op = row.operator("flute.play_note", text=f'{x["sharp_sol"]}/{x["flat_sol"]}',
                                      depress=(x["id"] == cur))
                    op.note = x["id"]
        lay.separator()
        lay.prop(context.scene, '["flute_sound"]', text="소리 내기")


classes = (FLUTE_OT_play, FLUTE_PT_panel)


def register():
    for c in classes:
        try:
            bpy.utils.register_class(c)
        except ValueError:
            bpy.utils.unregister_class(c)
            bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
else:
    register()
'''


def install(scene):
    txt = bpy.data.texts.new('flute_fingering_ui.py')
    txt.from_string(UI_SCRIPT)
    txt.use_module = True       # auto-registers when the file is opened (with script auto-run allowed)
    scene['flute_sound'] = True
    scene['flute_note'] = 'D4'
    # also register now and set the initial note pose (D4, like the reference diagram)
    ns = {'__name__': '__main__'}
    exec(compile(UI_SCRIPT, 'flute_fingering_ui.py', 'exec'), ns)
    return ns
