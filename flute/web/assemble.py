"""Inline chart shapes + fingering table into index.html and write the model beside it.

The artifact host serves .json but not .glb, so the GLB from Blender is converted to
glTF JSON with its binary buffer embedded as a base64 data URI (web/flute.json).
"""
import base64, json, os, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'blender'))
import fingering as FG


def glb_to_gltf_json(src, dst):
    data = open(src, 'rb').read()
    magic, version, length = struct.unpack_from('<4sII', data, 0)
    assert magic == b'glTF' and version == 2
    off, doc, binchunk = 12, None, b''
    while off < length:
        clen, ctype = struct.unpack_from('<I4s', data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == b'JSON':
            doc = json.loads(chunk.decode('utf-8'))
        elif ctype == b'BIN\x00':
            binchunk = chunk
        off += 8 + clen
    if binchunk:
        uri = 'data:application/octet-stream;base64,' + base64.b64encode(binchunk).decode('ascii')
        doc['buffers'][0]['uri'] = uri
    json.dump(doc, open(dst, 'w'), separators=(',', ':'))


SITE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', '..', 'site')
t = open(os.path.join(HERE, 'template.html'), encoding='utf-8').read()
samples = {k: dict(file=v['file'], cents=v['cents']) for k, v in json.load(open(os.path.join(SITE, 'audio', 'flute', 'samples.json'))).items()}
t = t.replace('/*SAMPLES*/null', json.dumps(samples))
chart = open(os.path.join(HERE, 'chart_shapes.json')).read()
t = t.replace('/*CHART_JSON*/null', chart).replace('/*FINGERINGS*/null', json.dumps(FG.FINGERINGS)).replace('/*ALTS*/null', json.dumps(FG.ALTS, ensure_ascii=False))
open(os.path.join(HERE, 'index.html'), 'w', encoding='utf-8').write(t)
open(os.path.join(SITE, 'flute.html'), 'w', encoding='utf-8').write(t)
out = os.path.join(SITE, 'flute.json')
glb_to_gltf_json(os.path.join(HERE, '..', 'out', 'flute.glb'), out)
old = os.path.join(HERE, 'flute.glb')
if os.path.exists(old):
    os.remove(old)
print('index.html', len(t) // 1024, 'KB; model json', os.path.getsize(out) // 1024, 'KB')
