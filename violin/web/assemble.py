"""Write the violin page and model into the site folder (site/violin.html + site/violin.json)."""
import base64, json, os, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'blender'))
import fingering as FG
SITE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', '..', 'site')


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
    doc['buffers'][0]['uri'] = 'data:application/octet-stream;base64,' + base64.b64encode(binchunk).decode('ascii')
    json.dump(doc, open(dst, 'w'), separators=(',', ':'))


t = open(os.path.join(HERE, 'template.html'), encoding='utf-8').read()
samples = json.load(open(os.path.join(SITE, 'audio', 'violin', 'samples.json')))
samples = {k: dict(file=v['file'], cents=v['cents']) for k, v in samples.items()}
t = (t.replace('/*FINGERINGS*/null', json.dumps(FG.FINGERINGS))
      .replace('/*ALTS*/null', json.dumps(FG.ALTS, ensure_ascii=False))
      .replace('/*SAMPLES*/null', json.dumps(samples)))
open(os.path.join(SITE, 'violin.html'), 'w', encoding='utf-8').write(t)
glb_to_gltf_json(os.path.join(HERE, '..', 'out', 'violin.glb'), os.path.join(SITE, 'violin.json'))
print('violin.html', len(t) // 1024, 'KB; violin.json', os.path.getsize(os.path.join(SITE, 'violin.json')) // 1024, 'KB')
