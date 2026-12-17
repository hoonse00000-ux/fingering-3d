"""Standard Boehm-flute fingerings (closed G#, C foot), low C (C4) to C7. Fixed-do solfège (C = 도).
Key ids:  T  = left thumb B key        Tb = left thumb on the Briccialdi B-flat lever
          L1 L2 L3 = left index/middle/ring
          Tr1 Tr2 = right-hand trill levers (D trill with the middle finger, D# trill with the ring finger)
          Gs = G# lever (left pinky)    R1 R2 R3 = right index/middle/ring
          Eb = E-flat key (right pinky) Cs / C   = foot C# / C rollers (right pinky)"""

SOL = {'C': '도', 'D': '레', 'E': '미', 'F': '파', 'G': '솔', 'A': '라', 'B': '시'}
CHROMA = [('C', ''), ('C', '#'), ('D', ''), ('E', 'b'), ('E', ''), ('F', ''), ('F', '#'),
          ('G', ''), ('G', '#'), ('A', ''), ('B', 'b'), ('B', '')]

F = {
    'C4':  'T L1 L2 L3 R1 R2 R3 C',
    'C#4': 'T L1 L2 L3 R1 R2 R3 Cs',
    'D4':  'T L1 L2 L3 R1 R2 R3',
    'Eb4': 'T L1 L2 L3 R1 R2 R3 Eb',
    'E4':  'T L1 L2 L3 R1 R2 Eb',
    'F4':  'T L1 L2 L3 R1 Eb',
    'F#4': 'T L1 L2 L3 R3 Eb',
    'G4':  'T L1 L2 L3 Eb',
    'G#4': 'T L1 L2 L3 Gs Eb',
    'A4':  'T L1 L2 Eb',
    'Bb4': 'T L1 R1 Eb',        # 1-and-1 (as in the reference charts); thumb B-flat below
    'B4':  'T L1 Eb',
    'C5':  'L1 Eb',
    'C#5': 'Eb',
    'D5':  'T L2 L3 R1 R2 R3',
    'Eb5': 'T L2 L3 R1 R2 R3 Eb',
    'E5':  'T L1 L2 L3 R1 R2 Eb',
    'F5':  'T L1 L2 L3 R1 Eb',
    'F#5': 'T L1 L2 L3 R3 Eb',
    'G5':  'T L1 L2 L3 Eb',
    'G#5': 'T L1 L2 L3 Gs Eb',
    'A5':  'T L1 L2 Eb',
    'Bb5': 'T L1 R1 Eb',
    'B5':  'T L1 Eb',
    'C6':  'L1 Eb',
    # third octave
    'C#6': 'Eb',                # same as C#5
    'D6':  'T L2 L3 Eb',
    'Eb6': 'T L1 L2 L3 Gs R1 R2 R3 Eb',
    'E6':  'T L1 L2 R1 R2 Eb',
    'F6':  'T L1 L3 R1 Eb',
    'F#6': 'T L1 L3 R3 Eb',
    'G6':  'L1 L2 L3 Eb',
    'G#6': 'L2 L3 Gs Eb',
    'A6':  'T L2 R1 Eb',
    'Bb6': 'T R1 Tr1',          # D trill lever (right middle), pinky off
    'B6':  'T L1 L3 Tr2',       # D# trill lever (right ring), pinky off
    'C7':  'L1 L2 L3 Gs R1',    # thumb off, pinky off
}
# alternate fingerings shown on request: (label, keys)
ALT = {
    'Bb4': [('엄지 B♭ 레버', 'Tb L1 Eb')],
    'Bb5': [('엄지 B♭ 레버', 'Tb L1 Eb')],
    'Bb6': [('왼손 검지 추가', 'T L1 R1 Tr1')],
}
ALTS = {k: [(lab, v.split()) for lab, v in a] for k, a in ALT.items()}
FINGERINGS = {k: v.split() for k, v in F.items()}

NOTES = []
for octv in (4, 5, 6):
    for i, (n, acc) in enumerate(CHROMA):
        nid = f'{n}{acc}{octv}'
        sym = '♯' if acc == '#' else ('♭' if acc == 'b' else '')
        d = dict(id=nid, sol=SOL[n] + sym, letter=n + sym, octave=octv, black=bool(acc), midi=60 + (octv - 4) * 12 + i)
        if acc:     # a black key has two names: the white key below raised, the one above lowered
            lo, hi = CHROMA[i - 1][0], CHROMA[i + 1][0]
            d.update(sharp_sol=SOL[lo] + '♯', flat_sol=SOL[hi] + '♭', sharp=lo + '♯', flat=hi + '♭')
        NOTES.append(d)
NOTES.append(dict(id='C7', sol='도', letter='C', octave=7, black=False, midi=96))


def note_name(n):
    """'도 (C4)', or for a black key both names: '도♯/레♭ (C♯4/D♭4)'."""
    if n['black']:
        return f"{n['sharp_sol']}/{n['flat_sol']} ({n['sharp']}{n['octave']}/{n['flat']}{n['octave']})"
    return f"{n['sol']} ({n['letter']}{n['octave']})"

# which finger presses which key, and which pose state that means
FINGER_OF = {
    'T': ['L', 'thumb', 'down'], 'Tb': ['L', 'thumb', 'Bb'], 'Tr1': ['R', 'middle', 'tr1'], 'Tr2': ['R', 'ring', 'tr2'], 'L1': ['L', 'index', 'down'], 'L2': ['L', 'middle', 'down'],
    'L3': ['L', 'ring', 'down'], 'Gs': ['L', 'pinky', 'down'],
    'R1': ['R', 'index', 'down'], 'R2': ['R', 'middle', 'down'], 'R3': ['R', 'ring', 'down'],
    'Eb': ['R', 'pinky', 'Eb'], 'Cs': ['R', 'pinky', 'Cs'], 'C': ['R', 'pinky', 'C'],
}
