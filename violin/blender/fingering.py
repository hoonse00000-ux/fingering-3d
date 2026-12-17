"""Violin fingerings, first position (G3-B5).

Each note: string (G D A E), semitones above the open string, finger (0 = open string, 1-4).
Finger placement in first position: 1 = a half or whole step, 2 = low/high (3 or 4 semitones),
3 = a perfect fourth (5) or a raised fourth (6), 4 = a fifth (7)."""

STRINGS = ['G', 'D', 'A', 'E']
OPEN = {'G': 55, 'D': 62, 'A': 69, 'E': 76}
FINGER_FOR = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4}
NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B']


def nid(m):
    return NAMES[m % 12] + str(m // 12 - 1)


def pos(s, semis):
    return dict(string=s, semis=semis, finger=FINGER_FOR[semis])


FINGERINGS, ALTS, NOTES = {}, {}, []
for m in range(55, 84):
    s = 'G' if m < 62 else 'D' if m < 69 else 'A' if m < 76 else 'E'
    semis = m - OPEN[s]
    FINGERINGS[nid(m)] = pos(s, semis)
    NOTES.append(dict(id=nid(m), midi=m))
    # an open string can also be stopped with the 4th finger on the string below
    if semis == 0 and s != 'G':
        lower = STRINGS[STRINGS.index(s) - 1]
        ALTS[nid(m)] = [['4지 (' + lower + '현)', pos(lower, 7)]]

# finger -> the states it is solved for: press_<string><semis> and hover over each string
PRESS_STATES = {1: [1, 2], 2: [3, 4], 3: [5, 6], 4: [7]}
FINGER_NAME = {1: 'index', 2: 'middle', 3: 'ring', 4: 'pinky'}
