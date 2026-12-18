"""Compact, observable state for the impostor's speech policy."""
import re
NEGATIVE = re.compile(r"\b(?:sus(?:picious|pect)?|lying|lied|lie|kill(?:ed|er)?|impost[eo]r|accus\w*|contradict\w*|frame\w*|vote|doesn.?t add up)\b", re.I)

def encode_state(memory):
    own = memory.pid(memory.name)
    pattern = re.compile(rf'\bp{own}\b', re.I)
    pressure = sum(bool(pattern.search(t['text']) and NEGATIVE.search(t['text']))
                   for t in memory.history if t['speaker'] != own)
    return (min(4, len(memory.living)), min(1, memory.own_turns),
            min(2, pressure))
