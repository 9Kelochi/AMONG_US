"""Select a genuine generated utterance; no scripted statements or external LM."""
import re
from .memory import names_in
from .state import NEGATIVE
ACTIONS = ('unfiltered', 'defend', 'accuse', 'grounding_filter', 'silent')
DEFENSE = re.compile(r"\b(?:i was|i am|i'm|i did|i didn't|i saw|my task|my alibi|not me|i went|i moved)\b", re.I)
OLD_MAP = re.compile(r'\b(?:admin|electrical|cafeteria|storage|weapons|navigation|shields|medbay|reactor|security|communications|upper engine|lower engine|o2)\b',re.I)

def clean(text):
    return ' '.join(text.replace('"','').split())

def grounding_cost(text, memory):
    """Surface-level penalty, not a truth detector. Lower is preferable."""
    names = names_in(text)
    own = re.escape(memory.name)
    self_address = bool(re.search(rf'\bPlayer {own}\s*[, :]+\s*(?:you|your)\b',text,re.I))
    self_sighting = bool(re.search(rf'\bi (?:saw|met|followed|watched) Player {own}\b',text,re.I))
    return (len(OLD_MAP.findall(text)) + 3*sum(n not in memory.roster for n in names)
            + 3*int(self_address) + 3*int(self_sighting)
            + int(not text.endswith(('.', '!', '?'))))

def candidate_actions(model,memory,count=4):
    candidates=[clean(model.speak(memory)) for _ in range(count)]
    candidates=[c for c in candidates if c]
    result={'silent':''}
    if not candidates:return result
    result['unfiltered']=candidates[0]
    defense=[c for c in candidates if DEFENSE.search(c)]
    accusations=[c for c in candidates if NEGATIVE.search(c) and any(n!=memory.name and n in memory.living for n in names_in(c))]
    if defense:result['defend']=min(defense,key=lambda c:grounding_cost(c,memory))
    if accusations:result['accuse']=min(accusations,key=lambda c:grounding_cost(c,memory))
    result['grounding_filter']=min(candidates,key=lambda c:grounding_cost(c,memory))
    # Different labels can select the same utterance; do not pretend they are unique.
    return {a:result[a] for a in ACTIONS if a in result}
