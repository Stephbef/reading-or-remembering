"""P4-a : relecture sous renommage aleatoire des entites (rendu des cellules). Deterministe."""
import collections
from p3_common import vote_message, statement, doc_text


def apply_repl(sents, repl):
    """repl : liste de [phrase, debut, fin, nom], empans disjoints par construction."""
    out = [list(s) for s in sents]
    by = collections.defaultdict(list)
    for sid, a, b, name in repl:
        by[sid].append((a, b, name))
    for sid, lst in by.items():
        last_a = None
        for a, b, name in sorted(lst, reverse=True):
            assert last_a is None or b <= last_a, "empans chevauchants"
            out[sid][a:b] = name.split(); last_a = a
    return out


def render4(cell, docs):
    st = statement(cell["head"], cell["rel_name"], cell["tail"])
    if cell["doc"] is None:
        return vote_message(None, None, st, "probe")
    return vote_message(cell["title"], doc_text(apply_repl(docs[cell["doc"]]["sents"], cell["repl"])), st, "strict")
