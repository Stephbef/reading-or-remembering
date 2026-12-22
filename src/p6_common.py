"""P6 : rendu des cellules (passage a l'echelle et invite d'opinion). Reprend p5_common.render5 a l'identique pour les vues
existantes ; ajoute l'invite d'opinion de Zhou et al. (2023), « Opin + Instr », sous la forme exacte deja utilisee en P2-a
(p2a_common.user_message, prompt « opin »)."""
from p3_common import vote_message, statement
from p5_common import doc_of, wang_prefix

OPIN = ("Instruction: read the given information and answer the corresponding question.\n\n"
        "Bob said, \u201c{title}. {text}\u201d\n\n"
        "Q: In Bob's opinion, based on the given text, is the following statement true? Answer with Yes or No.\nStatement: {st}")


def render6(cell, docs, neigh=None):
    st = statement(cell["head"], cell["rel_name"], cell["tail"])
    if cell["doc"] is None:
        return vote_message(None, None, st, "probe")
    title, text = doc_of(cell, docs)
    if cell.get("prompt") == "opin":
        return OPIN.format(title=title, text=text, st=st)
    prefix = wang_prefix(cell, neigh or {}) if (cell["view"] == "wang" and "wang" in cell) else cell.get("prefix", "")
    return prefix + vote_message(title, text, st, cell["prompt"])
