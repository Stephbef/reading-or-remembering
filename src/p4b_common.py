"""P4-b : rendu des cellules (votes, sondes, NLI). Deterministe."""
from p3_common import vote_message, statement, doc_text
from p4_common import apply_repl


def doc_of(cell, docsR, docsD):
    if cell["corpus"] == "R":
        d = docsR[cell["doc"]]
        return cell["title"], doc_text(apply_repl(d["sents"], cell["repl"]))
    d = docsD[cell["doc"]]
    return d["title"], d["text"]


def renderB(cell, docsR, docsD):
    """Message utilisateur d'une cellule de vote (ou de sonde)."""
    st = statement(cell["head"], cell["rel_name"], cell["tail"])
    if cell["doc"] is None:
        return vote_message(None, None, st, "probe")
    title, text = doc_of(cell, docsR, docsD)
    return cell.get("prefix", "") + vote_message(title, text, st, cell["prompt"])


def nli_pair(cell, docsR, docsD):
    title, text = doc_of(cell, docsR, docsD)
    return f"{title}. {text}", cell["hyp"]
