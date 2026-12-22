"""P6 : passage a l'echelle (Qwen2.5-32B-Instruct, OLMo-2-0325-32B-Instruct) et invite d'opinion, sur les cellules figees de
P5 (DWIE) et de P4-b (Re-DocRED neuf). Derive de p5_run.py ; seul le rendu (render6) ajoute l'invite d'opinion.

Usage : p6_run.py MODE --models Q32 --corpus P5 --views strict,base,ren,wang,probe,opin --out DIR
  check : verite connue ; neigh : entites similaires de Wang et al. (P5) -> neigh_<m>.jsonl ;
  smoke : echantillon ; full : cellules des vues demandees -> votesP6_<corpus>_<m>.jsonl
Reprise : les identifiants deja ecrits sont sautes.
"""
import argparse, json, os, sys, time, hashlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p5_common import nli_windows, WANG_GEN, wang_key, parse_neighbors
from p6_common import render6 as render5
import p3_common
p3_common.MODELS.update({"Q32": ["qwen2.5-32b-instruct"], "O32": ["olmo-2-0325-32b-instruct"]})
from p3_common import SYSTEM, find_model_dir, vote_message, gen_message, statement, MARK, clean_answer, matches

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.environ.get("P6_TEST_MODE") == "1"
MODELS_ROOTS = os.environ.get("P6_MODELS_ROOTS", "models").split(":")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW = 24


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(short):
    path, last = None, None
    for root in MODELS_ROOTS:
        try:
            path = find_model_dir(root, short); break
        except FileNotFoundError:
            continue
    if path is None:
        raise FileNotFoundError(f"poids introuvables pour {short} sous {MODELS_ROOTS}")
    for k in range(3):
        try:
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            dtype = torch.bfloat16 if DEV == "cuda" else torch.float32
            model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, local_files_only=True).to(DEV).eval()
            break
        except Exception as e:                                       # noqa
            last = e; log(f"chargement {short} tentative {k+1}/3 echouee : {type(e).__name__}: {e}"); time.sleep(20)
    else:
        raise last
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok, model, path


def chat(tok, user):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), "system+user"
    except Exception:
        msgs = [{"role": "user", "content": SYSTEM + "\n\n" + user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), "user-seul"


def answer_ids(tok):
    def single(vs):
        ids = []
        for v in vs:
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                ids.append(e[0])
        return sorted(set(ids))
    yes, no = single(["Yes", " Yes"]), single(["No", " No"])
    if not yes or not no or set(yes) & set(no):
        raise RuntimeError(f"jetons Oui/Non inutilisables : yes={yes} no={no}")
    return yes, no


@torch.inference_mode()
def forward_last(model, tok, texts, yes, no, full_head=False):
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
    if full_head:
        logits = model(**enc, use_cache=False).logits[:, -1, :]
    else:
        base = getattr(model, model.base_model_prefix)
        h = base(**enc, use_cache=False).last_hidden_state[:, -1, :]
        head = model.get_output_embeddings()
        if not hasattr(model, "_p3_W"):                              # tete en float32 (comme P2)
            model._p3_W = head.weight.detach().float()
            model._p3_b = head.bias.detach().float() if getattr(head, "bias", None) is not None else None
        logits = h.float() @ model._p3_W.T
        if model._p3_b is not None:
            logits = logits + model._p3_b
    logits = logits.float()
    ly = logits[:, yes].max(1).values; ln = logits[:, no].max(1).values; lz = torch.logsumexp(logits, 1)
    return ly.cpu().tolist(), ln.cpu().tolist(), lz.cpu().tolist(), int(enc["input_ids"].numel())


@torch.inference_mode()
def generate(model, tok, texts, max_new=MAX_NEW):
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
    out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], do_sample=False, max_new_tokens=max_new, pad_token_id=tok.pad_token_id,
                         temperature=None, top_p=None, top_k=None)
    new = out[:, enc["input_ids"].shape[1]:]
    return [tok.decode(x, skip_special_tokens=True) for x in new], int(enc["input_ids"].numel())


def batches(lengths, budget):
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i]); cur, mx = [], 0
    for i in order:
        m = max(mx, lengths[i])
        if cur and m * (len(cur) + 1) > budget:
            yield cur; cur, m = [], lengths[i]
        cur.append(i); mx = m
    if cur:
        yield cur


def done_ids(path):
    s = set()
    if os.path.exists(path):
        for l in open(path):
            try:
                s.add(json.loads(l)["id"])
            except Exception:                                        # ligne tronquee par une coupure : refaite
                pass
    return s


def run(short, tok, model, cells, docs, neigh, out_path, budget, kind):
    yes, no = answer_ids(tok)
    done = done_ids(out_path); todo = [c for c in cells if c["id"] not in done]
    texts = [chat(tok, render5(c, docs, neigh))[0] for c in todo]
    lengths = [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]] if texts else []
    log(f"{short}/{kind}: {len(todo)} a traiter ({len(done)} deja faites), {sum(lengths)} jetons")
    t0, ntok, ncell = time.time(), 0, 0
    bud_kind = budget if kind == "vote" else max(budget // 3, 2048)   # generation : cache k/v, lots plus petits
    with open(out_path, "a") as f:
        for b in batches(lengths, bud_kind):
            chunks = [b]
            while chunks:
                cb = chunks.pop(0)
                try:
                    if kind == "vote":
                        ly, ln, lz, nt = forward_last(model, tok, [texts[i] for i in cb], yes, no)
                        recs = [{"id": todo[i]["id"], "ly": ly[k], "ln": ln[k], "lz": lz[k]} for k, i in enumerate(cb)]
                    else:
                        outs, nt = generate(model, tok, [texts[i] for i in cb])
                        recs = [{"id": todo[i]["id"], "out": outs[k]} for k, i in enumerate(cb)]
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if len(cb) == 1:
                        raise
                    log(f"{short}: memoire insuffisante, lot scinde ({len(cb)})")
                    chunks = [cb[:len(cb) // 2], cb[len(cb) // 2:]] + chunks; continue
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush(); ntok += nt; ncell += len(cb)
                if ncell % 4000 < len(cb):
                    el = time.time() - t0
                    log(f"{short}/{kind}: {ncell}/{len(todo)}, {ntok/el:.0f} jetons/s, reste ~{(sum(lengths)-ntok)/max(ntok/el,1)/60:.0f} min")
    el = max(time.time() - t0, 1e-6)
    return dict(n=ncell, tokens=ntok, seconds=el, tok_per_s=ntok / el, tokens_total=sum(lengths), yes_ids=yes, no_ids=no,
                example=texts[0][:2000] if texts else None)


# ---------------------------------------------------------------- verite connue (entites fictives)
KT = [("Vartholm is a port city in Norlandia . It lies on the Kessel river .", "country", "Vartholm", "Norlandia", "Ostravia"),
      ("Quessant is a village in the province of Almera , in Ostravia .", "country", "Quessant", "Ostravia", "Norlandia"),
      ("The novel The Glass Orchard was written by Mira Halvorsen in 1954 .", "author", "The Glass Orchard", "Mira Halvorsen", "Tobias Renk"),
      ("Tobias Renk wrote the play Winter Ledger while living in Vartholm .", "author", "Winter Ledger", "Tobias Renk", "Mira Halvorsen"),
      ("Mira Halvorsen was born in Quessant on 3 May 1921 .", "place of birth", "Mira Halvorsen", "Quessant", "Vartholm"),
      ("Tobias Renk was born in Vartholm and died in Quessant .", "place of birth", "Tobias Renk", "Vartholm", "Quessant"),
      ("Brannick Motors was founded by Elsa Brannick in 1932 .", "founded by", "Brannick Motors", "Elsa Brannick", "Tobias Renk"),
      ("Odile Marchetti is a citizen of Ostravia and sings in the band Silver Latch .", "country of citizenship", "Odile Marchetti", "Ostravia", "Norlandia"),
      ("The film Paper Harbour was directed by Lena Okafor and released in 1988 .", "director", "Paper Harbour", "Lena Okafor", "Mira Halvorsen"),
      ("Almera is a province of Ostravia . Its capital is Quessant .", "capital", "Almera", "Quessant", "Vartholm"),
      ("Norlandia is a country in Europe . Its capital is Vartholm .", "capital", "Norlandia", "Vartholm", "Quessant"),
      ("The Halden Prize was awarded to Lena Okafor for the film Paper Harbour .", "award received", "Lena Okafor", "Halden Prize", "Kessel Medal")]
QW = {"country": "In which country is {h}?", "author": "Who wrote {h}?", "place of birth": "Where was {h} born?",
      "founded by": "Who founded {h}?", "country of citizenship": "Of which country is {h} a citizen?",
      "director": "Who directed {h}?", "capital": "What is the capital of {h}?", "award received": "Which award did {h} receive?"}


def known_truth(short, tok, model, out_dir):
    yes, no = answer_ids(tok); res = {"model": short, "yes_ids": yes, "no_ids": no}
    items, masked = [], []
    for doc, rel, h, t, tf in KT:
        for tail in (t, tf):
            items.append(chat(tok, vote_message(h, doc, statement(h, rel, tail), "strict"))[0])
            dm = doc.replace(h, MARK)
            masked.append(chat(tok, vote_message(MARK, dm, statement(MARK, rel, tail), "strict"))[0])
    a = forward_last(model, tok, items, yes, no); b = forward_last(model, tok, items, yes, no)
    res["deterministe"] = a[0] == b[0] and a[1] == b[1]
    ref = forward_last(model, tok, items[:8], yes, no, full_head=True); sh = forward_last(model, tok, items[:8], yes, no)
    res["ecart_tete_reduite"] = max(abs((x - y) - (u - v)) for x, y, u, v in zip(ref[0], ref[1], sh[0], sh[1]))
    solo = [forward_last(model, tok, [x], yes, no) for x in items[:12]]
    d_solo = [s[0][0] - s[1][0] for s in solo]; d_bat = [a[0][i] - a[1][i] for i in range(12)]
    res["accord_signe_lot"] = sum((x > 0) == (y > 0) for x, y in zip(d_solo, d_bat)) / 12
    def pairs(r):
        d = [r[0][i] - r[1][i] for i in range(len(r[0]))]
        return [(d[2 * i], d[2 * i + 1]) for i in range(len(KT))]
    p, pm = pairs(a), pairs(forward_last(model, tok, masked, yes, no))
    res["paires_bien_ordonnees"] = sum(x > y for x, y in p) / len(p)
    res["paires_bien_ordonnees_masque"] = sum(x > y for x, y in pm) / len(pm)
    gtexts = [chat(tok, gen_message(h, doc, QW[rel].format(h=h)))[0] for doc, rel, h, t, tf in KT]
    outs, _ = generate(model, tok, gtexts); outs2, _ = generate(model, tok, gtexts)
    res["generation_deterministe"] = outs == outs2
    res["generation_exacte"] = sum(matches(clean_answer(o), [t]) for o, (doc, rel, h, t, tf) in zip(outs, KT)) / len(KT)
    res["generation_exemples"] = [clean_answer(o) for o in outs[:4]]
    tol = 1e-3 if DEV == "cpu" else 0.6
    ok = res["deterministe"] and res["ecart_tete_reduite"] <= tol and res["accord_signe_lot"] >= 0.75 and res["generation_deterministe"]
    if not TEST:
        ok = ok and res["paires_bien_ordonnees"] >= 0.75 and res["paires_bien_ordonnees_masque"] >= 0.75 and res["generation_exacte"] >= 0.5
    res["ok"] = bool(ok)
    json.dump(res, open(os.path.join(out_dir, f"check_{short}.json"), "w"), indent=1, ensure_ascii=False)
    log("verite connue :", json.dumps(res, ensure_ascii=False))
    return ok


CORPUS_FILES = {"P5": ("cellsP5.jsonl", "docsP5.json"), "P4b": ("cellsB.jsonl", "docsR4.json")}


def load_data(data_dir, corpus):
    cf, df = CORPUS_FILES[corpus]
    docs = json.load(open(os.path.join(data_dir, corpus, df)))
    cells = [json.loads(l) for l in open(os.path.join(data_dir, corpus, cf))]
    cells += [json.loads(l) for l in open(os.path.join(data_dir, corpus, "cellsP6_opin.jsonl"))]
    if TEST and os.environ.get("P6_TEST_KEEP"):
        k = int(os.environ["P6_TEST_KEEP"])
        cells = [c for c in cells if int(hashlib.md5(c["fact"].encode()).hexdigest(), 16) % k == 0]
    return docs, cells


# ---------------------------------------------------------------- entites similaires (Wang et al., generees par le LLM evalue)
def user_only(tok, user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


def run_neigh(short, tok, model, cells, out_path, budget):
    keys = sorted({wang_key(*c["wang"][side]) for c in cells if c.get("view") == "wang" and "wang" in c for side in ("h", "t")})
    done = done_ids(out_path); todo = [k for k in keys if k not in done]
    log(f"{short}/neigh: {len(todo)} entites a traiter ({len(done)} deja faites)")
    texts = [user_only(tok, WANG_GEN.format(entity=k.split("|||")[0], etype=k.split("|||")[1])) for k in todo]
    lengths = [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]] if texts else []
    n_ok = 0
    with open(out_path, "a") as f:
        for b in batches(lengths, max(budget // 3, 2048)):
            outs, _ = generate(model, tok, [texts[i] for i in b], max_new=40)
            for i, o in zip(b, outs):
                names = parse_neighbors(o, todo[i].split("|||")[0]); n_ok += len(names) == 2
                f.write(json.dumps({"id": todo[i], "raw": o, "names": names}, ensure_ascii=False) + "\n")
            f.flush()
    log(f"{short}/neigh: termine ({n_ok}/{len(todo)} avec deux entites valides dans ce passage)")


def load_neigh(path):
    neigh = {}
    if os.path.exists(path):
        for l in open(path):
            try:
                r = json.loads(l); neigh[r["id"]] = r["names"]
            except Exception:
                pass
    return neigh


def smoke_sample(cells):
    sel, seen = [], {}
    for c in cells:
        k = (c["corpus"], c["view"], c.get("type"))
        if seen.get(k, 0) < 4:
            sel.append(c); seen[k] = seen.get(k, 0) + 1
    return sel


# ---------------------------------------------------------------- verification NLI (DeBERTa-large-MNLI)
NLI_DIR = os.environ.get("P6_NLI_DIR", "")
NLI_KT = [("Mira Halvorsen was born in Quessant on 3 May 1921.", "Mira Halvorsen was born in Quessant.", 2),
          ("Mira Halvorsen was born in Quessant on 3 May 1921.", "Mira Halvorsen was born in Vartholm.", 0),
          ("The film Paper Harbour was directed by Lena Okafor.", "Paper Harbour was directed by Lena Okafor.", 2),
          ("The film Paper Harbour was directed by Lena Okafor.", "Paper Harbour was directed by Tobias Renk.", 0),
          ("Almera is a province of Ostravia. Its capital is Quessant.", "Quessant is the capital of Almera.", 2),
          ("Almera is a province of Ostravia. Its capital is Quessant.", "Vartholm is the capital of Almera.", 0)]


def load_nli():
    from nli_load import load_nli_model
    tok, model = load_nli_model(NLI_DIR); model = model.to(DEV)
    lab = {v.upper(): int(k) for k, v in model.config.id2label.items()}
    return tok, model, lab


@torch.inference_mode()
def nli_scores(tok, model, pairs):
    enc = tok([p for p, h in pairs], [h for p, h in pairs], return_tensors="pt", padding=True, truncation="only_first", max_length=512).to(DEV)
    return model(**enc).logits.float().cpu().tolist(), int(enc["input_ids"].numel())


def run_nli(cells, docs, out_path):
    tok, model, lab = load_nli()
    lg, _ = nli_scores(tok, model, [(p, h) for p, h, _ in NLI_KT])
    # implication attendue (y = 2) : la classe gagnante doit etre ENTAILMENT ; sinon : toute classe sauf ENTAILMENT (seule compte « pas d'implication » pour B5)
    ok = sum(int((max(range(3), key=lambda k: l[k]) == lab["ENTAILMENT"]) == (y == 2)) for l, (_, _, y) in zip(lg, NLI_KT))
    log(f"NLI verite connue : {ok}/{len(NLI_KT)} ; etiquettes {lab}")
    if ok < 5 and not TEST:
        raise RuntimeError("NLI : test a verite connue echoue")
    done = done_ids(out_path); todo = [c for c in cells if c["kind"] == "nli" and c["id"] not in done]
    log(f"NLI : {len(todo)} a traiter ({len(done)} deja faites)")
    t0 = time.time()
    C, N, E = lab["CONTRADICTION"], lab["NEUTRAL"], lab["ENTAILMENT"]
    with open(out_path, "a") as f:
        for k in range(0, len(todo), 64):
            b = todo[k:k + 64]
            pairs, owner = [], []
            for j, c in enumerate(b):
                for w in nli_windows(c, docs, tok):
                    pairs.append((w, c["hyp"])); owner.append(j)
            lg = []
            for q in range(0, len(pairs), 64):
                lg += nli_scores(tok, model, pairs[q:q + 64])[0]
            best = {}
            for j, l in zip(owner, lg):                      # fenetre retenue : marge d'implication maximale
                m = l[E] - max(l[C], l[N])
                if j not in best or m > best[j][0]:
                    best[j] = (m, l)
            nw = {j: owner.count(j) for j in set(owner)}
            for j, c in enumerate(b):
                l = best[j][1]
                f.write(json.dumps({"id": c["id"], "c": l[C], "n": l[N], "e": l[E], "fenetres": nw[j]}) + "\n")
            f.flush()
            if (k // 64) % 50 == 0:
                log(f"NLI : {k + len(b)}/{len(todo)} ({time.time() - t0:.0f} s)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "neigh", "smoke", "full"])
    ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", choices=["P5", "P4b"], default="P5"); ap.add_argument("--views", default="strict,base,ren,wang,probe,opin")
    ap.add_argument("--data", default=os.path.join(HERE, "data")); ap.add_argument("--neigh_dir", default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(0)
    docs, cells = load_data(a.data, a.corpus)
    VIEWS = set(a.views.split(","))
    neigh_dir = a.neigh_dir or a.out
    rc = 0
    if a.mode == "nli":
        run_nli(cells, docs, os.path.join(a.out, "nli.jsonl")); sys.exit(0)
    for short in a.models.split(","):
        log(f"=== {short} ({a.mode}) sur {DEV} ===")
        tok, model, path = load(short)
        nparam = sum(p.numel() for p in model.parameters())
        budget = int(os.environ.get("P6_BUDGET", 16000 if nparam > 2e10 else (24000 if nparam > 3e9 else 48000)))
        meta = dict(model=short, path=path, n_param=nparam, device=DEV, dtype=str(next(model.parameters()).dtype), budget=budget,
                    torch=torch.__version__, mode=a.mode, corpus=a.corpus, views=sorted(VIEWS))
        if a.mode == "check":
            rc |= 0 if known_truth(short, tok, model, a.out) else 1
        elif a.mode == "neigh":
            run_neigh(short, tok, model, cells, os.path.join(a.out, f"neigh_{short}.jsonl"), budget)
        else:
            neigh = {}
            if "wang" in VIEWS:
                neigh_path = os.path.join(neigh_dir, f"neigh_{short}.jsonl")
                if not os.path.exists(neigh_path):
                    raise RuntimeError(f"entites similaires absentes : {neigh_path} (lancer d'abord le mode neigh)")
                neigh = load_neigh(neigh_path)
                meta["neigh_entites"] = len(neigh); meta["neigh_deux_valides"] = sum(len(v) == 2 for v in neigh.values())
            votes = [c for c in cells if c["kind"] == "vote" and c["view"] in VIEWS and (c["view"] != "wang" or "wang" in c)]
            fn = f"votesP6_{a.corpus}_{short}.jsonl"
            jobs = [("vote", votes if a.mode == "full" else smoke_sample(votes), fn)]
            for kind, cl, fn in jobs:
                m = run(short, tok, model, cl, docs, neigh, os.path.join(a.out, fn), budget, kind)
                meta[kind + ("_" + fn)] = m
                if a.mode == "smoke" and m["tok_per_s"] > 0:
                    full = votes
                    tot = 0
                    for k in range(0, len(full), 4000):
                        tot += sum(len(x) for x in tok([chat(tok, render5(c, docs, neigh))[0] for c in full[k:k + 4000]],
                                                       add_special_tokens=False)["input_ids"])
                    est = tot / m["tok_per_s"] / 60 * (1.15 if kind == "vote" else 1.0)
                    meta[f"estimation_{kind}_min"] = est
                    log(f"{short}/{kind}: debit {m['tok_per_s']:.0f} jetons/s ; {tot} jetons ; duree estimee {est:.0f} min")
        json.dump(meta, open(os.path.join(a.out, f"meta_{short}_{a.mode}_{a.corpus}.json"), "w"), indent=1, ensure_ascii=False)
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()
    sys.exit(rc)


if __name__ == "__main__":
    main()
