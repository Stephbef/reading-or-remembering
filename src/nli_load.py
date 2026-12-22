"""Chargement du verificateur NLI (DeBERTa-large-MNLI) sans executer de code arbitraire.

Le fichier pytorch_model.bin distribue est au format pickle ancien de torch (verifie : en-tete 0x80 0x02, trois
references globales seulement : collections.OrderedDict, torch._utils._rebuild_tensor_v2, torch.FloatStorage).
torch >= 2.6 refuse weights_only=True sur ce format, et weights_only=False executerait tout code present dans le
fichier. On passe donc a torch.load un module pickle dont le depickleur n'accepte que ces classes ; toute autre
reference arrete le chargement. Rien n'est ecrit sur disque."""
import os, pickle, types
import torch

ALLOWED = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch", "FloatStorage"),
           ("torch", "HalfStorage"), ("torch", "BFloat16Storage"), ("torch", "LongStorage"), ("torch", "IntStorage")}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"reference interdite dans le checkpoint : {module}.{name}")
        return super().find_class(module, name)


restricted_pickle = types.ModuleType("restricted_pickle")
restricted_pickle.Unpickler = _RestrictedUnpickler
restricted_pickle.load = lambda f, **kw: _RestrictedUnpickler(f, **kw).load()


def load_nli_model(d):
    """(tokenizer, modele en mode evaluation) depuis le dossier d (config.json, vocab.json, merges.txt, poids)."""
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(d, local_files_only=True)
    cfg = AutoConfig.from_pretrained(d, local_files_only=True)
    model = AutoModelForSequenceClassification.from_config(cfg)
    st = os.path.join(d, "model.safetensors")
    if os.path.exists(st):
        from safetensors.torch import load_file
        sd = load_file(st)
    else:
        sd = torch.load(os.path.join(d, "pytorch_model.bin"), map_location="cpu", weights_only=False, pickle_module=restricted_pickle)
    extra = {k: v for k, v in sd.items() if not torch.is_tensor(v)}      # le point de controle d'origine porte aussi une entree 'config' (dict de configuration Microsoft)
    if set(extra) - {"config"} or not isinstance(extra.get("config", {}), dict):
        raise RuntimeError(f"NLI : entrees non tensorielles inattendues {sorted(extra)[:8]}")
    sd = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    res = model.load_state_dict(sd, strict=False)
    missing = [k for k in res.missing_keys if not k.endswith("position_ids")]
    if missing or res.unexpected_keys:
        raise RuntimeError(f"NLI : cles manquantes {missing[:8]} ; inattendues {list(res.unexpected_keys)[:8]}")
    return tok, model.eval()
