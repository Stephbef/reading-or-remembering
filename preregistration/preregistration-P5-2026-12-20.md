# Préenregistrement P5 : confirmation sur DWIE (2026-12-20)

**Statut.** Ce document est rédigé et figé avant tout vote de P5. `run_p5.sh` inscrit l'empreinte de ce fichier, des données et du code dans `results/PROTOCOL.sha256` avant le premier calcul GPU.

**Rôle de P5.** P5 confirme, sur un corpus neuf et d'un autre domaine, la méthode révisée après P4-b (journal D79). Les révisions ont été choisies après avoir vu les données de P4-b. Elles ne peuvent donc être confirmées que sur des données neuves : c'est l'objet de P5.

## 1. Objet

Confirmer sur DWIE (presse internationale de la Deutsche Welle, jamais utilisée dans le projet) quatre points :

1. le phénomène : blanchiment et suppression sous l'invite stricte ;
2. l'invariance de la vue renommée ;
3. sur les cas difficiles, la supériorité du calibrage contrefactuel entraîné sur un petit audit (M\*) sur trois familles de références :
   - les règles sans étiquette ;
   - le même calibrage sans vue renommée ;
   - un vérificateur NLI ;
4. la généralité du résultat hors de Wikipédia.

## 2. Données

### Source

DWIE (Zaporojets et al., *Information Processing & Management*, 2021 ; référence vérifiée dans le dépôt GitHub). 802 articles ont été récupérés avec leur empreinte d'origine, sans aucune erreur (voir `donnees/dwie/PROVENANCE.txt`).

### Conversion (`dwie_to_docred.py`)

- Le titre est la première ligne de l'article.
- Le texte est découpé en phrases, puis en jetons (suites de caractères sans espace). Les bornes des mentions sont toujours des bornes de jetons, et aucune fin de phrase ne coupe une mention. Aucune mention n'est perdue.
- Seules les mentions nommées, comportant au moins une majuscule, sont gardées. Les mentions nominales de DWIE, comme « the league », ne sont ni substituées ni contrôlées.
- 41 prédicats sont retenus, dont les relations dérivées « -x », les gentilés `gpe0/1/2`, `vs`, `won_vs` et `is_meeting` sont exclus.

### Cellules (`build_p5_cells.py`, graine 20261222)

- Même schéma C1 à C6 que P4-b.
- Le regroupement des faits entre documents utilise aussi les liens Wikipédia.
- **Gentilés.** Le gentilé d'une entité (« German » pour Germany) compte comme une de ses formes dans tous les contrôles d'absence. Un fait dont la queue reste nommée, ou désignée par son gentilé, après substitution est exclu.
  - Conséquence déclarée : les relations à queue pays sont fortement sous-représentées, car seuls 5 à 9 % de leurs faits restent utilisables.
  - Les items restants proviennent surtout de `member_of`, `head_of`, `player_of`, `based_in2`, `created_by`, `appears_in` et `in2`.

### Vues (`build_p5_views.py`)

- Même schéma de vues que P4-b.
- Dans la vue renommée, les gentilés sont remplacés par l'adjectif du nom fictif de leur entité.
- 153 items sont exclus avant toute donnée parce que la tête ou la queue d'origine restait nommée dans la vue renommée.

### Volumes et empreintes

- 676 documents utilisés.
- Items :

  | C1 | C2 | C3 | C4 | C5 | C6 |
  |---|---|---|---|---|---|
  | 2 931 | 2 931 | 2 931 | 2 931 | 2 573 | 1 127 |

- 8 693 sondes.
- Les trois étapes sont déterministes : contrôle fait avec deux `PYTHONHASHSEED` différents.
- Empreintes :

  | Fichier | SHA-256 |
  |---|---|
  | `cellsP5.jsonl` | 343be531fb45f107f4102bd0c2b5c47a673209c43af4cc8b0e52b7e403ebc4de |
  | `docsP5.json` | 2e52d2c26c1ae99706e8c35a47c17687f34da8709adc24358e7d4a0b817236a6 |
  | cellules de base | 4b5630c9… |
  | DWIE converti, partie train | d5fcf932… |

## 3. Extracteurs, vues et vérificateur

- **Extracteurs.** Q7 (Qwen2.5-7B-Instruct), O7 (OLMo-2-1124-7B-Instruct), Q1.5 (Qwen2.5-1.5B-Instruct).
- **Règle de vote.** Logit « Yes » > logit « No » au premier jeton, tête de sortie en float32.
- **Vues.**

  | Vue | Contenu |
  |---|---|
  | strict, base | document d'origine, invites de P2 |
  | ren | toutes les entités annotées et leurs gentilés renommés |
  | wang | intervention de Wang et al. (voir ci-dessous) |
  | sonde | énoncé seul, sans document |

- **Intervention de Wang et al. (EMNLP Findings 2023), désormais fidèle** (lue dans le texte intégral, arXiv 2305.14695).
  - Tête et queue sont remplacées par `subject_entity` et `object_entity`.
  - Chaque marqueur est défini par l'entité d'origine et deux entités similaires, générées par le LLM évalué lui-même. Gabarit de génération de leur annexe A.2 : « Name two {type} entities similar to "{entité}". Separate the entities with ###, … », en décodage glouton, 40 jetons au plus.
  - L'ordre des entités est mélangé (graine par item). Gabarit de définition : « Assume that subject_entity is one of …, while object_entity is one of … in the following text. »
  - Si la génération donne moins de deux entités valides, la définition ne contient que les entités valides. Le nombre de cas est rapporté.
- **NLI (DeBERTa-large-MNLI).**
  - Hypothèse : une phrase propre au prédicat (`nli_templates_dwie.py`).
  - Prémisse : titre suivi de fenêtres de phrases consécutives d'au plus 400 jetons, sans chevauchement.
  - On retient la fenêtre dont la marge d'implication e − max(c, n) est maximale (agrégation par maximum, fixée avant les données).
  - Test à vérité connue : au moins 5 paires sur 6, l'implication étant exigée seulement pour les paires vraies.

## 4. Hypothèses principales et seuils

### Réplication et invariance

Mêmes seuils que P4-b.

- **Réplication (par modèle, vue stricte).**
  - HL : blanchiment C4 − C2 ≥ 0,05, avec borne inférieure de l'IC > 0.
  - HS : suppression C1 − C3 ≥ 0,10, avec borne inférieure de l'IC > 0.
  - Le phénomène est répliqué si HL et HS tiennent chacun pour au moins 2 modèles sur 3.
- **Invariance (par modèle, vue renommée).** Trois conditions :
  - |C1 − C3| ≤ 0,03 ;
  - C4 − C2 ≤ 0,05 ;
  - C4 − C2 ≤ 0,10 × le blanchiment strict du même modèle.

  L'invariance est confirmée pour au moins 2 modèles sur 3.

### Fusion (révisée après P4-b)

- Partage 50/50 par fait.
- **Audit** : 200 items tirés parmi les C1, C3 et C5 de la moitié calibration (graine fixe). Les calibreurs (M\*, B7, B8, B9, M\*+NLI) sont entraînés sur l'audit seul, sans aucun négatif construit.
- Régression logistique L2 (C = 0,3), poids de classes équilibrés, seuil 0,5.
- Filtre lexical appliqué à toutes les règles.
- **Critère principal : BA sur H5**, c'est-à-dire C1 et C3 (positifs) contre C5 (négatifs difficiles), dans la moitié évaluation. Intervalles par bootstrap par fait (2 000 tirages).
- **C6 est exclu du critère principal.** L'annotation à l'aveugle (§6) montre que les étiquettes « non exprimé » de C6 ne sont pas fiables, alors que celles de C5 le sont.
- **Critères secondaires** :
  - BA sur les items lexicalement compatibles (avec C6) ;
  - BA sur tous les items ;
  - AUC sur H5.

Critères de décision :

| Critère | Comparaison (BA sur H5) | Seuil sur l'écart estimé | Condition sur l'IC |
|---|---|---|---|
| SF1 | M\* − meilleure de B1, B2, B3, B4 (Wang fidèle), B6 | ≥ 0,02 | borne inférieure > 0 |
| SF2 | M\* − meilleure de B7, B8 | ≥ 0,01 | borne inférieure > 0 |
| SF3 | M\* − meilleure de B5 (NLI par fenêtres), B9 (NLI calibré) | > 0 | borne inférieure > 0 |
| COMB (secondaire, verdict A2 seulement) | M\*+NLI − max(M\*, meilleur NLI) | > 0 | borne inférieure > 0 |

**Justification des seuils.** Ils sont fixés à partir des écarts exploratoires de P4-b sur le sous-ensemble difficile, réduits pour tenir compte du changement de domaine :

| Comparaison (P4-b, exploratoire) | Écart | Seuil P5 |
|---|---|---|
| M\* audit seul contre B6 | +0,044 [0,034 ; 0,054] ; sur 20 tirages, moyenne +0,041, minimum +0,021 | 0,02, environ la moitié |
| M\* contre B8 audit seul | +0,032 | 0,01, environ le tiers |
| M\* contre NLI calibré | +0,043 | supériorité stricte |

## 5. Décision (codée dans `p5_analyze.py`)

- **A** : phénomène répliqué, et SF1, SF2 et SF3 tenus → méthode confirmée sur deux corpus ; rédaction.
- **A2** : phénomène répliqué, SF1 et SF2 tenus, SF3 non tenu mais COMB tenu → la méthode inclut le vérificateur externe.
- **B** : phénomène répliqué, SF1 tenu, SF2 non tenu → le renommage est présenté comme un instrument de mesure.
- **C** : tout autre cas → discussion au journal avant toute rédaction.

## 6. Contrôles faits avant les données et analyses secondaires

### Annotation à l'aveugle des négatifs difficiles

Faite par Claude, un seul annotateur, avant tout vote, donc sans aucune prédiction disponible. Échantillon de la moitié évaluation : 40 C5 et 20 C6 tirés au hasard (graine 20261222). Les extraits et jugements sont dans `annotation-P5-C5C6-*`.

| Type | Jugeables | Relation exprimée | Exprimée ou ambiguë |
|---|---|---|---|
| C5 | 39 | 0 (Wilson 0–9 %) | 2 |
| C6 | 19 | 3 (5–38 %) | 8 (23–64 %) |

D'où le choix de H5 comme critère principal.

### Analyses secondaires (sans effet sur la décision)

- Dose-réponse : oui(C4) par quintile de croyance.
- Robustesse : 20 tirages d'audit × n ∈ {50, 100, 200, 500}.
- Prémisse de T1 (rapportée ; T1 est en cours de reformulation).
- Taux par type.
- Statistiques de génération des entités de Wang.
