# Préenregistrement P4-b : confirmation sur données neuves (2026-12-20)

Statut : rédigé et figé avant tout vote de P4-b. Le script `run_p4b.sh` inscrit l'empreinte SHA-256 de ce fichier, des données et du code dans `results/PROTOCOL.sha256` avant le premier calcul GPU. Les seuils ci-dessous viennent du développement (P4-a, journal D71-D73) et ne seront pas modifiés après les données.

## 1. Objet

Confirmer sur des documents jamais utilisés :
1. le phénomène (blanchiment et suppression sous l'invite stricte) ;
2. l'invariance de la vue renommée (V3 de P4-a) ;
3. que le calibrage contrefactuel avec un petit audit (M\*) bat :
   - les règles de fusion sans étiquette sur les extracteurs LLM ;
   - le même calibrage privé de la vue renommée ;
   - un vérificateur externe d'implication textuelle (NLI).

## 2. Données

- **Documents.** 1 146 documents de Re-DocRED (train, dev et test révisés) jamais vus. Sont exclus les 2 756 documents de P2 à P4-a et les grappes de faits correspondant aux faits C1/C6 de P2. Graine 20261221 (`build_p4b_cells.py`).
- **Items.** 19 988 items, répartis ainsi :

  | Type | Items |
  |---|---|
  | C1 | 4 027 |
  | C2 | 4 027 |
  | C3 | 4 027 |
  | C4 | 4 027 |
  | C5 | 3 533 |
  | C6 | 347 |

  Ils couvrent 93 relations. 51 cellules sont exclues avant toute donnée (46 non renommables, 3 sommets introuvables, 2 chevauchements).
- **Empreintes.**
  - `cellsB.jsonl` : 4f68a5f4…2a5b
  - `docsR4.json` : 2ca7cb31…43f4d5
  - La construction est déterministe : contrôlée avec deux `PYTHONHASHSEED` différents.
- **DynamicQA retiré (journal D75).** Ses contextes n'expriment souvent pas la relation interrogée, si bien que l'étiquette « énoncé » n'est pas fiable.

## 3. Extracteurs, vues et vérificateur

- **Extracteurs.** Q7 (Qwen2.5-7B-Instruct), O7 (OLMo-2-1124-7B-Instruct), Q1.5 (Qwen2.5-1.5B-Instruct).
- **Règle de vote.** Logit « Yes » > logit « No » au premier jeton, tête de sortie en float32.
- **Vues par item :**
  - strict et base : document d'origine, avec la substitution de C3/C4, et invites de P2 ;
  - ren : toutes les entités annotées renommées, invite stricte ;
  - wang : intervention de Wang et al. 2023, invite stricte ;
  - sonde : une par énoncé distinct, sans document.
- **Écart déclaré pour la vue wang.** Les deux entités voisines de même type sont tirées du corpus, alors que Wang et al. les font générer par le LLM.
- **Vérificateur NLI (DeBERTa-large-MNLI).**
  - Prémisse : titre et document, tronquée à 512 jetons (prémisse seule).
  - Hypothèse : une phrase déclarative par relation (`nli_templates.py`), dans l'esprit de Sainz et al., EMNLP 2021 (vérifié au niveau de la notice et du résumé).
  - Le modèle est chargé en float32 par un dépickleur restreint (trois classes autorisées, vérifiées sur le fichier).
  - Test à vérité connue : au moins 5 paires sur 6.

## 4. Hypothèses principales et seuils

**Réplication (par modèle, vue stricte).**
- HL : blanchiment C4 − C2 ≥ 0,05, avec borne inférieure de l'IC à 95 % > 0.
- HS : suppression C1 − C3 ≥ 0,10, avec borne inférieure de l'IC > 0.
- Le phénomène est répliqué si HL et HS tiennent chacun pour au moins 2 modèles sur 3.

**Invariance (par modèle, vue renommée).** Trois conditions :
- |C1 − C3| ≤ 0,03 ;
- C4 − C2 ≤ 0,05 ;
- C4 − C2 ≤ 0,10 × le blanchiment strict du même modèle.

L'invariance est confirmée pour au moins 2 modèles sur 3. Valeurs de développement (P4-a, V3), qui fondent ces seuils :

| Modèle | C4 − C2 [IC] | Blanchiment strict | C1 − C3 |
|---|---|---|---|
| Q7 | +0,001 [−0,000 ; 0,002] | 0,093 | 0,007 |
| O7 | +0,023 [0,017 ; 0,030] | 0,442 | 0,009 |
| Q1.5 | +0,020 [0,013 ; 0,026] | 0,364 | 0,003 |

**Fusion.**
- Partage 50/50 par fait (md5(fait + "|split")).
- Audit : 200 items lexicalement compatibles tirés de la moitié calibration, plus les négatifs construits C2/C4 de cette moitié.
- Calibreur : régression logistique L2 (C = 0,3), poids de classes équilibrés.
- Filtre lexical appliqué à toutes les règles.
- Critère : exactitude équilibrée (BA) sur l'autre moitié.
- Intervalles par bootstrap par fait (2 000 tirages).

Règles comparées :

| Code | Règle |
|---|---|
| M\* | calibrage sur les marges strict, base, sonde et renommée des 3 modèles |
| B1 | majorité strict |
| B2 | majorité base |
| B3 | Dawid-Skene strict + base |
| B4 | majorité Wang |
| B5 | NLI brut (implication > max(contradiction, neutre)) |
| B6 | majorité renommée |
| B7 | calibrage strict + base, même audit |
| B8 | calibrage strict + base + sonde, même audit |
| B9 | NLI calibré, même audit |
| M\*+NLI | combinaison (secondaire) |

Critères de décision :

| Critère | Comparaison | Seuil sur l'écart estimé | Condition sur l'IC |
|---|---|---|---|
| SF1 | M\* − meilleure de B1, B2, B3, B4, B6 | ≥ 0,05 | borne inférieure > 0 |
| SF2 | M\* − meilleure de B7, B8 | ≥ 0,02 | borne inférieure > 0 |
| SF3 | M\* − meilleure de B5, B9 | > 0 | borne inférieure > 0 |
| COMB (secondaire, sert seulement au verdict A2) | M\*+NLI − max(M\*, meilleur NLI) | > 0 | borne inférieure > 0 |

## 5. Décision (codée dans `p4b_analyze.py`)

- **A** : phénomène répliqué, et SF1, SF2 et SF3 tenus → méthode confirmée ; rédaction.
  - Si le NLI est absent du serveur : « A sous réserve » ; le NLI est à lancer avant la rédaction.
- **A2** : phénomène répliqué, SF1 et SF2 tenus, SF3 non tenu mais COMB tenu → la méthode devient la fusion calibrée contrefactuelle incluant le vérificateur externe.
- **B** : phénomène répliqué, SF1 tenu, SF2 non tenu → méthode = calibrage avec sonde ; le renommage est présenté comme instrument de mesure.
- **C** : tout autre cas → discussion au journal avant toute rédaction.

L'invariance est rapportée, mais n'entre pas dans le verdict de la fusion.

## 6. Analyses secondaires (sans effet sur la décision)

- Dose-réponse : oui(C4) par quintile de croyance (sonde), strict contre renommé.
- Robustesse : 20 partages × taille d'audit n ∈ {50, 100, 200, 500, 1000}, pour SF1, SF2 et SF3.
- Condition de chevauchement de T1 : oui(C6) ≥ oui(C3), par vue et par modèle.
- Taux par type, pour chaque règle.

## 7. Changements avant données par rapport au brouillon de P4-b

Tous ces changements sont antérieurs à tout vote P4-b. Le test semi-synthétique a recopié des marges de développement et utilisé un NLI factice : il ne porte aucune information sur les résultats de P4-b.

1. **INV_L passé de 0,02 à 0,05, avec un critère relatif ajouté.** Avec 0,02, le seuil échouait déjà sur les données de développement d'O7 (0,023). C'était un seuil mal posé, pas un résultat.
2. **B5 (NLI) sorti de SF1 et évalué par SF3, avec B9 et COMB.** Un vérificateur externe entraîné à l'implication est une autre classe de référence que la fusion d'extracteurs LLM. Il exige sa propre comparaison et sa version calibrée sur le même audit, par équité.
3. **Hypothèses NLI réécrites par relation**, au lieu d'un gabarit générique. Une hypothèse peu naturelle aurait handicapé la référence.
4. **Ordre de remplacement des titres rendu total** (`title_ren`). Il dépendait de `PYTHONHASHSEED` pour 201 titres de la vue renommée.
   - Les données de P4-a, figées en un seul processus, restent celles qui ont été analysées.
   - Une reconstruction de P4-a pourrait différer sur des titres de même longueur.
