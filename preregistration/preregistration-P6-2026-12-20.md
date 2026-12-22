# Préenregistrement P6 : passage à l'échelle et références de fidélité au contexte (2026-12-20)

**Statut.** Ce document est rédigé et figé avant tout vote des modèles de 32B et avant tout vote sous l'invite d'opinion. `run_p6.sh` inscrit l'empreinte de ce fichier, des données, du code, des votes antérieurs et des poids de 32B dans `results/PROTOCOL.sha256` avant le premier calcul GPU.

**Analyses non faites avant le gel.** Les références CAD et AdaCAD n'ont pas été calculées sur les votes existants des petits modèles avant ce gel, bien qu'elles en dépendent entièrement. Les tests du pipeline ont utilisé des votes synthétiques.

## 1. Objet

Répondre aux deux critiques jugées les plus lourdes lors de la relecture sévère interne (journal D83) :

1. **« Seulement de petits modèles. »** Ajouter Qwen2.5-32B-Instruct (Q32) et OLMo-2-0325-32B-Instruct (O32), de mêmes familles que Q7/Q1.5 et O7. AI2 présente O32 comme le premier modèle entièrement ouvert dépassant GPT-3.5-Turbo et GPT-4o mini.
2. **« Références de fidélité au contexte absentes. »** Ajouter :
   - le décodage sensible au contexte (CAD ; Shi et al., NAACL 2024) ;
   - sa variante adaptative AdaCAD ;
   - l'invite d'opinion avec instruction (Zhou et al., 2023).

## 2. Données (inchangées, figées)

| Corpus | Rôle | Fichiers et empreintes |
|---|---|---|
| P5 (DWIE) | principal | `cellsP5.jsonl` 343be531…, `docsP5.json` (15 424 items) |
| P4-b (Re-DocRED neuf) | réplication | `cellsB.jsonl` 4f68a5f4…, `docsR4.json` 2ca7cb31… (19 988 items) |

- **Cellules d'opinion.** Une par item, copie de la cellule stricte avec l'invite d'opinion :
  - P5 : `cellsP6_opin.jsonl` 95a189af… ;
  - P4-b : 5c5de339….
- **Votes antérieurs des petits modèles.** Ils sont relus en lecture seule et vérifiés par empreinte (`PRIOR.sha256`) : votes P5 et P4-b de Q7, O7 et Q1.5, et NLI des deux corpus.
- **P4-b sert de réplication, pas de critère principal.** Ses items ont servi aux analyses exploratoires qui ont conduit à la révision de la méthode (D79).

## 3. Extracteurs, vues, références

- **Extracteurs.** Q7, O7, Q1.5 (déjà mesurés), Q32, O32 (nouveaux). Poids en bf16, un modèle de 32B par GPU A800. Les empreintes des poids de 32B sont enregistrées avant le calcul.
- **Vues mesurées dans P6.**

  | Modèles | P5 | P4-b |
  |---|---|---|
  | Q32, O32 | strict, base, ren, wang (fidèle), sonde, opinion | strict, base, ren, sonde, opinion |
  | Q7, O7, Q1.5 | opinion seulement | opinion seulement |

  Les autres vues des petits modèles proviennent de P5 et de P4-b. La vue wang de P4-b (voisins tirés du corpus, version non fidèle) est exclue de l'analyse P6.
- **Invite d'opinion.** Gabarit exact de P2-a (« Instruction… Bob said, “…” Q: In Bob's opinion… »).
- **CAD.** Marge (1 + α)·m(avec document) − α·m(sans document), avec α = 1, la valeur des auteurs pour les conflits de connaissances. Écart déclaré : la distribution « sans document » est celle de la sonde (même énoncé, invite sans document), faute d'une invite stricte sans document qui ait un sens.
- **AdaCAD.** Même formule, avec α égal à la divergence de Jensen-Shannon (base 2) entre les lois oui/non avec et sans document.
- **Règle de vote de ces références.** CAD, AdaCAD et l'opinion votent par majorité sur les extracteurs.

## 4. Hypothèses et seuils

### Phénomène et invariance

Mêmes seuils que P4-b et P5 :

- **Réplication (par modèle, vue stricte).**
  - HL : blanchiment C4 − C2 ≥ 0,05, avec borne inférieure de l'IC à 95 % > 0.
  - HS : suppression C1 − C3 ≥ 0,10, avec borne inférieure de l'IC > 0.
- **Invariance (par modèle, vue renommée).** |C1 − C3| ≤ 0,03 ; C4 − C2 ≤ 0,05 ; C4 − C2 ≤ 0,10 × le blanchiment strict.

« Phénomène à l'échelle 32B » signifie : HL et HS tenus pour Q32 et pour O32. C'est rapporté sans effet sur la décision de fusion. Une atténuation avec la taille serait un résultat à rapporter, pas un échec.

### Fusion

Critère principal sur P5, BA sur H5 (C1, C3 contre C5), moitié évaluation, avec les cinq extracteurs.

- **Méthode.** Celle de P5 : M\* entraîné sur l'audit seul de 200 items C1, C3, C5 de la moitié calibration (graine 20261223). Régression logistique L2 (C = 0,3), poids de classes équilibrés, filtre lexical appliqué à toutes les règles.
- **Familles de références.**
  - Sans étiquette : B1 majorité strict, B2 majorité base, B3 Dawid-Skene, B4 Wang (P5 seulement), B6 majorité renommée, B10 CAD, B11 AdaCAD, B12 opinion.
  - Calibrage sans vue renommée : B7 (strict + base), B8 (+ sonde), B13 (+ sonde + opinion).
  - Vérificateur externe : B5 NLI, B9 NLI calibré.

| Critère | Comparaison | Seuil sur l'écart estimé | Condition sur l'IC |
|---|---|---|---|
| SF1 | M\* − meilleure règle sans étiquette | ≥ 0,02 | borne inférieure > 0 |
| SF2 | M\* − meilleur calibrage sans vue renommée | ≥ 0,01 | borne inférieure > 0 |
| SF3 | M\* − meilleur vérificateur NLI | > 0 | borne inférieure > 0 |
| COMB (secondaire) | M\*+NLI − max(M\*, meilleur NLI) | > 0 | borne inférieure > 0 |

Les seuils sont ceux de P5, inchangés.

### Décision (codée dans `p6_analyze.py`)

- **A** : SF1, SF2 et SF3 tenus sur P5.
- **A2** : SF1 et SF2 tenus, SF3 non tenu mais COMB tenu.
- **B** : SF1 tenu, SF2 non tenu → l'apport du renommage ne se confirme pas à l'échelle.
- **C** : sinon.

La réplication sur P4-b (mêmes critères) est rapportée à part.

## 5. Analyses secondaires (sans effet sur la décision)

- (i) Fusion avec les seuls extracteurs de 32B.
- (ii) BA sur les items naturels seuls (C1 contre C5).
- (iii) Base de faits construite de bout en bout, au niveau des triplets, sur la moitié évaluation : précision, rappel et F1. Un triplet est accepté s'il l'est dans au moins un document. Deux variantes : corpus naturel (C1, C5) et corpus mis à jour (C3, C5).
- (iv) Robustesse : 20 tirages d'audit × n ∈ {50, 100, 200, 500}.
- (v) Partage par document (10 partages).
- (vi) Dose-réponse par quintile de croyance.
- (vii) Statistiques de génération des entités de Wang par les modèles de 32B.
