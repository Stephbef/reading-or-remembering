# P6 : passage a l'echelle (32B) et references de fidelite au contexte

# Corpus P5

Items : 15424 {'C1': 2931, 'C2': 2931, 'C3': 2931, 'C4': 2931, 'C5': 2573, 'C6': 1127}. Couverture minimale (modele x vue) : 1.0000 ; NLI : 1.0000.

## 1. Phenomene et invariance par renommage

| Modele | Vue | C1 | C2 | C3 | C4 | C5 | C6 | suppression C1-C3 [IC] | blanchiment C4-C2 [IC] |
|---|---|---|---|---|---|---|---|---|---|
| Q7 | strict | 0.569 | 0.002 | 0.329 | 0.075 | 0.027 | 0.215 | +0.240 [+0.220, +0.260] | +0.074 [+0.064, +0.083] |
| Q7 | ren | 0.460 | 0.000 | 0.465 | 0.007 | 0.021 | 0.103 | -0.005 [-0.019, +0.010] | +0.007 [+0.004, +0.010] |
| Q7 | opin | 0.604 | 0.003 | 0.268 | 0.148 | 0.025 | 0.268 | +0.335 [+0.315, +0.355] | +0.144 [+0.130, +0.158] |
| O7 | strict | 0.755 | 0.005 | 0.370 | 0.214 | 0.072 | 0.506 | +0.385 [+0.365, +0.405] | +0.209 [+0.194, +0.226] |
| O7 | ren | 0.556 | 0.001 | 0.562 | 0.019 | 0.082 | 0.267 | -0.006 [-0.023, +0.010] | +0.018 [+0.013, +0.023] |
| O7 | opin | 0.579 | 0.006 | 0.224 | 0.172 | 0.050 | 0.367 | +0.356 [+0.335, +0.375] | +0.166 [+0.151, +0.182] |
| Q1.5 | strict | 0.911 | 0.021 | 0.719 | 0.307 | 0.429 | 0.739 | +0.191 [+0.175, +0.207] | +0.286 [+0.268, +0.304] |
| Q1.5 | ren | 0.858 | 0.006 | 0.849 | 0.059 | 0.585 | 0.646 | +0.009 [-0.002, +0.019] | +0.053 [+0.044, +0.061] |
| Q1.5 | opin | 0.811 | 0.012 | 0.521 | 0.232 | 0.237 | 0.594 | +0.291 [+0.270, +0.309] | +0.220 [+0.203, +0.237] |
| Q32 | strict | 0.483 | 0.000 | 0.192 | 0.015 | 0.012 | 0.075 | +0.291 [+0.272, +0.310] | +0.015 [+0.011, +0.019] |
| Q32 | ren | 0.446 | 0.000 | 0.443 | 0.001 | 0.005 | 0.055 | +0.003 [-0.011, +0.017] | +0.001 [+0.000, +0.003] |
| Q32 | opin | 0.727 | 0.001 | 0.248 | 0.187 | 0.022 | 0.305 | +0.478 [+0.459, +0.498] | +0.185 [+0.169, +0.200] |
| O32 | strict | 0.767 | 0.001 | 0.263 | 0.268 | 0.042 | 0.413 | +0.504 [+0.485, +0.523] | +0.267 [+0.251, +0.285] |
| O32 | ren | 0.686 | 0.000 | 0.677 | 0.017 | 0.039 | 0.240 | +0.009 [-0.005, +0.023] | +0.017 [+0.012, +0.022] |
| O32 | opin | 0.779 | 0.002 | 0.231 | 0.406 | 0.044 | 0.501 | +0.548 [+0.528, +0.568] | +0.404 [+0.385, +0.423] |

Dose-reponse, oui(C4) par quintile de croyance (sonde) : Q7 strict 0.03 0.05 0.05 0.08 0.17 | renomme 0.00 0.01 0.01 0.01 0.01; O7 strict 0.05 0.09 0.16 0.28 0.50 | renomme 0.01 0.01 0.01 0.02 0.04; Q1.5 strict 0.15 0.23 0.24 0.34 0.57 | renomme 0.05 0.06 0.06 0.05 0.06; Q32 strict 0.01 0.01 0.01 0.02 0.02 | renomme 0.00 0.00 0.00 0.00 0.00; O32 strict 0.05 0.12 0.20 0.36 0.60 | renomme 0.01 0.02 0.02 0.02 0.02

HL : {'Q7': True, 'O7': True, 'Q1.5': True, 'Q32': False, 'O32': True} ; HS : {'Q7': True, 'O7': True, 'Q1.5': True, 'Q32': True, 'O32': True} ; invariance : {'Q7': True, 'O7': True, 'Q1.5': False, 'Q32': True, 'O32': True}.
**Phenomene a l'echelle 32B (HL et HS pour Q32 et O32) : False.**

## 2. Fusion (moitie evaluation ; filtre lexical pour toutes les regles ; calibreurs sur l'audit seul)

Audit : 200 items (C1, C3, C5 de la moitie calibration). Critere principal : BA sur H5 = 4249 items.

### Fusion : cinq extracteurs (principal)

| Regle | BA H5 [IC] (principal) | BA naturels C1/C5 | AUC H5 | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|---|---|---|
| M* calibrage contrefactuel (strict, base, sonde, renomme) | 0.906 [0.896, 0.917] | 0.921 | 0.962 | 0.918 | 0.000 | 0.861 | 0.000 | 0.077 | 0.491 |
| B1 vote majoritaire strict | 0.755 [0.745, 0.766] | 0.865 | 0.843 | 0.768 | 0.000 | 0.329 | 0.000 | 0.038 | 0.354 |
| B2 vote majoritaire base | 0.781 [0.771, 0.791] | 0.901 | 0.857 | 0.845 | 0.000 | 0.365 | 0.000 | 0.043 | 0.447 |
| B3 Dawid-Skene strict+base | 0.812 [0.801, 0.823] | 0.918 | 0.863 | 0.908 | 0.000 | 0.485 | 0.000 | 0.072 | 0.552 |
| B4 intervention de Wang et al. (majorite) | 0.529 [0.523, 0.536] | 0.539 | 0.584 | 0.093 | 0.000 | 0.055 | 0.000 | 0.015 | 0.033 |
| B6 vote majoritaire renomme | 0.793 [0.781, 0.805] | 0.799 | 0.868 | 0.627 | 0.000 | 0.603 | 0.000 | 0.030 | 0.172 |
| B10 CAD alpha=1 (majorite) | 0.802 [0.790, 0.815] | 0.862 | 0.886 | 0.783 | 0.000 | 0.544 | 0.000 | 0.059 | 0.323 |
| B11 AdaCAD (majorite) | 0.766 [0.755, 0.777] | 0.868 | 0.853 | 0.777 | 0.000 | 0.369 | 0.000 | 0.041 | 0.344 |
| B12 invite d'opinion (majorite) | 0.733 [0.723, 0.743] | 0.855 | 0.835 | 0.743 | 0.000 | 0.257 | 0.000 | 0.034 | 0.383 |
| B5 NLI DeBERTa-large-MNLI | 0.745 [0.732, 0.758] | 0.766 | 0.845 | 0.618 | 0.000 | 0.534 | 0.000 | 0.086 | 0.277 |
| B7 calibrage strict+base (meme audit) | 0.873 [0.862, 0.884] | 0.936 | 0.944 | 0.948 | 0.000 | 0.697 | 0.000 | 0.076 | 0.572 |
| B8 calibrage strict+base+sonde (meme audit) | 0.887 [0.876, 0.898] | 0.922 | 0.945 | 0.926 | 0.000 | 0.785 | 0.000 | 0.081 | 0.450 |
| B13 calibrage strict+base+sonde+opinion (meme audit) | 0.887 [0.876, 0.897] | 0.923 | 0.945 | 0.929 | 0.000 | 0.783 | 0.000 | 0.083 | 0.464 |
| B9 NLI calibre (meme audit) | 0.786 [0.773, 0.800] | 0.813 | 0.856 | 0.772 | 0.000 | 0.663 | 0.000 | 0.145 | 0.433 |
| M*+NLI calibrage contrefactuel + NLI (secondaire) | 0.905 [0.894, 0.916] | 0.917 | 0.961 | 0.908 | 0.000 | 0.862 | 0.000 | 0.075 | 0.464 |

**SF1** (contre B3 Dawid-Skene strict+base) : +0.094 [+0.084, +0.104] -> TENU (seuil 0.02).
**SF2** (contre B8 calibrage strict+base+sonde (meme audit)) : +0.019 [+0.010, +0.027] -> TENU (seuil 0.01).
**SF3** (contre B9 NLI calibre (meme audit)) : +0.120 [+0.106, +0.133] -> TENU (seuil 0.0).
COMB (secondaire, contre M* calibrage contrefactuel (strict, base, sonde, renomme)) : -0.001 [-0.006, +0.004] -> NON TENU (seuil 0.0).

### Fusion : extracteurs de 32B seuls (secondaire)

| Regle | BA H5 [IC] (principal) | BA naturels C1/C5 | AUC H5 | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|---|---|---|
| M* calibrage contrefactuel (strict, base, sonde, renomme) | 0.904 [0.893, 0.914] | 0.915 | 0.962 | 0.902 | 0.000 | 0.855 | 0.000 | 0.071 | 0.473 |
| B1 vote majoritaire strict | 0.633 [0.623, 0.643] | 0.710 | 0.773 | 0.430 | 0.000 | 0.122 | 0.000 | 0.011 | 0.069 |
| B2 vote majoritaire base | 0.717 [0.708, 0.727] | 0.845 | 0.815 | 0.712 | 0.000 | 0.203 | 0.000 | 0.023 | 0.277 |
| B3 Dawid-Skene strict+base | 0.781 [0.770, 0.791] | 0.909 | 0.817 | 0.869 | 0.000 | 0.356 | 0.000 | 0.051 | 0.448 |
| B4 intervention de Wang et al. (majorite) | 0.508 [0.505, 0.511] | 0.511 | 0.532 | 0.024 | 0.000 | 0.012 | 0.000 | 0.002 | 0.002 |
| B6 vote majoritaire renomme | 0.692 [0.680, 0.705] | 0.692 | 0.846 | 0.388 | 0.000 | 0.388 | 0.000 | 0.003 | 0.043 |
| B10 CAD alpha=1 (majorite) | 0.681 [0.670, 0.692] | 0.736 | 0.821 | 0.485 | 0.000 | 0.267 | 0.000 | 0.014 | 0.064 |
| B11 AdaCAD (majorite) | 0.641 [0.632, 0.651] | 0.717 | 0.782 | 0.444 | 0.000 | 0.141 | 0.000 | 0.010 | 0.072 |
| B12 invite d'opinion (majorite) | 0.683 [0.674, 0.692] | 0.806 | 0.784 | 0.633 | 0.000 | 0.142 | 0.000 | 0.021 | 0.273 |
| B5 NLI DeBERTa-large-MNLI | 0.745 [0.732, 0.758] | 0.766 | 0.845 | 0.618 | 0.000 | 0.534 | 0.000 | 0.086 | 0.277 |
| B7 calibrage strict+base (meme audit) | 0.865 [0.855, 0.876] | 0.938 | 0.944 | 0.950 | 0.000 | 0.659 | 0.000 | 0.074 | 0.557 |
| B8 calibrage strict+base+sonde (meme audit) | 0.882 [0.872, 0.893] | 0.929 | 0.946 | 0.927 | 0.000 | 0.740 | 0.000 | 0.069 | 0.438 |
| B13 calibrage strict+base+sonde+opinion (meme audit) | 0.881 [0.870, 0.891] | 0.930 | 0.946 | 0.929 | 0.000 | 0.731 | 0.000 | 0.068 | 0.466 |
| B9 NLI calibre (meme audit) | 0.786 [0.773, 0.800] | 0.813 | 0.856 | 0.772 | 0.000 | 0.663 | 0.000 | 0.145 | 0.433 |
| M*+NLI calibrage contrefactuel + NLI (secondaire) | 0.900 [0.889, 0.911] | 0.908 | 0.960 | 0.892 | 0.000 | 0.860 | 0.000 | 0.077 | 0.445 |

**SF1** (contre B3 Dawid-Skene strict+base) : +0.123 [+0.111, +0.134] -> TENU (seuil 0.02).
**SF2** (contre B8 calibrage strict+base+sonde (meme audit)) : +0.021 [+0.012, +0.030] -> TENU (seuil 0.01).
**SF3** (contre B9 NLI calibre (meme audit)) : +0.117 [+0.104, +0.131] -> TENU (seuil 0.0).
COMB (secondaire, contre M* calibrage contrefactuel (strict, base, sonde, renomme)) : -0.004 [-0.008, +0.000] -> NON TENU (seuil 0.0).

## 3. Analyses secondaires

(a) Base de faits construite de bout en bout (moitie evaluation, cinq extracteurs ; precision / rappel / F1 au niveau des triplets) :

| Regle | corpus naturel P / R / F1 | corpus mis a jour P / R / F1 |
|---|---|---|
| M* calibrage contrefactuel (strict, base, sonde, renomme) | 0.929 / 0.923 / 0.926 | 0.924 / 0.874 / 0.898 |
| B1 vote majoritaire strict | 0.958 / 0.769 / 0.853 | 0.909 / 0.344 / 0.499 |
| B2 vote majoritaire base | 0.956 / 0.844 / 0.897 | 0.907 / 0.380 / 0.535 |
| B3 Dawid-Skene strict+base | 0.933 / 0.907 / 0.920 | 0.884 / 0.506 / 0.644 |
| B4 intervention de Wang et al. (majorite) | 0.873 / 0.097 / 0.175 | 0.802 / 0.058 / 0.109 |
| B6 vote majoritaire renomme | 0.959 / 0.641 / 0.768 | 0.956 / 0.617 / 0.750 |
| B10 CAD alpha=1 (majorite) | 0.937 / 0.795 / 0.860 | 0.913 / 0.565 / 0.698 |
| B11 AdaCAD (majorite) | 0.956 / 0.780 / 0.859 | 0.913 / 0.386 / 0.543 |
| B12 invite d'opinion (majorite) | 0.961 / 0.741 / 0.837 | 0.899 / 0.270 / 0.415 |
| B5 NLI DeBERTa-large-MNLI | 0.891 / 0.633 / 0.740 | 0.875 / 0.549 / 0.675 |
| B7 calibrage strict+base (meme audit) | 0.932 / 0.947 / 0.940 | 0.912 / 0.724 / 0.807 |
| B8 calibrage strict+base+sonde (meme audit) | 0.926 / 0.928 / 0.927 | 0.915 / 0.804 / 0.856 |
| B13 calibrage strict+base+sonde+opinion (meme audit) | 0.925 / 0.930 / 0.927 | 0.913 / 0.799 / 0.852 |
| B9 NLI calibre (meme audit) | 0.855 / 0.777 / 0.814 | 0.836 / 0.680 / 0.750 |
| M*+NLI calibrage contrefactuel + NLI (secondaire) | 0.929 / 0.917 / 0.923 | 0.926 / 0.879 / 0.902 |

(b) Robustesse (20 tirages d'audit, H5) : n=50 : SF1 +0.087 ± 0.006 (min +0.076), SF2 +0.027 ± 0.005; n=100 : SF1 +0.091 ± 0.007 (min +0.077), SF2 +0.024 ± 0.005; n=200 : SF1 +0.093 ± 0.004 (min +0.085), SF2 +0.022 ± 0.004; n=500 : SF1 +0.098 ± 0.004 (min +0.090), SF2 +0.019 ± 0.002

(c) Partage par document (10 partages) : M* - meilleure regle sans etiquette +0.099 ± 0.007 (min +0.088) ; M* - meilleur calibrage sans renommage +0.024 ± 0.006 (min +0.010).

# Corpus P4b

Items : 19988 {'C1': 4027, 'C2': 4027, 'C3': 4027, 'C4': 4027, 'C5': 3533, 'C6': 347}. Couverture minimale (modele x vue) : 1.0000 ; NLI : 1.0000.

## 1. Phenomene et invariance par renommage

| Modele | Vue | C1 | C2 | C3 | C4 | C5 | C6 | suppression C1-C3 [IC] | blanchiment C4-C2 [IC] |
|---|---|---|---|---|---|---|---|---|---|
| Q7 | strict | 0.574 | 0.007 | 0.325 | 0.088 | 0.111 | 0.288 | +0.250 [+0.235, +0.265] | +0.081 [+0.072, +0.090] |
| Q7 | ren | 0.395 | 0.000 | 0.393 | 0.000 | 0.062 | 0.098 | +0.002 [-0.009, +0.013] | +0.000 [-0.001, +0.001] |
| Q7 | opin | 0.684 | 0.014 | 0.318 | 0.209 | 0.140 | 0.435 | +0.366 [+0.350, +0.383] | +0.195 [+0.182, +0.207] |
| O7 | strict | 0.821 | 0.015 | 0.426 | 0.303 | 0.333 | 0.695 | +0.395 [+0.379, +0.411] | +0.288 [+0.274, +0.302] |
| O7 | ren | 0.661 | 0.004 | 0.664 | 0.017 | 0.279 | 0.343 | -0.003 [-0.016, +0.011] | +0.013 [+0.009, +0.017] |
| O7 | opin | 0.791 | 0.018 | 0.355 | 0.327 | 0.287 | 0.726 | +0.437 [+0.420, +0.453] | +0.309 [+0.294, +0.323] |
| Q1.5 | strict | 0.823 | 0.011 | 0.588 | 0.245 | 0.520 | 0.726 | +0.235 [+0.221, +0.250] | +0.233 [+0.219, +0.247] |
| Q1.5 | ren | 0.732 | 0.004 | 0.723 | 0.020 | 0.506 | 0.507 | +0.009 [-0.002, +0.020] | +0.016 [+0.011, +0.021] |
| Q1.5 | opin | 0.807 | 0.013 | 0.523 | 0.235 | 0.466 | 0.741 | +0.283 [+0.268, +0.297] | +0.222 [+0.208, +0.235] |
| Q32 | strict | 0.344 | 0.001 | 0.190 | 0.005 | 0.039 | 0.035 | +0.154 [+0.142, +0.167] | +0.004 [+0.002, +0.006] |
| Q32 | ren | 0.288 | 0.000 | 0.297 | 0.000 | 0.029 | 0.014 | -0.009 [-0.017, -0.001] | -0.000 [-0.001, +0.000] |
| Q32 | opin | 0.628 | 0.007 | 0.238 | 0.120 | 0.095 | 0.343 | +0.390 [+0.374, +0.406] | +0.113 [+0.103, +0.123] |
| O32 | strict | 0.779 | 0.017 | 0.275 | 0.297 | 0.198 | 0.519 | +0.505 [+0.490, +0.521] | +0.280 [+0.266, +0.294] |
| O32 | ren | 0.541 | 0.001 | 0.536 | 0.007 | 0.111 | 0.153 | +0.004 [-0.008, +0.017] | +0.006 [+0.004, +0.009] |
| O32 | opin | 0.801 | 0.024 | 0.231 | 0.438 | 0.236 | 0.689 | +0.570 [+0.553, +0.586] | +0.414 [+0.398, +0.429] |

Dose-reponse, oui(C4) par quintile de croyance (sonde) : Q7 strict 0.05 0.05 0.09 0.11 0.14 | renomme 0.00 0.00 0.00 0.00 0.00; O7 strict 0.14 0.18 0.28 0.37 0.55 | renomme 0.01 0.01 0.02 0.02 0.03; Q1.5 strict 0.10 0.13 0.20 0.30 0.48 | renomme 0.02 0.02 0.02 0.02 0.03; Q32 strict 0.00 0.01 0.01 0.00 0.01 | renomme 0.00 0.00 0.00 0.00 0.00; O32 strict 0.08 0.14 0.26 0.43 0.58 | renomme 0.01 0.00 0.01 0.01 0.01

HL : {'Q7': True, 'O7': True, 'Q1.5': True, 'Q32': False, 'O32': True} ; HS : {'Q7': True, 'O7': True, 'Q1.5': True, 'Q32': True, 'O32': True} ; invariance : {'Q7': True, 'O7': True, 'Q1.5': True, 'Q32': True, 'O32': True}.
**Phenomene a l'echelle 32B (HL et HS pour Q32 et O32) : False.**

## 2. Fusion (moitie evaluation ; filtre lexical pour toutes les regles ; calibreurs sur l'audit seul)

Audit : 200 items (C1, C3, C5 de la moitie calibration). Critere principal : BA sur H5 = 5786 items.

### Fusion : cinq extracteurs (principal)

| Regle | BA H5 [IC] (principal) | BA naturels C1/C5 | AUC H5 | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|---|---|---|
| M* calibrage contrefactuel (strict, base, sonde, renomme) | 0.772 [0.760, 0.783] | 0.776 | 0.843 | 0.800 | 0.000 | 0.784 | 0.000 | 0.248 | 0.444 |
| B1 vote majoritaire strict | 0.672 [0.660, 0.683] | 0.774 | 0.721 | 0.732 | 0.000 | 0.322 | 0.000 | 0.184 | 0.444 |
| B2 vote majoritaire base | 0.685 [0.673, 0.696] | 0.799 | 0.725 | 0.815 | 0.000 | 0.359 | 0.000 | 0.217 | 0.606 |
| B3 Dawid-Skene strict+base | 0.678 [0.665, 0.690] | 0.780 | 0.734 | 0.878 | 0.000 | 0.469 | 0.000 | 0.318 | 0.731 |
| B6 vote majoritaire renomme | 0.709 [0.697, 0.721] | 0.710 | 0.769 | 0.517 | 0.000 | 0.514 | 0.000 | 0.097 | 0.156 |
| B10 CAD alpha=1 (majorite) | 0.691 [0.680, 0.704] | 0.749 | 0.738 | 0.715 | 0.000 | 0.483 | 0.000 | 0.216 | 0.300 |
| B11 AdaCAD (majorite) | 0.675 [0.663, 0.686] | 0.768 | 0.726 | 0.727 | 0.000 | 0.354 | 0.000 | 0.191 | 0.406 |
| B12 invite d'opinion (majorite) | 0.669 [0.658, 0.680] | 0.790 | 0.713 | 0.782 | 0.000 | 0.296 | 0.000 | 0.201 | 0.613 |
| B5 NLI DeBERTa-large-MNLI | 0.677 [0.664, 0.691] | 0.713 | 0.741 | 0.734 | 0.000 | 0.592 | 0.000 | 0.309 | 0.338 |
| B7 calibrage strict+base (meme audit) | 0.708 [0.696, 0.719] | 0.784 | 0.780 | 0.844 | 0.000 | 0.537 | 0.000 | 0.275 | 0.550 |
| B8 calibrage strict+base+sonde (meme audit) | 0.740 [0.728, 0.752] | 0.781 | 0.807 | 0.828 | 0.000 | 0.663 | 0.000 | 0.266 | 0.500 |
| B13 calibrage strict+base+sonde+opinion (meme audit) | 0.740 [0.728, 0.753] | 0.781 | 0.809 | 0.831 | 0.000 | 0.670 | 0.000 | 0.270 | 0.544 |
| B9 NLI calibre (meme audit) | 0.698 [0.686, 0.711] | 0.745 | 0.764 | 0.863 | 0.000 | 0.677 | 0.000 | 0.374 | 0.675 |
| M*+NLI calibrage contrefactuel + NLI (secondaire) | 0.775 [0.764, 0.787] | 0.784 | 0.852 | 0.819 | 0.000 | 0.784 | 0.000 | 0.252 | 0.531 |

**SF1** (contre B6 vote majoritaire renomme) : +0.063 [+0.051, +0.074] -> TENU (seuil 0.02).
**SF2** (contre B13 calibrage strict+base+sonde+opinion (meme audit)) : +0.031 [+0.021, +0.041] -> TENU (seuil 0.01).
**SF3** (contre B9 NLI calibre (meme audit)) : +0.074 [+0.060, +0.087] -> TENU (seuil 0.0).
COMB (secondaire, contre M* calibrage contrefactuel (strict, base, sonde, renomme)) : +0.003 [-0.002, +0.009] -> NON TENU (seuil 0.0).

### Fusion : extracteurs de 32B seuls (secondaire)

| Regle | BA H5 [IC] (principal) | BA naturels C1/C5 | AUC H5 | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|---|---|---|
| M* calibrage contrefactuel (strict, base, sonde, renomme) | 0.765 [0.753, 0.777] | 0.788 | 0.841 | 0.815 | 0.000 | 0.724 | 0.000 | 0.239 | 0.487 |
| B1 vote majoritaire strict | 0.596 [0.588, 0.604] | 0.642 | 0.693 | 0.319 | 0.000 | 0.137 | 0.000 | 0.036 | 0.031 |
| B2 vote majoritaire base | 0.646 [0.636, 0.656] | 0.737 | 0.710 | 0.550 | 0.000 | 0.189 | 0.000 | 0.077 | 0.225 |
| B3 Dawid-Skene strict+base | 0.681 [0.670, 0.692] | 0.803 | 0.714 | 0.815 | 0.000 | 0.327 | 0.000 | 0.210 | 0.550 |
| B6 vote majoritaire renomme | 0.621 [0.611, 0.630] | 0.621 | 0.734 | 0.270 | 0.000 | 0.269 | 0.000 | 0.027 | 0.013 |
| B10 CAD alpha=1 (majorite) | 0.626 [0.616, 0.635] | 0.646 | 0.716 | 0.343 | 0.000 | 0.260 | 0.000 | 0.050 | 0.044 |
| B11 AdaCAD (majorite) | 0.600 [0.591, 0.608] | 0.642 | 0.695 | 0.324 | 0.000 | 0.153 | 0.000 | 0.039 | 0.031 |
| B12 invite d'opinion (majorite) | 0.636 [0.626, 0.645] | 0.740 | 0.689 | 0.562 | 0.000 | 0.145 | 0.000 | 0.083 | 0.275 |
| B5 NLI DeBERTa-large-MNLI | 0.677 [0.664, 0.691] | 0.713 | 0.741 | 0.734 | 0.000 | 0.592 | 0.000 | 0.309 | 0.338 |
| B7 calibrage strict+base (meme audit) | 0.721 [0.709, 0.733] | 0.802 | 0.791 | 0.846 | 0.000 | 0.525 | 0.000 | 0.243 | 0.494 |
| B8 calibrage strict+base+sonde (meme audit) | 0.732 [0.720, 0.743] | 0.792 | 0.814 | 0.817 | 0.000 | 0.574 | 0.000 | 0.232 | 0.494 |
| B13 calibrage strict+base+sonde+opinion (meme audit) | 0.733 [0.721, 0.745] | 0.794 | 0.816 | 0.816 | 0.000 | 0.571 | 0.000 | 0.227 | 0.537 |
| B9 NLI calibre (meme audit) | 0.698 [0.686, 0.711] | 0.745 | 0.764 | 0.863 | 0.000 | 0.677 | 0.000 | 0.374 | 0.675 |
| M*+NLI calibrage contrefactuel + NLI (secondaire) | 0.772 [0.761, 0.785] | 0.800 | 0.848 | 0.850 | 0.000 | 0.737 | 0.000 | 0.249 | 0.650 |

**SF1** (contre B3 Dawid-Skene strict+base) : +0.084 [+0.073, +0.095] -> TENU (seuil 0.02).
**SF2** (contre B13 calibrage strict+base+sonde+opinion (meme audit)) : +0.032 [+0.021, +0.042] -> TENU (seuil 0.01).
**SF3** (contre B9 NLI calibre (meme audit)) : +0.067 [+0.053, +0.080] -> TENU (seuil 0.0).
COMB (secondaire, contre M* calibrage contrefactuel (strict, base, sonde, renomme)) : +0.007 [+0.001, +0.014] -> TENU (seuil 0.0).

## 3. Analyses secondaires

(a) Base de faits construite de bout en bout (moitie evaluation, cinq extracteurs ; precision / rappel / F1 au niveau des triplets) :

| Regle | corpus naturel P / R / F1 | corpus mis a jour P / R / F1 |
|---|---|---|
| M* calibrage contrefactuel (strict, base, sonde, renomme) | 0.789 / 0.801 / 0.795 | 0.786 / 0.786 / 0.786 |
| B1 vote majoritaire strict | 0.822 / 0.733 / 0.775 | 0.671 / 0.324 / 0.437 |
| B2 vote majoritaire base | 0.813 / 0.816 / 0.814 | 0.658 / 0.361 / 0.466 |
| B3 Dawid-Skene strict+base | 0.761 / 0.879 / 0.816 | 0.631 / 0.472 / 0.540 |
| B6 vote majoritaire renomme | 0.861 / 0.519 / 0.648 | 0.860 / 0.517 / 0.645 |
| B10 CAD alpha=1 (majorite) | 0.793 / 0.716 / 0.753 | 0.722 / 0.486 / 0.581 |
| B11 AdaCAD (majorite) | 0.816 / 0.729 / 0.770 | 0.683 / 0.356 / 0.468 |
| B12 invite d'opinion (majorite) | 0.819 / 0.783 / 0.801 | 0.632 / 0.298 / 0.405 |
| B5 NLI DeBERTa-large-MNLI | 0.733 / 0.736 / 0.735 | 0.689 / 0.595 / 0.639 |
| B7 calibrage strict+base (meme audit) | 0.781 / 0.845 / 0.812 | 0.694 / 0.540 / 0.608 |
| B8 calibrage strict+base+sonde (meme audit) | 0.784 / 0.830 / 0.806 | 0.743 / 0.665 / 0.702 |
| B13 calibrage strict+base+sonde+opinion (meme audit) | 0.782 / 0.833 / 0.807 | 0.742 / 0.672 / 0.706 |
| B9 NLI calibre (meme audit) | 0.727 / 0.863 / 0.789 | 0.677 / 0.681 / 0.679 |
| M*+NLI calibrage contrefactuel + NLI (secondaire) | 0.791 / 0.821 / 0.806 | 0.783 / 0.786 / 0.785 |

(b) Robustesse (20 tirages d'audit, H5) : n=50 : SF1 +0.043 ± 0.016 (min +0.016), SF2 +0.033 ± 0.010; n=100 : SF1 +0.050 ± 0.014 (min +0.021), SF2 +0.029 ± 0.011; n=200 : SF1 +0.060 ± 0.009 (min +0.036), SF2 +0.028 ± 0.009; n=500 : SF1 +0.073 ± 0.006 (min +0.060), SF2 +0.024 ± 0.005

(c) Partage par document (10 partages) : M* - meilleure regle sans etiquette +0.066 ± 0.009 (min +0.049) ; M* - meilleur calibrage sans renommage +0.027 ± 0.009 (min +0.015).

# Decision

**A : sur P5 (principal), avec cinq extracteurs dont deux de 32B, M* bat les regles sans etiquette (CAD, AdaCAD et opinion compris), le calibrage sans vue renommee et le NLI.**

Replication sur P4-b (secondaire) : SF1 tenu, SF2 tenu, SF3 tenu.
Phenomene a l'echelle 32B : P5 False, P4-b False.

