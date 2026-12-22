"""P5 : verbalisation des relations de DWIE pour la verification NLI (une phrase declarative par predicat ; tete = sujet).
Ecrits avant toute donnee de P5, dans l'esprit de la verbalisation de relations pour l'implication (Sainz et al., EMNLP 2021)."""
T = {
    "based_in0": "{h} is based in {t}.", "based_in1": "{h} is based in {t}.", "based_in2": "{h} is based in {t}.",
    "in0": "{h} is located in {t}.", "in1": "{h} is located in {t}.", "in2": "{h} is located in {t}.",
    "citizen_of": "{h} is a citizen of {t}.", "member_of": "{h} is a member of {t}.", "agent_of": "{h} works for {t}.",
    "head_of": "{h} is the head of {t}.", "agency_of": "{h} is an agency of {t}.", "player_of": "{h} plays for {t}.",
    "head_of_state": "{h} is the head of state of {t}.", "head_of_gov": "{h} is the head of government of {t}.",
    "minister_of": "{h} is a minister of {t}.", "part_of": "{h} is part of {t}.", "created_by": "{h} was created by {t}.",
    "event_in0": "{h} takes place in {t}.", "event_in1": "{h} takes place in {t}.", "event_in2": "{h} takes place in {t}.",
    "award_received": "{h} received the award {t}.", "institution_of": "{h} is an institution of {t}.",
    "ministry_of": "{h} is a ministry of {t}.", "coach_of": "{h} is the coach of {t}.", "spouse_of": "{h} is married to {t}.",
    "directed_by": "{h} was directed by {t}.", "spokesperson_of": "{h} is a spokesperson for {t}.", "plays_in": "{h} acts in {t}.",
    "product_of": "{h} is a product of {t}.", "parent_of": "{h} is a parent of {t}.", "child_of": "{h} is a child of {t}.",
    "signed_by": "{h} was signed by {t}.", "character_in": "{h} is a character in {t}.", "law_of": "{h} is a law of {t}.",
    "mayor_of": "{h} is the mayor of {t}.", "advisor_of": "{h} is an advisor to {t}.", "royalty_of": "{h} is a royal of {t}.",
    "founder_of": "{h} founded {t}.", "sibling": "{h} and {t} are siblings.", "played_by": "{h} is played by {t}.",
    "brand_of": "{h} is a brand of {t}.", "appears_in": "{h} competes in {t}.",
}


def verbalize(head, rel, tail):
    return T[rel].format(h=head, t=tail)
