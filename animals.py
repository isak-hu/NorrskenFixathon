"""Species -> apparent height prior (box height of a standing animal incl. head, metres).

Local species weights: GBIF mammal records within ~5 km of Sattra Gard (queried 2026-12-04).
Edge-model taxa lists are candidates, not truth (e.g. 'Wapiti'/'Turkey' do not occur here).
"""
import math

HEIGHT = {  # mean, sd  (ponytail: rough literature values; BioCLIP + better priors replace this)
    'Roe deer': (1.00, 0.15),
    'Fallow deer': (1.25, 0.15),
    'Wild boar': (0.85, 0.12),
    'Red fox': (0.45, 0.07),
    'Hares': (0.40, 0.08),
}
GBIF_LOCAL_DEER = {'Fallow deer': 28, 'Roe deer': 10}


def _mix(weights):
    tot = sum(weights.values())
    mu = sum(w * HEIGHT[k][0] for k, w in weights.items()) / tot
    var = sum(w * (HEIGHT[k][1] ** 2 + (HEIGHT[k][0] - mu) ** 2) for k, w in weights.items()) / tot
    return mu, math.sqrt(var)


def height_prior(taxa):
    """taxa: the clip's taxa_names_en list. Returns (label, mean_m, sd_m)."""
    t = set(taxa)
    if 'Roe deer' in t:
        return ('Roe deer', *HEIGHT['Roe deer'])
    # 'Deer' or non-local deer guesses (Wapiti) -> deer species that actually live here, weighted by GBIF
    return ('Deer (fallow/roe mix)', *_mix(GBIF_LOCAL_DEER))


if __name__ == '__main__':
    assert height_prior(['Roe deer', 'Wapiti'])[0] == 'Roe deer'
    lbl, mu, sd = height_prior(['Deer'])
    assert 1.0 < mu < 1.25 and sd > 0.15, (mu, sd)
    print('animals ok', lbl, round(mu, 3), round(sd, 3))
