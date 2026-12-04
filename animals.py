"""Species -> apparent height prior (box height of a standing animal incl. head, metres).

Local species weights: GBIF mammal records within ~5 km of Sattra Gard (queried 2026-12-04).
Edge-model taxa lists are candidates, not truth (e.g. 'Wapiti'/'Turkey' do not occur here).
"""
import json, math

HEIGHT = {  # mean, sd  (ponytail: rough literature values; BioCLIP + better priors replace this)
    'Roe deer': (1.00, 0.15),
    'Fallow deer': (1.25, 0.15),
    'Wild boar': (0.85, 0.12),
    'Red fox': (0.45, 0.07),
    'Hares': (0.40, 0.08),
    'Hare': (0.40, 0.08),
    'Red deer': (1.60, 0.20),
    'Moose': (2.10, 0.25),
    'European badger': (0.35, 0.05),
}
GBIF_LOCAL_DEER = {'Fallow deer': 28, 'Roe deer': 10}


def _mix(weights):
    tot = sum(weights.values())
    mu = sum(w * HEIGHT[k][0] for k, w in weights.items()) / tot
    var = sum(w * (HEIGHT[k][1] ** 2 + (HEIGHT[k][0] - mu) ** 2) for k, w in weights.items()) / tot
    return mu, math.sqrt(var)


def height_prior(taxa, posterior=None):
    """taxa: the clip's taxa_names_en list; posterior: BioCLIP x GBIF species probs (species.json).
    Returns (label, mean_m, sd_m)."""
    if posterior:
        top = max(posterior, key=posterior.get)
        return (f'{top} ({posterior[top]:.0%})', *_mix({k: v for k, v in posterior.items() if v > 0.001}))
    t = set(taxa)
    if 'Roe deer' in t:
        return ('Roe deer', *HEIGHT['Roe deer'])
    # 'Deer' or non-local deer guesses (Wapiti) -> deer species that actually live here, weighted by GBIF
    return ('Deer (fallow/roe mix)', *_mix(GBIF_LOCAL_DEER))


def clip_prior(det):
    """Height prior for one detections JSON, using species.json if species.py has been run."""
    global _SPECIES
    if _SPECIES is None:
        try:
            _SPECIES = json.load(open('species.json'))
        except FileNotFoundError:
            _SPECIES = {}
    return height_prior(det['taxa_names_en'], _SPECIES.get(det['event_id']))


_SPECIES = None

if __name__ == '__main__':
    assert height_prior(['Roe deer', 'Wapiti'])[0] == 'Roe deer'
    lbl, mu, sd = height_prior(['Deer'])
    assert 1.0 < mu < 1.25 and sd > 0.15, (mu, sd)
    lbl, mu, sd = height_prior([], {'Roe deer': 0.5, 'Fallow deer': 0.5})
    assert abs(mu - 1.125) < 1e-9 and lbl.startswith('Roe deer'), (lbl, mu)
    print('animals ok', lbl, round(mu, 3), round(sd, 3))
