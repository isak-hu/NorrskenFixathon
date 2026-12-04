"""Species size priors from GBIF 'Descriptive notes' (free text, Handbook of the Mammals of the World)."""
import re, json, os, requests
from .geo import DATA, HDR
CACHE = os.path.join(DATA, "gbif_cache.json")
CANDIDATES = {  # scientific name -> English label (Swedish fauna plausible at these sites + edge-model confusions)
 "Capreolus capreolus": "roe deer", "Cervus elaphus": "red deer", "Dama dama": "fallow deer", "Alces alces": "moose",
 "Sus scrofa": "wild boar", "Lepus europaeus": "European hare", "Lepus timidus": "mountain hare", "Vulpes vulpes": "red fox",
 "Meles meles": "badger", "Martes martes": "pine marten", "Lynx lynx": "lynx", "Canis lupus": "wolf",
 "Bos taurus": "cattle", "Meleagris gallopavo": "turkey", "Tetrao urogallus": "capercaillie", "Corvus corax": "raven"}
# assumptions where GBIF text has no shoulder height: height ~ frac * head-body length (flagged as weaker)
HEIGHT_FRAC_OF_LENGTH = {"Lepus europaeus": 0.40, "Lepus timidus": 0.40, "Vulpes vulpes": 0.45, "Meles meles": 0.35}

def _load():
    return json.load(open(CACHE)) if os.path.exists(CACHE) else {}

def _range_m(text, key, first_only=False):
    """first clause after `key` up to ';' -> (lo, hi) metres from all 'a - b unit' ranges."""
    m = re.search(key + r"([^;]*)", text, re.I)
    if not m: return None
    clause = m.group(1)
    vals = []
    for a, b, u in re.findall(r"(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)\s*(cm|mm|m)\b", clause):
        k = {"cm": 0.01, "mm": 0.001, "m": 1.0}[u]; vals += [float(a) * k, float(b) * k]
        if first_only: break
    return (min(vals), max(vals)) if vals else None

def gbif_species(name):
    c = _load()
    if name in c: return c[name]
    m = requests.get("https://api.gbif.org/v1/species/match", params={"name": name}, headers=HDR, timeout=30).json()
    k = m["usageKey"]
    d = requests.get(f"https://api.gbif.org/v1/species/{k}/descriptions", params={"limit": 200}, headers=HDR, timeout=30).json()["results"]
    txt = next((r["description"] for r in d if r.get("language") == "eng" and r.get("description", "").startswith("Descriptive notes")), "")
    rec = dict(name=name, gbif_key=k, taxonomy=" ".join(m.get(r, "") for r in ("kingdom", "phylum", "class", "order", "family", "genus", "species")),
               shoulder_m=_range_m(txt, r"shoulder height"), head_body_m=_range_m(txt, r"head\s*[-–—]*\s*body", first_only=True), source_text=txt[:400])
    c[name] = rec; json.dump(c, open(CACHE, "w"), indent=1); return rec

def height_prior(name):
    """-> dict(median_m, lo_m, hi_m, basis). Body height (shoulder / back) used as the size reference."""
    r = gbif_species(name)
    if r["shoulder_m"]:
        lo, hi = r["shoulder_m"]; basis = "GBIF shoulder height"
    elif r["head_body_m"] and name in HEIGHT_FRAC_OF_LENGTH:
        f = HEIGHT_FRAC_OF_LENGTH[name]; lo, hi = (x * f for x in r["head_body_m"]); basis = f"GBIF head-body x {f} (assumed)"
    else:
        return None
    return dict(median_m=(lo + hi) / 2, lo_m=lo, hi_m=hi, basis=basis)

if __name__ == "__main__":
    for n in CANDIDATES:
        print(f"{n:22s}", height_prior(n))
