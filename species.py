"""BioCLIP zero-shot species per clip, with GBIF local occurrence counts as the prior.

Hierarchy: Flox's edge model (trained on their footage) decides the family; BioCLIP only picks the species
within it, since zero-shot BioCLIP alone fails on night-IR and tiny blurry crops (calls deer 'fox'/'boar').
P(species | clip) ∝ mean_over_frames(BioCLIP softmax over allowed species) × P_gbif(species) × edge_vote(species)
Writes species.json {event_id: {species: prob}}; animals.py turns it into a body-height prior.
"""
import json, glob
import cv2, torch, open_clip
from PIL import Image

D = 'flox_challenge_a_pixel_to_gps'
# candidate -> (taxonomy for the prompt, GBIF records within ~5 km, queried 2026-12-04)
CANDIDATES = {
    'Roe deer': ('Mammalia Artiodactyla Cervidae Capreolus capreolus', 10),
    'Fallow deer': ('Mammalia Artiodactyla Cervidae Dama dama', 28),
    'Red deer': ('Mammalia Artiodactyla Cervidae Cervus elaphus', 0),
    'Moose': ('Mammalia Artiodactyla Cervidae Alces alces', 0),
    'Wild boar': ('Mammalia Artiodactyla Suidae Sus scrofa', 26),
    'Red fox': ('Mammalia Carnivora Canidae Vulpes vulpes', 44),
    'European badger': ('Mammalia Carnivora Mustelidae Meles meles', 5),
    'Hare': ('Mammalia Lagomorpha Leporidae Lepus europaeus', 0),
}
CERVIDS = ['Roe deer', 'Fallow deer', 'Red deer', 'Moose']
DEER_WORDS = {'Deer', 'Roe deer', 'Wapiti', 'wapiti', 'Ungulate'}
EDGE_VOTE = 4.0  # likelihood ratio when Flox's edge model names the species itself (it's trained on their footage)
SMOOTH = 3  # pseudo-count: unrecorded != impossible (moose, hare live in the region)
MAX_CROPS = 12  # largest boxes per clip


def crop(img, bbox, pad=0.6):
    x, y, w, h = bbox
    H, W = img.shape[:2]
    cx, cy, s = (x + w / 2) * W, (y + h / 2) * H, max(w * W, h * H) * (1 + pad)
    s = max(s, 48)
    x0, y0 = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
    c = img[y0:int(min(cy + s / 2, H)), x0:int(min(cx + s / 2, W))]
    return Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))


def main():
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model, _, pre = open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip')
    tok = open_clip.get_tokenizer('hf-hub:imageomics/bioclip')
    model = model.to(dev).eval()
    names = list(CANDIDATES)
    texts = [f'a photo of Animalia Chordata {t} with common name {n.lower()}.' for n, (t, _) in CANDIDATES.items()]
    with torch.no_grad():
        tf = model.encode_text(tok(texts).to(dev))
        tf = tf / tf.norm(dim=-1, keepdim=True)
    counts = torch.tensor([c + SMOOTH for _, c in CANDIDATES.values()], dtype=torch.float32)
    prior = counts / counts.sum()

    out = {}
    for p in sorted(glob.glob(f'{D}/detections/*/*/*.json')):
        k = json.load(open(p))
        frames = sorted(k['frames'], key=lambda f: -f['bbox'][2] * f['bbox'][3])[:MAX_CROPS]
        cap = cv2.VideoCapture(f"{D}/{k['video']}")
        crops = []
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f['frame_index'])
            ok, img = cap.read()
            if ok:
                crops.append(pre(crop(img, f['bbox'])))
        allowed = torch.tensor([n in CERVIDS for n in names]) if DEER_WORDS & set(k['taxa_names_en']) else torch.ones(len(names), dtype=torch.bool)
        with torch.no_grad():
            imf = model.encode_image(torch.stack(crops).to(dev))
            imf = imf / imf.norm(dim=-1, keepdim=True)
            logits = (100 * imf @ tf.T).cpu().masked_fill(~allowed, -1e9)
            probs = logits.softmax(-1).mean(0)
        vote = torch.tensor([EDGE_VOTE if n in k['taxa_names_en'] else 1.0 for n in names])
        post = probs * prior * vote
        post = post / post.sum()
        out[k['event_id']] = {n: round(float(v), 4) for n, v in zip(names, post)}
        top = sorted(out[k['event_id']].items(), key=lambda kv: -kv[1])[:3]
        img_top = names[int(probs.argmax())]
        print(f"{k['device_serial'][-3:]} {k['event_time_local'][:16]} edge:{','.join(k['taxa_names_en'][:3]):28} "
              f"bioclip:{img_top:12} posterior: " + ', '.join(f'{n} {v:.2f}' for n, v in top))
    json.dump(out, open('species.json', 'w'), indent=1)
    print('wrote species.json')


if __name__ == '__main__':
    main()
