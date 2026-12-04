"""BioCLIP zero-shot species ID on detection crops. Text prompts are built from the GBIF backbone taxonomy."""
import numpy as np, torch, cv2, open_clip
from PIL import Image
from .species import CANDIDATES, gbif_species
NON_ANIMAL = ["a photo of a tree trunk", "a photo of grass and ground", "an infrared camera lens glare", "a photo of a bush"]

class BioClip:
    def __init__(self, name="hf-hub:imageomics/bioclip-2", device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.pre = open_clip.create_model_and_transforms(name)
        self.model = self.model.to(self.dev).eval(); self.tok = open_clip.get_tokenizer(name)
        self.sci = list(CANDIDATES)
        texts = [f"a photo of {gbif_species(n)['taxonomy']}, {CANDIDATES[n]}" for n in self.sci] + NON_ANIMAL
        with torch.no_grad():
            t = self.model.encode_text(self.tok(texts).to(self.dev)); self.t = t / t.norm(dim=-1, keepdim=True)
        self.labels = [CANDIDATES[n] for n in self.sci] + ["(not an animal)"] * len(NON_ANIMAL)

    @staticmethod
    def crop(frame_bgr, box_px, ctx=1.7, min_side=64):
        x, y, w, h = box_px; s = max(w, h, min_side / ctx) * ctx; cx, cy = x + w / 2, y + h / 2
        H, W = frame_bgr.shape[:2]
        x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)); x1, y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
        return cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)

    @torch.no_grad()
    def probs(self, crops_rgb, T=100.0):
        x = torch.stack([self.pre(Image.fromarray(cv2.resize(c, (224, 224), interpolation=cv2.INTER_CUBIC))) for c in crops_rgb]).to(self.dev)
        f = self.model.encode_image(x); f = f / f.norm(dim=-1, keepdim=True)
        p = (T * f @ self.t.T).softmax(-1).cpu().numpy()
        n = len(self.sci)   # merge the non-animal prompts into one class
        return np.c_[p[:, :n], p[:, n:].sum(1)]

    def classify_track(self, crops_rgb):
        """Average probabilities over a track's crops -> (sci_name or None, prob, full dict)"""
        p = self.probs(crops_rgb).mean(0); names = self.sci + ["(not an animal)"]
        d = {n: float(v) for n, v in sorted(zip(names, p), key=lambda t: -t[1])}
        top = max(d, key=d.get); return (None if top == "(not an animal)" else top), d[top], d
