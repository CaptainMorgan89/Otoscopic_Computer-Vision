"""Prediction core of the otoscopy prototype.

No user interface in this file. The Streamlit app (app.py), the parity check and any later
interface (for example a phone backend) all call the same OtoPredictor class, so they all
give the same answer for the same photo.

Files it needs in the export folder (written by Cell 8b of the notebook):
    model.pt            the trained network (TorchScript, so no architecture code is needed here)
    model_config.json   class names, image size, normalisation, blur settings, confidence threshold
"""
import io
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_image(source):
    """Opens a path, raw bytes or an open file as an RGB image (same .convert("RGB") as the notebook)."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    img = Image.open(source)
    img.load()
    return img.convert("RGB")


def summarise_probs(probs, classes, display, threshold):
    """Turns one row of class probabilities into the answer the interface shows."""
    probs = [float(p) for p in probs]
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    ranking = [{"class": classes[i], "name": display[classes[i]], "prob": probs[i]} for i in order]
    conf = ranking[0]["prob"]
    margin = conf - ranking[1]["prob"] if len(ranking) > 1 else conf
    return {
        "label": ranking[0]["class"],
        "name": ranking[0]["name"],
        "confidence": conf,                                  # probability of the top class
        "margin": margin,                                    # gap to the second class
        "uncertain": conf < threshold,                       # below the threshold: show "not sure"
        "ranking": ranking,                                  # all classes, most likely first
        "probabilities": {classes[i]: probs[i] for i in range(len(probs))},
    }


class OtoPredictor:
    def __init__(self, export_dir):
        export_dir = Path(export_dir)
        cfg_file, model_file = export_dir / "model_config.json", export_dir / "model.pt"
        if not cfg_file.exists() or not model_file.exists():
            raise FileNotFoundError(
                f"model.pt and model_config.json were not found in {export_dir}. Run Cell 8b of the notebook first.")
        self.cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.classes = self.cfg["class_names"]
        names = self.cfg.get("display_names", {})
        self.display = {c: names.get(c, c.replace("_", " ")) for c in self.classes}
        self.threshold = float(self.cfg.get("confidence_threshold", 0.6))
        self.model = torch.jit.load(str(model_file), map_location="cpu").eval()

        size, blur = self.cfg["image_size"], self.cfg["gaussian_blur"]
        # Exactly the evaluation transform of the notebook (eval_tf in Cell 6): resize, light denoising, normalise.
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.GaussianBlur(kernel_size=blur["kernel_size"], sigma=blur["sigma"]),
            transforms.ToTensor(),
            transforms.Normalize(self.cfg["mean"], self.cfg["std"]),
        ])

    @torch.no_grad()
    def predict_batch(self, images, apply_exif=True, threshold=None):
        """images: list of RGB PIL images. Returns one result dictionary per image.

        apply_exif=True turns phone photos upright using their EXIF tag. The dataset images were read without it,
        so the parity check switches it off to copy the notebook exactly.
        """
        thr = self.threshold if threshold is None else threshold
        if apply_exif:
            images = [ImageOps.exif_transpose(im) for im in images]
        x = torch.stack([self.transform(im) for im in images])
        probs = torch.softmax(self.model(x).float(), dim=1).numpy()
        return [summarise_probs(p, self.classes, self.display, thr) for p in probs]

    def predict(self, image, **kw):
        return self.predict_batch([image], **kw)[0]


if __name__ == "__main__":
    # Quick use without the interface:  python predictor.py photo1.jpg photo2.png some_folder
    if len(sys.argv) < 2:
        sys.exit("Usage: python predictor.py <image or folder> [more images or folders]")
    files = []
    for a in sys.argv[1:]:
        p = Path(a)
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_TYPES) if p.is_dir() else [p]
    predictor = OtoPredictor(Path(__file__).parent / "export")
    for f in files:
        r = predictor.predict(load_image(f))
        flag = "  (not sure)" if r["uncertain"] else ""
        print(f"{f.name}: {r['name']}  {r['confidence'] * 100:.1f}%{flag}")
