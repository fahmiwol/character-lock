"""Face detection + embedding with licence-clean models: YuNet (MIT) and SFace (Apache-2.0) from OpenCV Zoo.
No InsightFace / ArcFace weights (non-commercial). Models are downloaded by scripts/get_models.py, never committed."""
import os
import numpy as np

MODELS = os.environ.get("CHARACTER_LOCK_MODELS", os.path.join(os.path.dirname(__file__), "..", "..", "models"))
DET = "face_detection_yunet_2023mar.onnx"
REC = "face_recognition_sface_2021dec.onnx"
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".avif")


def read_image(path: str):
    import cv2
    from PIL import Image
    im = Image.open(path).convert("RGB")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


class FaceEmbedder:
    def __init__(self, models_dir: str = MODELS, min_face_px: int = 60):
        import cv2
        self.det = cv2.FaceDetectorYN.create(os.path.join(models_dir, DET), "", (320, 320), 0.8, 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(os.path.join(models_dir, REC), "")
        self.min_face_px = min_face_px

    def detect(self, img) -> list[tuple[tuple[float, float, float, float], np.ndarray]]:
        """[(box x,y,w,h in original pixels, unit embedding)] for every face at least min_face_px wide."""
        return [(d["box"], d["emb"]) for d in self.detect_full(img)]

    def detect_full(self, img) -> list[dict]:
        """Like detect, plus the 5 YuNet landmarks (right eye, left eye, nose tip, right/left mouth corner; image
        coordinates, original pixels) so the view angle of each face can be estimated."""
        import cv2
        h, w = img.shape[:2]; s = 1.0
        if max(h, w) > 1600:
            s = 1600 / max(h, w); img = cv2.resize(img, (int(w * s), int(h * s)))
        self.det.setInputSize((img.shape[1], img.shape[0]))
        _, found = self.det.detect(img)
        out = []
        for f in (found if found is not None else []):
            if f[2] / s < self.min_face_px:
                continue
            e = self.rec.feature(self.rec.alignCrop(img, f)).flatten()
            out.append({"box": tuple(float(v) / s for v in f[:4]), "emb": e / np.linalg.norm(e),
                        "lm": np.array(f[4:14], float).reshape(5, 2) / s})
        return out

    def faces(self, img) -> np.ndarray:
        """Unit embeddings of every face at least min_face_px wide (tiny full-body faces are unreliable)."""
        return np.array([e for _, e in self.detect(img)])


def list_images(target: str) -> list[str]:
    if os.path.isdir(target):
        return sorted(os.path.join(r, f) for r, _, fs in os.walk(target) for f in fs
                      if f.lower().endswith(IMG_EXT) and not f.startswith("_"))
    return [target]
