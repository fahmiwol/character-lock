"""Download the licence-clean face models (YuNet MIT, SFace Apache-2.0) from OpenCV Zoo into ./models."""
import hashlib, os, sys, urllib.request
BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
FILES = {"face_detection_yunet_2023mar.onnx": "face_detection_yunet/", "face_recognition_sface_2021dec.onnx": "face_recognition_sface/"}
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(out, exist_ok=True)
for name, sub in FILES.items():
    p = os.path.join(out, name)
    if not os.path.exists(p):
        urllib.request.urlretrieve(BASE + sub + name, p)
    print(name, hashlib.sha256(open(p, "rb").read()).hexdigest())
