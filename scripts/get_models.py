"""Download the models into ./models: YuNet (MIT) + SFace (Apache-2.0) from OpenCV Zoo for faces,
MediaPipe Pose Landmarker (full) for the marks gate (check its model card licence before commercial use)."""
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
POSE = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
p = os.path.join(out, "pose_landmarker_full.task")
if not os.path.exists(p):
    urllib.request.urlretrieve(POSE, p)
print("pose_landmarker_full.task", hashlib.sha256(open(p, "rb").read()).hexdigest())
