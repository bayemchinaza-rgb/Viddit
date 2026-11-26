# Viddit

Browser based semantic segmentation for images, video, and a live camera. The app runs inference locally in the browser with ONNX Runtime Web.

## Model

Viddit is configured for the Ultralytics YOLO26m semantic segmentation model trained on Cityscapes. It labels each pixel as one of 19 road scene classes. The exported ONNX file is named `yolo26m-sem.onnx` and is loaded from this folder at runtime. The current model file is included in this project folder.

Create the ONNX model with Python 3.10 or newer:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python export_model.py
```

The first export downloads the pretrained checkpoint and can take a while. Keep the resulting model file beside `index.html` and `app.js` when publishing the site. Review Ultralytics licensing terms before distributing the model or using it commercially.

## Run locally

Serve this folder over HTTP (for example, with `py -m http.server 8000`) and open `http://localhost:8000`. Camera access requires localhost or HTTPS.

The supplied `yolo26n-seg.onnx` is the previous instance segmentation model; this semantic-only version expects `yolo26m-sem.onnx` instead.

