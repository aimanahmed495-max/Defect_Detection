"""Web demo (Gradio): upload a fabric strip, see detected defects. Also exposes an API automatically.
Run locally:  python app.py      (needs weights/best.pt)      Hosted: Hugging Face Space (sdk: gradio, app_file: app.py)
"""
import os, time
import cv2, gradio as gr
from ultralytics import YOLO
from predict import detect, draw, zoom_crops

WEIGHTS = os.environ.get("WEIGHTS", "weights/best.pt")
model = YOLO(WEIGHTS)


def run(image, conf):
    if image is None: return None, [], [], "Upload an image first."
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
    t0 = time.time(); dets = detect(model, bgr, conf); ms = (time.time() - t0) * 1000
    rows = [[d["cls"], d["conf"], *d["box"]] for d in dets]
    shown = cv2.cvtColor(draw(bgr, dets), cv2.COLOR_BGR2RGB)
    crops = zoom_crops(bgr, dets)
    gallery = [(img, caption) for caption, img in crops]
    return shown, gallery, rows, f"{len(dets)} detections in {ms:.0f} ms (whole image, CPU/GPU depending on host)"


demo = gr.Interface(
    fn=run,
    inputs=[gr.Image(type="numpy", label="Fabric strip (e.g. an AITEX image)"), gr.Slider(0.05, 0.95, value=0.4, step=0.05, label="Confidence threshold")],
    outputs=[gr.Image(label="Predictions (full strip)"), gr.Gallery(label="Zoomed detections", columns=4, height=260), gr.Dataframe(headers=["class", "confidence", "x0", "y0", "x1", "y1"], label="Detections"), gr.Textbox(label="Timing")],
    title="Fabric defect detector (YOLO11n on AITEX)",
    description="Detects fuzzy ball, nep, broken pick, cut selvage and broken end. Image is tiled into 256x256 pieces; boxes are stitched back together.",
    allow_flagging="never",
)
if __name__ == "__main__":
    demo.launch(show_api=False)
