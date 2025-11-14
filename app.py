from flask import Flask, render_template, request, redirect, url_for
from ultralytics import YOLO
import cv2
import os
import logging

UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
CONFIDENCE_THRESHOLD = 0.4
BASELINE_MODEL_PATH = "yolov8n-cls.pt"
SOTA_MODEL_PATH = "yolov8m.pt"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
logging.basicConfig(level=logging.INFO)

try:
    baseline_model = YOLO(BASELINE_MODEL_PATH)
    sota_model = YOLO(SOTA_MODEL_PATH)
    logging.info(f"Loaded models: {BASELINE_MODEL_PATH}, {SOTA_MODEL_PATH}")
except Exception as e:
    logging.error(f"Error loading models: {e}")

def allowed_file(filename):
    return "." in filename and \
           filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_detection_image(model, img_path, save_path):
    results = model(img_path)[0]
    annotated_img = results.plot()
    cv2.imwrite(save_path, annotated_img)
    return results

def format_classification_results(results, model):
    pred_class_id = int(results.probs.argmax())
    confidence = float(results.probs.max())
    class_name = model.names[pred_class_id]
    return [{"class": class_name, "confidence": round(confidence, 2)}]


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return render_template("index.html", error="No file part in the request.")

    file = request.files["file"]
    if file.filename == "":
        return render_template("index.html", error="No file selected.")

    if not allowed_file(file.filename):
        return render_template("index.html", error="File type not allowed. Please upload a JPG or PNG.")

    original_filename = file.filename
    img_path = os.path.join(app.config["UPLOAD_FOLDER"], original_filename)
    file.save(img_path)
    logging.info(f"File saved to {img_path}")

    baseline_filename = "baseline_" + original_filename
    sota_filename = "sota_" + original_filename

    baseline_img_path = os.path.join(app.config["UPLOAD_FOLDER"], baseline_filename)
    sota_img_path = os.path.join(app.config["UPLOAD_FOLDER"], sota_filename)

    try:
        baseline_results = baseline_model(img_path)[0]

        baseline_objects = []
        if hasattr(baseline_results, "probs"):
            pred_class_id = baseline_results.probs.top1
            confidence = float(baseline_results.probs.top1conf)
            class_name = baseline_model.names[pred_class_id]
            baseline_objects.append({"class": class_name, "confidence": round(confidence, 2)})
        else:
            logging.warning("Baseline model returned no classification probabilities.")


        cv2.imwrite(baseline_img_path, cv2.imread(img_path))

        sota_results = sota_model(img_path)[0]

        annotated_img = sota_results.plot()
        cv2.imwrite(sota_img_path, annotated_img)

        sota_objects = []
        if sota_results.boxes is not None:
            for box, score, class_id in zip(sota_results.boxes.xyxy, sota_results.boxes.conf, sota_results.boxes.cls):
                if float(score) >= CONFIDENCE_THRESHOLD:
                    class_name = sota_model.names[int(class_id)]
                    sota_objects.append({"class": class_name, "confidence": round(float(score), 2)})

        return render_template(
            "result.html",
            original_img=img_path,
            baseline_img=baseline_img_path,
            sota_img=sota_img_path,
            baseline_objects=baseline_objects,
            sota_objects=sota_objects
        )

    except Exception as e:
        logging.error(f"Error during model processing: {e}")
        return render_template("index.html", error=f"An error occurred during detection: {e}")


if __name__ == "__main__":
    app.run(debug=True)