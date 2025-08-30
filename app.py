from flask import Flask, render_template, request, send_file, Response
import cv2
import numpy as np
import base64
from io import BytesIO

app = Flask(__name__)

# --- Helpers: same as before (order_points, four_point_transform) ---

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))

def process_document(image):
    """ Takes a NumPy image array, returns processed grayscale image """
    orig = image.copy()
    max_height = 1000
    ratio = image.shape[0] / max_height if image.shape[0] > max_height else 1.0
    image_resized = cv2.resize(image, (int(image.shape[1] / ratio), int(image.shape[0] / ratio)))

    gray = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    blurred = cv2.bilateralFilter(gray_eq, 11, 17, 17)
    edged = cv2.Canny(blurred, 30, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    screenCnt = None
    h, w = image_resized.shape[:2]
    min_area = 0.15 * w * h
    max_area = 0.95 * w * h
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        area = cv2.contourArea(approx)
        if len(approx) == 4 and min_area < area < max_area:
            screenCnt = approx
            break

    if screenCnt is not None:
        warped = four_point_transform(orig, screenCnt.reshape(4, 2) * ratio)
    else:
        warped = orig

    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    blurred_gray = cv2.GaussianBlur(warped_gray, (5, 5), 0)
    return cv2.adaptiveThreshold(
        blurred_gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        21, 10
    )

def to_base64(image):
    _, buffer = cv2.imencode(".jpg", image)
    return base64.b64encode(buffer).decode("utf-8")

# --- Flask Routes ---

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("file")
        if not file:
            return render_template("index.html", message="⚠️ No file uploaded")

        # Read into numpy image
        npimg = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        processed = process_document(img)

        # Convert to base64 for inline preview
        input_b64 = to_base64(img)
        processed_b64 = to_base64(processed)

        return render_template(
            "index.html",
            input_image=input_b64,
            processed_image=processed_b64,
            message="✅ Document processed successfully"
        )

    return render_template("index.html")

@app.route("/download", methods=["POST"])
def download():
    """Serve processed image as download from memory"""
    npimg = np.frombuffer(request.files['file'].read(), np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    processed = process_document(img)
    _, buffer = cv2.imencode(".jpg", processed)
    return Response(buffer.tobytes(),
                    mimetype="image/jpeg",
                    headers={"Content-Disposition": "attachment;filename=processed.jpg"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000,debug=True)
