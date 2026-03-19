from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import cv2, numpy as np, os, base64

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Search for images/ folder in multiple possible locations automatically
def find_images_dir():
    candidates = [
        os.path.join(BASE_DIR, "images"),
        os.path.join(os.path.dirname(BASE_DIR), "images"),
        os.path.join(os.path.dirname(BASE_DIR), "crowdsense_ai", "images"),
        os.path.join(BASE_DIR, "..", "images"),
        "/opt/render/project/src/images",        # Render.com path
        "/opt/render/project/src/crowdsense_ai/images",
    ]
    for p in candidates:
        p = os.path.normpath(p)
        if os.path.isdir(p):
            return p
    # Last resort: walk filesystem looking for folder containing 12b.jpg
    for search_root in [BASE_DIR, os.path.dirname(BASE_DIR), os.getcwd()]:
        for root, dirs, files in os.walk(search_root):
            if "12b.jpg" in files or "meenakshi.jpg" in files:
                return root
    return os.path.join(BASE_DIR, "images")

IMG_DIR = find_images_dir()

model = YOLO("yolov8n.pt")

# ── Data registry ─────────────────────────────────────────────────────────────
BUS_DATA = {
    "12b": {
        "label":        "12B",
        "route":        "Thiruvanmiyur → Broadway",
        "destination":  "Broadway",
        "capacity":     80,
        "next_arrival": "5 mins",
        "best_time":    "10:00 AM – 11:00 AM",
    },
    "21g": {
        "label":        "21G",
        "route":        "Adyar → Koyambedu",
        "destination":  "Koyambedu",
        "capacity":     80,
        "next_arrival": "8 mins",
        "best_time":    "9:00 AM – 10:00 AM",
    },
    "142": {
        "label":        "142",
        "route":        "Anna Nagar → T.Nagar",
        "destination":  "T.Nagar",
        "capacity":     60,
        "next_arrival": "3 mins",
        "best_time":    "7:00 AM – 8:00 AM",
    },
    "29c": {
        "label":        "29C",
        "route":        "Tambaram → Chennai Central",
        "destination":  "Chennai Central",
        "capacity":     80,
        "next_arrival": "12 mins",
        "best_time":    "8:00 AM – 9:00 AM",
    },
}

HOSPITAL_DATA = {
    "appolo": {
        "label":     "Apollo Hospital",
        "location":  "Greams Road, Chennai",
        "type":      "Multi-Specialty",
        "best_time": "2:00 PM – 4:00 PM",
        "capacity":  200,
    },
    "meridian": {
        "label":     "Meridian Hospital",
        "location":  "Anna Nagar, Chennai",
        "type":      "General",
        "best_time": "11:00 AM – 1:00 PM",
        "capacity":  150,
    },
    "rajiv": {
        "label":     "Rajiv Gandhi Govt. Hospital",
        "location":  "Park Town, Chennai",
        "type":      "Government",
        "best_time": "6:00 AM – 8:00 AM",
        "capacity":  300,
    },
}

TEMPLE_DATA = {
    "meenakshi": {
        "label":     "Meenakshi Amman Temple",
        "location":  "Madurai",
        "deity":     "Goddess Meenakshi",
        "best_time": "6:00 AM – 8:00 AM",
        "capacity":  500,
    },
    "palani": {
        "label":     "Palani Murugan Temple",
        "location":  "Palani, Dindigul",
        "deity":     "Lord Murugan",
        "best_time": "5:00 AM – 7:00 AM",
        "capacity":  400,
    },
    "ramanathaswamy": {
        "label":     "Ramanathaswamy Temple",
        "location":  "Rameswaram",
        "deity":     "Lord Shiva",
        "best_time": "5:00 AM – 7:00 AM",
        "capacity":  600,
    },
}

ALL_DATA = {}
for k, v in BUS_DATA.items():
    ALL_DATA[k] = {**v, "category": "bus"}
for k, v in HOSPITAL_DATA.items():
    ALL_DATA[k] = {**v, "category": "hospital"}
for k, v in TEMPLE_DATA.items():
    ALL_DATA[k] = {**v, "category": "temple"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def img_path(name):
    """Find image file — tries all common extensions."""
    for ext in ["jpg", "jpeg", "png", "webp", "JPG", "JPEG", "PNG"]:
        p = os.path.join(IMG_DIR, f"{name}.{ext}")
        if os.path.exists(p):
            return p
    return None


def run_yolo(path, conf=0.15, annotate=False):
    """
    Run YOLO person detection.
    conf=0.15 catches partial/occluded/indoor people missed at default 0.25.
    Returns (count, annotated_base64_or_None).
    """
    img = cv2.imread(path)
    if img is None:
        return 0, None

    # Resize very large images to speed up inference
    h, w = img.shape[:2]
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    results = model(img, conf=conf, verbose=False)
    count   = sum(
        1 for r in results
        for box in r.boxes
        if int(box.cls[0]) == 0   # class 0 = person
    )

    ann_b64 = None
    if annotate:
        annotated = results[0].plot()
        _, buf    = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
        ann_b64   = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

    return count, ann_b64


# ── Per-category crowd thresholds ─────────────────────────────────────────────

def bus_status(count):
    """User-defined: >45 High | 20–45 Medium | <20 Low"""
    if count > 45:   return "High"
    elif count >= 20: return "Medium"
    else:             return "Low"


def hospital_status(count):
    """>30 High | 10–30 Medium | <10 Low"""
    if count > 30:   return "High"
    elif count >= 10: return "Medium"
    else:             return "Low"


def temple_status(count):
    """>40 High | 15–40 Medium | <15 Low"""
    if count > 40:   return "High"
    elif count >= 15: return "Medium"
    else:             return "Low"


def queue_risk(count):
    """Returns (crowd_status, density, risk_level) for upload."""
    if count > 20:   return "High",   "High",   "Critical"
    elif count >= 10: return "Medium", "Medium", "Crowded"
    elif count >= 5:  return "Medium", "Medium", "Moderate"
    else:             return "Low",    "Low",    "Safe"


def encode_image(path):
    try:
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        ext  = path.rsplit(".", 1)[-1].lower()
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        return f"data:{mime};base64,{data}"
    except Exception:
        return ""


# ── Analysis builders ─────────────────────────────────────────────────────────

def analyze_bus(key, meta):
    path             = img_path(key)
    count, annotated = run_yolo(path, conf=0.15, annotate=True) if path else (0, None)
    status           = bus_status(count)
    capacity         = meta.get("capacity", 80)
    pct              = min(int(count / capacity * 100), 100)

    print(f"[BUS] {key.upper()} | img={path} | people={count} | status={status}")

    return {
        "key":          key,
        "label":        meta["label"],
        "route":        meta["route"],
        "destination":  meta["destination"],
        "capacity":     capacity,
        "next_arrival": meta["next_arrival"],
        "best_time":    meta["best_time"],
        "count":        count,
        "status":       status,
        "wait":         count * 2,
        "pct":          pct,
        "image":        encode_image(path) if path else "",
        "annotated":    annotated or "",
    }


def analyze_place(key, meta, status_fn):
    path        = img_path(key)
    count, _    = run_yolo(path, conf=0.15) if path else (0, None)
    status      = status_fn(count)

    print(f"[PLACE] {key} | img={path} | people={count} | status={status}")

    result = {
        "key":       key,
        "label":     meta["label"],
        "location":  meta.get("location", ""),
        "best_time": meta["best_time"],
        "count":     count,
        "capacity":  meta.get("capacity", 100),
        "status":    status,
        "wait":      count * 2,
        "image":     encode_image(path) if path else "",
    }
    if "deity" in meta: result["deity"] = meta["deity"]
    if "type"  in meta: result["type"]  = meta["type"]
    return result


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def home():      return render_template("index.html")

@app.route("/bus")
def bus():       return render_template("bus.html")

@app.route("/hospital")
def hospital():  return render_template("hospital.html")

@app.route("/temple")
def temple():    return render_template("temple.html")

@app.route("/queue")
def queue():     return render_template("queue.html")


@app.route("/dashboard")
def dashboard(): return render_template("dashboard.html")


@app.route("/api/summary")
def api_summary():
    """Run YOLO on all stored images and return aggregated stats for dashboard."""
    results = []

    for k, v in BUS_DATA.items():
        p = img_path(k)
        count, _ = run_yolo(p, conf=0.15) if p else (0, None)
        results.append({
            "key": k, "label": v["label"], "category": "Bus",
            "count": count, "status": bus_status(count),
            "capacity": v.get("capacity", 80),
            "location": v.get("destination", "")
        })

    for k, v in HOSPITAL_DATA.items():
        p = img_path(k)
        count, _ = run_yolo(p, conf=0.15) if p else (0, None)
        results.append({
            "key": k, "label": v["label"], "category": "Hospital",
            "count": count, "status": hospital_status(count),
            "capacity": v.get("capacity", 200),
            "location": v.get("location", "")
        })

    for k, v in TEMPLE_DATA.items():
        p = img_path(k)
        count, _ = run_yolo(p, conf=0.15) if p else (0, None)
        results.append({
            "key": k, "label": v["label"], "category": "Temple",
            "count": count, "status": temple_status(count),
            "capacity": v.get("capacity", 500),
            "location": v.get("location", "")
        })

    total_people  = sum(r["count"] for r in results)
    high_count    = sum(1 for r in results if r["status"] == "High")
    medium_count  = sum(1 for r in results if r["status"] == "Medium")
    low_count     = sum(1 for r in results if r["status"] == "Low")
    busiest       = max(results, key=lambda x: x["count"], default={"label": "N/A", "count": 0})
    avg_wait      = round(sum(r["count"] * 2 for r in results) / len(results)) if results else 0

    return jsonify({
        "locations":    results,
        "total_people": total_people,
        "high_count":   high_count,
        "medium_count": medium_count,
        "low_count":    low_count,
        "busiest":      busiest,
        "avg_wait":     avg_wait,
        "total_locations": len(results),
        "timestamp":    __import__("datetime").datetime.now().strftime("%H:%M:%S")
    })


@app.route("/api/bus")
def api_bus():
    q = request.args.get("q", "").lower().strip().replace(" ", "")
    if q not in BUS_DATA:
        available = ", ".join(k.upper() for k in BUS_DATA)
        return jsonify({"error": f"Bus '{q.upper()}' not found. Available: {available}"}), 404
    return jsonify(analyze_bus(q, BUS_DATA[q]))


@app.route("/api/hospitals")
def api_hospitals():
    return jsonify([analyze_place(k, v, hospital_status) for k, v in HOSPITAL_DATA.items()])


@app.route("/api/temples")
def api_temples():
    return jsonify([analyze_place(k, v, temple_status) for k, v in TEMPLE_DATA.items()])


@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file  = request.files["image"]
    npimg = np.frombuffer(file.read(), np.uint8)
    img   = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Could not read image"}), 400

    h, w = img.shape[:2]
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        img   = cv2.resize(img, (int(w * scale), int(h * scale)))

    results   = model(img, conf=0.15, verbose=False)
    count     = sum(1 for r in results for box in r.boxes if int(box.cls[0]) == 0)
    annotated = results[0].plot()
    _, buf    = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_b64   = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

    crowd, density, risk = queue_risk(count)
    print(f"[UPLOAD] people={count} | risk={risk}")

    return jsonify({
        "people":       count,
        "status":       crowd,
        "density":      density,
        "risk":         risk,
        "waiting_time": count * 2,
        "annotated":    img_b64,
    })


@app.route("/api/capture", methods=["POST"])
def api_capture():
    """Receive a base64 webcam frame, run YOLO, return annotated result."""
    data = request.get_json()
    if not data or "frame" not in data:
        return jsonify({"error": "No frame received"}), 400

    # Decode base64 → numpy image
    b64 = data["frame"].split(",")[-1]   # strip "data:image/...;base64,"
    npimg = np.frombuffer(base64.b64decode(b64), np.uint8)
    img   = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Could not decode frame"}), 400

    h, w = img.shape[:2]
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        img   = cv2.resize(img, (int(w * scale), int(h * scale)))

    results   = model(img, conf=0.15, verbose=False)
    count     = sum(1 for r in results for box in r.boxes if int(box.cls[0]) == 0)
    annotated = results[0].plot()
    _, buf    = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    img_b64   = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

    crowd, density, risk = queue_risk(count)

    return jsonify({
        "people":       count,
        "status":       crowd,
        "density":      density,
        "risk":         risk,
        "waiting_time": count * 2,
        "annotated":    img_b64,
    })


@app.route("/api/camera_frame", methods=["POST"])
def api_camera_frame():
    """
    Receive a base64 JPEG frame from browser webcam,
    run YOLO, return annotated frame + count + status.
    Accepts JSON: { "frame": "data:image/jpeg;base64,..." , "category": "bus|hospital|temple|queue" }
    """
    data = request.get_json(force=True)
    if not data or "frame" not in data:
        return jsonify({"error": "No frame received"}), 400

    # Decode base64 image
    try:
        header, b64 = data["frame"].split(",", 1)
        npimg = np.frombuffer(base64.b64decode(b64), np.uint8)
        img   = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    except Exception as e:
        return jsonify({"error": f"Frame decode error: {e}"}), 400

    if img is None:
        return jsonify({"error": "Could not decode frame"}), 400

    # Resize if large
    h, w = img.shape[:2]
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        img   = cv2.resize(img, (int(w * scale), int(h * scale)))

    results   = model(img, conf=0.15, verbose=False)
    count     = sum(1 for r in results for box in r.boxes if int(box.cls[0]) == 0)

    # Draw bounding boxes
    annotated = results[0].plot()
    _, buf    = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    ann_b64   = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

    # Determine status based on category
    category = data.get("category", "queue")
    if category == "bus":
        status = bus_status(count)
        crowd, density, risk = status, status, ("Critical" if status=="High" else ("Moderate" if status=="Medium" else "Safe"))
    elif category == "hospital":
        status = hospital_status(count)
        crowd, density, risk = status, status, ("Critical" if status=="High" else ("Moderate" if status=="Medium" else "Safe"))
    elif category == "temple":
        status = temple_status(count)
        crowd, density, risk = status, status, ("Critical" if status=="High" else ("Moderate" if status=="Medium" else "Safe"))
    else:
        crowd, density, risk = queue_risk(count)
        status = crowd

    print(f"[CAMERA] category={category} | people={count} | status={status}")

    return jsonify({
        "people":       count,
        "status":       status,
        "crowd":        crowd,
        "density":      density,
        "risk":         risk,
        "waiting_time": count * 2,
        "annotated":    ann_b64,
    })


@app.route("/api/suggest")
def api_suggest():
    q       = request.args.get("q", "").lower().strip()
    matches = [k for k in ALL_DATA if k.startswith(q) or q in k]
    return jsonify([{"key": k, "label": ALL_DATA[k]["label"]} for k in matches[:8]])


# ── Debug: check which images are found ──────────────────────────────────────
@app.route("/api/debug")
def api_debug():
    report = {}
    for key in ALL_DATA:
        p = img_path(key)
        report[key] = {"found": p is not None, "path": p or "NOT FOUND"}
    return jsonify(report)


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  CrowdSenseAI — Flask Server")
    print("=" * 55)
    print(f"  Images folder : {IMG_DIR}")
    if os.path.exists(IMG_DIR):
        files = os.listdir(IMG_DIR)
        print(f"  Images found  : {files}")
        # Check each key
        for key in ALL_DATA:
            p = img_path(key)
            status = f"✅ {p}" if p else "❌ NOT FOUND"
            print(f"    [{key}] {status}")
    else:
        print("  ❌ images/ folder NOT FOUND!")
    print(f"\n  Open: http://127.0.0.1:5000")
    print(f"  Debug: http://127.0.0.1:5000/api/debug")
    print("=" * 55 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)