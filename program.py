import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from twilio.rest import Client
from dotenv import load_dotenv
load_dotenv()


# ======================================
# 1️⃣ Twilio Configuration
# ======================================
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")
TO_PHONE_NUMBER = os.getenv("TO_PHONE_NUMBER")

twilio_client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)


twilio_client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)

# ======================================
# 2️⃣ Load Vehicle Detection Model
# ======================================
print("🚗 Loading MobileNet SSD...")

MODEL_DIR = r"D:\project_iot\models\MobileNet-SSD-master"

net = cv2.dnn.readNetFromCaffe(
    os.path.join(MODEL_DIR, "deploy.prototxt"),
    os.path.join(MODEL_DIR, "mobilenet_iter_73000.caffemodel")
)

CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor"
]

VEHICLE_CLASSES = ["car", "motorbike", "bus", "truck"]

print("✅ Vehicle detector ready")

# ======================================
# 3️⃣ Load Trash Classifier
# ======================================
print("🗑️ Loading Trash Classifier...")
trash_model = load_model(r"D:\project_iot\trash_classifier_model.h5")
print("✅ Trash classifier ready")

# ======================================
# 4️⃣ Output Directory
# ======================================
OUTPUT_DIR = "trash_detected"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ======================================
# 5️⃣ Video Input
# ======================================
cap = cv2.VideoCapture(r"D:\project_iot\data\video4.mp4")

frame_id = 0
trash_detected = False

# ======================================
# 6️⃣ Main Loop
# ======================================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    h, w = frame.shape[:2]

    # -----------------------------
    # Vehicle Detection (per frame)
    # -----------------------------
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        0.007843,
        (300, 300),
        127.5
    )

    net.setInput(blob)
    detections = net.forward()

    vehicle_boxes = []

    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        cls_id = int(detections[0, 0, i, 1])
        label = CLASSES[cls_id]

        if conf > 0.4 and label in VEHICLE_CLASSES:
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)

            vehicle_boxes.append((x1, y1, x2, y2, conf, label))

    if not vehicle_boxes:
        cv2.imshow("Trash Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    # ------------------------------------
    # Trash Detection (BELOW vehicle ONLY)
    # ------------------------------------
    for (x1, y1, x2, y2, vconf, label) in vehicle_boxes:

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        veh_width = x2 - x1

        # 🔥 BELOW region (tight & reliable)
        by1 = y2
        by2 = min(h, y2 + int(veh_width * 0.8))
        bx1 = max(0, x1 - int(veh_width * 0.25))
        bx2 = min(w, x2 + int(veh_width * 0.25))

        below_roi = frame[by1:by2, bx1:bx2]

        # Visualize below ROI
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 0), 2)

        if below_roi.size == 0:
            continue

        resized = cv2.resize(below_roi, (128, 128))
        normalized = resized / 255.0
        input_tensor = np.expand_dims(normalized, axis=0)

        trash_conf = trash_model.predict(input_tensor, verbose=0)[0][0]

        print(
            f"Frame {frame_id} | "
            f"Vehicle={label} ({vconf:.2f}) | "
            f"Trash={trash_conf:.2f}"
        )

        if trash_conf > 0.5:
            print("🚨 TRASH DETECTED BELOW VEHICLE!")

            cv2.putText(
                frame, "TRASH DETECTED",
                (40, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

            snapshot = os.path.join(
                OUTPUT_DIR, f"trash_{frame_id}.jpg"
            )
            cv2.imwrite(snapshot, frame)

            try:
                twilio_client.messages.create(
                    body="🚨 Trash detected from a vehicle. Fine issued.",
                    from_=TWILIO_PHONE_NUMBER,
                    to=TO_PHONE_NUMBER
                )
                print("✅ SMS sent")
            except Exception as e:
                print("⚠️ SMS failed:", e)

            trash_detected = True
            break

    if trash_detected:
        print("🛑 Processing stopped.")
        break

    cv2.imshow("Trash Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ======================================
# 7️⃣ Cleanup
# ======================================
cap.release()
cv2.destroyAllWindows()
