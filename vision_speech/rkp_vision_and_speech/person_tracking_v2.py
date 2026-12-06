import cv2
import numpy as np
import sqlite3
import time

from pathlib import Path
from collections import defaultdict, deque
from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

YOLO_MODEL = ROOT / "yolo26n.pt"
YUNET_MODEL = ROOT / "yunet.onnx"
SFACE_MODEL = ROOT / "sface.onnx"

DATABASE = ROOT / "identities.sqlite3"

CAMERA_INDEX = 0

CONFIDENCE = 0.35
IMAGE_SIZE = 640

FACE_THRESHOLD = 0.50
FACE_MARGIN = 0.06

CENTER_MARGIN = 0.15


# ==========================================
# DATABASE
# ==========================================

def initialize_database():

    with sqlite3.connect(DATABASE) as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS identities (
                name TEXT COLLATE NOCASE,
                embedding BLOB NOT NULL
            )
        """)


def load_gallery():

    gallery = defaultdict(list)

    with sqlite3.connect(DATABASE) as db:

        rows = db.execute(
            "SELECT name, embedding FROM identities"
        ).fetchall()

    for name, blob in rows:

        vector = np.frombuffer(
            blob,
            dtype=np.float32
        ).copy()

        gallery[name].append(vector)

    return gallery


def save_identity(name, embedding):

    with sqlite3.connect(DATABASE) as db:

        db.execute(
            "INSERT INTO identities VALUES (?, ?)",
            (name, embedding.astype(np.float32).tobytes())
        )


# ==========================================
# FACE RECOGNITION
# ==========================================

def recognize_face(embedding, gallery):

    scores = []

    for name, references in gallery.items():

        score = max(
            float(np.dot(embedding, reference))
            for reference in references
        )

        scores.append((score, name))

    scores.sort(reverse=True)

    if not scores:
        return None

    best_score, best_name = scores[0]

    if best_score < FACE_THRESHOLD:
        return None

    if len(scores) > 1:

        second_score = scores[1][0]

        if best_score - second_score < FACE_MARGIN:
            return None

    return best_name


# ==========================================
# FACE TO BODY ASSOCIATION
# ==========================================

def associate_face(face, bodies):

    x, y, w, h = face[:4]

    center_x = x + w / 2
    center_y = y + h / 2

    candidates = []

    for body in bodies:

        bx1, by1, bx2, by2 = body["box"]

        body_height = by2 - by1

        inside_x = bx1 <= center_x <= bx2

        # Face must be in the upper portion of the body.
        inside_y = (
            by1 <= center_y <= by1 + 0.45 * body_height
        )

        if inside_x and inside_y:

            candidates.append(body)

    # Don't associate if multiple bodies could own this face.
    if len(candidates) != 1:
        return None

    return candidates[0]["id"]


# ==========================================
# POSITION ESTIMATION
# ==========================================

def get_position(box, frame_width):

    x1, _, x2, _ = box

    center_x = (x1 + x2) / 2

    normalized_x = center_x / frame_width

    if normalized_x < 0.5 - CENTER_MARGIN:
        return "LEFT"

    elif normalized_x > 0.5 + CENTER_MARGIN:
        return "RIGHT"

    return "CENTER"


# ==========================================
# INITIALIZATION
# ==========================================

print("Initializing RKP V2...")

initialize_database()

gallery = load_gallery()

person_model = YOLO(str(YOLO_MODEL))

face_detector = cv2.FaceDetectorYN.create(
    str(YUNET_MODEL),
    "",
    (640, 480),
    0.8,
    0.3,
    5000
)

face_recognizer = cv2.FaceRecognizerSF.create(
    str(SFACE_MODEL),
    ""
)

cap = cv2.VideoCapture(CAMERA_INDEX)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")


# ==========================================
# TRACKING STATE
# ==========================================

face_votes = defaultdict(
    lambda: deque(maxlen=7)
)

target_id = None
target_name = None

previous_time = time.time()

print("\nRKP V2 READY")

print("""
CONTROLS:

E - Enrol a new face
F - Follow a recognized person
T - Select target by name or track ID
C - Clear target
Q - Quit
""")


# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    height, width = frame.shape[:2]

    # --------------------------------------
    # 1. BODY DETECTION + TRACKING
    # --------------------------------------

    result = person_model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        verbose=False
    )[0]

    bodies = []

    if result.boxes is not None:

        boxes = result.boxes.xyxy.cpu().numpy()

        ids = (
            result.boxes.id.int().cpu().tolist()
            if result.boxes.id is not None
            else [None] * len(boxes)
        )

        for box, track_id in zip(boxes, ids):

            if track_id is None:
                continue

            bodies.append({
                "id": int(track_id),
                "box": tuple(map(int, box))
            })

    # --------------------------------------
    # 2. FACE DETECTION
    # --------------------------------------

    face_detector.setInputSize((width, height))

    _, faces = face_detector.detect(frame)

    face_data = []

    if faces is not None:

        for face in faces:

            x, y, w, h = map(int, face[:4])

            if min(w, h) < 45:
                continue

            aligned = face_recognizer.alignCrop(
                frame,
                face
            )

            embedding = face_recognizer.feature(
                aligned
            ).flatten()

            embedding = embedding.astype(np.float32)

            embedding /= max(
                np.linalg.norm(embedding),
                1e-8
            )

            name = recognize_face(
                embedding,
                gallery
            )

            face_data.append({
                "face": face,
                "embedding": embedding,
                "name": name
            })

    # --------------------------------------
    # 3. FACE-TO-BODY ASSOCIATION
    # --------------------------------------

    current_people = {}

    for item in face_data:

        body_id = associate_face(
            item["face"],
            bodies
        )

        if body_id is None:
            continue

        if item["name"] is not None:

            face_votes[body_id].append(item["name"])

        else:

            face_votes[body_id].append(None)

        votes = list(face_votes[body_id])

        recognized = [
            name for name in votes
            if name is not None
        ]

        stable_name = None

        if recognized:

            candidate = max(
                set(recognized),
                key=recognized.count
            )

            if recognized.count(candidate) >= 3:
                stable_name = candidate

        current_people[body_id] = {
            "name": stable_name,
            "embedding": item["embedding"]
        }

    # --------------------------------------
    # 4. TARGET REBINDING
    # --------------------------------------

    # If the selected person reappears with a new
    # body ID, use face recognition to reconnect.

    if target_name is not None:

        matches = [
            body_id
            for body_id, person in current_people.items()
            if person["name"] == target_name
        ]

        if len(matches) == 1:

            target_id = matches[0]

    # --------------------------------------
    # 5. DRAW BODY TRACKS
    # --------------------------------------

    visible_target = False

    for body in bodies:

        track_id = body["id"]

        x1, y1, x2, y2 = body["box"]

        person = current_people.get(track_id, {})

        name = person.get("name")

        is_target = (
            target_id is not None
            and track_id == target_id
        )

        if is_target:

            color = (0, 255, 0)
            visible_target = True

        else:

            color = (0, 165, 255)

        label = f"PERSON {track_id}"

        if name:
            label += f" | {name}"

        if is_target:
            label += " | TARGET"

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            3 if is_target else 2
        )

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        if is_target:

            position = get_position(
                body["box"],
                width
            )

            cv2.putText(
                frame,
                f"TARGET POSITION: {position}",
                (15, height - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    # --------------------------------------
    # 6. TARGET STATUS
    # --------------------------------------

    if target_id is not None and not visible_target:

        cv2.putText(
            frame,
            "TARGET LOST - SEARCHING",
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    elif target_id is None:

        cv2.putText(
            frame,
            "NO TARGET SELECTED",
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    # --------------------------------------
    # 7. FPS
    # --------------------------------------

    now = time.time()

    fps = 1 / max(now - previous_time, 1e-6)

    previous_time = now

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # --------------------------------------
    # 8. DISPLAY
    # --------------------------------------

    cv2.imshow(
        "RKP V2 - Identity + Body Tracking",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    # --------------------------------------
    # 9. KEYBOARD CONTROLS
    # --------------------------------------

    if key == ord("q"):
        break

    elif key == ord("c"):

        target_id = None
        target_name = None

        print("Target cleared.")

    elif key == ord("f"):

        recognized = {
            person["name"]
            for person in current_people.values()
            if person["name"] is not None
        }

        if len(recognized) == 1:

            target_name = next(iter(recognized))

            matches = [
                body_id
                for body_id, person in current_people.items()
                if person["name"] == target_name
            ]

            if len(matches) == 1:

                target_id = matches[0]

                print("Following:", target_name)

        else:

            print(
                "Could not uniquely identify a target. "
                "Use T to select one."
            )

    elif key == ord("t"):

        selection = input(
            "\nEnter recognized name or body track ID: "
        ).strip()

        matches = [
            (body_id, person["name"])
            for body_id, person in current_people.items()
            if person["name"] is not None
            and person["name"].casefold() == selection.casefold()
        ]

        if len(matches) == 1:

            target_id, target_name = matches[0]

        elif selection.isdigit():

            track = int(selection)

            if any(b["id"] == track for b in bodies):

                target_id = track

                target_name = current_people.get(
                    track, {}
                ).get("name")

            else:

                print("Track ID not currently visible.")

        else:

            print("Could not find that person.")

    elif key == ord("e"):

        if len(face_data) == 1:

            item = face_data[0]

            body_id = associate_face(
                item["face"],
                bodies
            )

            if body_id is not None:

                name = input(
                    "\nEnter person's name: "
                ).strip()

                if name:

                    if any(
                        existing.casefold() == name.casefold()
                        for existing in gallery
                    ):

                        print("Name already enrolled.")

                    else:

                        save_identity(
                            name,
                            item["embedding"]
                        )

                        gallery[name].append(
                            item["embedding"].copy()
                        )

                        print("Enrolled:", name)

            else:

                print("Could not uniquely associate face with body.")

        else:

            print("Enrollment requires exactly one visible face.")


# ==========================================
# CLEANUP
# ==========================================

cap.release()

cv2.destroyAllWindows()

print("RKP V2 stopped.")
