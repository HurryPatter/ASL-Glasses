"""
Data collection tool for the landmark-based ML classifier.

Captures MediaPipe hand landmarks and normalizes them into a "hand frame"
(origin at wrist, unit length = wrist-to-middle-knuckle distance, thumb
always on +x) before logging them. This is the same normalization the
rule-based fallback branch uses -- it makes the features invariant to
hand distance-from-camera, left/right hand, and arm rotation, so the
model doesn't have to learn that from data the way a pixel-based CNN did.

J and Z are motion signs (handled separately, see motion.py on the trial
branch) and are skipped here -- this collects the 24 static letters only.

Output: landmark_data.csv, one row per captured frame:
    label, person, view, p0_x, p0_y, ..., p20_x, p20_y   (3 + 42 columns)

and, for the same frames in the same order, landmark_raw.csv: what MediaPipe
returned before normalization (image and world landmarks, frame size,
handedness), with the session, timestamp, device and camera settings. The
features in landmark_data.csv are a summary that cannot be undone; if the
normalization or the motion rules change, the raw file lets every recording be
reprocessed instead of re-recorded. See dataset.RAW_HEADER.

`view` is where the camera is: `front` (a camera facing the signer, which is
every row collected before the glasses) or `firstperson` (the camera on the
signer's head, looking down at their own hands). Pass --view, or answer the
prompt. Collect first-person data only with the camera mounted where it will
be on the glasses: its position and tilt are part of what the model learns.

    python collect_data.py --view firstperson

The `person` column is asked for at startup and matters more than the row
count: a random train/test split over frames measures memorisation, because
frames within one recording are near-duplicates. Accuracy is reported by
holding out a whole person, so every row needs to say who signed it.

Collect from as many different people as you can. Measured: a second person was
worth about +10 points on an unseen signer and a fourth +4.7, while tripling the
rows from the same people was worth nothing.

When recording, tilt the hand and vary the handshape. Do NOT bother moving it
around the frame or changing distance -- the normalization below removes both
exactly, so those frames are duplicates however different they look on screen.

Controls:
  [ / ]   = previous / next letter
  SPACE   = start / stop recording for the current letter
  Q       = quit and save
"""
import argparse
import csv
import datetime
import os
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

import camera
from features import normalize_landmarks
import dataset
import hwprofile

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LETTERS = [c for c in ALPHABET if c not in ("J", "Z")]  # motion signs, skipped

# Static word signs (not fingerspelled) go here. Add new ones the same way --
# any static, single-handed handshape can be collected identically to a
# letter. Multi-character labels are what tell main.py "this is a whole
# word, not a fingerspelled character" -- no other code needs to know about
# a specific new word.
WORDS = ["ILY", "IHATEYOU", "HELLO"]

LABELS = LETTERS + WORDS

LANDMARKER_PATH = "hand_landmarker.task"
OUT_PATH = "landmark_data.csv"
CAPTURE_EVERY_N_FRAMES = 2  # avoid logging near-duplicate consecutive frames

# A camera that stops giving frames for this long has gone, not hiccuped.
CAMERA_GRACE_S = 2.0

# Past this many rows for one label, a person is mostly contributing duplicate
# frames. Measured: accuracy on an unseen signer plateaued at roughly 4,000
# training rows total, so ~100 per label per person is where effort is better
# spent on another person than on a longer take.
#
# Rows are not the whole story though. What makes a row useful is variation the
# features can actually represent, and normalize_landmarks() removes position,
# distance-from-camera and in-plane rotation exactly (verified: those change the
# 42 floats by ~1e-16). Only out-of-plane tilt and genuine handshape change
# survive. So a take should tilt the hand and vary finger curl; waving it around
# the frame contributes literally nothing.
SUGGESTED_ROWS_PER_LABEL = 100


def ask_person():
    """Who is signing. Recorded per row so accuracy can be measured by holding
    out a whole person rather than a random sample of near-duplicate frames."""
    while True:
        name = input("Who is signing? (first name, e.g. omar): ").strip().lower()
        if name and all(c.isalnum() or c in "-_" for c in name):
            return name
        print("  Please enter a single name (letters/digits, no spaces).")


def ask_view():
    while True:
        view = dataset.parse_view(input(
            "Camera view? [f]ront (camera faces the signer) or "
            "[g]lasses (camera on the signer's head): "))
        if view:
            return view
        print("  Type f or g.")


def open_output(person):
    """Append to landmark_data.csv, refusing to mix schemas."""
    if os.path.exists(OUT_PATH):
        header = dataset.read_header(OUT_PATH)
        if not dataset.has_person_column(header):
            sys.exit(
                f"{OUT_PATH} predates the `person` column. Run "
                f"`python backfill_person.py` first, then collect."
            )
        if header == dataset.PRE_VIEW_HEADER:
            n = dataset.add_view_column(OUT_PATH)
            print(f"Added the `view` column to {OUT_PATH}: its {n} existing rows "
                  f"are marked `front`.")
            header = dataset.HEADER
        if header != dataset.HEADER:
            sys.exit(f"{OUT_PATH} has an unexpected header; not appending to it.")
        csv_file = open(OUT_PATH, "a", newline="")
        return csv_file, csv.writer(csv_file)

    csv_file = open(OUT_PATH, "a", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(dataset.HEADER)
    return csv_file, writer


def open_raw_output(path=None):
    """Append to landmark_raw.csv, creating it with its header; refuse any
    other header rather than write rows under the wrong columns."""
    path = path or dataset.RAW_PATH
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    if exists and dataset.read_header(path) != dataset.RAW_HEADER:
        sys.exit(f"{path} has an unexpected header; not appending to it.")
    raw_file = open(path, "a", newline="")
    writer = csv.writer(raw_file)
    if not exists:
        writer.writerow(dataset.RAW_HEADER)
    return raw_file, writer


def camera_label(source):
    """csi, or usb with the exposure camera.py set (usb:exp10000, usb:auto),
    plus :rot180 when the picture was turned the right way up."""
    rot = ":rot180" if camera.rotation() == 180 else ""
    if source != "usb":
        return source + rot
    exposure = camera.last_usb.get("exposure")
    if exposure == "auto":
        return "usb:auto" + rot
    return (f"usb:exp{exposure}" if exposure else "usb") + rot


def main():
    p = argparse.ArgumentParser(description="Record labelled hand landmarks.")
    p.add_argument("--view", choices=dataset.VIEWS,
                   help="where the camera is (asked if not given)")
    args = p.parse_args()
    person = ask_person()
    view = args.view or ask_view()
    base_options = mp_python.BaseOptions(model_asset_path=LANDMARKER_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    source = camera.detect_source()
    cap = camera.open_camera(source=source)   # ribbon camera, else USB webcam
    mirror = camera.mirror_enabled()          # ASL_MIRROR=0: worn camera
    rotate = camera.rotation()                # ASL_ROTATE=180: upside down
    if not cap.isOpened():
        landmarker.close()
        sys.exit("ERROR: could not open the camera.\n  "
                 + camera.no_image_help(source))
    cam_label = camera_label(source)
    device = hwprofile.device_label()
    session = datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")
    # Real elapsed time, as in main.py: MediaPipe's tracker smooths across
    # frames using these timestamps, and a fixed 33ms step tells it the camera
    # runs at exactly 30fps whatever it actually does.
    start_time = time.monotonic()

    csv_file, writer = open_output(person)
    raw_file, raw_writer = open_raw_output()

    letter_idx = 0
    recording = False
    frame_count = 0
    saved_counts = {L: 0 for L in LABELS}

    print(f"Data collection ready -- signing as '{person}', view '{view}'.")
    print("[ / ] = prev/next letter | SPACE = start/stop recording | Q = quit")
    print(f"Aim for ~{SUGGESTED_ROWS_PER_LABEL} rows per label, then stop.")
    print("While recording, vary what the FEATURES can see:")
    print("  - TILT the hand toward and away from the camera")
    print("  - vary the handshape slightly: finger curl, thumb position")
    print("Moving it around the frame, closer/further, or rotating it in the")
    print("image plane does NOTHING -- the hand frame normalizes all three away.")

    camera_failed = False
    failing_since = None
    while True:
        ret, frame = cap.read()
        if not ret:
            # A dropped frame is retried; only a camera that stays silent
            # ends the session -- and says so, rather than reporting "Saved".
            now = time.monotonic()
            failing_since = failing_since or now
            if now - failing_since >= CAMERA_GRACE_S:
                camera_failed = True
                break
            time.sleep(0.05)
            continue
        failing_since = None
        frame = camera.orient(frame, rotate, mirror)
        h, w = frame.shape[:2]

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_timestamp_ms = int((time.monotonic() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        current_letter = LABELS[letter_idx]
        status_color = (0, 255, 0) if recording else (0, 0, 255)

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            for lm in landmarks:
                px, py = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (px, py), 2, (255, 255, 0), -1)

            if recording:
                frame_count += 1
                if frame_count % CAPTURE_EVERY_N_FRAMES == 0:
                    row = ([current_letter, person, view]
                           + normalize_landmarks(landmarks, w, h).tolist())
                    world = (result.hand_world_landmarks[0]
                             if result.hand_world_landmarks else None)
                    hand = (result.handedness[0][0]
                            if result.handedness and result.handedness[0] else None)
                    raw = dataset.raw_row(
                        current_letter, person, view, session,
                        frame_timestamp_ms, device, cam_label, w, h, mirror,
                        landmarks, world, hand)
                    writer.writerow(row)
                    raw_writer.writerow(raw)
                    saved_counts[current_letter] += 1
        else:
            cv2.putText(frame, "No hand detected", (10, h - 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

        saved = saved_counts[current_letter]
        enough = " ENOUGH" if saved >= SUGGESTED_ROWS_PER_LABEL else ""
        cv2.putText(frame, f"{current_letter}  ({saved}/{SUGGESTED_ROWS_PER_LABEL}{enough})",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 255) if enough else status_color, 2)
        cv2.putText(frame, f"signer: {person}   view: {view}", (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, "REC" if recording else "PAUSED",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        cv2.putText(frame, "[ / ] letter   SPACE rec/pause   Q quit",
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        cv2.imshow("Landmark Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('['):
            letter_idx = (letter_idx - 1) % len(LABELS)
            recording = False
        elif key == ord(']'):
            letter_idx = (letter_idx + 1) % len(LABELS)
            recording = False
        elif key == ord(' '):
            recording = not recording

    csv_file.close()
    raw_file.close()
    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    recorded = {k: v for k, v in saved_counts.items() if v}
    if recorded:
        print(f"Saved {sum(recorded.values())} rows to {OUT_PATH} and "
              f"{dataset.RAW_PATH} as '{person}' ({view}, {device}, {cam_label})")
        print("Per-label counts:", recorded)
        missing = [l for l in LABELS if not saved_counts[l]]
        if missing:
            print(f"Not recorded this session: {', '.join(missing)}")
    else:
        print("Nothing was recorded this session.")
    if camera_failed:
        sys.exit("ERROR: the camera stopped giving images"
                 + (" -- rows recorded before that are saved." if recorded
                    else ".") + "\n  " + camera.no_image_help(source))


if __name__ == "__main__":
    main()