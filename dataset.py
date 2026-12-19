"""Schema and grouping helpers for landmark_data.csv.

Deliberately standard-library only: the tests for this module run in CI,
where neither pandas nor numpy is installed.

The dataset has one row per captured frame:

    label, person, view, p0_x, p0_y, ..., p20_x, p20_y      (3 + 42 columns)

`person` exists because a random train/test split over these rows badly
overstates accuracy. Frames inside one recording burst are near-duplicates of
a single held pose -- measured on the collected data, consecutive frames in a
burst are about five times closer together than two random frames of the same
letter. A shuffled split therefore puts frame 200 in training and frame 201 in
test, and measures memorisation. Holding out a whole *person* is the estimate
that matches what a new signer experiences: on the first three people that was
81.7% against the shuffled split's 98.6%.

Alongside it, from the glasses onward, landmark_raw.csv keeps what MediaPipe
actually returned for each of those rows (see RAW_HEADER): the hand features
above are a lossy summary, and a change to them -- or a new feature, such as
the J/Z motion rules needing pixel positions -- can be recomputed from the raw
file instead of re-recording every signer.

`view` says where the camera was. Every row before the glasses is `front`: a
signer facing a laptop or desk camera. The glasses see the signer's own hands
from behind and above (`firstperson`), which is a different input to the
model, not more of the same. Keeping both in one file with the view on every
row lets training use either or both, and lets evaluation train on one view
and test on the other, which is the question the glasses chapter asks.
"""
import csv
import os

LANDMARK_COLUMNS = [f"p{i}_{axis}" for i in range(21) for axis in ("x", "y")]
HEADER = ["label", "person", "view"] + LANDMARK_COLUMNS
PRE_VIEW_HEADER = ["label", "person"] + LANDMARK_COLUMNS
LEGACY_HEADER = ["label"] + LANDMARK_COLUMNS

UNKNOWN_PERSON = "unknown"

FRONT, FIRSTPERSON = "front", "firstperson"
VIEWS = (FRONT, FIRSTPERSON)


# landmark_raw.csv: one row for every landmark_data.csv row written since it
# existed, in the same order, and complete on its own -- the normalized
# features can be recomputed from it with features.normalize_landmarks().
#   session      when this collect_data.py run started (UTC, ISO 8601)
#   t_ms         milliseconds since the session started (frame timestamp)
#   device       hwprofile.device_label(): laptop, pi5, ...
#   camera       csi, or usb plus the exposure set (usb:exp10000, usb:auto),
#                then :rot180 if ASL_ROTATE=180 turned the picture up
#   frame_w/h    frame size in pixels
#   mirrored     1 if the frame was flipped left-right before MediaPipe saw it
#                (flipped unless ASL_MIRROR=0, as in main.py and evaluate.py)
#   handedness   MediaPipe's Left/Right for that (mirrored) image, and its score
#   x_i, y_i     landmark i in normalised image coordinates (0-1), z_i its
#                relative depth, as MediaPipe gives them
#   wx_i..wz_i   landmark i in MediaPipe's world coordinates: metres, centred
#                on the hand -- a 3D shape that does not depend on the camera
#                angle, which first-person data may need
RAW_PATH = "landmark_raw.csv"
RAW_IMAGE_COLUMNS = [f"{a}{i}" for i in range(21) for a in ("x", "y", "z")]
RAW_WORLD_COLUMNS = [f"w{a}{i}" for i in range(21) for a in ("x", "y", "z")]
RAW_HEADER = (["label", "person", "view", "session", "t_ms", "device",
               "camera", "frame_w", "frame_h", "mirrored", "handedness",
               "handedness_score"] + RAW_IMAGE_COLUMNS + RAW_WORLD_COLUMNS)


def _num(v):
    return f"{v:.6f}"


def raw_row(label, person, view, session, t_ms, device, camera, frame_w,
            frame_h, mirrored, landmarks, world_landmarks=None, handedness=None):
    """One landmark_raw.csv row. `landmarks` and `world_landmarks` are
    MediaPipe landmark lists (anything with .x .y .z); `handedness` a
    MediaPipe category (.category_name, .score). Missing parts are left blank
    rather than guessed."""
    if len(landmarks) != 21:
        raise ValueError(f"expected 21 landmarks, got {len(landmarks)}")
    image = [_num(c) for lm in landmarks for c in (lm.x, lm.y, lm.z)]
    if world_landmarks is not None and len(world_landmarks) == 21:
        world = [_num(c) for lm in world_landmarks for c in (lm.x, lm.y, lm.z)]
    else:
        world = [""] * len(RAW_WORLD_COLUMNS)
    hand = getattr(handedness, "category_name", "") or ""
    score = getattr(handedness, "score", None)
    return ([label, person, view, session, int(t_ms), device, camera,
             int(frame_w), int(frame_h), 1 if mirrored else 0, hand,
             "" if score is None else f"{score:.4f}"] + image + world)


class _Point:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


def raw_landmarks(row, world=False):
    """The 21 landmarks of a landmark_raw.csv row (a dict, as csv.DictReader
    gives), as objects with .x .y .z -- what features.normalize_landmarks()
    takes. world=True gives the world landmarks (None if not recorded)."""
    prefix = "w" if world else ""
    if world and row.get("wx0", "") == "":
        return None
    return [_Point(float(row[f"{prefix}x{i}"]), float(row[f"{prefix}y{i}"]),
                   float(row[f"{prefix}z{i}"])) for i in range(21)]


def has_person_column(header):
    return "person" in header


def add_view_column(path):
    """Rewrite a pre-`view` landmark_data.csv in place, marking every existing
    row `front` -- true of all of them, since no first-person data existed
    before the column did. Returns the number of rows migrated (0 if the file
    is already current). Refuses any other header rather than guess."""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] == HEADER:
        return 0
    if rows[0] != PRE_VIEW_HEADER:
        raise ValueError(f"{path}: unexpected header, not migrating it")
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        for r in rows[1:]:
            w.writerow(r[:2] + [FRONT] + r[2:])
    os.replace(tmp, path)      # never leave a half-written dataset behind
    return len(rows) - 1


def parse_view(text):
    """'f'/'front' -> front, 'g'/'glasses'/'firstperson' -> firstperson."""
    t = (text or "").strip().lower()
    if t in ("f", FRONT):
        return FRONT
    if t in ("g", "glasses", "fp", FIRSTPERSON):
        return FIRSTPERSON
    return None


def read_header(path):
    with open(path, newline="") as fh:
        return next(csv.reader(fh))


def infer_sessions(labels):
    """Map each row to a recording-session index, for the historical file only.

    collect_data.py appends rows in capture order, and each session was one
    pass through the alphabet, so a label reappearing means a new pass has
    started. This is how the pre-`person` rows get attributed; data collected
    from now on carries the person explicitly and must not be run through this.
    """
    sessions = [0] * len(labels)
    index = 0
    seen = set()
    for label, start, end in bursts(labels):
        if label in seen:          # this pass already covered it -> new pass
            index += 1
            seen = set()
        seen.add(label)
        for i in range(start, end):
            sessions[i] = index
    return sessions


def bursts(labels):
    """(label, start, end) for each run of identical consecutive labels.

    One burst is one uninterrupted press of SPACE in collect_data.py, i.e. one
    continuous recording of one pose -- the unit that is genuinely independent,
    as opposed to the individual frames inside it.
    """
    out = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((labels[start], start, i))
            start = i
    return out
