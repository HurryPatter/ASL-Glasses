# Project notes — history, known issues, next steps

Working notes for the ASL Smart Glasses pipeline. See `README.md` for how to
run things; this file is the "why it looks like this" and "what's still broken"
record. **Thesis due late December 2026** — the glasses build needs to be
running on embedded hardware by then.

## Architecture history

1. **Pixel CNN (original).** Cropped hand image → skin-color HSV segmentation →
   Keras CNN trained on Sign Language MNIST. Real problems: background and
   lighting sensitivity (only worked against a white background), a
   false-positive-prone skin-color detector, and aspect-ratio distortion from
   non-square crops.
2. **MediaPipe rewrite.** Replaced skin-color segmentation with the MediaPipe
   Hand Landmarker — 21 3D landmarks per frame instead of a raw pixel crop.
3. **Rule-based branch (`trial`).** `rules.py` classifies letters purely from
   hand-crafted geometric tests on normalized landmarks, no trained model at
   all. Kept as a fallback, since the thesis basis is ML.
4. **Landmark ML pipeline (`main`, current).** Normalized landmarks → a small
   scikit-learn `MLPClassifier` (64, 32). Deliberately **not** TensorFlow/Keras:
   TF's native DLL failed to load on the Windows / Microsoft-Store-Python dev
   setup, a 42-input MLP does not need a deep learning framework, and dropping
   TF fits the "lightweight" objective. J/Z still come from `motion.py`.
5. **Result.** The pipeline is fully on-device — MediaPipe + scikit-learn, no
   cloud call, no TensorFlow.

> **The thesis slides are out of date.** They still describe a cloud-inference
> CNN architecture. What was actually built (fully on-device) is both accurate
> and a stronger story. Update before the defense.

## Known issues

### FIXED: reported accuracy was measured the wrong way

`train_classifier.py` used a random 15% row split. Frames inside one recording
burst are near-duplicates of a single held pose — measured on the collected
data, consecutive frames in a burst sit about 5x closer together than two random
frames of the same label. A shuffled split therefore trains on frame 200 and
tests on frame 201, measuring memorisation rather than recognition.

Measured on the three signers, on letters only:

| Measurement | Accuracy |
| --- | --- |
| Random 15% row split | 98.6% |
| Leave-one-person-out, letters | **86.8%** |
| Leave-one-person-out, all 27 labels | **87.3%** |
| — word signs alone | **~98.8%** |

Five signers, 30,807 rows, averaged over seeds (0, 42, 123). Per fold, all 27
labels: hagar 93.5, nourhan 90.8, riad 89.7, omar 83.0, laila 79.6.

### Never quote a single run

Refitting one fold with a different `random_state` moves it by up to **5.4
points** on identical data (omar's fold: 81.3 / 82.9 / 85.1 / 86.7 across four
seeds). Single-seed figures therefore carry roughly +/-2-3 points of noise,
which is wider than most differences worth drawing conclusions from — an
earlier 2.5-point "drop" in omar's fold was chased before this was measured,
and turned out to be nothing. Report the mean of several seeds with its spread.

### Word signs beat the alphabet, and that is a result

~98.8% cross-person against 86.8% for letters, holding even for the hardest
signer (laila 97.4%). The three word signs are grossly distinct handshapes,
whereas the alphabet contains pairs this representation collapses. It argues
for growing the static word-sign vocabulary rather than chasing the last points
on fingerspelling — the architecture already supports it (add the label to
WORDS, the phrase to WORD_SIGNS, collect, retrain).

It also answers how much more data to collect:

| Training set | Accuracy on an unseen signer |
| --- | --- |
| 1 person | 71.9% |
| 2 people | 81.7% |
| 3 people | 79.3% |
| 4 people | **84.0%** |

Adding rows from people already in the set does nothing by comparison: 2,176 —
4,352 — 7,254 — 14,509 rows from the same two people gave 77.4, 80.2, 81.3,
80.4%. Rows saturate around 4,000; people do not.

Collect **~100 rows per label per person** and then recruit the next person.
Roughly 8-10 people is the conventional target; the per-signer gains here are
diminishing (+9.8 for the second, +4.7 for the fourth) but still far better
than anything else available.

`landmark_data.csv` now carries a `person` column (`backfill_person.py`
attributed the historical rows from the recording structure), `collect_data.py`
asks who is signing, and `train_classifier.py` reports leave-one-person-out as
the headline with the random-split figure printed only as an explicitly
inflated comparison.

### It is the take that is the outlier, not the signer

**Superseded reading below.** Laila's low fold was first explained as
distinctive hand geometry. Her second recording session disproves that: the
same hands, scored by a model that has never seen her either way, give

| Laila's rows | Cross-person accuracy |
| --- | --- |
| First session (7,800 rows, old recording advice, ~20s takes) | **74.4%** |
| Second session (3,203 rows, corrected advice, ~8s takes) | **92.1%** |

If it were her hands, both would score alike. What differs is the session. Two
candidates, not separable from this data: how she signed (the first session used
the movement advice that turned out to be a no-op, over long takes that drift
into poses far from where everyone else sits), or landmark quality under
different lighting. Either way the conclusion is the same and it is a better
one than "Laila is unusual":

**This pipeline is sensitive to how consistently someone signs relative to the
training distribution, not to whose hands they are.** A signer who drifts
produces poses the model has not seen; the same signer recorded tightly reads
at 92%.

Note also that her fold rising 74.4% -> 79.6% after the second session is **not
an improvement in generalisation** — it is test-set composition. Her old rows
still score 74.4%; the fold moved only because 3,203 easier rows joined the
7,800 hard ones: (7800*0.744 + 3203*0.921)/11003 = 0.796. The genuine effect of
her new data shows up in *other* folds, whose test sets did not change: nourhan
89.2 -> 90.8, hagar 92.5 -> 93.5, riad ~88.6 -> 89.7, omar unchanged.

### An outlier signer is not bad data — do not re-collect them

Laila's held-out fold reads **75.2%** while the other three sit at 83.8-89.2%.
The instinct is that her landmarks were recorded badly and should be redone.
Two measurements say otherwise, and both were run before anyone spent time on it.

**Re-collecting cannot change that number.** In her own fold her rows are not in
the training set at all — the model is trained on the other three and tested on
her. The 75.2% is a statement about how well *they* cover her, not about the
quality of her recording.

**Her rows are the most valuable in the set.** Removing them from training makes
everyone else worse:

| Held out | With laila's rows | Without |
| --- | --- | --- |
| riad | 88.0% | 84.3% |
| omar | 83.8% | 81.4% |
| nourhan | 89.2% | 88.6% |

Noisy or mislabelled data drags other people's folds *down*; hers lift them by
up to 3.7 points. Both findings are the same fact from two sides: her average
handshape sits furthest from the group (0.743, vs omar 0.581, nourhan 0.694,
riad 0.665), so the others do not span her **and** she contributes variety
nobody else does.

Her within-label spread is also the highest (0.612, vs ~0.51 for omar and
nourhan) — which reads as variety, not noise, given the above.

Riad's is 0.264, and the first guess — that he held a frozen pose — was wrong;
he was moving throughout. The real cause is that **the movement being asked for
did not reach the features.** `normalize_landmarks()` removes position,
distance-from-camera and in-plane rotation exactly, so all three change the 42
floats by about 1e-16:

| Variation | Max feature change |
| --- | --- |
| Shifted 150px across the frame | 4e-16 |
| Moved closer (1.6x) / further (0.5x) | ~1e-15 |
| Rotated 25 / 90 / 200 degrees in-plane | ~1e-16 |
| **Tilted out of the image plane** | **0.84** |
| **Finger curled differently** | **0.80** |

This is the same invariance that makes G and Q indistinguishable, seen from the
data-collection side. Only **out-of-plane tilt** and **genuine handshape
variation** produce new feature vectors; waving the hand around the frame
produces duplicates however different the picture looks. Riad's takes were also
shorter (~108 rows ~= 7s, against ~20s for the others), leaving less room for
the drift that does count.

The guidance in `collect_data.py` and `README.md` has been corrected
accordingly. Tell the next person to **tilt the hand and vary finger curl**.

The fix for a low outlier fold was thought to be **more different people**.
That was half right. Her rows genuinely do help everyone else and deleting them
would cost up to 3.7 points, so the "do not delete" conclusion stands. But the
prediction that re-recording her could not help was wrong on one point: a
second, tighter take from the same person reads at 92% where the first reads at
74% (see the section above), so recording *discipline* matters as much as
recruiting more people. Both takes are kept — the first still contributes
variety no one else supplies.

**`ILY`, `IHATEYOU` and `HELLO` cannot be validated across people.** All three
signers recorded them in one sitting, and since each label is a single
continuous run there is no boundary in the file marking who signed what. Their
rows are marked `unknown`: trained on in every fold, never tested on. Guessing
an attribution would corrupt the grouping every number here depends on.
Riad is now the only identified signer for all three, and cross-person testing
needs two — one more person signing them closes it, about 90 seconds.

Cross-person confusions rank differently from the in-sample ones, which is
itself a result: **K->P 415, P->K 410, S->N 345, N->S 242**, all larger than
**G->Q 146** (and G->X 168 is larger still). The K/P and S/N pairs were
invisible in the 98.6% figure and are now the biggest accuracy problem —
bigger than the G/Q question that had been the open one.

### FIXED: a single steady hold committed the same letter many times

`eval_results.csv` recorded committed strings like `QQQQQQQQQQ`, `GGGGGGGGGGG`
and `IIIIIIIIII` from one continuous hold. The old debouncer treated `""` as
just another label, so any frame without a reading reset the hold and the
letter re-committed a few frames later. `main.py` produces `""` for three
separate reasons, none of which mean the signer let go:

1. confidence at or below 0.85 (`main.py:132`),
2. `is_motion_candidate()` suppressing static classification (`main.py:119`),
3. tracking dropout past `MISSED_FRAME_TOLERANCE` (`main.py:158`).

Source 2 explains the worst strings. Checking `_is_point_shape` /
`_is_i_shape` over all 21,526 rows of `landmark_data.csv`: X (100%), L (99%),
I (99%), Y (98%), G (98%) and Q (84%) all satisfy the motion gate while held
perfectly still, and those are exactly the letters with the longest repeat
runs. A/B/C/F/W never trip it and never repeated. The gate only needs 0.08
hand-widths of drift over 180ms, which ordinary tremor clears.

`debouncer.py` now distinguishes absence of evidence (`""`) from evidence of a
different handshape, and commits once per letter *run* rather than per hold.
See `test_debouncer.py`, which replays the recorded strings through both the
old and new implementations.

**Still worth tuning separately:** `is_motion_candidate()` is over-broad. It
fires on six static letters, and the debouncer now absorbs the consequences
rather than removing the cause. Raising `deadband` or requiring sustained
directional motion would cut the blank frames at the source.

**`evaluate.py` scores `target in committed`**, a substring test, so
`QQQQQQQQQQ` counted as correct. The 96.2% figure is blind to this class of
bug. Tightening it to exact-match once the fix is validated on camera would
give a more defensible thesis number, and re-scoring the existing
`eval_results.csv` under exact-match is a free before/after measurement.

### FIXED: a held Q could emit Z repeatedly

Observed live: holding Q with the palm toward the camera produced `Z Z Z Z`.
With the back of the hand toward the camera it did not.

Q is a pointing handshape by this module's test — 84% of the recorded Q
samples pass `_is_point_shape` — so holding a Q puts the Z trajectory rules
under continuous evaluation. Palm forward, the curled fingers are
self-occluded, MediaPipe's estimate of them wobbles, and `_is_z()` measured the
zigzag on the **index fingertip alone**, so a fingertip oscillating in place
could satisfy "three alternating strokes" by chance. `_fire()` clears the
buffer, so it re-armed and fired roughly 3-4 times a second.

It also erased the correct answer: `commit_motion()` drops static commits made
inside the gesture span, so the false Z deleted the Q that had been recognised
properly. That is why the raw output showed `Z Z Z Z` and not `Q Z Z Z Z`.

The fix is a gate, not a threshold tweak: `_is_z()` now also requires the
**whole hand** to have travelled `z_travel` (0.3 hand widths) horizontally,
measured on the centroid of all 21 landmarks via the new
`MotionDetector.hand_travel()`. Averaging 21 landmarks cancels most
per-landmark jitter while a real translation survives, so it separates "the
hand went somewhere" from "the fingers wobbled in place". A hand that has not
moved has not signed a motion letter, however noisy its landmarks — retuning
`z_stroke` would only have moved the noise floor.

`debug_info()` now reports `hand_travel`, and `main.py` can finally show it: press **D** for the readout. It had been dead code -- computed every frame, never called anywhere -- so none of these thresholds could be tuned against a real hand.

**This was already intermittent before the fix** — it stopped reproducing
after an unrelated retrain, which cannot have affected it: `motion.py` never
consults the model, and `motion_detector.update()` runs at `main.py:116`,
before any `predict_proba` call. The jitter that triggered it depends on
lighting, hand angle and distance, so absence of the symptom was never
evidence of a fix.

### Motion signs need about 11fps at all (constrains the hardware choice)

`min_samples` (8) has to be met *inside* `window_ms` (650ms), so the camera
must deliver 8 samples within 650ms: `(8-1)*1000/650` — about **10.8fps**.
Below that the buffer is pruned by time before it ever fills, and **no J or Z
can fire however the gesture is performed**. Verified in `test_motion.py`:
fires at 30 and 15fps, never at 10.

This is a floor on the embedded target, not a tuning preference. Whatever
hardware is chosen has to sustain ~15fps of MediaPipe inference with headroom,
or the motion letters stop existing — and lowering `min_samples` to
compensate buys noise, since the floor is there to stop 2-3 samples firing a
gesture.

### Z occasionally never fires (read as X instead)

Seen in the `white_bg_dim` run: expected `Z`, committed `XX`. In the earlier
`green_bg_dim` run the same sign committed `XZZZ` — an X leaked through before
Z fired. So this is flaky rather than dead.

Likely root cause is the **window length**, in `motion.py`:

- `MotionDetector.window_ms` defaults to **650 ms**, and the buffer is pruned by
  time on every `update()`.
- `_is_z()` requires **three alternating strokes plus net downward drift to all
  be visible in the buffer simultaneously**.
- A deliberately-drawn Z takes most people noticeably longer than 650 ms. By the
  time the third stroke completes, the samples from the first stroke have
  already been pruned, so `_strokes()` never sees three completed strokes at
  once, and `drifted_down` under-measures the total drop because it is computed
  across a truncated span.

This also explains why **J is reliable in both runs and Z is not** — J is a
quick flick that fits inside 650 ms, whereas Z is three deliberate strokes.

Suggested fix (**not implemented** — needs a camera to validate): give Z its own
longer window rather than widening `window_ms` for both, since J does not need
it and a longer J window risks false positives:

```python
def __init__(self, window_ms=650, z_window_ms=1200, ...):
```

...then have `_is_z()` evaluate over the full buffer while `_is_j()` keeps
looking only at the trailing `window_ms`, and prune at `max(window_ms,
z_window_ms)`. The travel gate above should land first and has: widening the
window increases false-positive exposure, which is exactly what the gate
bounds. Instrument first: `debug_info()` already reports `z_strokes` and
`z_drift` live, so watch those while signing Z to confirm the stroke count is
what is actually falling short before changing thresholds.

### G/Q confusion — watch, do not fix yet

The first evaluation run (`green_bg_dim`) missed only G, reading it as Q.
Hypothesis: G and Q are the same handshape distinguished only by orientation,
and the hand-frame normalization deliberately removes rotation, which would make
them genuinely indistinguishable in feature space.

**The second run (`white_bg_dim`) read G correctly** (11 consecutive G commits),
so this is not currently a recurring failure. A fix was drafted — a runtime-only
orientation override, no retraining needed — and deliberately **not**
implemented: it is not worth the added runtime complexity on one miss. Revisit
only if G→Q recurs across more runs.

### FIXED: spelling correction deleted one-letter words

SymSpell's `word_segmentation` at its normal edit distance treats deleting a
letter as a cheap correction, so "I" and "a" disappeared: IAMOMAR read
"Am Omar", ILOVEYOU "Love You", ABAG "Bag". It also misread a missed double
letter, the debouncer's most likely slip (HELO read "Help"), and turned
random letters into words (XQZ read "xxx").

`nlp_bridge.correct()` now splits at edit distance 0 first (every letter
kept), then repairs only pieces that are not words: a doubled letter first,
using the neighbouring words too since HELO splits as "hel o"; then ordinary
correction, accepted only for small changes and never on a lone stray
letter. About 1ms for a 36-letter sentence, and still cached per commit.
Remaining blind spot: a wrong letter that happens to spell a real word
(GODMORNING reads "God morning") cannot be caught without a language model.

### FIXED: a slip inside a team name split it into words (Dec 12)

A name spelled exactly came out right, but one wrong, missing or extra
letter split it into dictionary words, which then counted as correct:
HASANEIN read "Has ane in", HASSANEN "Hassan en", NOURAN "N our an". Of
every one-letter slip of the seven names (2,423), only 66 came back as the
name.

`_names_first()` now runs right after the split: neighbouring pieces that,
joined, are one letter from a name become that name, but only when one of
the pieces is not a word or a rare one (under 10M in the frequency list).
So "has an" and "Hassan in" stay as signed. Result: 2,112 of 2,423 slips
now give the name. On 3,000 phrases from README/NOTES plus the 18,000
commonest words nothing changed except two phrases that contained names. Of
all 70,000 dictionary words alone, 9 rare ones now read as a name: Leila,
Layla, Lila, Lala -> Laila; agar, hangar, haar, hadar, harar -> Hagar.
Omar is excluded: at 4 letters one slip is a quarter of the name. No
measurable time cost (0.9ms for 41 letters, as before). Hassanein was
added to the names the same day. Riad is not on the list yet.

### FIXED: `audio.py` was Windows-only and spliced text into a command

It shelled out to PowerShell with `f'$s.Speak("{text}")'`. That could not run on
the Pi at all, an apostrophe (ordinary spell-corrector output: "I'm") broke
speech mid-sentence, and a quote or semicolon could run arbitrary PowerShell.

It now auto-detects a backend — Windows' System.Speech, espeak-ng, Piper, macOS
`say`, or printing when nothing is installed — and passes text only as data:
through stdin, or for Windows an environment variable read by a constant script.
No backend uses a shell. `test_audio.py` asserts the spoken text never appears
in any command line, using a deliberately hostile string.

espeak-ng was verified end to end here (real speech rendered from the exact
flags the class builds). **Piper was not**: its CLI was confirmed from
`piper-tts` 1.8.0's own help, but the voice download is blocked in the
development sandbox, so synthesis and latency are unmeasured until it runs on
the Pi.

### DECIDED: hardware target is the Raspberry Pi 5

**Measured before buying.** `evaluate.py --width/--height/--fps` emulated
slower hardware on the laptop and `hw_report.py` compared the runs:

- **J/Z need ~25-30fps in practice**, not just the 10.8fps floor: at a 15fps
  cap J and Z both failed, and at 12fps one of two survived.
- **Low resolution does not rescue a slow board**: 320x240 at 10fps collapsed
  to 11/24 (11/23 on static letters alone), against 25/26 at 640x480
  uncapped.
- That rules out the Pi 4 (8-15fps reported) and the Jetson Nano (<5fps reported;
  the TFLite GPU delegate does not load on it). An MCU cannot run MediaPipe at all,
  which would have meant giving up "fully on-device". The Raspberry AI Kit is
  discontinued (now AI HAT+), and its Hailo chip would need the `.task` models
  converted to `.hef` — unnecessary if the CPU keeps up.

Two things learned building that emulation:

- A frame-rate cap has to be scheduled by an accumulating deadline, not by
  measuring from the last kept frame. Frames arrive only on the camera's grid,
  so "wait a full interval" quantises downward: a 12fps cap on a 30fps camera
  keeps every third frame and delivers **10fps** — below the J/Z floor, which
  would have made a 12fps run look like a motion-detection failure when it was
  really an arithmetic one.
- The achievable caps on a 30fps camera are otherwise 30, 15, 10, 7.5... so
  without that fix the only honest test points would have been 15 and 10.

**On the Pi 5 itself** (ribbon camera, 640x480, `pi5` branch):

- `bench_pi.py`: **29.9fps sustained over 120s at 55-60°C** — the camera's
  30fps ceiling, no throttling. That run had no hand in view, so it measured
  only the palm-detector path; `bench_pi.py` now reports per-frame processing
  time split by hand / no hand and warns when a hand was in view for under
  half the run. *Pending: a re-run with a hand up, for the latency figure.*
- `evaluate.py`: **75/78 (96.2%)** over three signers at 25-29fps — Omar
  25/26, Nourhan 26/26, Laila 24/26 — level with the laptop. Misses: Z twice
  (read as X; never fired) and one H that never committed. The drop from the
  benchmark's 30fps is the preview window and classifier, and Screen Sharing
  when it was on.
- Results now carry a **`device`** column. A 640x480 laptop run and a 640x480
  Pi run share a profile, and `hw_report.py` would otherwise have pooled them.

### OPEN: the Pi ribbon camera looks dark, and grey renders blue

**Dark** is largely by design. `camera.py` pins the frame rate at 30fps so J/Z
get steady samples, which caps every exposure at 33ms; in a dim room the camera
raises gain instead of exposing longer (a webcam would quietly drop to 15fps).
`python camera.py` now says whether that limit is hit (`LIGHT-LIMITED`);
`ASL_CAMERA_EV` brightens further using gain. Continuous autofocus is enabled
on modules that have it (Camera Module 3).

**Blue** is not explained yet. Grey curtains came out deep blue. A red/blue
channel swap would leave grey grey, so the suspect is white balance — the
module's tuning, or mixed warm-lamp / window light — not the BGR handling.
Next: `rpicam-hello --list-cameras`, then compare `camera_check.jpg` (our
pipeline, now reporting the white-balance temperature) with
`rpicam-still -o still.jpg` (bypasses our code). Both blue → camera/lighting;
only ours blue → a bug here.

Brightness and colour matter only as far as MediaPipe finds the hand; the
thesis runs should be in a lit room, with one deliberately dim run labelled
as such.

## Deliberate non-changes

- **`debouncer.py` commits once per letter run.** Do **not** change this to a
  periodic-repeat scheme — that was tried and reverted. Double letters (the
  "LL" in HELLO) come from the signer briefly bouncing out of the shape and
  back in; that bounce must now last longer than `blank_ms` (250ms) to read
  as two runs.
- **`motion.py` uses wall-clock time windows, not frame counts.** A frame-count
  window means a different real-world duration on every device; embedded
  hardware will not match the dev laptop's fps. Keep it time-based.
- **One hand only** (`num_hands=1`). Two-handed signs are an architecture
  change, not a quick add.

### Rejected word-sign candidates

- **CALM DOWN** — two-handed with real movement. Out of scope (see above).
- **HATE, OK (as real ASL signs)** — both involve genuine movement or a
  handshape transition (HATE: a flick; OK: O→K). The informal "OK circle"
  gesture is also literally identical to the ASL letter F, so it cannot be a
  distinct class anyway. These would need a short two-state transition detector
  like `motion.py`, not a static pose — same risk class as J/Z.

## Road to the glasses

**Decided: the signer wears the glasses.** The camera looks down at the
wearer's own hands, and speech goes out loud to the person they are talking
to. The finale is a working, 3D-printed pair.

### What that changes

- **The camera sees the hands from behind and above, not from the front.**
  Every row of training data so far is the opposite view: a signer facing a
  camera. The normalization helps more than it might seem — seen from behind,
  a flat hand is roughly a mirror image of the front view, and the thumb-on-+x
  flip already undoes mirroring — but the steep downward angle foreshortens
  the fingers, and from behind the back of the hand hides curled fingertips
  and the thumb tucked under them. Expect **A/E/M/N/S/T** (told apart by
  exactly those) to suffer most. **New first-person data is needed**,
  collected with the camera in its final position on the head.
- **Mount first, then collect.** The camera's position and tilt are part of
  what the model learns, so data is collected only after the mount is fixed.
- **Wide angle, tilted down.** The hands sit 30-50cm away and well below the
  eye line while the wearer looks at the other person, not at their hands. A
  wide lens (around 90-120° diagonal) tilted 30-40° down; the hand is large
  in frame, so detection at distance stops being a concern.
- **J and Z need retuning.** `_is_j` reads "pinky drops" as image y growing;
  from above, a downward movement is partly along the camera's line of sight
  and shows as less. `_is_z`'s stroke count does not care about direction, but
  its drift and travel thresholds were set on the front view.
- **Head movement moves the picture.** Signers move their heads; the motion
  rules track the hand in image coordinates, so head motion can fake or spoil
  a J or Z. Measure with first-person data before choosing a fix.
- **Speech has to be loud**, so it needs a real amplifier and speaker. A
  speaker on the body (chest clip or the pocket unit) is louder and keeps the
  cable to the head to just the camera; one on the glasses frame is weaker.
- **The wearer cannot hear the output**, so they need another way to see what
  was recognised: a small display (e.g. a 0.96" OLED on the body unit), a
  buzz per letter, or both. A Deaf user must be able to catch a wrong letter
  before it is spoken.
- **Speaking without a keyboard**: a "send" gesture or dropping the hands for
  ~1.5s, plus a button on the body unit.

### Hardware

- **Camera: a small USB (UVC) module, not the ribbon camera.** The official
  Pi 5 ribbon cables top out at 50cm and are flat and fragile; USB is round,
  flexible and can run 1-2m from pocket to head, and `camera.py` already
  supports it. Buy two candidates. Requirements: 640x480 at a steady 30fps
  (MJPEG preferred), manual exposure (so it does not drop to 15fps in dim
  light), wide angle, focus covering 20-60cm, small enough for the frame.
- **Body unit**: Pi 5 with the Active Cooler, USB-C power bank (a non-5A bank
  limits USB devices to 600mA in total — enough for one camera), amplifier
  (e.g. MAX98357A on the Pi's I2S pins, or a USB audio adapter) and speaker,
  feedback display, one button. Vented, 3D-printed case.
- **Glasses**: 3D-printed (Onshape or Fusion 360, starting from an existing
  frame), camera pocket at the bridge in 0/20/35° tilt variants, cable
  channel through one arm with strain relief at the exit, no hinges; PLA for
  test prints, PETG for the final.

### Thesis angle

Fingerspelling recognition from the **signer's own viewpoint** is a stronger
question than the front view: it is what a wearable actually sees. The
existing front-view dataset becomes the baseline, and three measurements
make the chapter:

1. **Transfer**: the current model, unchanged, on first-person video — how
   much of the front-view learning carries over.
2. **First-person model**: retrained on first-person data, evaluated
   leave-one-person-out as before; per-letter results show which letters the
   viewpoint costs.
3. **Mixed**: front + first-person data together, against first-person only.

### Order of work

1. **Feasibility, this week, nothing to buy**: put the Pi and ribbon camera
   on a cap or headband (the ribbon reaches when the Pi rides on the head),
   tilt the camera down, and run `evaluate.py` with the current model,
   condition `firstperson_cap`. That is measurement 1 above.
2. Order the USB cameras, amplifier, speaker, display and power bank.
3. ~~Software~~ **done**, except the feedback display (waits for the
   hardware): USB camera found in sysfs and locked at 30fps; `view` column
   in both data files with `train_classifier.py --train-view/--test-view`;
   `main.py --headless` speaking when the hands are lowered, with an
   optional button; `install_service.sh` for power-on start.
4. First wearable mount (a printed frame or a temporary one), fixed.
5. Collect first-person data with that mount: ~100 rows per label per
   person, as many signers as possible. Retrain; LOPO; retune J/Z.
6. Final printed glasses and body unit; evaluate on the glasses; battery,
   heat and end-to-end delay; record a demo video as a backup for the defence.

### First-person transfer test: done (Hood W502N webcam, worn)

Camera chosen: **Hood W502N** USB webcam (bought in Egypt), to be taken out
of its case and built into the glasses. On the Pi 5 it offers MJPG 640x480 at
30 or 25fps, has a manual focus ring and no autofocus, and **lacks the
frame-rate lock controls** (`exposure_dynamic_framerate` /
`exposure_auto_priority`), so `camera.py`'s lock reports failure. Desk
benchmark: ~25.8fps steady, hand found 93-99%, 28ms processing per frame.

Worn by the signer, looking down at their own hands, with the **front-trained
model unchanged** (measurement 1, transfer):

- **72/78 (92.3%)**: Hagar 25/26, Nourhan 24/26, Laila 23/26 — against 75/78
  front view on the ribbon camera. Static letters 69/72, J 3/3, **Z 0/3**.
- The front-view learning largely carries over; retraining on first-person
  data is now a way to raise 92%, not a requirement.
- **Frame rate fell to 17-21fps** during the evaluation (25-29 on the ribbon
  camera), falling as the session went on. Suspected cause: the camera's
  auto exposure metering the dark background (lap, floor, desk), lengthening
  each frame and **overexposing the hands** — the signers saw washed-out
  hands with lost finger detail. Overheating is not yet ruled out.
- Z failing may be the frame rate, the viewing angle (from above, Z's
  vertical strokes are foreshortened), or both. Re-test after the exposure
  fix: if Z still fails at ~25fps, the motion rules need first-person tuning.
- These rows were first recorded as `view=front` by mistake (wrong flag) and
  were relabelled `firstperson`. Omar's partial run (A-F, stopped on purpose)
  was removed.

**Exposure test (camera worn, `exposure_test2/`)** confirmed the cause:

| exposure | fps | picture |
|---|---|---|
| auto | 17.0 | brightest, hands washed out |
| 3000 | 25.5 | too dark |
| 10000 | 25.5 | slightly dim, finger detail clear |
| 20000 | 25.5 | bright, detail clear, nothing clipped |
| 33000 | 15.4 | bright but too slow |

Auto exposure measured exactly the evaluation's 17fps. The long exposure also
blurs a moving hand, which is likely the "fading detail" the signers saw and
part of why Z failed. The camera tops out at ~25.5fps even at short
exposures. Its exposure units are not the usual 100us (max 100000; 330 was
near black), and it ignores an exposure sent together with the switch to
manual, so the two are sent separately.

**Decision: fixed manual exposure 10000** (chosen by Omar; shorter means less
blur). `camera.py` applies it to any USB camera that cannot lock its frame
rate; `ASL_EXPOSURE` overrides (a number, or `auto`), and the service carries
it. A fixed exposure does not adapt to the room: if lighting varies too much
in practice, the next step is a capped auto-exposure in software (never above
~20000).

**Re-run with exposure 10000 (first person, front-trained model):**

| signer | auto exposure | exposure 10000 |
|---|---|---|
| Nourhan | 24/26 at 21fps | **26/26 at 25fps** |
| Laila | 23/26 at 17fps | **25/26 at 25fps** |
| static letters (both) | 45/48 | **48/48** |
| exact (no stray letters) | 35/52 | **46/52** |
| Z | 0/2 | 1/2 (Laila's read as X) |

The steady frame rate removed the static misses and most of the stray
letters (Nourhan's J: IJJO -> J). Z is better but still weak — it was 1/3 on
the ribbon camera from the front too, so Z is a general weakness, not only a
first-person one. Partial runs (Laila A-W, Omar A-H) and an Omar run taken
before the fix was pulled were removed so each signer has one complete run
per condition. Still to run under the fix: Hagar (25/26 before) and Omar. In
`eval_results.csv` the auto-exposure runs are device `pi5-w502n-auto` and the
exposure-10000 runs `pi5-w502n`, so `hw_report.py` keeps them apart.

Next: Hagar and Omar under the fix, then collect first-person training data
(raw landmarks are now stored, see below) with the camera tilted so the wrist
stays in frame.

**Raw landmarks are now stored (review #6, done before any first-person
collection).** `collect_data.py` writes `landmark_raw.csv` beside
`landmark_data.csv`, one row per feature row in the same order: image
landmarks (x, y, z), MediaPipe's world landmarks (3D, metres, independent of
camera angle), frame size, mirrored flag, handedness, session start,
timestamp, device and camera/exposure. The 42 features can be recomputed from
it exactly (to the 6 stored decimals; tested), so a change to the
normalization, a new feature (3D from world landmarks for first person), or
pixel-based J/Z work no longer means re-recording every signer. The 30,807
front-view rows collected earlier have no raw counterpart and stay as they
are.

### Mirror setting for the worn camera (Dec 19)

Every program flipped frames left-right (selfie view), set up when the
camera faced the signer. From the glasses that swaps the wearer's left and
right in the preview. `ASL_MIRROR=0` now turns the flip off in `main.py`,
`collect_data.py` and `evaluate.py` together (`camera.mirror_enabled`), and
the service carries it. Default unchanged (on), so earlier runs stay
comparable. No effect on recognition, checked in the code rather than
assumed: `normalize_landmarks` mirrors every hand so the thumb is on +x, and
the J/Z checks use `abs()` and max-min ranges for sideways movement, never
its direction. The raw file's `mirrored` column now records the real setting
instead of always 1. All earlier data and evaluations were mirrored.

**Same day: the camera sits upside down in the glasses.** `ASL_ROTATE=180`
turns the picture up in the same three programs (`camera.orient`: rotate,
then mirror). Unlike the mirror this one matters: `_is_j` needs the pinky to
drop (image y grows) and `_is_z` needs the index to drift down, so upside
down neither can fire. Static letters are unaffected (in-plane rotation is
removed by the features). Only 180 is offered; 90/270 would make the picture
portrait, untested. Rows recorded rotated carry `:rot180` in `camera`.
Command for the glasses as mounted:
`ASL_CAMERA=usb ASL_EXPOSURE=6000 ASL_MIRROR=0 ASL_ROTATE=180 python main.py`.

### First-person training data and the three-model comparison (Dec 7)

Collected with the W502N worn, tilted so the wrist stays in frame (wrist
inside the image in >99.8% of frames for four signers, 97.8% for Riad):
**15,419 first-person rows from five signers** — Hagar 3,864, Laila 2,957,
Nourhan 2,902, Riad 2,880, Hassan 2,816 — every label (24 static letters +
3 word signs) at ~100 rows per signer; Hagar recorded A-G two or three times.
All at manual exposure 6000 except part of Hagar's (10000): the room was
brighter than the one 10000 was chosen in. Hassan has no front-view data, so
he is an entirely new signer to every model. Omar has no first-person data.

Leave-one-person-out on first-person frames, seeds 0/42/123 averaged
(frame-level; live accuracy is higher because the debouncer filters single
wrong frames):

| model trained on | mean | hagar | hassan | laila | nourhan | riad |
|---|---|---|---|---|---|---|
| front only (previous model) | 89.3% | 88.4 | 89.4 | 88.8 | 89.0 | 90.6 |
| first person only | 93.3% | 93.0 | 92.4 | 92.0 | 92.3 | 96.8 |
| **both views** | **95.2%** | 92.6 | 91.8 | 98.5 | 97.2 | 95.8 |

- The front-view model transfers, with one large blind spot: **D read as X**
  (1,333 frames) — from above, D's raised index looks like X's hook. Also
  G->P, V->K, C->O, E->M.
- First-person data alone has different blind spots: H/Q/G -> P, M/N/S.
- Both together cover each other: D->X falls to 336, V->K and E->M mostly
  vanish. Remaining weak pairs: D->X, C->O, R->H, G->P.

**Decision: the shipped model (`landmark_model.joblib`) is now trained on
both views, all 46,226 rows** (`python train_classifier.py --train-view all
--quick`). Next: live first-person evaluation with it on the Pi, to compare
against 51/52 (front model, exposure 10000).

**Open questions**: exact deadline and defence date; whether testing with
people outside the team needs ethics approval; who takes CAD and hardware.

## Current status

- Full pipeline working end-to-end, fully on-device, **on the Raspberry Pi 5**
  as well as the laptop (`pi5` branch).
- Training data: **46,226 rows across 27 classes** (24 static letters plus
  `HELLO`, `IHATEYOU`, `ILY`): 30,807 front-view from five signers, 15,419
  first-person from five (Hassan new).
- Held-out-person accuracy, seed-averaged: front view **86.8% letters, 87.3%
  all 27**; first person **95.2%** with the shipped both-views model.
- End-to-end evaluation on the laptop: **149/156 (95.5%)** across four
  signers and six setups. On the Pi 5: **75/78 (96.2%)** across three signers.
- **First person (W502N webcam worn by the signer), front-trained model:
  72/78 (92.3%)** across three signers; Z 0/3 at 17-21fps on auto
  exposure. With manual exposure 10000 (25fps): Nourhan 26/26, Laila 25/26.
- Remote access to the Pi works through Raspberry Pi Connect and SSH; see
  the README.
- **Demo video recorded (Dec 13)** with the both-views model and the name
  fix, as the backup for the defence. Kept outside the repo.
- Glasses software ready ahead of the hardware: headless mode, speak by
  lowering the hands, USB camera support, first-person data column and
  training options, start at power-on. Not yet run on the Pi.

## Next steps

1. ~~First-person feasibility test~~ **done: 72/78**, then 51/52 with the
   exposure fixed. ~~First-person data + retrain~~ **done: both-views model
   shipped, 95.2% frame-level**. Now: live first-person evaluation with it.
   Software auto-exposure (capped at ~20000) proposed: the fixed value had to
   drop from 10000 to 6000 in a brighter room.
2. Glasses hardware: board measured (25 x 30 x 23 mm), v2 camera pod drafted
   (30 deg tilt). Still to confirm before printing: tilt angle, forehead
   room, whether the lens sticks out of the 23 mm.
3. On the Pi: `git pull`, `bash setup_pi.sh` (adds v4l-utils), then try
   `python main.py --headless` and `bash install_service.sh`.
4. Feedback display for the wearer, once the part is chosen.
5. Pi camera colour/brightness — the comparison in the open issue above,
   less urgent now that the ribbon camera is not the final camera.
6. `bench_pi.py` with a hand in view, for the latency figure.
7. Instrument and fix the Z window — Z is still the miss that recurs, on both
   devices; do it on first-person data once there is some.
8. Merge `pi5` into `main`.
9. Update the thesis slides and the hardware memo.
