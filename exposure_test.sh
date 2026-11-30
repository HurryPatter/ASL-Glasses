#!/usr/bin/env bash
# Exposure test for the USB webcam, worn as on the glasses.
#
#     bash exposure_test.sh               # webcam on /dev/video0
#     bash exposure_test.sh /dev/video2   # if it is somewhere else
#
# Takes one photo and measures the frame rate at several manual exposures,
# then once on auto, saves them in exposure_test2/ and pushes them. When it
# says HAND UP, hold your hand in signing position until it says rest.
set -uo pipefail
DEV="${1:-/dev/video0}"
OUT=exposure_test2

cd "$(dirname "$0")"
source .venv/bin/activate
systemctl --user stop asl-glasses 2>/dev/null || true
mkdir -p "$OUT"
: > "$OUT/fps.txt"

fps() {
    timeout 20 v4l2-ctl -d "$DEV" \
        --set-fmt-video=width=640,height=480,pixelformat=MJPG \
        --stream-mmap --stream-count=60 --stream-to=/dev/null 2>&1 \
        | grep -o '[0-9.]* fps' | tail -1
}

shot() {
    echo
    echo ">>> HAND UP for $1"
    for i in 5 4 3 2 1; do printf '%s ' "$i"; sleep 1; done; echo
    ASL_CAMERA=usb python camera.py > /dev/null 2>&1
    cp camera_check.jpg "$OUT/$1.jpg"
    echo "$1: $(fps)" | tee -a "$OUT/fps.txt"
    echo "    rest"
}

for e in 1000 3000 10000 20000 33000; do
    v4l2-ctl -d "$DEV" -c auto_exposure=1 -c exposure_time_absolute=$e
    shot "exp_$e"
done
v4l2-ctl -d "$DEV" -c auto_exposure=3
shot auto

echo; cat "$OUT/fps.txt"
git add "$OUT" && git commit -q -m "W502N exposure test 2" && git push -q && echo "Pushed."
