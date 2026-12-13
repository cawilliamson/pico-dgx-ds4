#!/bin/bash
# The media worker's memory high-water with every lane full at once, at the shipped settings, against DeepSeek's largest images
# (media_highwater_8k_client.py): --pixel-decodes PIXELS decodes of 8,192 x 8,192 images, --decodes PLAN-lane decodes (its long
# calls' share of whole-request 8K decodes and an 8K WebP PLAN), --fetches downloads of 32 MiB files held while their decodes wait,
# and the intake full of 32 MiB inline bodies. The worker runs as the unit runs it (--memory MEMORY with no swap, read-only root,
# 192m /tmp, no capabilities, no GPU), with this tree's media_worker.py mounted over the image's and its public-address rule
# replaced (media_worker_highwater_wrapper.py: the downloads come from the client on 127.0.0.1); --max-call-s 900 so no call is
# dropped for its time while the lanes are full. The client runs in a second container of the same image with no memory cap, so
# the inputs do not count against the worker.
# The wrapper (HW_HOLD=1) holds every lane full AT ONCE: each 8K decode waits at its peak (the decoded image and its copy alive) until
# all decodes, all downloads and a waiting intake body are there, logs "ALLFULL" with what is held, and holds it 2 s (0.1 s samples
# see it). PASS: the lanes were full at once, the worker is not OOM-killed, every call is answered with its image, and its cgroup's
# memory.peak is at most the memory it was given. Printed: the peak, memory.current over the all-full hold, and what was held: the
# most one worker holds with every lane full, what its leases may need at once. DeepSeek's limits are never lowered to fit. Run it on a
# Spark that is not serving.
#
#   bash media_highwater_8k.sh [TREE] [IMAGE] [MEMORY]
#
# TREE    the folder with tools/vision/ (default: this script's own checkout, two folders up)
# IMAGE   the media worker's image, for its Python and libraries (default pico-media:rev2); the tree's media_worker.py is mounted
# MEMORY  the container's memory (default 8g: room to see the peak; then rerun at the size chosen from it)
# env CONFIG (the checkpoint's inference/config.json; default ~/dsgb10/model/inference/config.json, else TREE/ref/inference/config.json),
#     DECODES (3), PIXEL_DECODES (2), FETCHES (16), FETCHES_PER_REQUEST (2), INTAKE_MIB (160): the unit's MEDIA_* values;
#     SMALL=1 makes every image small (a check of the script, not a measurement), OUT_DIR (default ./out, relative to where it is
#     run): the run's files go to OUT_DIR/media-highwater-8k-<time>
set -u
TREE=${1:-$(cd "$(dirname "$0")/../.." && pwd)}
IMAGE=${2:-pico-media:rev2}
MEMORY=${3:-8g}
DECODES=${DECODES:-3} PIXEL_DECODES=${PIXEL_DECODES:-2} FETCHES=${FETCHES:-16} FETCHES_PER_REQUEST=${FETCHES_PER_REQUEST:-2} INTAKE_MIB=${INTAKE_MIB:-160}
CFG=${CONFIG:-$HOME/dsgb10/model/inference/config.json}
[ -f "$CFG" ] || CFG=$TREE/ref/inference/config.json
V=$TREE/tools/vision
# ports of its own, never the serving worker's 18951: the run refuses to start if either is taken
PORT=${PORT:-18971} DLPORT=${DLPORT:-18972}
for port in $PORT $DLPORT; do
  if (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; then echo "port $port is taken on this host: not running (set PORT / DLPORT)"; exit 2; fi
done
OUT=${OUT_DIR:-./out}/media-highwater-8k-$(date +%m%d-%H%M%S); mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
for f in "$CFG" "$V/media_worker.py" "$V/media_worker_highwater_wrapper.py" "$V/media_highwater_8k_client.py"; do
  [ -f "$f" ] || { echo "missing $f"; exit 2; }
done
cname=pico-media-highwater8k-$$
HEAVY=$((DECODES + PIXEL_DECODES))  # the PLAN lane's decodes (its long calls and a WebP PLAN) and the PIXELS lane's, held at once
docker run -d --name "$cname" --net=host --read-only -e HW_HOLD=1 -e HW_HEAVY=$HEAVY -e HW_FETCHES="$FETCHES" \
  -e HW_MIN_SIDE=$([ "${SMALL:-0}" = 1 ] && echo 256 || echo 4096) --tmpfs /tmp:rw,size=192m --cap-drop=ALL --security-opt=no-new-privileges \
  --memory "$MEMORY" --memory-swap "$MEMORY" -v "$CFG":/model/inference/config.json:ro \
  -v "$V/media_worker.py":/app/media_worker.py:ro -v "$V/media_worker_highwater_wrapper.py":/h/w.py:ro --entrypoint python3 "$IMAGE" \
  /h/w.py --host 127.0.0.1 --port $PORT --max-images 600 --max-side 8192 --decodes "$DECODES" --pixel-decodes "$PIXEL_DECODES" \
  --fetches "$FETCHES" --fetches-per-request "$FETCHES_PER_REQUEST" --intake-mib "$INTAKE_MIB" --max-call-s 900 > /dev/null \
  || { echo "worker did not start: FAIL"; exit 1; }
for _ in $(seq 1 50); do (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && break; sleep 0.2; done
if [ "$(docker inspect -f '{{.State.Running}}' "$cname" 2>/dev/null)" != true ]; then
  echo "the worker is not running: FAIL"; docker logs "$cname" 2>&1 | tail -5; docker rm -f "$cname" > /dev/null; exit 1
fi
id=$(docker inspect -f '{{.Id}}' "$cname")
cg=$(ls -d /sys/fs/cgroup/system.slice/docker-$id.scope 2>/dev/null || find /sys/fs/cgroup -maxdepth 4 -type d -name "*$id*" | head -1)
if [ -z "$cg" ] || [ ! -r "$cg/memory.peak" ]; then echo "the container's cgroup is not readable from the host: FAIL"; docker rm -f "$cname" > /dev/null; exit 1; fi
limit=$(cat "$cg/memory.max")
( while [ -r "$cg/memory.current" ]; do
    printf '%s cur %d %s\n' "$(date +%s.%N | cut -c1-14)" $(( $(cat "$cg/memory.current") >> 20 )) \
      "$(awk '$1~/^(anon|file|shmem|kernel)$/{printf "%s %d ", $1, $2/1048576}' "$cg/memory.stat")"
    sleep 0.1; done > "$OUT/samples" 2> /dev/null ) &
sp=$!
sleep 0.5
idle=$(( $(cat "$cg/memory.peak") >> 20 ))
docker run --rm --net=host --entrypoint python3 -v "$V/media_highwater_8k_client.py":/h/c.py:ro "$IMAGE" /h/c.py --port $PORT \
  --dl-port $DLPORT --decodes "$DECODES" --pixel-decodes "$PIXEL_DECODES" --fetches "$FETCHES" --per-request "$FETCHES_PER_REQUEST" \
  --intake-mib "$INTAKE_MIB" $([ "${SMALL:-0}" = 1 ] && echo --small) > "$OUT/client.json" 2> "$OUT/client.err"
result=$(tail -1 "$OUT/client.json")
sleep 1
oom=$(docker inspect -f '{{.State.OOMKilled}}' "$cname")
pk=$(cat "$cg/memory.peak" 2> /dev/null); peak=$(( ${pk:--1048576} >> 20 ))
kill $sp 2> /dev/null; wait $sp 2> /dev/null
docker logs "$cname" > "$OUT/worker.log" 2>&1
full=$(grep -o 'ALLFULL .*' "$OUT/worker.log" | head -1 | cut -c9-)
# memory.current over the all-full hold (its time and HW_HOLD_S = 2 s after), from the 0.1 s samples
held=$(python3 - "$OUT/samples" "$full" <<'PY'
import json, sys
try:
    f = json.loads(sys.argv[2])
except ValueError:
    print("-1 -1 0"); sys.exit()
xs = [(float(l.split()[0]), int(l.split()[2])) for l in open(sys.argv[1]) if l.strip()]
win = [m for t, m in xs if f["t"] - 0.05 <= t <= f["t"] + 2.0]
print(min(win) if win else -1, max(win) if win else -1, len(win))
PY
)
verdict=PASS
if [ -z "$full" ]; then verdict="FAIL (the lanes were never full at once: $(grep -o 'NOTFULL .*' "$OUT/worker.log" | head -1 | cut -c1-300))"
elif [ "$oom" != false ] || [ "$peak" -lt 0 ]; then verdict="FAIL (worker killed or memory.peak unreadable)"
elif [[ "$result" != *'"result": "ok"'* ]]; then verdict="FAIL (a call was not answered with its image, or a ping failed or took over 2 s: $OUT/client.json)"
elif [ "$limit" != max ] && [ $(( peak << 20 )) -gt "$limit" ]; then verdict="FAIL (peak over the container's memory)"; fi
printf 'media worker (%s, this tree), --memory %s, decodes %s, pixel decodes %s, fetches %s (%s a request), intake %s MiB on %s: idle peak %d MiB, peak %d MiB (the measurement to size MEDIA_MEMORY and --media-mib), OOMKilled=%s | %s | records %s\n' \
  "$IMAGE" "$MEMORY" "$DECODES" "$PIXEL_DECODES" "$FETCHES" "$FETCHES_PER_REQUEST" "$INTAKE_MIB" "$(hostname)" "$idle" "$peak" "$oom" "$verdict" "$OUT"
echo "pings under the run (the front-end's liveness probe, one every 0.25 s): $(python3 -c 'import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1]).get("pings"))' "$OUT/client.json" 2>/dev/null)"
read -r hmin hmax hn <<< "$held"
printf 'all lanes full at once: memory.current %s-%s MiB over the %s samples of the 2 s hold; held then: %s\n' "$hmin" "$hmax" "$hn" "${full:-none}"
docker rm -f "$cname" > /dev/null
[ "$verdict" = PASS ]
