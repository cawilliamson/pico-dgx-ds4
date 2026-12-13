#!/bin/bash
# A 600-image request's pulls through four media workers beside other users' text and image requests, against the mock engine
# (protocol version 8: it pulls each image of a request with a PULL and waits for its PIXELS): the front-end and workers' side of
# the acceptance rule (one user's images never hold up another's). Four workers (this tree's media_worker.py mounted over the image's), each on two cores of its own like
# one per Spark; this tree's dsfront between them and the mock; pull_timing_client.py drives users A (600 images), B (3 images) and C
# (text). PASS: the client's verdict (B and C beside A within 25 % + 50 ms of alone, every request 200, the runs inside A's time)
# and every image pulled once (the workers' PIXELS calls = the images sent). Everything under OUT_DIR/pull-timing-<time> (OUT_DIR: default ./out,
# relative to where it is run); ports of
# its own (never the serving front's or workers').
#
#   bash pull_timing_600.sh DSFRONT [TREE] [IMAGE]
#
# DSFRONT the dsfront binary built from this tree (cargo build --release in frontend/ leaves it in frontend/target/release)
# TREE    the folder with tools/vision/ (default: two folders up from this script)
# IMAGE   the media worker's image (default pico-media:rev2; this tree's media_worker.py is mounted)
# GPU variant: the client alone against a front-end of this tree that serves a GPU engine with the four workers deployed:
#   docker run --rm --net=host -v TREE/tools/vision/pull_timing_client.py:/h/c.py:ro -v KEYFILE:/h/key:ro --entrypoint python3 \
#     pico-media:rev2 /h/c.py --url http://127.0.0.1:PORT --key-file /h/key --model MODEL
set -u
DSFRONT=${1:?the dsfront binary}
TREE=${2:-$(cd "$(dirname "$0")/../.." && pwd)}
IMAGE=${3:-pico-media:rev2}
V=$TREE/tools/vision
CFG=${CONFIG:-$HOME/dsgb10/model/inference/config.json}
TOK=${TOKENIZER:-$HOME/dsgb10/model/tokenizer.json}
D=${OUT_DIR:-./out}/pull-timing-$(date +%m%d-%H%M%S); mkdir -p "$D"; D=$(cd "$D" && pwd)  # absolute: the containers mount it
FRONT=18990 PORTS="18981 18982 18983 18984" CPUS=(1-2 3-4 5-6 7-8)
for port in $FRONT $PORTS; do
  if (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; then echo "port $port is taken on this host: not running"; exit 2; fi
done
cp -L "$CFG" "$D/config.json"
pids=() names=()
cleanup() { kill "${pids[@]}" 2>/dev/null; for n in "${names[@]}"; do docker logs "$n" > "$D/$n.log" 2>&1; docker rm -f "$n" > /dev/null 2>&1; done; }
trap cleanup EXIT
"$DSFRONT" mock-engine --tokenizer "$TOK" --socket "$D/engine.sock" --mock-version 8 --delay-ms 5 --prefill-tps 20000 > "$D/mock.log" 2>&1 & pids+=($!)
i=0 addrs=""
for port in $PORTS; do
  n=pull-timing-w$port-$$; names+=("$n")
  docker run -d --name "$n" --net=host --read-only --tmpfs /tmp:rw,size=192m --cap-drop=ALL --security-opt=no-new-privileges \
    --memory 4g --memory-swap 4g --cpuset-cpus "${CPUS[$i]}" -v "$D/config.json":/model/inference/config.json:ro \
    -v "$V/media_worker.py":/app/media_worker.py:ro "$IMAGE" --host 127.0.0.1 --port "$port" --max-images 600 > /dev/null \
    || { echo "worker $port did not start: FAIL"; exit 1; }
  addrs="$addrs${addrs:+,}127.0.0.1:$port"; i=$((i + 1))
done
for _ in $(seq 1 50); do [ -S "$D/engine.sock" ] && break; sleep 0.2; done
[ -S "$D/engine.sock" ] || { echo "the mock engine did not start: FAIL"; tail -3 "$D/mock.log"; exit 1; }
# --front-mib 1280: the sessions' 656 MiB beside the images' own 400
"$DSFRONT" serve --listen 127.0.0.1:$FRONT --engine-socket "$D/engine.sock" --tokenizer "$TOK" --media-addr "$addrs" --model-name m \
  --front-mib ${FRONT_MIB:-1280} --hold-s 60 > "$D/front.log" 2>&1 & pids+=($!)
for _ in $(seq 1 100); do curl -sf -o /dev/null http://127.0.0.1:$FRONT/health && break; sleep 0.2; done
docker run --rm --net=host -v "$V/pull_timing_client.py":/h/c.py:ro --entrypoint python3 "$IMAGE" /h/c.py --url http://127.0.0.1:$FRONT \
  > "$D/client.json" 2> "$D/client.err"
result=$(tail -1 "$D/client.json")
sent=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("images_sent", -1))' "$result" 2>/dev/null || echo -1)
pulled=0
for n in "${names[@]}"; do c=$(docker logs "$n" 2>&1 | grep -cE '^[0-9:]+ pixels [0-9]+ B'); pulled=$((pulled + c)); done
verdict=PASS
[[ "$result" == *'"verdict": "PASS"'* ]] || verdict="FAIL (client: $result)"
[ "$pulled" = "$sent" ] || verdict="FAIL (images sent $sent, PIXELS calls $pulled: each image is pulled once)"
echo "$result"
echo "pull timing 600: images sent $sent, PIXELS calls $pulled | $verdict | records $D"
[ "$verdict" = PASS ]
