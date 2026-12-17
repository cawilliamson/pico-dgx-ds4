#!/usr/bin/env bash
# deploy/setup.sh: deepseek-v4.1-flash-4x-dgx-spark, from the downloaded checkpoint to a served and checked engine.
#
# Run it on rank 0, from a clone of this repository, after copying deploy/setup.conf.example to deploy/setup.conf and
# filling it in. The only thing done before is the checkpoint's download (setup.conf says how).
#
#   deploy/setup.sh               every step, in order
#   deploy/setup.sh STEP ...      only those steps
#
# Steps: check network build install weights settings ring media units start. Every step can be run again: work that is
# already done is kept and said so. docs/setup.md explains what each step does and why.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
SRC=$REPO/ds41f-4xgx10-switchless            # the engine's and the front-end's sources
B=$SRC/engine/build                          # the engine's build folder
PICO=$HOME/dsgb10                            # everything installed lives here, on every Spark
ETC=${SETUP_ETC:-/etc}                       # each Spark's /etc for the network check (a test's stand-in Sparks name their own)
CUT=$PICO/cut                                # rank 0's scratch space for the files cut from the checkpoint
LOG=$PICO/logs                               # the build's and the checks' full output
RUST_VERSION=1.91.1                          # the Rust release the front-end was built and measured with
# This release serves DeepSeek-V4.1-Flash-1214 at revision 1589ebaad349c28fa53ee02584ff0b48c1728522.
# ABLIT_SHA256 is tools/ablit/ablit.bin (docs/ablit.md); INDEX_SHA256 is the checkpoint's
# model.safetensors.index.json, which names its files: an edit or weights made for another checkpoint are
# silently wrong. SETUP_INDEX_SHA256 is for the tests' stand-in checkpoint.
ABLIT_SHA256=79e433efc9a37eec99777a89493c1dd915a6cd1bb45e1974f0d0217946eb6361
INDEX_SHA256=${SETUP_INDEX_SHA256:-defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e}
STEPS=(check network build install weights settings ring media units start)
declare -A ABOUT=(  # what each step does and how long it took on four Sparks
  [check]="a few seconds: what the later steps need, on all four Sparks"
  [network]="about 1 minute: the rails' setup, then full-size frames between every pair of Sparks"
  [build]="about 2 minutes: the engine and the front-end with every core (Rust is installed first if missing)"
  [install]="seconds: folders, the fleet file, binaries, tools and units"
  [weights]="about 18 minutes: each Spark's files cut and checked here (about 4 minutes a Spark), then sent over RDMA (about 1.5 minutes)"
  [settings]="seconds: the settings file, the abliteration file, the API key"
  [ring]="about 2 minutes: the engine's transport test on all four Sparks, in both modes"
  [media]="about 2 minutes: the media worker's container image"
  [units]="seconds: the services enabled at boot: the engine and the front-end on rank 0, the media worker and the memory-limit helper on every Spark"
  [start]="about 1 minute: the media workers and helpers restarted, the engine loads on all four Sparks, then a first answer, the -ablit name and an image")

say()  { printf '%s  %s\n' "$(date +%T)" "$*"; }
warn() { printf '%s  NOTE: %s\n' "$(date +%T)" "$*"; }
die()  { printf '%s  STOPPED: %s\n' "$(date +%T)" "$*" >&2; exit 1; }

# a command on Spark r (rank 0 is this machine); on_in passes this script's input on to it
on()    { local r=$1; shift; if (( r == 0 )); then bash -c "$*"; else ssh -n -o BatchMode=yes "${LAN[r]}" "$*"; fi; }
on_in() { local r=$1; shift; if (( r == 0 )); then bash -c "$*"; else ssh -o BatchMode=yes "${LAN[r]}" "$*"; fi; }
# a script on stdin, run on Spark r with arguments
on_script() { local r=$1; shift; if (( r == 0 )); then bash -s -- "$@"; else ssh -o BatchMode=yes "${LAN[r]}" bash -s -- "$@"; fi; }
# Spark r's address on its cable to the next Spark (next) or from the one before (prev), on rail d (0 or 1). The cable from
# Spark r to the next has one subnet per rail, RING_NET.(2r + d).0/24: .1 at Spark r's port 0, .2 at the next Spark's port 1.
ring_ip() {
  local side=$1 r=$2 d=$3
  if [[ $side == next ]]; then echo "$RING_NET.$((2 * r + d)).1"; else echo "$RING_NET.$((2 * ((r + 3) % 4) + d)).2"; fi
}
load_config() {
  local conf=$REPO/deploy/setup.conf
  [[ -r $conf ]] || die "there is no deploy/setup.conf: copy deploy/setup.conf.example to deploy/setup.conf and fill it in"
  grep -v '^#' "$conf" | grep '<' > /dev/null && die "deploy/setup.conf still has a <placeholder>: fill in every value"
  # shellcheck source=/dev/null
  source "$conf"
  HOST=() LAN=() RAIL_A=() RAIL_B=() SERVICE=()
  CABLING=${CABLING:-switch}
  [[ $CABLING =~ ^(switch|ring)$ ]] || die "CABLING in deploy/setup.conf must be switch or ring"
  RING_NET=${RING_NET:-10.255}
  [[ $RING_NET =~ ^[0-9]{1,3}\.[0-9]{1,3}$ ]] || die "RING_NET in deploy/setup.conf is the first two numbers of the cables' addresses, such as 10.255"
  for r in 0 1 2 3; do
    local line=SPARK$r
    read -r "HOST[$r]" "LAN[$r]" "RAIL_A[$r]" "RAIL_B[$r]" <<< "${!line:-}"
    if [[ $CABLING == ring ]]; then
      [[ -n ${LAN[r]:-} && -z ${RAIL_A[r]:-} ]] || die "SPARK$r in deploy/setup.conf needs two values on a ring: hostname, LAN address (setup gives the cables their addresses)"
      [[ ${LAN[r]} =~ ^[0-9]+(\.[0-9]+){3}$ ]] || die "SPARK$r in deploy/setup.conf: on a ring the LAN address is an IPv4 address (Sparks 0 and 2 share no cable and reach each other by it)"
    else
      [[ -n ${RAIL_B[r]:-} ]] || die "SPARK$r in deploy/setup.conf needs four values: hostname, LAN address, rail A address, rail B address"
    fi
  done
  # SERVICE is where rank 0 reaches Spark r's media worker and statistics: its rail A, or on a ring its LAN address.
  # On a ring RAIL_A and RAIL_B are Spark r's ends of the cable it shares with rank 0 (rank 0 uses the cable to Spark 1; Spark 2 has none).
  if [[ $CABLING == ring ]]; then
    SERVICE=("${LAN[@]}")
    RAIL_A=("$(ring_ip next 0 0)" "$(ring_ip prev 1 0)" "" "$(ring_ip next 3 0)")
    RAIL_B=("$(ring_ip next 0 1)" "$(ring_ip prev 1 1)" "" "$(ring_ip next 3 1)")
    DEVICES=(mlx5_0 mlx5_1 mlx5_2 mlx5_3)
  else
    SERVICE=("${RAIL_A[@]}")
    DEVICES=(mlx5_0 mlx5_2)
  fi
  [[ -d $CHECKPOINT ]] || die "CHECKPOINT=$CHECKPOINT in deploy/setup.conf is not a folder"
  [[ $NETWORK =~ ^(ask|yes|no)$ ]] || die "NETWORK in deploy/setup.conf must be ask, yes or no"
  [[ $GPU_CLOCK =~ ^(2400|2200|2000|1800)$ ]] || die "GPU_CLOCK in deploy/setup.conf must be 2400, 2200, 2000 or 1800"
}

# ---- check: everything the later steps rely on, before anything is changed ------------------------------------------
step_check() {
  local problems=() line r t id='' newest='' state cut
  for t in cmake g++ gcc make git python3 rsync curl openssl docker; do command -v "$t" > /dev/null || problems+=("rank 0 has no $t"); done
  [[ -e /usr/include/infiniband/verbs.h ]] || problems+=("rank 0 has no libibverbs-dev (the file copy over RDMA is built against it)")
  [[ -x /usr/local/cuda-13.0/bin/nvcc ]] || problems+=("rank 0 has no CUDA 13.0 (/usr/local/cuda-13.0/bin/nvcc)")
  docker info > /dev/null 2>&1 || problems+=("rank 0: $USER cannot run docker (add $USER to the docker group, then log in again)")
  for t in config.json tokenizer.json inference/config.json model.safetensors.index.json; do
    [[ -e $CHECKPOINT/$t ]] || problems+=("the checkpoint has no $t: is the download complete?")
  done
  [[ ! -r $CHECKPOINT/model.safetensors.index.json || $(checkpoint_id) == "$INDEX_SHA256" ]] ||
    problems+=("$CHECKPOINT is not the checkpoint this release serves (its index has sha256 $(checkpoint_id), not $INDEX_SHA256): download DeepSeek-V4.1-Flash-1214 at revision 1589ebaad349c28fa53ee02584ff0b48c1728522 (setup.conf.example)")
  [[ ! -r $CHECKPOINT/model.safetensors.index.json ]] || { id=$(checkpoint_id); newest=$(checkpoint_newest); }
  for r in 0 1 2 3; do
    (( r == 0 )) || ssh -n -o BatchMode=yes -o ConnectTimeout=10 "${LAN[r]}" true 2> /dev/null ||
      { problems+=("rank 0 cannot ssh to ${LAN[r]} without a password (Spark $r)"); continue; }
    # the weight files it holds, read here so that nothing is installed beside files the weights step refuses
    cut=yes
    if [[ $id == "$INDEX_SHA256" ]]; then
      state=$(marker_state "$r" "$id" "$newest")
      case $state in
        kept|adopt) cut=no ;;
        stale*) problems+=("Spark $r (${HOST[r]}): its weight files were cut from another checkpoint (${state#stale }); setup never keeps them and never writes over them: move them aside as docs/setup.md says, Changing the checkpoint") ;;
      esac
    fi
    while read -r line; do [[ -z $line ]] || problems+=("Spark $r (${HOST[r]}): $line"); done < <(on_script "$r" "${HOST[r]}" "$GPU_CLOCK" "$r" "$cut" "${DEVICES[@]}" <<'EOF'
want_host=$1 clock=$2 rank=$3 cut=$4; shift 4
[[ $(hostname) == "$want_host" ]] || echo "its hostname is $(hostname), not $want_host as setup.conf says"
command -v nvidia-smi > /dev/null || echo "no NVIDIA driver (nvidia-smi)"
for d in "$@"; do [[ -d /sys/class/infiniband/$d ]] || echo "no RDMA device $d (rdma-core and the ConnectX-7 driver)"; done
sudo -n -l nvidia-smi -lgc "0,$clock" > /dev/null 2>&1 || echo "sudo without a password is missing for: nvidia-smi -lgc 0,$clock (docs/setup.md section 7)"
sudo -n -l sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' > /dev/null 2>&1 || echo "sudo without a password is missing for: sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' (docs/setup.md section 7)"
need=$(( rank == 0 ? 550 : 150 )); [[ $cut == yes ]] || need=20  # the cut: every Spark's files on rank 0, then its own on each; else binaries and an image
free=$(( $(df --output=avail -k "$HOME" | tail -1) / 1048576 )); cache=$(( $(du -sk --apparent-size "$HOME/dsgb10/spill" 2> /dev/null | cut -f1) + 0 >> 20 ))
(( free >= need )) || echo "only $free GiB free in $HOME, $need GiB needed$( (( cache < 1 )) || echo " (the engine's SSD cache, ~/dsgb10/spill, holds $cache GiB: with the engine stopped it may be deleted; it holds only kept conversations)")"
EOF
    )
    on "$r" "grep -qw kho=off /proc/cmdline" || warn "Spark $r runs without the kernel option kho=off; if the engine's start fails in ibv_reg_mr, add it (docs/setup.md section 1)"
    on "$r" "test -r /dev/dri/card0 -a -w /dev/dri/card0" || warn "Spark $r: $USER cannot open /dev/dri/card0, so the Engram cache uses ordinary memory (docs/setup.md section 1)"
  done
  if (( ${#problems[@]} )); then printf '  - %s\n' "${problems[@]}" >&2; die "fix the problems above, then run deploy/setup.sh again"; fi
  say "all four Sparks are ready for the setup"
}

# ---- network: each Spark's two rails addressed, MTU 9000, priority flow control on (network/, NETWORK.md) ------------
rail_plan() {  # the netplan file Spark r needs: the repository's template with its addresses (two, or four on a ring)
  if [[ $CABLING == ring ]]; then
    sed -e "s|NEXT_A/|$(ring_ip next "$1" 0)/|" -e "s|NEXT_B/|$(ring_ip next "$1" 1)/|" \
      -e "s|PREV_A/|$(ring_ip prev "$1" 0)/|" -e "s|PREV_B/|$(ring_ip prev "$1" 1)/|" "$REPO/network/51-cx7-roce-ring.yaml"
    return
  fi
  sed -e "s|10.255.0.N/|${RAIL_A[$1]}/|" -e "s|10.255.1.N/|${RAIL_B[$1]}/|" "$REPO/network/51-cx7-roce-static.yaml"
}
pfc_unit() { if [[ $CABLING == ring ]]; then echo "$REPO/network/roce-pfc-ring.service"; else echo "$REPO/network/roce-pfc.service"; fi; }
rail_setup_in_place() {  # the same settings (comments aside) in Spark r's netplan file and flow-control unit, the unit enabled
  local want got
  want=$(rail_plan "$1" | grep -v '^\s*#')
  got=$(on "$1" "sudo -n cat $ETC/netplan/51-cx7-roce-static.yaml 2> /dev/null" | grep -v '^\s*#') || return 1
  [[ $want == "$got" ]] || return 1
  want=$(grep -v '^\s*#' "$(pfc_unit)")
  got=$(on "$1" "cat $ETC/systemd/system/roce-pfc.service 2> /dev/null" | grep -v '^\s*#') || return 1
  [[ $want == "$got" ]] &&
    on "$1" "systemctl is-enabled -q roce-pfc.service"
}
peer_addresses() {  # the fabric addresses Spark r must reach: every other Spark's addresses, or on a ring its two neighbours' ends of their cables
  local r=$1 s d
  if [[ $CABLING == ring ]]; then
    for d in 0 1; do ring_ip prev $(((r + 1) % 4)) $d; ring_ip next $(((r + 3) % 4)) $d; done
    return
  fi
  for s in 0 1 2 3; do (( s == r )) || echo "${RAIL_A[s]} ${RAIL_B[s]}"; done
}
step_network() {
  local r todo=() s d ok
  for r in 0 1 2 3; do rail_setup_in_place "$r" || todo+=("$r"); done
  if (( ${#todo[@]} )); then
    [[ $NETWORK == no ]] && die "the rails' setup is missing on Spark(s) ${todo[*]} and NETWORK=no: set it up by NETWORK.md, or set NETWORK=ask"
    if [[ $NETWORK == ask ]]; then
      [[ -t 0 ]] || die "the rails' setup is missing on Spark(s) ${todo[*]}: run deploy/setup.sh network on a terminal, or set NETWORK=yes"
      echo "Spark(s) ${todo[*]} need the rails' setup: a netplan file with their fabric addresses and MTU 9000, and the"
      echo "flow-control unit (network/$(basename "$(pfc_unit)")). Applying netplan can drop the network for a few seconds."
      read -r -p "Install it now? [y/N] " ok; [[ $ok == [yY]* ]] || die "the rails' setup is needed: set it up by NETWORK.md, then run again"
    fi
    for r in "${todo[@]}"; do
      on "$r" "sudo -n true" || die "Spark $r: the rails' setup needs sudo without a password"
      rail_plan "$r" | on_in "$r" "sudo -n install -m 600 /dev/stdin /etc/netplan/51-cx7-roce-static.yaml && sudo -n netplan generate && sudo -n netplan apply"
      say "Spark $r: rails addressed ($(rail_plan "$r" | sed -n 's/.*addresses: \[\(.*\)\/24\].*/\1/p' | paste -sd' '), MTU 9000)"
    done
    local targets=(); for r in "${todo[@]}"; do targets+=("$USER@${LAN[r]}"); done
    [[ $CABLING == switch ]] || targets=(--ring --start "${targets[@]}")
    [[ $CABLING == ring ]] || targets=(--start "${targets[@]}")
    "$REPO/network/install-roce-pfc.sh" "${targets[@]}"
  else
    say "the rails' setup is in place on all four Sparks"
  fi
  # the checks that must pass before the engine runs: each rail up at full PCIe width with flow control on priority 3,
  # GID 3 of type RoCE v2, and a full-size frame with the don't-fragment bit from every Spark to every other, on both rails
  for r in 0 1 2 3; do
    while read -r line; do [[ -z $line ]] || die "Spark $r: $line"; done < <(on_script "$r" "${DEVICES[@]}" <<'EOF'
for d in "$@"; do
  net=$(ls /sys/class/infiniband/$d/device/net | head -1); pci=/sys/class/infiniband/$d/device
  [[ $(cat $pci/current_link_width) == "$(cat $pci/max_link_width)" ]] ||
    echo "$d's PCIe link trained at x$(cat $pci/current_link_width) of x$(cat $pci/max_link_width): reboot this Spark (it slows every decode step)"
  [[ $(cat /sys/class/net/$net/mtu) == 9000 ]] || echo "$net has MTU $(cat /sys/class/net/$net/mtu), not 9000"
  dcb pfc show dev "$net" | grep -q '3:on' || echo "$net has no priority flow control on priority 3 (roce-pfc.service)"
  [[ $(cat /sys/class/infiniband/$d/ports/1/gid_attrs/types/3 2> /dev/null) == "RoCE v2" ]] || echo "$d: GID index 3 is not RoCE v2"
done
EOF
    )
    for d in $(peer_addresses "$r"); do
      on "$r" "ping -M do -s 8972 -c 2 -W 2 -q $d > /dev/null" || die "Spark $r cannot reach $d with a 9000-byte frame (MTU, cabling or the switch: NETWORK.md)"
    done
  done
  say "the fabric checks passed: full-width links, MTU 9000, flow control, and full-size frames $([[ $CABLING == ring ]] && echo "over every cable" || echo "between every pair") on both rails"
}

# ---- build: the engine and the front-end, from this clone ---------------------------------------------------------
step_build() {
  if ! command -v cargo > /dev/null && [[ ! -x $HOME/.cargo/bin/cargo ]]; then
    say "installing Rust $RUST_VERSION for $USER (rustup, the Rust project's installer)"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "$RUST_VERSION" > "$LOG/setup-rust.log" 2>&1 ||
      die "Rust's installer failed: $LOG/setup-rust.log"
  fi
  export PATH=$HOME/.cargo/bin:$PATH
  # every core unless setup.conf's BUILD_JOBS says otherwise: setup runs only with the engine stopped (refuse_beside_a_running_engine)
  local jobs=${BUILD_JOBS:-$(nproc)}
  [[ $jobs =~ ^[1-9][0-9]*$ ]] || die "BUILD_JOBS in setup.conf is '$jobs': a whole number of jobs, or empty for every core"
  say "building the engine with $jobs jobs (the output goes to $LOG/setup-build.log)"
  { cmake -S "$SRC/engine" -B "$B" && cmake --build "$B" -j"$jobs"; } > "$LOG/setup-build.log" 2>&1 || die "the engine's build failed: $LOG/setup-build.log"
  say "building the front-end with $jobs jobs"
  (cd "$SRC/frontend" && cargo build --release -j"$jobs") >> "$LOG/setup-build.log" 2>&1 || die "the front-end's build failed: $LOG/setup-build.log"
  make -C "$REPO/deploy/fabric-xfer" >> "$LOG/setup-build.log" 2>&1 || die "the file copy's build failed: $LOG/setup-build.log"
  "$REPO/deploy/fabric-xfer/fabric-xfer" selftest --addr "${RAIL_A[0]}" --addr "${RAIL_B[0]}" >> "$LOG/setup-build.log" 2>&1 ||
    die "the file copy's self-test found no RDMA on rank 0's rails: $LOG/setup-build.log"
  say "built: the engine, the weight tools, the front-end and the file copy over RDMA (its self-test found both rails)"
}

# ---- install: the folders on every Spark, the fleet file from setup.conf, the binaries, tools and units on rank 0 ---
step_install() {
  local r d f=$REPO/deploy/fleet.conf.example
  for r in 0 1 2 3; do on "$r" "mkdir -p ~/dsgb10/{bin,logs,run,spill,weights,vision,engram}"; done
  cp "$f" "$PICO/fleet.conf"
  if [[ $CABLING == ring ]]; then  # port 0 leads to the next Spark, port 1 to the one before
    sed -i -e 's|^PREV_DEV0=.*|PREV_DEV0=mlx5_1|' -e 's|^PREV_DEV1=.*|PREV_DEV1=mlx5_3|' -e 's|^# One 200G port a Spark.*|# A cabled ring: NEXT is port 0 (to the next Spark), PREV is port 1 (from the one before). GID index 3 must be RoCE v2.|' "$PICO/fleet.conf"
    for r in 0 1 2 3; do for d in 0 1; do
      sed -i -e "s|^RANK${r}_NEXT_IP$d=.*|RANK${r}_NEXT_IP$d=$(ring_ip next "$r" "$d")|" -e "s|^RANK${r}_PREV_IP$d=.*|RANK${r}_PREV_IP$d=$(ring_ip prev "$r" "$d")|" "$PICO/fleet.conf"
    done; done
    # the dashboard's samplers listen where rank 0 reaches them
    for r in 0 1 2 3; do echo "RANK${r}_STATS_IP=${SERVICE[r]}" >> "$PICO/fleet.conf"; done
  fi
  for r in 0 1 2 3; do
    sed -i -e "s|<rank$r-hostname>|${HOST[r]}|" -e "s|<rank$r-lan-address>|${LAN[r]}|" \
      -e "s|<rank$r-rail-a-address>|${RAIL_A[r]}|g" -e "s|<rank$r-rail-b-address>|${RAIL_B[r]}|g" "$PICO/fleet.conf"
  done
  cp "$PICO/fleet.conf" "$PICO/bin/fleet.conf"
  "$REPO/deploy/pico-ctl.sh" install "$SRC"
  # ~/dsgb10/model is the checkpoint: a link to setup.conf's CHECKPOINT, or the folder itself when the checkpoint was downloaded into it
  if [[ -d $PICO/model && ! -L $PICO/model ]]; then
    [[ $(realpath "$PICO/model") == "$(realpath "$CHECKPOINT")" ]] ||
      die "$PICO/model is a folder, not the checkpoint setup.conf names ($CHECKPOINT): set CHECKPOINT to it, or move it away"
  else
    ln -sfn "$CHECKPOINT" "$PICO/model"
  fi
  # the workers: the memory-limit helper and its config, the media worker's unit, and the checkpoint's inference/config.json the
  # worker reads (small files; rank 0 has its own from pico-ctl.sh install)
  for r in 1 2 3; do
    on "$r" "mkdir -p ~/.config/systemd/user ~/dsgb10/media-model/inference"
    scp -q -o BatchMode=yes "$REPO/deploy/pico-memlimit/pico_memlimit.py" "${LAN[r]}:dsgb10/bin/pico_memlimit.py"
    scp -q -o BatchMode=yes "$REPO/deploy/pico-memlimit.service" "$REPO/deploy/pico-media.service" "${LAN[r]}:.config/systemd/user/"
    scp -q -o BatchMode=yes "$CHECKPOINT/inference/config.json" "${LAN[r]}:dsgb10/media-model/inference/config.json"
    on "$r" "test -r ~/dsgb10/pico-memlimit.json" ||  # the socket in that Spark's $HOME, where its engine looks
      on_in "$r" "sed \"s|<home>|\$HOME|g\" > ~/dsgb10/pico-memlimit.json" < "$REPO/deploy/pico-memlimit.json.example"
  done
  say "installed: the binaries and tools in $PICO/bin, the units in ~/.config/systemd/user (the media worker's and the memory-limit helper's on every Spark), the checkpoint as $PICO/model"
}

# ---- weights: every Spark's files cut from the checkpoint on rank 0, checked against it, and sent over the fabric ----
checkpoint_id() {
  sha256sum < "$CHECKPOINT/model.safetensors.index.json" | cut -d' ' -f1
}
checkpoint_newest() {
  local t; t=$(find -L "$CHECKPOINT" -maxdepth 1 \( -name '*.safetensors' -o -name '*.json' \) -printf '%T@\n' | sort -n | tail -1 | cut -d. -f1); echo "${t:-0}"
}
# What Spark $1's marker (weights/.complete-rank$1) says about its files, against checkpoint id $2:
#   none   no marker: the files are cut (again)       kept   the marker names this checkpoint
# adopt  an empty marker on a weight file whose header names this
# checkpoint's folder and is newer than its files ($3)
#   stale  anything else: another checkpoint's files, or a marker that cannot be told from them
marker_state() {
  local r=$1 id=$2 newest=$3 out marker source epoch
  out=$(on_script "$r" "$r" <<'EOF'
r=$1; m=$HOME/dsgb10/weights/.complete-rank$r
[[ -e $m ]] || { echo none; exit 0; }
echo "marker $(tr -d '\n' < "$m")"
python3 - "$HOME/dsgb10/weights/rank$r.dsw" <<'PY' 2> /dev/null || echo "header unreadable"
import calendar, struct, sys, time
with open(sys.argv[1], "rb") as f:
    h = struct.unpack("<8sIIIIII QQQQ II 64s256s32s", f.read(struct.calcsize("<8sIIIIII QQQQ II 64s256s32s")))
text = lambda b: b.split(b"\0", 1)[0].decode()
print("source", text(h[14]))
print("created", calendar.timegm(time.strptime(text(h[15])[:19], "%Y-%m-%dT%H:%M:%S")))
PY
EOF
  )
  [[ $out == none ]] && { echo none; return; }
  marker=$(sed -n 's/^marker //p' <<< "$out"); source=$(sed -n 's/^source //p' <<< "$out"); epoch=$(sed -n 's/^created //p' <<< "$out")
  if [[ $marker == "index $id" ]]; then echo kept
  elif [[ -z $marker && $source == "$CHECKPOINT" && $epoch =~ ^[0-9]+$ ]] && (( epoch >= newest )); then echo adopt
  else echo "stale ${marker:-no record of its checkpoint (cut by an earlier setup)}"; fi
}
step_weights() {
  local r todo=() workers=() id newest state stale=()
  id=$(checkpoint_id)
  [[ $id == "$INDEX_SHA256" ]] ||
    die "$CHECKPOINT is not the checkpoint this release serves (its index has sha256 $id, not $INDEX_SHA256): download DeepSeek-V4.1-Flash-1214 at revision 1589ebaad349c28fa53ee02584ff0b48c1728522 (setup.conf.example)"
  newest=$(checkpoint_newest)
  for r in 0 1 2 3; do
    state=$(marker_state "$r" "$id" "$newest")
    case $state in
      kept) say "Spark $r already has its files, cut from this checkpoint: kept" ;;
      adopt) on "$r" "echo 'index $id' > \$HOME/dsgb10/weights/.complete-rank$r"
             say "Spark $r's files were cut before setup recorded their checkpoint; their header names this one and is newer than its files: recorded, kept" ;;
      none) todo+=("$r") ;;
      *) stale+=("Spark $r (${state#stale })") ;;
    esac
  done
  if (( ${#stale[@]} )); then
    printf '  - %s\n' "${stale[@]}" >&2
    die "files already in ~/dsgb10 were cut from another checkpoint than $CHECKPOINT (index sha256 $id), or setup cannot tell: setup never keeps them and never writes over them, so no two checkpoints' files can mix. Move that Spark's files aside by renaming, then run setup again: docs/setup.md, Changing the checkpoint"
  fi
  (( ${#todo[@]} )) || return 0
  mkdir -p "$CUT"/{weights,vision,engram,bin}
  cp "$B/weights/dsw_load" "$CUT/bin/"
  for r in "${todo[@]}"; do cut_rank "$r"; (( r == 0 )) || workers+=("$r"); done
  (( ${#workers[@]} == 0 )) || send_to_workers "${workers[@]}"
  if [[ " ${todo[*]} " == *" 0 "* ]]; then  # rank 0's own files: moved into place, the shared ones copied
    mv "$CUT/weights/rank0.dsw" "$PICO/weights/"; mv "$CUT/vision/vision.rank0.dsw" "$PICO/vision/"
    mv "$CUT/engram/engram-l1-r0of4.bin" "$CUT/engram/engram-l14-r0of4.bin" "$PICO/engram/"
    cp "$CUT/engram/engram_hashmap.bin" "$PICO/engram/"; cp "$CUT/bin/dsw_load" "$PICO/bin/"
  fi
  say "loading each Spark's weight file with every tensor's CRC (about 30 s a Spark)"
  for r in "${todo[@]}"; do
    on "$r" "\$HOME/dsgb10/bin/dsw_load \$HOME/dsgb10/weights/rank$r.dsw --verify-crc --rank $r" > /dev/null 2>&1 ||
      die "Spark $r's weight file does not load with its CRCs"
    on "$r" "echo 'index $id' > \$HOME/dsgb10/weights/.complete-rank$r"
  done
  rm -rf "$CUT"
  say "every Spark has its weight file (loaded with every tensor's CRC), its quarter of the image encoder, its Engram shards and the hash map"
}
run_logged() { local log=$LOG/setup-$1.log; shift; "$@" >> "$log" 2>&1 || die "$(basename "$1") failed: $log"; }
cut_rank() {  # Spark r's files, cut and checked on rank 0 into $CUT, laid out as under ~/dsgb10
  local r=$1
  say "Spark $r: cutting its weight file (about 80 s), then comparing every byte with the checkpoint (about 70 s)"
  run_logged weights "$B/weights/dsw_convert" --ckpt "$CHECKPOINT" --rank "$r" --out "$CUT/weights/rank$r.dsw"
  run_logged weights "$B/weights/dsw_verify" --ckpt "$CHECKPOINT" --file "$CUT/weights/rank$r.dsw" --threads 4
  run_logged vision "$B/weights/dsw_convert" --vision --ckpt "$CHECKPOINT" --rank "$r" --out "$CUT/vision/vision.rank$r.dsw"
  run_logged vision "$B/weights/dsw_verify" --vision --ckpt "$CHECKPOINT" --file "$CUT/vision/vision.rank$r.dsw" --threads 4
  say "Spark $r: packing its Engram shards (about 75 s)"
  run_logged engram "$B/engram/engram_pack" "$CHECKPOINT" "$CUT/engram" "$r"
  [[ -s $CUT/engram/engram_hashmap.bin ]] ||
    run_logged engram python3 "$SRC/engine/engram/py/make_hashmap_stdlib.py" "$CHECKPOINT" "$CUT/engram/engram_hashmap.bin"
}
# Files under $CUT to the workers' ~/dsgb10, over RDMA: send_files LABEL LOG RANK... < lines "RANK<TAB>PATH" (that Spark only) or
# "PATH" (every one named). On a switch one run sends them all at once; on a ring Sparks 1 and 3 each get theirs over their own cable to rank
# 0, and Spark 2, which has none to it, over the LAN.
send_files() {
  local label=$1 log=$2 lines r i=0 targets=() addresses=() index=(); shift 2
  lines=$(cat)
  if [[ $CABLING == ring ]]; then
    for r in "$@"; do
      if (( r == 2 )); then
        say "Spark 2 shares no cable with rank 0: its files go over the LAN (${LAN[2]})"
        paths_for 2 "$lines" | rsync -aL --partial --files-from=- "$CUT/" "${LAN[2]}:dsgb10/" >> "$log" 2>&1 || return 1
      else
        paths_for "$r" "$lines" | FX_OPTS="--progress-s 30" "$REPO/deploy/fabric-xfer/fabric-xfer.sh" -l "$label" "${LAN[r]}" "${RAIL_A[r]},${RAIL_B[r]}" \
          "$CUT" "\$HOME/dsgb10" 2>&1 | tee -a "$log" || return 1
      fi
    done
    return 0
  fi
  for r in "$@"; do targets+=("${LAN[r]}"); addresses+=("${RAIL_A[r]},${RAIL_B[r]}"); i=$((i + 1)); index[r]=$i; done
  # "N<TAB>PATH" goes to the Nth target only (deploy/fabric-xfer/README.md)
  while IFS=$'\t' read -r r i; do if [[ -n $i ]]; then printf '%s\t%s\n' "${index[r]}" "$i"; else echo "$r"; fi; done <<< "$lines" |
    FX_OPTS="--progress-s 30" "$REPO/deploy/fabric-xfer/fabric-xfer.sh" -l "$label" "$(IFS=,; echo "${targets[*]}")" "$(IFS=';'; echo "${addresses[*]}")" \
      "$CUT" "\$HOME/dsgb10" 2>&1 | tee -a "$log"
}
paths_for() { awk -F'\t' -v r="$1" 'NF == 1 { print } NF == 2 && $1 == r { print $2 }' <<< "$2"; }  # the paths for Spark $1 from send_files' lines
send_to_workers() {  # each worker gets its own files and the shared ones
  local r
  say "sending Spark(s) $* their files: 128 GB each, every chunk checked (over RDMA on a switch about 1.5 minutes for all)"
  {
    for r in "$@"; do
      printf '%s\t%s\n' "$r" "weights/rank$r.dsw" "$r" "vision/vision.rank$r.dsw" "$r" "engram/engram-l1-r${r}of4.bin" "$r" "engram/engram-l14-r${r}of4.bin"
    done
    printf '%s\n' engram/engram_hashmap.bin bin/dsw_load   # every one of them
  } | send_files setup "$LOG/setup-copy.log" "$@" || die "sending the workers their files failed: $LOG/setup-copy.log"
}

# ---- settings: rank 0's settings file, the abliteration file and the API key ---------------------------------------
step_settings() {
  local env=$PICO/pico.env new r
  cp "$SRC/tools/ablit/ablit.bin" "$PICO/ablit.bin"
  [[ $(sha256sum < "$PICO/ablit.bin" | cut -d' ' -f1) == "$ABLIT_SHA256" ]] || die "ablit.bin's sha256 is not the expected one"
  [[ -s $PICO/api-key ]] || { (umask 077; openssl rand -hex 24 > "$PICO/api-key"); say "made an API key: $PICO/api-key"; }
  new=$(mktemp)
  sed -e "s|<user>|$USER|g" -e "s|^GPU_CLOCK=.*|GPU_CLOCK=$GPU_CLOCK|" "$REPO/deploy/pico.env.example" > "$new"
  for r in 0 1 2 3; do sed -i -e "s|<rank$r-lan-address>|${LAN[r]}|g" -e "s|<rank$r-rail-a-address>|${SERVICE[r]}|g" "$new"; done
  # on a ring the engine passes the opposite Spark's data on through a neighbour; if left out, the served settings use 2 (a switch)
  [[ $CABLING == switch ]] || sed -i "s|^ENGINE_ARGS=|ENGINE_ARGS=--setenv DSGB10_RING_DIRECT=0 |" "$new"
  [[ -z ${EXTRA_LISTEN:-} ]] || sed -i "s|^FRONT_ARGS=|FRONT_ARGS=--listen $EXTRA_LISTEN |" "$new"
  if [[ ! -x /usr/local/bin/dgx-fan-fleet ]]; then  # no fan tool: the dashboard shows no cooling box (docs/setup.md section 9)
    sed -i -e 's| --fan-tool /usr/local/bin/dgx-fan-fleet||' -e '/^DGX_FAN_/d' "$new"
  fi
  # the worker image's tag from its files (the Dockerfile and the two scripts it copies): another release's image keeps its own tag
  local tag; tag=$(cat "$SRC/tools/vision/Dockerfile.media-worker" "$SRC/tools/vision/media_worker.py" "$SRC/tools/vision/video_frames.py" | sha256sum | cut -c1-12)
  sed -i "s|^MEDIA_IMAGE=pico-media:<worker-files>$|MEDIA_IMAGE=pico-media:$tag|" "$new"
  grep -v '^#' "$new" | grep '<' > /dev/null && die "pico.env would keep a <placeholder>: $new"
  # every Spark's media worker: where it listens and whom it answers (rank 0 uses loopback; a worker listens on its SERVICE address and answers rank 0 only).
  # Rank 0's media.env holds only that: its image and checkpoint come from pico.env (the media step carries them to the workers)
  local image; image=$(sed -n 's/^MEDIA_IMAGE=//p' "$new")
  printf 'MEDIA_HOST=127.0.0.1\nMEDIA_ALLOW=\n' > "$PICO/media.env"
  for r in 1 2 3; do
    printf 'MEDIA_IMAGE=%s\nMODEL_SNAPSHOT=%s\nMEDIA_HOST=%s\nMEDIA_ALLOW=%s,%s\n' "$image" "$PICO/media-model" "${SERVICE[r]}" "${SERVICE[0]}" "$([[ $CABLING == ring ]] && echo "${SERVICE[0]}" || echo "${RAIL_B[0]}")" |
      on_in "$r" "cat > ~/dsgb10/media.env"
  done
  if [[ -e $env ]] && ! cmp -s "$new" "$env"; then cp "$env" "$env.before-setup"; say "kept your previous pico.env as $env.before-setup"; fi
  mv "$new" "$env"
  say "settings: $env (the served settings: README, As served), ablit.bin, the API key"
}

# ---- ring: the engine's own transport test on all four, as the fleet file says and in the served direct mode --------
step_ring() {
  if systemctl --user is-active -q pico-engine; then say "the engine is running: the ring check runs only with it stopped, skipped"; return; fi
  local mode out modes=(0 2)
  [[ $CABLING == switch ]] || modes=(0)  # on a ring no Spark reaches the opposite one itself
  for mode in "${modes[@]}"; do
    out=$(cd "$SRC" && DSGB10_RING_DIRECT=$mode FLEET=$PICO/fleet.conf engine/server/ring.sh engine/comm/run4.sh engine/build/comm/ring_test 2>&1) ||
      { echo "$out" > "$LOG/setup-ring.log"; die "the ring check failed (DSGB10_RING_DIRECT=$mode): $LOG/setup-ring.log"; }
    grep -q FAIL <<< "$out" && { echo "$out" > "$LOG/setup-ring.log"; die "the ring check reported a failure (DSGB10_RING_DIRECT=$mode): $LOG/setup-ring.log"; }
  done
  say "the ring check passed on all four (DSGB10_RING_DIRECT=${modes[*]})"
}

# ---- media: the worker that reads images and clips, as a container image ------------------------------------------
step_media() {
  local image; image=$(sed -n 's/^MEDIA_IMAGE=//p' "$PICO/pico.env")
  (cd "$SRC/tools/vision" && docker build -q -f Dockerfile.media-worker -t "$image" .) > "$LOG/setup-media.log" 2>&1 || die "the media worker's image failed: $LOG/setup-media.log"
  # the same image on every worker (one is the same image when its layers are: a docker on the containerd image store gives it
  # another id), sent over the fabric
  local layers r workers=()
  layers=$(docker image inspect "$image" --format '{{json .RootFS.Layers}}')
  for r in 1 2 3; do
    [[ $(on "$r" "docker image inspect $image --format '{{json .RootFS.Layers}}' 2>/dev/null") == "$layers" ]] && continue
    workers+=("$r")
  done
  if (( ${#workers[@]} )); then
    mkdir -p "$CUT"; docker save "$image" -o "$CUT/media-image.tar"
    echo media-image.tar | send_files media "$LOG/setup-media.log" "${workers[@]}" > /dev/null || die "sending the workers the media worker's image failed: $LOG/setup-media.log"
    rm -f "$CUT/media-image.tar"
    for r in 1 2 3; do
      on "$r" "test ! -e ~/dsgb10/media-image.tar || { docker load -i ~/dsgb10/media-image.tar > /dev/null && rm -f ~/dsgb10/media-image.tar; }"
      [[ $(on "$r" "docker image inspect $image --format '{{json .RootFS.Layers}}'") == "$layers" ]] || die "Spark $r's media worker image is not rank 0's"
    done
  fi
  for r in 1 2 3; do  # the workers, which have no pico.env, run the image pico.env names
    on "$r" "sed -i 's|^MEDIA_IMAGE=.*|MEDIA_IMAGE=$image|' ~/dsgb10/media.env" || die "Spark $r: its media.env"
  done
  say "media worker image built: $image, the same on every Spark"
}

# ---- units: the four services start at boot --------------------------------------------------------------------
step_units() {
  local r
  for r in 0 1 2 3; do
    [[ $(on "$r" "loginctl show-user \$USER -p Linger --value 2> /dev/null") == yes ]] ||
      on "$r" "loginctl enable-linger 2> /dev/null || sudo -n loginctl enable-linger \$USER" ||
      die "starting the services at boot needs, on Spark $r: sudo loginctl enable-linger $USER"
    on "$r" "systemctl --user daemon-reload && systemctl --user enable pico-media pico-memlimit 2> /dev/null"
  done
  systemctl --user enable pico-engine pico-front 2> /dev/null
  say "pico-media and pico-memlimit start at boot on every Spark, pico-engine and pico-front on rank 0"
}

# ---- start: the services, then the checks of a first answer ----------------------------------------------------
step_start() {
  say "restarting the media worker and the memory-limit helper on every Spark, then starting the engine on all four Sparks and the front-end"
  local r
  # restart, not start: on an upgrade the old worker still runs, and start would leave it serving the old image; the engine is
  # stopped (setup refuses otherwise), so no request is in flight
  for r in 0 1 2 3; do
    on "$r" "systemctl --user restart pico-media pico-memlimit" || die "Spark $r: the media worker or the memory-limit helper did not start"
  done
  systemctl --user start pico-engine || die "the engine did not start: journalctl --user -u pico-engine"
  systemctl --user start pico-front
  for _ in $(seq 60); do curl -sf http://127.0.0.1:8000/health > /dev/null && break; sleep 2; done
  PICO_KEY_FILE=$PICO/api-key python3 - <<'EOF' || die "the first-answer checks failed (above)"
import base64, json, os, urllib.request
key = open(os.environ["PICO_KEY_FILE"]).read().strip()
def call(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:8000" + path, json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    return json.load(urllib.request.urlopen(req, timeout=600))
def ask(model, content):
    r = call("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 64,
                                      "temperature": 0, "chat_template_kwargs": {"thinking": False}})
    return r["model"], r["choices"][0]["message"]["content"] or ""
names = [m["id"] for m in call("/v1/models")["data"]]
plain = min(names, key=len); ablit = plain + "-ablit"
assert ablit in names, f"the models are {names}: no {ablit}"
_, text = ask(plain, "Say pong and nothing else.")
assert "pong" in text.lower(), f"asked for pong, got {text!r}"
model, _ = ask(ablit, "Say pong and nothing else.")
assert model == ablit, f"the -ablit name answered as {model}"
red = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAUElEQVR42u3PQREAAAQAMGTQP5kwUni42xospzs+q3hOQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBA4N4CQ5MBhMgt2OkAAAAASUVORK5CYII="
_, text = ask(plain, [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + red}},
                      {"type": "text", "text": "What colour fills this image? One word."}])
assert "red" in text.lower(), f"asked for the colour of a red image, got {text!r}"
print(f"  the API answers: {plain} and {ablit}, a text answer, and an image read as {text.strip()!r}")
EOF
  local lan; lan=$(sed -n 's/^LAN_ADDR=//p' "$PICO/pico.env")
  say "pico is serving: http://$lan:8000/v1 (OpenAI and Anthropic APIs), the dashboard at http://$lan:8000/dashboard, the key in $PICO/api-key"
}

# setup replaces the binaries and starts the services; beside a running engine the old one would keep serving. Stopping it
# ends the requests in flight, so it is the user's choice: setup names the command and stops nothing itself.
refuse_beside_a_running_engine() {
  local u running=()
  for u in pico-front pico-engine; do systemctl --user is-active -q "$u" 2> /dev/null && running+=("$u"); done
  (( ${#running[@]} )) || return 0
  die "${running[*]} running: setup replaces the binaries and restarts the services, and stopping them ends the requests in flight, so stop them when you choose: systemctl --user stop pico-front pico-engine (an upgrade with the engine serving: docs/operations.md, Upgrade)"
}

# ---- main ------------------------------------------------------------------------------------------------------
load_config
mkdir -p "$LOG"
refuse_beside_a_running_engine
(( $# )) || { say "deepseek-v4.1-flash-4x-dgx-spark's setup: ${#STEPS[@]} steps, about 25 minutes on four Sparks for a first install (the weights about 18), about 5 for an upgrade (the weights kept)"; set -- "${STEPS[@]}"; }
for step in "$@"; do
  [[ " ${STEPS[*]} " == *" $step "* ]] || die "no step '$step': the steps are ${STEPS[*]}"
  say "== $step (${ABOUT[$step]})"
  start=$(date +%s)
  "step_$step"
  took=$(( $(date +%s) - start )); say "== $step done in $(( took / 60 )) min $(( took % 60 )) s"
done
