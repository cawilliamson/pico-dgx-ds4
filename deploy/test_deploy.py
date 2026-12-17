"""Host tests of what the installer puts in place for images: the memory-limit helper on every Spark, the media worker on every
Spark, and the settings and docs that name them agreeing with each other (nothing here touches systemd, docker or a Spark: a fake
source tree, a temporary HOME and a stand-in systemctl).

    python3 -m unittest test_deploy -v
"""
import json
import os
import re
import hashlib
import shutil
import struct
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def read(path):
    with open(os.path.join(REPO, path)) as f:
        return f.read()


# The engine's served --memlimit-socket (engine/server/main.cpp's served list), a leading ~/ being the engine's $HOME.
ENGINE_SOCKET = "dsgb10/run/pico-memlimit.sock"

FAKES = {
    # ssh [-n] [-o X]... HOST CMD: CMD run here, in HOST's own home under the fake root
    "ssh": """#!/bin/bash
while [[ $1 == -* ]]; do case $1 in -o) shift 2;; *) shift;; esac; done
host=$1; shift
export HOME="$FAKE_ROOT/$host"; mkdir -p "$HOME"; cd "$HOME" && exec bash -c "$*"
""",
    # scp [-q] [-o X]... SRC... HOST:DEST (DEST relative to that home)
    "scp": """#!/bin/bash
args=(); while (($#)); do case $1 in -q) shift;; -o) shift 2;; *) args+=("$1"); shift;; esac; done
dest=${args[-1]}; unset 'args[-1]'; host=${dest%%:*}; path=${dest#*:}
case $path in /*) t=$path;; *) t="$FAKE_ROOT/$host/$path";; esac
exec cp "${args[@]}" "$t"
""",
    # systemctl: logged; is-active answers "running" only for a unit named in $FAKE_ROOT/active
    "systemctl": "#!/bin/bash\necho \"$HOME $*\" >> \"$FAKE_ROOT/systemctl.log\"\n"
                 "if [[ \" $* \" == *\" is-active \"* ]]; then for u in \"$@\"; do grep -qxF -e \"$u\" \"$FAKE_ROOT/active\" < /dev/null 2>/dev/null && exit 0; done; exit 3; fi\n",
    # curl: /health answers at once (the first-answer checks after it then fail: no engine here)
    "curl": "#!/bin/bash\nexit 0\n",
    # the build's tools: their arguments logged, nothing built
    "cmake": "#!/bin/bash\necho \"cmake $*\" >> \"$FAKE_ROOT/build.log\"\n",
    "cargo": "#!/bin/bash\necho \"cargo $*\" >> \"$FAKE_ROOT/build.log\"\n",
    "make": "#!/bin/bash\necho \"make $*\" >> \"$FAKE_ROOT/build.log\"\n",
    "loginctl": "#!/bin/bash\n[[ $1 == show-user ]] && echo yes\nexit 0\n",
    # docker: a build that succeeds, and every image the same layers on every Spark
    "docker": "#!/bin/bash\n[[ $1 == image && $2 == inspect ]] && echo '[\"sha256:1\"]'\nexit 0\n",
    # sudo -n CMD...: the command itself (a stand-in Spark's own files, under its home)
    "sudo": "#!/bin/bash\n[[ $1 == -n ]] && shift\nexec \"$@\"\n",
}


class SetupTests(unittest.TestCase):
    """deploy/setup.sh's settings, install, units and media steps run for real, every Spark a home under a fake root (ssh and scp
    stand-ins run there), with stand-ins for systemctl, loginctl and docker."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        repo = os.path.join(self.root, "repo")
        shutil.copytree(HERE, os.path.join(repo, "deploy"), ignore=shutil.ignore_patterns("__pycache__", "fabric-xfer"))
        with open(os.path.join(repo, "deploy", "pico-ctl.sh"), "w") as f:
            f.write("#!/bin/bash\nexit 0\n")  # rank 0's own install is InstallTests'
        ablit = os.path.join(repo, "ds41f-4xgx10-switchless", "tools", "ablit")
        os.makedirs(ablit)
        shutil.copy(os.path.join(REPO, "ds41f-4xgx10-switchless", "tools", "ablit", "ablit.bin"), ablit)
        vision = os.path.join(repo, "ds41f-4xgx10-switchless", "tools", "vision")
        os.makedirs(vision)
        for name in ("Dockerfile.media-worker", "media_worker.py", "video_frames.py"):  # the worker image's files, as the repository has them
            shutil.copy(os.path.join(REPO, "ds41f-4xgx10-switchless", "tools", "vision", name), vision)
        ckpt = self.ckpt = os.path.join(self.root, "ckpt")
        os.makedirs(os.path.join(ckpt, "inference"))
        open(os.path.join(ckpt, "inference", "config.json"), "w").write("{}")
        with open(os.path.join(repo, "deploy", "setup.conf"), "w") as f:
            f.write("CHECKPOINT=%s\n" % ckpt)
            for r in range(4):
                f.write('SPARK%d="spark%d %s 10.255.0.%d 10.255.1.%d"\n' % (r, r, "rank0" if r == 0 else "w%d" % r, 33 + r, 33 + r))
            f.write("NETWORK=no\nGPU_CLOCK=2200\nEXTRA_LISTEN=\n")
        fake = os.path.join(self.root, "fakebin")
        os.makedirs(fake)
        for name, text in FAKES.items():
            with open(os.path.join(fake, name), "w") as f:
                f.write(text)
            os.chmod(os.path.join(fake, name), 0o755)
        self.home = {r: os.path.join(self.root, "rank0" if r == 0 else "w%d" % r) for r in range(4)}
        for h in self.home.values():  # every Spark's ~/dsgb10, as the setup's earlier steps leave it
            os.makedirs(os.path.join(h, "dsgb10", "bin"))
        self.env = dict(os.environ, HOME=self.home[0], USER="tester", FAKE_ROOT=self.root, PATH=fake + ":" + os.environ["PATH"])
        self.setup_sh = os.path.join(repo, "deploy", "setup.sh")

    def run_steps(self, *steps):
        p = subprocess.run(["bash", self.setup_sh, *steps], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def env_file(self, r, name):
        with open(os.path.join(self.home[r], "dsgb10", name)) as f:
            return dict(l.split("=", 1) for l in f.read().splitlines() if l and not l.startswith("#"))

    def test_rank_0s_media_env_holds_only_what_differs_per_spark(self):
        # pico.env holds the worker's image and the checkpoint on rank 0; a copy in media.env, read after it, would shadow an edit
        self.run_steps("settings")
        self.assertEqual(set(self.env_file(0, "media.env")), {"MEDIA_HOST", "MEDIA_ALLOW"})
        w = self.env_file(1, "media.env")
        self.assertEqual((w["MEDIA_HOST"], w["MEDIA_ALLOW"]), ("10.255.0.34", "10.255.0.33,10.255.1.33"))
        self.assertEqual(w["MEDIA_IMAGE"], self.env_file(0, "pico.env")["MEDIA_IMAGE"])

    def test_pico_env_offers_no_setting_that_media_env_overrides(self):
        # MEDIA_HOST and MEDIA_ALLOW live in each Spark's media.env, read after pico.env: offered in pico.env, an edit there does nothing
        self.run_steps("settings")
        text = open(os.path.join(self.home[0], "dsgb10", "pico.env")).read()
        for key in self.env_file(0, "media.env"):
            self.assertNotRegex(text, r"(?m)^#?\s*%s=" % key, "pico.env offers %s, which media.env sets" % key)

    def image_files(self, worker_text):
        vision = os.path.join(os.path.dirname(os.path.dirname(self.setup_sh)), "ds41f-4xgx10-switchless", "tools", "vision")
        for name, text in (("Dockerfile.media-worker", "FROM x\n"), ("media_worker.py", worker_text), ("video_frames.py", "v\n")):
            open(os.path.join(vision, name), "w").write(text)

    def test_the_worker_image_tag_follows_its_files(self):
        # the image's tag is made from its files: a machine that ran another release keeps that release's image under its own tag,
        # never re-pointed, and the same files give the same tag
        self.image_files("one\n")
        self.run_steps("settings")
        first = self.env_file(0, "pico.env")["MEDIA_IMAGE"]
        self.assertRegex(first, r"^pico-media:[0-9a-f]{12}$")
        self.run_steps("settings")
        self.assertEqual(self.env_file(0, "pico.env")["MEDIA_IMAGE"], first, "the same files: the same tag")
        self.image_files("two\n")
        self.run_steps("settings")
        self.assertNotEqual(self.env_file(0, "pico.env")["MEDIA_IMAGE"], first, "a changed worker: another tag")
        self.assertEqual(self.env_file(1, "media.env")["MEDIA_IMAGE"], self.env_file(0, "pico.env")["MEDIA_IMAGE"])

    def test_a_changed_image_in_pico_env_reaches_every_worker_with_the_media_step(self):
        self.run_steps("settings")
        env = os.path.join(self.home[0], "dsgb10", "pico.env")
        text = open(env).read()
        open(env, "w").write(re.sub(r"^MEDIA_IMAGE=.*$", "MEDIA_IMAGE=pico-media:next", text, flags=re.M))
        self.run_steps("media")
        for r in (1, 2, 3):
            self.assertEqual(self.env_file(r, "media.env")["MEDIA_IMAGE"], "pico-media:next", "Spark %d" % r)

    def test_install_gives_every_worker_the_helper_at_the_engines_socket(self):
        self.run_steps("install")
        for r in (1, 2, 3):
            h = self.home[r]
            for f in ("dsgb10/bin/pico_memlimit.py", ".config/systemd/user/pico-memlimit.service", ".config/systemd/user/pico-media.service",
                      "dsgb10/media-model/inference/config.json"):
                self.assertTrue(os.path.exists(os.path.join(h, f)), "Spark %d has no %s" % (r, f))
            c = json.load(open(os.path.join(h, "dsgb10", "pico-memlimit.json")))
            self.assertEqual(c["socket"], os.path.join(h, ENGINE_SOCKET), "Spark %d's helper is not where its engine looks" % r)
            self.assertIsNone(c["front"])

    def test_a_checkpoint_downloaded_into_dsgb10_model_stays_the_model(self):
        # setup.md's download puts the checkpoint in ~/dsgb10/model itself (hf download --local-dir ~/dsgb10/model): with CHECKPOINT
        # naming that folder, the install leaves it the model, with no link made inside it
        model = os.path.join(self.home[0], "dsgb10", "model")
        shutil.copytree(self.ckpt, model)
        conf = os.path.join(os.path.dirname(self.setup_sh), "setup.conf")
        text = open(conf).read()
        open(conf, "w").write(re.sub(r"(?m)^CHECKPOINT=.*$", "CHECKPOINT=" + model, text))
        self.run_steps("install")
        self.assertTrue(os.path.isdir(model) and not os.path.islink(model), "~/dsgb10/model is no longer the folder")
        self.assertEqual(sorted(os.listdir(model)), sorted(os.listdir(self.ckpt)), "a link was made inside the checkpoint's folder")

    def test_a_model_folder_that_is_not_the_checkpoint_stops_the_install(self):
        # a real ~/dsgb10/model that is another folder than setup.conf's CHECKPOINT: the install says so and changes nothing there
        model = os.path.join(self.home[0], "dsgb10", "model")
        os.makedirs(model)
        p = subprocess.run(["bash", self.setup_sh, "install"], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("dsgb10/model", p.stdout + p.stderr)
        self.assertEqual(os.listdir(model), [], "a link was made inside the other folder")

    def ring_conf(self):
        """setup.conf of a cabled ring: hostnames and LAN addresses only (the ssh stand-in's homes are named by the address)."""
        conf = os.path.join(os.path.dirname(self.setup_sh), "setup.conf")
        with open(conf, "w") as f:
            f.write("CHECKPOINT=%s\nCABLING=ring\nRING_NET=10.20\n" % self.ckpt)
            for r in range(4):
                f.write('SPARK%d="spark%d 192.0.2.%d"\n' % (r, r, r))
            f.write("NETWORK=no\nGPU_CLOCK=2200\nEXTRA_LISTEN=\n")
        for r in (1, 2, 3):
            self.home[r] = os.path.join(self.root, "192.0.2.%d" % r)
            os.makedirs(os.path.join(self.home[r], "dsgb10", "bin"))

    def test_a_ring_gets_its_addresses_and_no_direct_mode(self):
        # every cable's two ends share a subnet per rail, port 0 of a Spark on port 1 of the next, and each address is used once
        self.ring_conf()
        self.run_steps("install", "settings")
        fleet = self.env_file(0, "fleet.conf")
        self.assertEqual([fleet[k] for k in ("NEXT_DEV0", "NEXT_DEV1", "PREV_DEV0", "PREV_DEV1")], ["mlx5_0", "mlx5_2", "mlx5_1", "mlx5_3"])
        used = []
        for r in range(4):
            for d in (0, 1):
                near, far = fleet["RANK%d_NEXT_IP%d" % (r, d)], fleet["RANK%d_PREV_IP%d" % ((r + 1) % 4, d)]
                self.assertEqual(near.rsplit(".", 1)[0], far.rsplit(".", 1)[0], "the cable from Spark %d, rail %d" % (r, d))
                used += [near, far]
        self.assertEqual(len(set(used)), 16, used)
        self.assertEqual(len({a.rsplit(".", 1)[0] for a in used}), 8, "a subnet a cable and rail")
        self.assertNotIn("<", "".join(fleet.values()))
        self.assertEqual([fleet["RANK%d_STATS_IP" % r] for r in range(4)], ["192.0.2.%d" % r for r in range(4)], "where pico.env looks for them")
        env = self.env_file(0, "pico.env")
        self.assertIn("--setenv DSGB10_RING_DIRECT=0 ", env["ENGINE_ARGS"])
        self.assertIn("192.0.2.2:9760", env["FRONT_ARGS"], "Spark 2 shares no cable with rank 0: its LAN address")
        self.assertNotIn("10.20.", env["FRONT_ARGS"])
        w = self.env_file(2, "media.env")
        self.assertEqual((w["MEDIA_HOST"], w["MEDIA_ALLOW"]), ("192.0.2.2", "192.0.2.0,192.0.2.0"))

    def test_a_switch_keeps_the_served_direct_mode(self):
        self.run_steps("settings")
        self.assertNotIn("DSGB10_RING_DIRECT", self.env_file(0, "pico.env")["ENGINE_ARGS"])

    def test_a_ring_refuses_rail_addresses_and_an_unknown_cabling_stops(self):
        conf = os.path.join(os.path.dirname(self.setup_sh), "setup.conf")
        text = open(conf).read()
        for line, want in (("CABLING=ring", "needs two values on a ring"), ("CABLING=mesh", "must be switch or ring")):
            with open(conf, "w") as f:
                f.write(text + line + "\n")
            p = subprocess.run(["bash", self.setup_sh, "settings"], env=self.env, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(want, p.stdout + p.stderr)

    def test_a_rings_network_is_checked_over_every_cable_and_no_further(self):
        # the four Sparks' files as the ring templates make them: in place; each Spark pings its two neighbours' ends, never the opposite Spark
        self.ring_conf()
        shutil.copytree(os.path.join(REPO, "network"), os.path.join(self.root, "repo", "network"))
        ping = os.path.join(self.root, "fakebin", "ping")
        with open(ping, "w") as f:
            f.write("#!/bin/bash\necho \"$(basename \"$HOME\") ${@: -1}\" >> \"$FAKE_ROOT/ping.log\"\n")
        os.chmod(ping, 0o755)
        source = open(self.setup_sh).read()
        fn = source[source.index("# Spark r's address on its cable"):source.index("# ---- main ---")]
        script = "set -euo pipefail\nREPO=%s\n%s\nload_config\nfor r in 0 1 2 3; do rail_plan $r > \"$FAKE_ROOT/plan$r\"; peer_addresses $r > \"$FAKE_ROOT/peers$r\"; done\npfc_unit\n" % (
            os.path.join(self.root, "repo"), 'say() { echo "$*"; }; die() { echo "STOPPED: $*" >&2; exit 1; }\n' + fn)
        p = subprocess.run(["bash", "-c", script], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("roce-pfc-ring.service", p.stdout)
        ends = {}
        for r in range(4):
            plan = open(os.path.join(self.root, "plan%d" % r)).read()
            self.assertEqual(len(re.findall(r"mtu: 9000", plan)), 4)
            for a in re.findall(r"addresses: \[([0-9.]+)/24\]", plan):
                ends[a] = r
        self.assertEqual(len(ends), 16)
        for r in range(4):
            peers = open(os.path.join(self.root, "peers%d" % r)).read().split()
            self.assertEqual(len(set(peers)), 4)
            self.assertEqual({ends[a] for a in peers}, {(r + 1) % 4, (r + 3) % 4}, "Spark %d" % r)

    def test_the_workers_files_go_by_cable_where_there_is_one(self):
        # on a ring, Sparks 1 and 3 get one run of the RDMA copy each, with their own files only, and Spark 2 goes over the LAN; on a switch there is one run for all
        for cabling in ("ring", "switch"):
            log = os.path.join(self.root, "copies-" + cabling)
            stub = ('say() { :; }\nCABLING=%s LAN=(l0 l1 l2 l3) RAIL_A=(a0 a1 a2 a3) RAIL_B=(b0 b1 b2 b3) CUT=/cut REPO=%s\n'
                    'rsync() { { echo "rsync ${@: -1}"; cat; } >> "%s"; }\n' % (cabling, self.root, log))
            xfer = os.path.join(self.root, "deploy", "fabric-xfer")
            os.makedirs(xfer, exist_ok=True)
            with open(os.path.join(xfer, "fabric-xfer.sh"), "w") as f:
                f.write('#!/bin/bash\n{ echo "xfer $3 $4"; cat; } >> "%s"\n' % log)
            os.chmod(os.path.join(xfer, "fabric-xfer.sh"), 0o755)
            source = open(self.setup_sh).read()
            fn = source[source.index("send_files() {"):source.index("send_to_workers() {")]
            p = subprocess.run(["bash", "-c", "set -euo pipefail\n" + stub + fn + "printf '1\\tone\\n2\\ttwo\\n3\\tthree\\nall\\n' | send_files t /dev/null 1 2 3"],
                               env=self.env, capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            got = open(log).read()
            if cabling == "ring":
                self.assertEqual(got, "xfer l1 a1,b1\none\nall\nrsync l2:dsgb10/\ntwo\nall\nxfer l3 a3,b3\nthree\nall\n")
            else:
                self.assertEqual(got, "xfer l1,l2,l3 a1,b1;a2,b2;a3,b3\n1\tone\n2\ttwo\n3\tthree\nall\n")

    def test_a_network_equal_but_for_its_comments_is_in_place(self):
        # each Spark's netplan file and flow-control unit as the repository makes them, their comment lines changed (a release that
        # reworded them): the setup takes the network as in place and installs nothing (before this, every Spark read "missing")
        shutil.copytree(os.path.join(REPO, "network"), os.path.join(self.root, "repo", "network"))
        unit = open(os.path.join(REPO, "network", "roce-pfc.service")).read()
        template = open(os.path.join(REPO, "network", "51-cx7-roce-static.yaml")).read()
        for r in range(4):
            etc = os.path.join(self.home[r], "etc")
            os.makedirs(os.path.join(etc, "netplan"))
            os.makedirs(os.path.join(etc, "systemd", "system"))
            plan = template.replace("10.255.0.N/", "10.255.0.%d/" % (33 + r)).replace("10.255.1.N/", "10.255.1.%d/" % (33 + r))
            open(os.path.join(etc, "netplan", "51-cx7-roce-static.yaml"), "w").write("# an older comment\n" + plan)
            open(os.path.join(etc, "systemd", "system", "roce-pfc.service"), "w").write(
                "# the release before reworded this\n# and this\n" + "\n".join(l for l in unit.splitlines() if not l.lstrip().startswith("#")) + "\n")
        env = dict(self.env, SETUP_ETC="$HOME/etc")
        p = subprocess.run(["bash", self.setup_sh, "network"], env=env, capture_output=True, text=True, timeout=120)
        out = p.stdout + p.stderr
        self.assertNotIn("is missing", out, out)
        self.assertIn("the rails' setup is in place on all four Sparks", out, out)

    def build_jobs(self, conf_line=None, engine_active=False):
        """setup.sh build on the stand-in rank 0 (cmake, cargo and make stand-ins log their arguments): the -j of each build."""
        os.makedirs(os.path.join(self.root, "repo", "ds41f-4xgx10-switchless", "frontend"), exist_ok=True)
        xfer = os.path.join(self.root, "repo", "deploy", "fabric-xfer")
        os.makedirs(xfer, exist_ok=True)
        with open(os.path.join(xfer, "fabric-xfer"), "w") as f:
            f.write("#!/bin/bash\nexit 0\n")
        os.chmod(os.path.join(xfer, "fabric-xfer"), 0o755)
        if conf_line:
            open(os.path.join(os.path.dirname(self.setup_sh), "setup.conf"), "a").write(conf_line + "\n")
        open(os.path.join(self.root, "active"), "w").write("pico-engine\n" if engine_active else "")
        if os.path.exists(os.path.join(self.root, "build.log")):
            os.remove(os.path.join(self.root, "build.log"))
        self.run_steps("build")
        log = open(os.path.join(self.root, "build.log")).read()
        return re.findall(r"^cmake --build \S+ -j(\d+)", log, re.M), re.findall(r"^cargo build --release -j(\d+)", log, re.M)

    def test_the_build_takes_every_core_with_the_engine_stopped(self):
        n = str(os.cpu_count())
        self.assertEqual(self.build_jobs(), ([n], [n]), "the engine's and the front-end's builds with every core (nproc %s)" % n)

    def test_setup_refuses_while_the_engine_or_the_front_end_runs_and_changes_nothing(self):
        # setup replaces the binaries and starts the services: beside a running engine it would end with the old one serving
        for unit in ("pico-engine", "pico-front"):
            open(os.path.join(self.root, "active"), "w").write(unit + "\n")
            for f in ("build.log", "systemctl.log"):
                if os.path.exists(os.path.join(self.root, f)):
                    os.remove(os.path.join(self.root, f))
            p = subprocess.run(["bash", self.setup_sh, "build", "install", "units", "start"], env=self.env,
                               capture_output=True, text=True, timeout=120)
            out = p.stdout + p.stderr
            self.assertNotEqual(p.returncode, 0, unit + " running: setup ran on\n" + out)
            self.assertIn("systemctl --user stop pico-front pico-engine", out, unit)
            self.assertIn(unit, out)
            self.assertFalse(os.path.exists(os.path.join(self.root, "build.log")), unit + ": a build ran")
            calls = open(os.path.join(self.root, "systemctl.log")).read().splitlines()
            self.assertTrue(all(" is-active " in c for c in calls), unit + ": systemctl did more than ask\n" + "\n".join(calls))

    def test_start_restarts_a_running_worker_and_helper_on_every_spark_before_the_engine(self):
        # an upgrade over a running install: setup has refused a running engine, so restarting the workers ends no request,
        # and a running old worker must not survive setup (systemctl start leaves a running unit as it is)
        open(os.path.join(self.root, "active"), "w").write("pico-media\npico-memlimit\n")
        subprocess.run(["bash", self.setup_sh, "start"], env=self.env, capture_output=True, text=True, timeout=120)
        calls = open(os.path.join(self.root, "systemctl.log")).read().splitlines()
        engine = [i for i, c in enumerate(calls) if c.endswith("start pico-engine")]
        self.assertTrue(engine, "the engine was not started\n" + "\n".join(calls))
        for r in range(4):
            want = "%s --user restart pico-media pico-memlimit" % self.home[r]
            self.assertIn(want, calls, "Spark %d's worker and helper not restarted\n" % r + "\n".join(calls))
            self.assertLess(calls.index(want), engine[0], "Spark %d restarted after the engine's start" % r)

    def test_build_jobs_in_setup_conf_is_taken(self):
        self.assertEqual(self.build_jobs(conf_line="BUILD_JOBS=7"), (["7"], ["7"]))

    def test_units_enable_the_worker_and_the_helper_on_every_spark(self):
        self.run_steps("units")
        log = open(os.path.join(self.root, "systemctl.log")).read().splitlines()
        for r in range(4):
            self.assertIn("%s --user enable pico-media pico-memlimit" % self.home[r], log, "Spark %d" % r)
        self.assertIn("%s --user enable pico-engine pico-front" % self.home[0], log)


    def stand_in_checkpoint(self):
        """The checkpoint folder gets an index file; returns its sha256, which the run is told is the pin."""
        index = os.path.join(self.ckpt, "model.safetensors.index.json")
        with open(index, "w") as f:
            f.write('{"metadata": {"total_size": 1}, "weight_map": {}}')
        os.utime(index, (1765000000, 1765000000))
        self.env["SETUP_INDEX_SHA256"] = hashlib.sha256(open(index, "rb").read()).hexdigest()
        return self.env["SETUP_INDEX_SHA256"]

    def stand_in_rank_files(self, r, marker, source=None, created="2026-12-15T01:02:03Z"):
        """Spark r's weight file (a header only: what setup reads of it) and its marker (None: no marker)."""
        d = os.path.join(self.home[r], "dsgb10", "weights")
        os.makedirs(d, exist_ok=True)
        hdr = struct.pack("<8sIIIIII QQQQ II 64s256s32s", b"DSGB10W\0", 1, 4096, r, 4, 0, 512, 0, 0, 0, 0, 4096, 0, b"model",
                          (source or self.ckpt).encode(), created.encode())
        with open(os.path.join(d, "rank%d.dsw" % r), "wb") as f:
            f.write(hdr.ljust(4096, b"\0"))
        if marker is not None:
            with open(os.path.join(d, ".complete-rank%d" % r), "w") as f:
                f.write(marker)

    def weights_run(self):
        p = subprocess.run(["bash", self.setup_sh, "weights"], env=self.env, capture_output=True, text=True, timeout=120)
        return p, p.stdout + p.stderr

    def snapshot(self):
        """Every rank's weight file and marker, byte for byte."""
        out = {}
        for r in range(4):
            d = os.path.join(self.home[r], "dsgb10", "weights")
            for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                out[(r, n)] = open(os.path.join(d, n), "rb").read()
        return out

    def test_files_marked_with_this_checkpoint_are_kept(self):
        ident = self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "index %s\n" % ident)
        before = self.snapshot()
        p, out = self.weights_run()
        self.assertEqual(p.returncode, 0, out)
        self.assertEqual(out.count("cut from this checkpoint: kept"), 4, out)
        self.assertEqual(self.snapshot(), before)

    def test_files_marked_with_another_checkpoint_are_refused_and_left_as_they_are(self):
        ident = self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "index %s\n" % (ident if r != 2 else "0" * 64))
        before = self.snapshot()
        p, out = self.weights_run()
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("Spark 2", out)
        self.assertIn("cut from another checkpoint", out)
        self.assertIn("Changing the checkpoint", out)
        self.assertEqual(self.snapshot(), before, "a file or marker was changed")

    def test_an_old_marker_is_adopted_only_for_a_file_cut_from_this_checkpoint_after_its_last_file(self):
        ident = self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "")
        p, out = self.weights_run()
        self.assertEqual(p.returncode, 0, out)
        self.assertEqual(out.count("recorded, kept"), 4, out)
        for r in range(4):
            self.assertEqual(open(os.path.join(self.home[r], "dsgb10", "weights", ".complete-rank%d" % r)).read(), "index %s\n" % ident)

    def test_an_old_marker_on_a_file_cut_from_another_folder_is_refused(self):
        self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "", source="/home/x/models/DeepSeek-V4.1-Flash-1017")
        before = self.snapshot()
        p, out = self.weights_run()
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("no record of its checkpoint", out)
        self.assertEqual(self.snapshot(), before)

    def test_an_old_marker_on_a_file_older_than_the_checkpoints_files_is_refused(self):
        self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "", created="2025-11-01T00:00:00Z")
        p, out = self.weights_run()
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("cut from another checkpoint", out)


    def check_run(self, free_gib):
        """The check step with `free_gib` GiB free on every Spark (a stand-in df); its output."""
        df = os.path.join(self.root, "fakebin", "df")
        with open(df, "w") as f:
            f.write("#!/bin/bash\necho Avail; echo %d\n" % (free_gib << 20))
        os.chmod(df, 0o755)
        p = subprocess.run(["bash", self.setup_sh, "check"], env=self.env, capture_output=True, text=True, timeout=120)
        return p.stdout + p.stderr

    def test_the_check_names_files_of_another_checkpoint_before_anything_is_changed(self):
        ident = self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "index %s\n" % (ident if r != 2 else "0" * 64))
        out = self.check_run(900)
        self.assertIn("Spark 2 (", out)
        self.assertIn("cut from another checkpoint", out)
        self.assertIn("Changing the checkpoint", out)
        self.assertEqual(out.count("cut from another checkpoint"), 1, "a Spark with this checkpoint's files was named too: " + out)

    def test_an_upgrade_that_keeps_the_weights_needs_little_space(self):
        ident = self.stand_in_checkpoint()
        for r in range(4):
            self.stand_in_rank_files(r, "index %s\n" % ident)
        self.assertNotIn("GiB needed", self.check_run(32))
        self.assertEqual(self.check_run(5).count("only 5 GiB free"), 4, "an upgrade needs some space too")

    def test_a_first_install_needs_the_room_for_the_cut_and_names_the_ssd_cache(self):
        self.stand_in_checkpoint()
        spill = os.path.join(self.home[1], "dsgb10", "spill")
        os.makedirs(spill)
        with open(os.path.join(spill, "rank1.service.spill"), "wb") as f:
            f.truncate(3 << 30)
        out = self.check_run(120)
        self.assertIn("550 GiB needed", out)
        self.assertEqual(out.count("150 GiB needed"), 3, out)
        line = next(x for x in out.splitlines() if "Spark 1" in x and "GiB needed" in x)
        self.assertIn("dsgb10/spill", line, "the engine's SSD cache is what may be deleted")
        self.assertIn("3 GiB", line)
        self.assertFalse(any("dsgb10/spill" in x for x in out.splitlines() if "Spark 2" in x), out)

    def test_a_checkpoint_that_is_not_the_one_this_release_serves_is_refused(self):
        self.stand_in_checkpoint()
        del self.env["SETUP_INDEX_SHA256"]
        p, out = self.weights_run()
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("not the checkpoint this release serves", out)
        self.assertIn("DeepSeek-V4.1-Flash-1214", out)


class InstallTests(unittest.TestCase):
    def install(self):
        """pico-ctl.sh install run against a fake source tree, in a temporary HOME, with a systemctl that does nothing."""
        home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, home, True)
        src = os.path.join(home, "src")
        for p in ("engine/build/server/dsgb10_rank", "frontend/target/release/dsfront", "engine/server/fleet.sh",
                  "engine/server/tools/evict_cache.py", "tools/stack4/cfmlp_cml.bin", "tools/gpu-clock", "tools/wait-addr"):
            os.makedirs(os.path.dirname(os.path.join(src, p)), exist_ok=True)
            open(os.path.join(src, p), "w").write("x")
        os.makedirs(os.path.join(home, "dsgb10", "bin"))
        open(os.path.join(home, "dsgb10", "bin", "fleet.conf"), "w").write("x")
        fake = os.path.join(home, "fakebin")
        os.makedirs(fake)
        with open(os.path.join(fake, "systemctl"), "w") as f:
            f.write("#!/bin/sh\nexit 0\n")
        os.chmod(os.path.join(fake, "systemctl"), 0o755)
        # USER's home is not /home/USER here: the engine finds the helper at ~/dsgb10/run/pico-memlimit.sock, ~ being $HOME
        env = dict(os.environ, HOME=home, USER="tester", PATH=fake + ":" + os.environ["PATH"])
        p = subprocess.run(["bash", os.path.join(HERE, "pico-ctl.sh"), "install", src], env=env, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return home

    def test_install_puts_the_helper_and_its_unit_in_place(self):
        home = self.install()
        unit = os.path.join(home, ".config/systemd/user/pico-memlimit.service")
        self.assertTrue(os.path.exists(unit), "no pico-memlimit.service installed")
        script = re.search(r"^ExecStart=\S+ (\S+) (\S+)", open(unit).read(), re.M)
        self.assertIsNotNone(script, "the unit names no script and config")
        path = script.group(1).replace("%h", home)
        self.assertTrue(os.path.exists(path), "the unit's script %s is not installed" % path)
        cfg = script.group(2).replace("%h", home)
        self.assertTrue(os.path.exists(cfg), "the unit's config %s is not installed" % cfg)
        c = json.load(open(cfg))
        self.assertNotIn("<user>", json.dumps(c), "a placeholder left in the config")
        self.assertIsNotNone(c.get("front"), "rank 0's config names dsfront's unit")
        self.assertEqual(c["socket"], os.path.join(home, ENGINE_SOCKET), "the helper listens where the engine's served default looks")

    def test_install_puts_the_media_worker_unit_in_place(self):
        home = self.install()
        self.assertTrue(os.path.exists(os.path.join(home, ".config/systemd/user/pico-media.service")))


class AgreeTests(unittest.TestCase):
    def test_the_example_lists_a_media_worker_on_every_spark(self):
        front = next(l for l in read("deploy/pico.env.example").splitlines() if l.startswith("FRONT_ARGS="))
        addrs = re.search(r"--media-addr (\S+)", front).group(1).split(",")
        self.assertEqual(len(addrs), 4, "FRONT_ARGS' --media-addr names %d workers, not one a Spark: %s" % (len(addrs), addrs))

    def test_no_document_promises_a_429_the_front_end_never_sends(self):
        # over --front-mib the front-end drops idle sessions; it refuses no request for it (no 429 in frontend/src)
        for doc in ("README.md", "docs/vision.md", "docs/media.md", "docs/operations.md"):
            text = read(doc)
            self.assertFalse(re.search(r"429[^.\n|]*(Retry-After|--front-mib)|(--front-mib|memory line)[^.|]*429", text),
                             "%s promises a 429 for the front-end's memory" % doc)

    def test_no_page_describes_the_old_work_area(self):
        for doc in ("docs/vision.md", "docs/media.md", "docs/store.md"):
            text = read(doc)
            for old in ("One image at a time", "two groups (356 MiB)", "taken once at start", "never while the engine runs",
                        "two groups of the store, 356 MiB", "128 chunks (356 MiB), from the start on"):
                self.assertNotIn(old, text, "%s still says: %s" % (doc, old))

    def test_no_document_names_a_flag_the_front_end_no_longer_has(self):
        for doc in ("README.md", "docs/vision.md", "docs/media.md", "docs/operations.md", "docs/store.md"):
            self.assertFalse("--front-image-mib" in read(doc), "%s names --front-image-mib" % doc)

    def test_the_pinned_edit_is_the_file_in_the_repository_and_the_docs_name_it(self):
        pin = re.search(r"(?m)^ABLIT_SHA256=([0-9a-f]{64})$", read("deploy/setup.sh")).group(1)
        with open(os.path.join(REPO, "ds41f-4xgx10-switchless", "tools", "ablit", "ablit.bin"), "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), pin)
        self.assertEqual(pin, "79e433efc9a37eec99777a89493c1dd915a6cd1bb45e1974f0d0217946eb6361")
        for doc in ("docs/setup.md", "docs/ablit.md"):
            self.assertIn(pin, read(doc), "%s does not give the file's sha256" % doc)

    def test_the_example_and_the_pages_name_the_checkpoint_this_release_serves(self):
        rev = "1589ebaad349c28fa53ee02584ff0b48c1728522"
        index = re.search(r"(?m)^INDEX_SHA256=\$\{SETUP_INDEX_SHA256:-([0-9a-f]{64})\}$", read("deploy/setup.sh")).group(1)
        self.assertEqual(index, "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e")
        example = read("deploy/setup.conf.example")
        self.assertIn("DeepSeek-V4.1-Flash-1214 --revision " + rev, example)
        self.assertIn("models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/" + rev, example)
        self.assertNotIn("1017", example)
        for doc in ("docs/setup.md", "docs/layout.md"):
            self.assertIn(rev, read(doc), "%s does not name the revision" % doc)
        self.assertIn(index, read("docs/setup.md"), "setup.md does not give the index's sha256")

    def test_the_served_name_is_the_same_in_the_front_end_and_the_pages(self):
        name = re.search(r'pub const MODEL_NAME: &str = "([^"]+)"', read("ds41f-4xgx10-switchless/frontend/src/served.rs")).group(1)
        self.assertEqual(name, "deepseek-v4.1-flash-1214")
        self.assertIn("`%s`" % name, read("docs/options.md"))
        self.assertIn('"model":"%s"' % name, read("docs/setup.md"))
        self.assertIn("deepseek-v4.1-flash-1214", re.search(r"(?m)^MODEL=.*$", read("tools/bench/readme-bench.sh")).group(0))


if __name__ == "__main__":
    unittest.main()
