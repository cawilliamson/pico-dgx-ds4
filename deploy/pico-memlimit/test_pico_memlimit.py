"""Host tests of pico-memlimit, the memory lend's fixed-form helper: a fake Docker Engine API on a unix socket,
a fake cgroup directory and a fake systemctl stand in for the real ones (nothing here touches docker, systemd or a real cgroup).

    python3 -m unittest test_pico_memlimit -v
"""
import http.server
import json
import os
import socket
import socketserver
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pico_memlimit as pm  # noqa: E402

MiB = 1 << 20
PAGE = os.sysconf("SC_PAGE_SIZE")


class UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def fake_docker(test, cg, hang=False, ids=None):
    """A Docker Engine API stand-in: GET /containers/<name or id>/json (running, its pid this process), POST .../update (writes
    memory.max in the fake cgroup). `hang`: accepts and never answers. `ids`: the container's id at each GET in turn (the last one
    stays: a container restarted between two GETs)."""
    path = os.path.join(tempfile.mkdtemp(), "docker.sock")
    seen = []
    gets = [0]

    class H(http.server.BaseHTTPRequestHandler):
        def address_string(self):
            return "unix"

        def do_GET(self):
            if hang:
                time.sleep(30)
            cid = "abcdef123456789" if not ids else ids[min(gets[0], len(ids) - 1)]
            gets[0] += 1
            body = json.dumps({"Id": cid, "State": {"Running": True, "Pid": os.getpid()},
                               "HostConfig": {"Memory": int(open(cg + "/memory.max").read().strip() or 0)}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            b = json.loads(self.rfile.read(n))
            seen.append((self.path, b))
            open(cg + "/memory.max", "w").write(str(b["Memory"]))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass
    srv = UnixHTTPServer(path, H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    test.addCleanup(srv.shutdown)
    return path, seen


def fake_cgroup(anon, shmem, mx):
    d = tempfile.mkdtemp()
    open(d + "/memory.stat", "w").write("anon %d\nfile 999999999\nshmem %d\n" % (anon, shmem))
    open(d + "/memory.max", "w").write(str(mx))
    return d


class HelperTests(unittest.TestCase):
    def helper(self, cg, docker, front=False, timeout=2.0):
        cfg = {"socket": "/dev/null", "docker_socket": docker, "timeout_s": timeout, "cgroup_of_pid": cg,
               "worker": {"container": "pico-media", "min": 128 * MiB, "max": 8192 * MiB}, "front": None}
        if front:
            # a stand-in systemctl: set-property writes the unit's memory.high in a fake cgroup tree, show reads it back
            root = tempfile.mkdtemp()
            os.makedirs(root + "/user.slice/pico-front.service")
            high = root + "/user.slice/pico-front.service/memory.high"
            open(high, "w").write("max")
            open(root + "/user.slice/pico-front.service/memory.current", "w").write("%d\n" % (913 * MiB))
            open(root + "/user.slice/pico-front.service/memory.stat", "w").write("anon %d\nfile 999999999\nshmem %d\n" % (700 * MiB, 12 * MiB))
            script = os.path.join(tempfile.mkdtemp(), "systemctl")
            open(script, "w").write("#!/bin/sh\n"
                                    "if [ \"$2\" = set-property ]; then echo \"${5#MemoryHigh=}\" > %s; exit 0; fi\n"
                                    "if [ \"$4\" = MemoryHigh ]; then cat %s; exit 0; fi\n"
                                    "if [ \"$4\" = ControlGroup ]; then echo /user.slice/pico-front.service; exit 0; fi\n" % (high, high))
            os.chmod(script, 0o755)
            cfg["systemctl"] = script
            cfg["cgroup_root"] = root
            cfg["front"] = {"unit": "pico-front.service", "min": 840 * MiB, "max": 2048 * MiB}
        return pm.Helper(cfg)

    def test_only_its_fixed_forms(self):
        h = self.helper(fake_cgroup(0, 0, 128 * MiB), "/nonexistent")
        for line in ("set worker -5", "set worker 1e9", "set engine 1000", "read now", "set worker 1000 1000",
                     "rm -rf /", "set worker " + "9" * 20, ""):
            self.assertEqual(h.handle(line), "err refused", line)

    def test_a_value_outside_its_range_is_refused(self):
        cg = fake_cgroup(0, 0, 128 * MiB)
        docker, seen = fake_docker(self, cg)
        h = self.helper(cg, docker)
        self.assertTrue(h.handle("set worker %d" % (64 * MiB)).startswith("err out of range"))
        self.assertTrue(h.handle("set worker %d" % (9000 * MiB)).startswith("err out of range"))
        self.assertEqual(seen, [], "nothing reached docker")

    def test_a_worker_limit_below_anon_and_shmem_is_refused(self):
        # tmpfs (shmem) and anon cannot be reclaimed with no swap: a lower below them would make the kernel kill the worker
        cg = fake_cgroup(400 * MiB, 200 * MiB, 1024 * MiB)
        docker, seen = fake_docker(self, cg)
        h = self.helper(cg, docker)
        self.assertTrue(h.handle("set worker %d" % (512 * MiB)).startswith("err below usage"))
        self.assertEqual(seen, [])
        self.assertTrue(h.handle("set worker %d" % (600 * MiB)).startswith("ok"), "page cache (file) is not counted")

    def test_a_set_updates_memory_and_swap_together_and_reads_back(self):
        cg = fake_cgroup(10 * MiB, 0, 128 * MiB)
        docker, seen = fake_docker(self, cg)
        h = self.helper(cg, docker)
        b = 1024 * MiB
        self.assertEqual(h.handle("set worker %d" % b), "ok worker %d" % b)
        self.assertEqual(seen, [("/containers/abcdef123456789/update", {"Memory": b, "MemorySwap": b})], "by the id of the container checked")
        r = h.handle("read")
        self.assertIn("worker_max=%d" % b, r)
        self.assertIn("worker_anon_shmem=%d" % (10 * MiB), r)
        self.assertIn("worker_id=abcdef123456", r)

    def test_the_worker_cgroup_is_read_under_cgroup_root(self):
        # the worker's cgroup path is its /proc/<pid>/cgroup line under the configured cgroup_root, as the front's is
        line = next(l for l in open("/proc/self/cgroup") if l.startswith("0::"))
        root = tempfile.mkdtemp()
        cg = root + line[3:].strip()
        os.makedirs(cg, exist_ok=True)
        open(cg + "/memory.stat", "w").write("anon 0\nshmem 0\n")
        open(cg + "/memory.max", "w").write(str(123 * MiB))
        docker, _ = fake_docker(self, cg)
        cfg = {"socket": "/dev/null", "docker_socket": docker, "timeout_s": 2.0, "cgroup_of_pid": None, "cgroup_root": root,
               "worker": {"container": "pico-media", "min": 128 * MiB, "max": 8192 * MiB}, "front": None}
        r = pm.Helper(cfg).handle("read")
        self.assertIn("worker_max=%d" % (123 * MiB), r)

    def test_a_container_restarted_during_a_set_is_not_taken_for_the_one_checked(self):
        # the limit goes to the container that was checked (by its id), and a read-back that finds another container fails the set
        cg = fake_cgroup(10 * MiB, 0, 128 * MiB)
        docker, seen = fake_docker(self, cg, ids=["aaaaaaaaaaaa1111", "bbbbbbbbbbbb2222"])
        h = self.helper(cg, docker)
        r = h.handle("set worker %d" % (1024 * MiB))
        self.assertTrue(r.startswith("err") and "restarted" in r, r)
        self.assertEqual([p for p, _ in seen], ["/containers/aaaaaaaaaaaa1111/update"], "the update named the container checked")

    def test_a_hung_docker_fails_within_the_timeout(self):
        cg = fake_cgroup(0, 0, 128 * MiB)
        docker, _ = fake_docker(self, cg, hang=True)
        h = self.helper(cg, docker, timeout=0.5)
        t0 = time.monotonic()
        self.assertEqual(h.handle("set worker %d" % (256 * MiB)), "err timeout")
        self.assertLess(time.monotonic() - t0, 1.5)

    def test_the_front_gets_memory_high_never_memory_max(self):
        cg = fake_cgroup(0, 0, 128 * MiB)
        h = self.helper(cg, "/nonexistent", front=True)
        b = 1024 * MiB
        self.assertEqual(h.handle("set front %d" % b), "ok front %d" % b)
        self.assertTrue(h.handle("set front %d" % (100 * MiB)).startswith("err out of range"))

    def test_the_read_says_the_fronts_current_usage(self):
        h = self.helper(fake_cgroup(0, 0, 128 * MiB), "/nonexistent", front=True)
        h.worker = None
        r = h.handle("read")
        self.assertTrue(r.startswith("ok "), r)
        self.assertIn("front_current=%d" % (913 * MiB), r.split(), r)
        self.assertIn("front_anon_shmem=%d" % (712 * MiB), r.split(), r)

    def test_the_fronts_usage_fields_are_absent_when_its_cgroup_cannot_be_read(self):
        h = self.helper(fake_cgroup(0, 0, 128 * MiB), "/nonexistent", front=True)
        h.worker = None
        cg = h.cgroup_root + "/user.slice/pico-front.service"
        for f in ("memory.current", "memory.stat"):
            os.remove(os.path.join(cg, f))
        r = h.handle("read")
        self.assertTrue(r.startswith("ok "), r)
        self.assertFalse(any(t.startswith(("front_current=", "front_anon_shmem=")) for t in r.split()), r)
        self.assertIn("front_high=max", r.split(), r)

    def test_the_socket_answers_one_line(self):
        cg = fake_cgroup(0, 0, 128 * MiB)
        h = self.helper(cg, "/nonexistent")
        path = os.path.join(tempfile.mkdtemp(), "h.sock")
        t = threading.Thread(target=pm.serve, args=(h, path), daemon=True)
        t.start()
        for _ in range(50):
            if os.path.exists(path):
                break
            time.sleep(0.02)
        self.assertEqual(oct(os.stat(path).st_mode & 0o777), "0o600", "the socket is its user's only")
        c = socket.socket(socket.AF_UNIX)
        c.connect(path)
        c.sendall(b"rm -rf /\n")
        self.assertEqual(c.recv(100), b"err refused\n")


if __name__ == "__main__":
    unittest.main()
