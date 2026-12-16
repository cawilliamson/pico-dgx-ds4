#!/usr/bin/env python3
"""pico-memlimit: the memory lend's fixed-form helper (a set with its read-back takes about 10 ms; out-of-form requests, a lower
below what the worker holds and a hung call past the 2 s timeout are refused).

The only process that changes the media worker's container memory limit (through the Docker Engine API) and, on rank 0's Spark,
dsfront's MemoryHigh (through `systemctl --user set-property --runtime`). The engine asks it over a unix socket. It accepts
exactly these lines and nothing else:

    set worker <bytes>     the worker container's Memory and MemorySwap, both <bytes>
    set front <bytes>      MemoryHigh of the front-end's unit (only where the config names a front unit)
    read                   the read-back values, one line: ok worker_id=.. worker_limit=.. worker_max=..
                           worker_anon_shmem=.. [front_high=.. front_cg_high=.. [front_current=..]]
                           [front_anon_shmem=<its memory.stat anon + shmem>]]

and answers one line: "ok ..." or "err <reason>". The container's and the unit's names, the allowed ranges, the docker socket
and the timeout come from its config file at start, never from a request. Each request is bounded by the timeout (2 s by
default): a hung dockerd or systemd fails the request; it holds nothing else.

A worker limit below the container's anon + shmem (memory.stat: what the kernel cannot reclaim without swap, tmpfs included) is
refused, so a lower can never make the kernel kill the worker.

A set goes to the container it checked, by its id, and is read back: an "err" after the update (another container under the
name, or a read-back that differs) says the limit may have changed all the same; the engine asks again at its next tick. The helper
itself restores nothing when it stops: the engine brings every worker's limit to its idle line at its start and at its stop, and a
restarted container starts at its unit's idle line. The config's worker "min" is that idle line (134217728, --media-idle-mib 128).

Config (JSON):
  {"socket": "/path/helper.sock",
   "docker_socket": "/var/run/docker.sock",
   "timeout_s": 2.0,
   "worker": {"container": "pico-media", "min": <bytes>, "max": <bytes>} or null,
   "front": {"unit": "pico-front.service", "min": <bytes>, "max": <bytes>} or null (rank 0's Spark only; elsewhere a "set front" is answered
            "err no front here", which the engine reads as covered with no front limit). Rank 0's range: from the front's base, 840 MiB,
            to 840 MiB + 2 x the largest lease's F + E (the engine asks base + S: the open and waiting leases' F + E and one largest
            more; with --lease-max-mib 1434: 3,708 MiB): deploy/pico-memlimit.rank0.json.example,
   "systemctl": "systemctl" (the command; a test names a stand-in),
   "cgroup_of_pid": null (a test names a fixed cgroup directory; else /proc/<pid>/cgroup's),
   "cgroup_root": "/sys/fs/cgroup" (a test names its own)}

Usage: pico_memlimit.py CONFIG
"""
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import time

LINE_MAX = 64
REQ = re.compile(r"^(?:set (worker|front) ([0-9]{1,15})|read)$")
PAGE = os.sysconf("SC_PAGE_SIZE")


class Fail(Exception):
    pass


class UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.unix_path = path

    def connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self.unix_path)
        self.sock = s


class Helper:
    def __init__(self, cfg):
        self.cfg = cfg
        self.timeout = float(cfg.get("timeout_s", 2.0))
        self.docker_socket = cfg.get("docker_socket", "/var/run/docker.sock")
        self.worker = cfg.get("worker")
        self.front = cfg.get("front")
        self.systemctl_cmd = cfg.get("systemctl", "systemctl")
        self.fixed_cgroup = cfg.get("cgroup_of_pid")
        self.cgroup_root = cfg.get("cgroup_root", "/sys/fs/cgroup")
        self.env = dict(os.environ)
        rt = "/run/user/%d" % os.getuid()
        self.env.setdefault("XDG_RUNTIME_DIR", rt)
        self.env.setdefault("DBUS_SESSION_BUS_ADDRESS", "unix:path=%s/bus" % rt)

    # ---- the deadline of one request ----
    def left(self, deadline):
        t = deadline - time.monotonic()
        if t <= 0:
            raise Fail("timeout")
        return t

    # ---- docker ----
    def docker(self, method, path, body, deadline):
        c = UnixHTTP(self.docker_socket, self.left(deadline))
        try:
            data = json.dumps(body).encode() if body is not None else None
            hdr = {"Content-Type": "application/json"} if data is not None else {}
            c.request(method, path, body=data, headers=hdr)
            r = c.getresponse()
            raw = r.read()
            if r.status >= 300:
                raise Fail("docker %s %s: %d %s" % (method, path, r.status, raw[:200].decode("utf-8", "replace").strip()))
            return json.loads(raw) if raw else {}
        except socket.timeout:
            raise Fail("timeout")
        except OSError as e:
            raise Fail("docker unreachable: %s" % e.__class__.__name__)
        finally:
            c.close()

    def worker_info(self, deadline, ref=None):
        """The container's id, limits and usage: by its configured name, or by `ref` (an id, so a restart in between shows)."""
        name = ref or self.worker["container"]
        j = self.docker("GET", "/containers/%s/json" % name, None, deadline)
        pid = j.get("State", {}).get("Pid", 0)
        if not j.get("State", {}).get("Running") or pid <= 0:
            raise Fail("container %s is not running" % name)
        cg = self.fixed_cgroup
        if cg is None:
            with open("/proc/%d/cgroup" % pid) as f:
                for line in f:
                    if line.startswith("0::"):
                        cg = self.cgroup_root + line[3:].strip()
        if not cg:
            raise Fail("no cgroup v2 path for %s" % name)
        stat = {}
        with open(cg + "/memory.stat") as f:
            for line in f:
                k, v = line.split()
                stat[k] = int(v)
        with open(cg + "/memory.max") as f:
            mx = f.read().strip()
        return {"id": j.get("Id", "")[:12], "full_id": j.get("Id", ""), "limit": int(j.get("HostConfig", {}).get("Memory", 0)), "max": mx,
                "anon_shmem": stat.get("anon", 0) + stat.get("shmem", 0), "cgroup": cg}

    def set_worker(self, b, deadline):
        w = self.worker
        if w is None:
            raise Fail("no worker here")
        if not (w["min"] <= b <= w["max"]):
            raise Fail("out of range [%d, %d]" % (w["min"], w["max"]))
        if b % PAGE:
            raise Fail("not a multiple of the page (%d)" % PAGE)
        info = self.worker_info(deadline)
        if b < info["anon_shmem"]:
            raise Fail("below usage: anon+shmem %d" % info["anon_shmem"])
        # the update goes to the container just checked, by its id (one started under the name since is not touched); its
        # read-back is that container's, by the name: another one there means it was restarted in between
        cid = info["full_id"] or w["container"]
        self.docker("POST", "/containers/%s/update" % cid, {"Memory": b, "MemorySwap": b}, deadline)
        after = self.worker_info(deadline)
        if after["full_id"] != info["full_id"]:
            raise Fail("the container restarted during the set (%s, now %s)" % (info["id"], after["id"]))
        if after["max"] != str(b) or after["limit"] != b:
            raise Fail("read back %s / %d, not %d" % (after["max"], after["limit"], b))
        return "ok worker %d" % b

    # ---- systemd --user (front) ----
    def systemctl(self, args, deadline):
        try:
            p = subprocess.run([self.systemctl_cmd, "--user"] + args, capture_output=True, text=True, env=self.env,
                               timeout=self.left(deadline))
        except subprocess.TimeoutExpired:
            raise Fail("timeout")
        if p.returncode != 0:
            raise Fail("systemctl %s: %s" % (args[0], (p.stderr or p.stdout).strip()[:200]))
        return p.stdout.strip()

    def front_info(self, deadline):
        unit = self.front["unit"]
        high = self.systemctl(["show", "-p", "MemoryHigh", "--value", unit], deadline)
        cg = self.systemctl(["show", "-p", "ControlGroup", "--value", unit], deadline)
        cg_high, current, anon_shmem = "", None, None
        if cg:
            try:
                with open(self.cgroup_root + cg + "/memory.high") as f:
                    cg_high = f.read().strip()
            except OSError:
                cg_high = "unreadable"
            try:
                with open(self.cgroup_root + cg + "/memory.current") as f:
                    current = int(f.read().strip())
            except (OSError, ValueError):
                current = None
            try:
                stat = {}
                with open(self.cgroup_root + cg + "/memory.stat") as f:
                    for line in f:
                        k, _, v = line.partition(" ")
                        stat[k] = int(v)
                anon_shmem = stat.get("anon", 0) + stat.get("shmem", 0)
            except (OSError, ValueError):
                anon_shmem = None
        return {"high": high, "cg_high": cg_high, "current": current, "anon_shmem": anon_shmem}

    def set_front(self, b, deadline):
        f = self.front
        if f is None:
            raise Fail("no front here")
        if not (f["min"] <= b <= f["max"]):
            raise Fail("out of range [%d, %d]" % (f["min"], f["max"]))
        if b % PAGE:
            raise Fail("not a multiple of the page (%d)" % PAGE)
        self.systemctl(["set-property", "--runtime", f["unit"], "MemoryHigh=%d" % b], deadline)
        after = self.front_info(deadline)
        if after["high"] != str(b) or after["cg_high"] != str(b):
            raise Fail("read back %s / %s, not %d" % (after["high"], after["cg_high"], b))
        return "ok front %d" % b

    def read(self, deadline):
        parts = ["ok"]
        if self.worker is not None:
            i = self.worker_info(deadline)
            parts += ["worker_id=%s" % i["id"], "worker_limit=%d" % i["limit"], "worker_max=%s" % i["max"],
                      "worker_anon_shmem=%d" % i["anon_shmem"]]
        if self.front is not None:
            i = self.front_info(deadline)
            parts += ["front_high=%s" % i["high"], "front_cg_high=%s" % i["cg_high"]]
            if i["current"] is not None:
                parts.append("front_current=%d" % i["current"])
            if i["anon_shmem"] is not None:
                parts.append("front_anon_shmem=%d" % i["anon_shmem"])
        return " ".join(parts)

    def handle(self, line):
        m = REQ.match(line)
        if not m:
            return "err refused"
        deadline = time.monotonic() + self.timeout
        try:
            if line == "read":
                return self.read(deadline)
            what, b = m.group(1), int(m.group(2))
            return self.set_worker(b, deadline) if what == "worker" else self.set_front(b, deadline)
        except Fail as e:
            return "err %s" % e
        except Exception as e:  # never a dead helper for one bad answer
            return "err %s" % e.__class__.__name__


def read_line(conn, limit):
    buf = b""
    while b"\n" not in buf:
        chunk = conn.recv(limit + 1 - len(buf))
        if not chunk:
            break
        buf += chunk
        if len(buf) > limit:
            return None
    line = buf.split(b"\n", 1)[0]
    try:
        return line.decode("ascii").strip()
    except UnicodeDecodeError:
        return None


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: pico_memlimit.py CONFIG")
    with open(sys.argv[1]) as f:
        cfg = json.load(f)
    serve(Helper(cfg), cfg["socket"])


def serve(h, path):
    """Answer one line a connection on the unix socket `path` (its user's only: 0600), for ever."""
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o177)
    srv.bind(path)
    os.umask(old)
    srv.listen(8)
    print("pico-memlimit: listening on %s" % path, flush=True)
    while True:
        conn, _ = srv.accept()
        with conn:
            conn.settimeout(h.timeout)
            try:
                line = read_line(conn, LINE_MAX)
                ans = "err refused" if line is None else h.handle(line)
                conn.sendall((ans + "\n").encode())
            except OSError:
                pass


if __name__ == "__main__":
    main()
