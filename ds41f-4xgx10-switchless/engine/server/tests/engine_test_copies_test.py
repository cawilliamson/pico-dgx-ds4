"""engine-test.sh and the serving copies it keeps (pico.env.serving, bin/dsgb10_rank.serving): a test takes them for the serving
installation only while they are. Host only: a temporary HOME with a stand-in installation, and stand-ins for systemctl and
journalctl on the PATH; no engine, no GPU, no Spark.

    python3 -m unittest engine_test_copies_test -v      (from engine/server/tests)

  fresh      no copies: the test makes them from the installed files and goes on (the engine started)
  again      copies an earlier test made, the installation still holding that test's binary and settings: kept, it goes on
  stale      copies, and an installation the tests did not leave (setup.sh installed another release since): refused before
             anything is touched, both md5s of each file printed and the two ways out named
  unknown    copies and no record of the test that left them: refused the same way
  restored   copies equal to the installed files (put back by hand, the copies left): kept, it goes on
  interrupted
             a test cut off after it edited pico.env and before it installed its binary (after an earlier test, and as the very
             first test): the next run keeps the copies (they are the serving ones), says an interrupted test left the
             installation, and names the way back (put the copies back), never "remove the copies"
  install cut
             a test cut off while it writes its binary (a stand-in install that writes part of the file, then fails): the
             installed binary is still the old one, the next run reads an interrupted test and keeps the copies
  copy cut   the very first test cut off while it makes the copies (a stand-in cp that fails on the binary): the next run
             makes the copies again from the installation (untouched), and both are the installed files
  old record a record of fcb81f4's form ("BIN ENV", no key) is read as what the last test left
"""
import hashlib
import os
import shutil
import socket
import stat
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, 'engine-test.sh')

SYSTEMCTL = """#!/bin/bash
echo "systemctl $*" >> "$HOME/calls"
case " $* " in *" is-active "*) exit 0;; *" show "*) echo 0; exit 0;; esac
exit 0
"""
JOURNALCTL = """#!/bin/bash
exit 0
"""


def md5(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()[:8]


def read(path):
    with open(path) as f:
        return f.read()


class CopiesTests(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp(prefix='etc.', dir='/tmp')  # short: the socket's path is at most 108 bytes (AF_UNIX)
        self.p = os.path.join(self.home, 'dsgb10')
        for d in ('bin', 'run', 'logs', 'testdata'):
            os.makedirs(os.path.join(self.p, d))
        self.write('bin/dsgb10_rank', '#!/bin/true\ninstalled release\n', 0o755)
        self.write('pico.env', 'ENGINE_ARGS=--weights w\nKEEP_GIB=64\n')
        self.write('testdata/tokens.npy', 'x')
        fakes = os.path.join(self.home, 'fakes')
        os.makedirs(fakes)
        for name, body in (('systemctl', SYSTEMCTL), ('journalctl', JOURNALCTL)):
            with open(os.path.join(fakes, name), 'w') as f:
                f.write(body)
            os.chmod(os.path.join(fakes, name), 0o755)
        # the engine's socket, as a started engine leaves it
        s = socket.socket(socket.AF_UNIX)
        s.bind(os.path.join(self.p, 'run', 'engine.sock'))
        s.close()
        # the test the tool runs: a stand-in that passes
        self.tests = os.path.join(self.home, 'tests')
        os.makedirs(self.tests)
        with open(os.path.join(self.tests, 'noop_test.py'), 'w') as f:
            f.write('print("noop ran")\n')
        self.binary = os.path.join(self.home, 'test_rank')
        with open(self.binary, 'w') as f:
            f.write('#!/bin/true\na test build\n')
        os.chmod(self.binary, 0o755)
        self.env = dict(os.environ, HOME=self.home, PATH=fakes + ':' + os.environ['PATH'], TESTDIR=self.tests,
                        TOKENS=os.path.join(self.p, 'testdata', 'tokens.npy'))

    def tearDown(self):
        shutil.rmtree(self.home, ignore_errors=True)

    def write(self, rel, text, mode=0o644):
        path = os.path.join(self.p, rel)
        with open(path, 'w') as f:
            f.write(text)
        os.chmod(path, mode)

    def run_tool(self, env=None, tag='copiestest'):
        return subprocess.run(['bash', TOOL, self.binary, '--disk-tag ' + tag, 'noop_test.py'], env=env or self.env,
                              capture_output=True, text=True, timeout=60)

    def cut_off_at_install(self):
        """a run cut off where it installs its binary (a stand-in install that fails): pico.env edited, the binary not yet"""
        cut = os.path.join(self.home, 'cut')
        os.makedirs(cut, exist_ok=True)
        with open(os.path.join(cut, 'install'), 'w') as f:
            f.write('#!/bin/bash\nexit 1\n')
        os.chmod(os.path.join(cut, 'install'), 0o755)
        p = self.run_tool(dict(self.env, PATH=cut + ':' + self.env['PATH']), tag='cutoff')  # another test's settings
        self.assertNotEqual(p.returncode, 0, 'the stand-in cut the run off')
        self.assertNotIn('noop ran', p.stdout)

    def calls(self):
        c = os.path.join(self.home, 'calls')
        return read(c) if os.path.exists(c) else ''

    def test_fresh(self):
        p = self.run_tool()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('noop ran', p.stdout)
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank.serving')), '#!/bin/true\ninstalled release\n')

    def test_again(self):
        self.assertEqual(self.run_tool().returncode, 0)  # the first test makes the copies and leaves its own state
        p = self.run_tool()                              # the next one, nothing changed in between
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('noop ran', p.stdout)
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank.serving')), '#!/bin/true\ninstalled release\n')

    def stale_case(self, keep_record):
        self.assertEqual(self.run_tool().returncode, 0)
        if not keep_record:  # copies a tool without the record made (an older engine-test.sh)
            for n in os.listdir(self.p):
                if n.startswith('engine-test.'):
                    os.remove(os.path.join(self.p, n))
        # setup.sh installs another release over the test's files; the copies stay
        self.write('bin/dsgb10_rank', '#!/bin/true\nthe next release\n', 0o755)
        self.write('pico.env', 'ENGINE_ARGS=--weights w --leases\nKEEP_GIB=64\n')
        before = {n: md5(os.path.join(self.p, n)) for n in ('pico.env', 'pico.env.serving', 'bin/dsgb10_rank', 'bin/dsgb10_rank.serving')}
        os.remove(os.path.join(self.home, 'calls'))
        p = self.run_tool()
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        self.assertNotIn('noop ran', out)
        self.assertEqual(self.calls(), '', 'nothing stopped or started')
        after = {n: md5(os.path.join(self.p, n)) for n in before}
        self.assertEqual(before, after, 'no file touched')
        for n, h in before.items():  # each file's md5 named
            self.assertIn(h, out, n)
        self.assertIn('rm ', out)           # the way out when the installed files are the serving ones
        self.assertIn('cp -p ', out)        # the way out when the copies are

    def test_stale(self):
        self.stale_case(keep_record=True)

    def test_unknown(self):
        self.stale_case(keep_record=False)

    def test_restored(self):
        self.assertEqual(self.run_tool().returncode, 0)
        # put back by hand, the copies (and any record) left in place
        shutil.copy2(os.path.join(self.p, 'pico.env.serving'), os.path.join(self.p, 'pico.env'))
        shutil.copy2(os.path.join(self.p, 'bin', 'dsgb10_rank.serving'), os.path.join(self.p, 'bin', 'dsgb10_rank'))
        p = self.run_tool()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('noop ran', p.stdout)


    def stand_in(self, name, body):
        d = os.path.join(self.home, 'cut-' + name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name), 'w') as f:
            f.write(body)
        os.chmod(os.path.join(d, name), 0o755)
        return dict(self.env, PATH=d + ':' + self.env['PATH'])

    def test_install_cut(self):
        self.assertEqual(self.run_tool().returncode, 0)
        # install -m MODE SRC DST: the first 10 bytes of SRC written to DST, then a failure (a run killed while it writes)
        env = self.stand_in('install', '#!/bin/bash\nwhile [[ $1 == -* ]]; do case $1 in -m) shift 2;; *) shift;; esac; done\n'
                                       'head -c 10 "$1" > "$2"; exit 1\n')
        p = self.run_tool(env, tag='cutoff')
        self.assertNotEqual(p.returncode, 0)
        p = self.run_tool()
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, out)
        self.assertIn('an interrupted test', out)
        self.assertNotIn('REFUSED', out)
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank.serving')), '#!/bin/true\ninstalled release\n')

    def test_copy_cut(self):
        real_cp = shutil.which('cp')
        env = self.stand_in('cp', '#!/bin/bash\nfor a in "$@"; do case $a in */bin/dsgb10_rank) exit 1;; esac; done\n'
                                  'exec %s "$@"\n' % real_cp)
        p = self.run_tool(env)
        self.assertNotEqual(p.returncode, 0, 'the stand-in cut the first copies off')
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank')), '#!/bin/true\ninstalled release\n', 'nothing installed')
        p = self.run_tool()
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, out)
        self.assertNotIn('REFUSED', out)
        self.assertIn('noop ran', out)
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank.serving')), '#!/bin/true\ninstalled release\n')
        self.assertEqual(read(os.path.join(self.p, 'pico.env.serving')), 'ENGINE_ARGS=--weights w\nKEEP_GIB=64\n')

    def test_old_record(self):
        self.assertEqual(self.run_tool().returncode, 0)
        held = os.path.join(self.p, 'engine-test.held')
        with open(held, 'w') as f:  # the record as fcb81f4 wrote it: the two md5s, no key
            f.write('%s %s\n' % (md5(os.path.join(self.p, 'bin', 'dsgb10_rank')), md5(os.path.join(self.p, 'pico.env'))))
        p = self.run_tool()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('noop ran', p.stdout)

    def interrupted_case(self, after_a_test):
        if after_a_test:
            self.assertEqual(self.run_tool().returncode, 0)
        self.cut_off_at_install()
        with open(os.path.join(self.p, 'pico.env')) as f:
            self.assertIn('cutoff', f.read(), 'the cut-off run had edited pico.env')
        p = self.run_tool()
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, out)
        self.assertIn('noop ran', out)
        self.assertIn('an interrupted test', out)
        self.assertNotIn('REFUSED', out)
        self.assertEqual(read(os.path.join(self.p, 'bin', 'dsgb10_rank.serving')), '#!/bin/true\ninstalled release\n')
        self.assertEqual(read(os.path.join(self.p, 'pico.env.serving')), 'ENGINE_ARGS=--weights w\nKEEP_GIB=64\n')

    def test_interrupted(self):
        self.interrupted_case(after_a_test=True)

    def test_interrupted_first(self):
        self.interrupted_case(after_a_test=False)


if __name__ == '__main__':
    unittest.main()
