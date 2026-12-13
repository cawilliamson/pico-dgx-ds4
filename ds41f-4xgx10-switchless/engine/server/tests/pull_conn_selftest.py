#!/usr/bin/env python3
"""Host only, no engine: every connection pull_serve_test.py opens for an image request speaks the protocol the engine is run with: with
--leases protocol 9 and its leases staged (connect(a)), never a bare protocol-8 PullEngine. An engine with --leases refuses a
protocol-8 front-end's images (DONE refused 'protocol 9', as lease_serve_test old proves), so a case that opened PullEngine(a.socket)
(protocol 8), such as the 'dead connection during the wait' case, would get a DONE as its first frame, not the kPull it waits for.
A source check with a negative control. Exit code: the number of failed lines."""
import os
import re
import sys

fails = 0


def check(ok, what):
    global fails
    print('%s %s' % ('ok  ' if ok else 'FAIL', what))
    fails += not ok


def bare(src):
    """the lines that open a pulling connection with no protocol named (protocol 8 under --leases)"""
    return [i + 1 for i, l in enumerate(src.splitlines()) if re.search(r'PullEngine\(a\.socket\)', l)]


check(bare('    d = PullEngine(a.socket)\n') == [1], 'control: a bare PullEngine(a.socket) is seen')
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pull_serve_test.py')).read()
b = bare(src)
check(not b, 'pull_serve_test opens no bare protocol-8 pulling connection (lines %s)' % (b or '-'))
check('def connect(a)' in src and src.count('connect(a)') >= 3, "its extra connections go through connect(a) (protocol 9 + leases under --leases)")
print('pull_conn_selftest: %s' % ('FAIL' if fails else 'PASS'))
sys.exit(fails)
