"""What a GPU test keeps when its premise is NOT REACHED: rank 0's engine log, copied next to the test's own output, and the lines of
the requests it names printed (a later run overwrites the engine's log, so the evidence is kept by the run that needs it).

The engine's log is engine-test.sh's (~/dsgb10/logs/engine-<test>.log on rank 0's Spark, where the test runs); the copy goes beside the
file the test's stdout is redirected to (<that file>.rank0.log), or into the working directory when stdout is not a file.
"""
import os
import shutil
import sys
import time


def default_log(test):
    return os.path.expanduser('~/dsgb10/logs/engine-%s.log' % test)


def keep(test, log=None, req_ids=(), max_lines=80):
    """Copies the engine log beside the test's output and prints the lines that name the requests in `req_ids` (at most max_lines,
    the last ones). Never raises: the evidence is best effort, the verdict is the test's."""
    log = log or default_log(test)
    try:
        out = os.readlink('/proc/self/fd/1')
    except OSError:
        out = ''
    dest = (out if out.startswith('/') and os.path.isfile(out) else os.path.join(os.getcwd(), '%s-%d' % (test, int(time.time())))) + '.rank0.log'
    try:
        shutil.copyfile(log, dest)
        print('  rank 0\'s engine log kept: %s' % dest)
    except OSError as x:
        print('  rank 0\'s engine log not kept (%s): %s' % (log, x))
        return
    if not req_ids:
        return
    keys = ['req %d ' % r for r in req_ids] + ['req %d:' % r for r in req_ids]
    try:
        with open(log, errors='replace') as f:
            lines = [ln.rstrip('\n') for ln in f if any(k in ln for k in keys)]
    except OSError:
        return
    print('  its lines for req %s (%d, the last %d):' % (', '.join(str(r) for r in req_ids), len(lines), min(len(lines), max_lines)))
    for ln in lines[-max_lines:]:
        print('    ' + ln[:400])
    sys.stdout.flush()
