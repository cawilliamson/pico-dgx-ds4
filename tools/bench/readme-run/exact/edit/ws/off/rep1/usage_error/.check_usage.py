import sys, io, contextlib
src = open("golden/doc_tokens.py").read()
print("guard before transformers import:", src.index("sys.exit(2)") < src.index("from transformers"))
for args in ([], ["a"], ["a", "b"]):
    sys.argv = ["golden/doc_tokens.py"] + args
    buf = io.StringIO()
    status = "no exit"
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(src, "golden/doc_tokens.py", "exec"), {"__name__": "__main__"})
    except SystemExit as e:
        status = e.code
    except Exception as e:
        status = "other %s: %s" % (type(e).__name__, e)
    print(args, "->", status, "| out:", repr(buf.getvalue()))
