// The two context probes (ctx_probe.h) as a program of their own; exit 0 when both pass.
#include "kernels/tests/ctx_probe.h"

int main() { return ctxprobe::run_ctx_probes(); }
