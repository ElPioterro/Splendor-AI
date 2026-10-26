"""Stage B: AlphaZero-style self-play (network + tree search). Needs numpy; training needs torch."""

import os

# The network is evaluated one small position at a time and parallelism comes from worker
# processes, so multi-threaded BLAS only adds synchronisation overhead (10x slower when all
# cores are busy). Must be set before numpy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
