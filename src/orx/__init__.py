"""Open road extraction: weakly supervised road and road-marking extraction."""

import os

# OpenBLAS reserves memory for every CPU thread in every process: 1.4 GB per worker with 28 threads.
# The pipeline runs one process per CPU task, so each process needs one BLAS thread.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__version__ = "0.1.0.dev0"
