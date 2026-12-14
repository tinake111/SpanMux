# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Set rank-private compilation caches before importing torch or Megatron."""

import os
import runpy
from pathlib import Path


directory = Path(__file__).resolve().parent
identity = Path(os.environ.get("SLURM_JOB_ID", "local")) / f"rank{os.environ['RANK']}"
for variable, folder in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
    cache = directory / ".cache" / folder / identity
    cache.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(cache)
runpy.run_path(str(directory / "run_omni.py"), run_name="__main__")
