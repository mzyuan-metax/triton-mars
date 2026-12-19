#!/bin/bash
export HTSHMEM_BOOTSTRAP=UID
export HTSHMEM_IB_ENABLE_IBRC=0
python -m torch.distributed.run --nproc_per_node=2 --nnodes=1 run_ring_put.py
