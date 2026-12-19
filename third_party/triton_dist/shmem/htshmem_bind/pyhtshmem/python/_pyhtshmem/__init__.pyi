from typing import List, Sequence

import sys
import numpy as np
import torch

HTSHMEM_TEAM_INVALID = -1
HTSHMEM_TEAM_WORLD = 0
HTSHMEM_TEAM_WORLD_INDEX = 0
HTSHMEM_TEAM_SHARED = 1
HTSHMEM_TEAM_SHARED_INDEX = 1
HTSHMEMX_TEAM_NODE = 2
HTSHMEM_TEAM_NODE_INDEX = 2
HTSHMEMX_TEAM_SAME_MYPE_NODE = 3
HTSHMEM_TEAM_SAME_MYPE_NODE_INDEX = 3
HTSHMEMI_TEAM_SAME_GPU = 4
HTSHMEM_TEAM_SAME_GPU_INDEX = 4
HTSHMEMI_TEAM_GPU_LEADERS = 5
HTSHMEM_TEAM_GPU_LEADERS_INDEX = 5
HTSHMEM_TEAMS_MIN = 6
HTSHMEM_TEAM_INDEX_MAX = sys.maxsize


def htshmemx_cumodule_init(module: np.intp) -> None:
    ...


def htshmemx_cumodule_finalize(module: np.intp) -> None:
    ...


def htshmem_malloc(size: np.uint) -> np.intp:
    ...


def htshmemx_get_uniqueid() -> bytes:
    ...


def htshmemx_init_attr_with_uniqueid(rank: np.int32, nranks: np.int32, unique_id: bytes) -> None:
    ...


def htshmem_int_p(ptr: np.intp, src: np.int32, dst: np.int32) -> None:
    ...


def htshmem_barrier_all():
    ...


def htshmem_barrier_all_on_stream():
    ...


def htshmem_ptr(ptr, peer):
    ...


def htshmemx_mc_ptr(team, ptr):
    ...


# torch related
def htshmem_create_tensor(shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
    ...


def htshmem_create_tensor_list_intra_node(shape: Sequence[int], dtype: torch.dtype) -> List[torch.Tensor]:
    ...
