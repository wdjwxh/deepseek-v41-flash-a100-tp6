"""Register contiguous Engram host tables in smaller CUDA-pinned chunks."""

import mmap
import weakref

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor


logger = init_logger(__name__)
CHUNK_BYTES = 128 << 20


def unregister(mapping, registered):
    # Hold the mapping until CUDA has released all its pages.
    runtime = torch.cuda.cudart()
    for address in reversed(registered):
        result = runtime.cudaHostUnregister(address)
        if result.value != 0:
            logger.error("Engram CUDA host unregister failed: %d", result.value)


def allocate_registered(num_bytes: int) -> torch.Tensor:
    size = (num_bytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
    mapping = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    owner = np.frombuffer(mapping, dtype=np.uint8)
    registered = []
    finalizer = weakref.finalize(owner, unregister, mapping, registered)
    finalizer.atexit = False
    tensor = torch.from_numpy(owner)
    runtime = torch.cuda.cudart()

    for offset in range(0, size, CHUNK_BYTES):
        width = min(CHUNK_BYTES, size - offset)
        address = owner.ctypes.data + offset
        result = runtime.cudaHostRegister(address, width, 0)
        if result.value != 0:
            raise RuntimeError(
                f"Engram cudaHostRegister failed with CUDA error {result.value} "
                f"at offset {offset} / {num_bytes}"
            )
        registered.append(address)
        marker = tensor[offset:offset + 1]
        if not marker.is_pinned():
            raise RuntimeError("CUDA did not pin the Engram chunk")
        if get_accelerator_view_from_cpu_tensor(marker).data_ptr() != address:
            raise RuntimeError("CUDA did not preserve the Engram host virtual address")

    logger.info("Registered Engram host memory in %d chunks", len(registered))
    return tensor[:num_bytes]
