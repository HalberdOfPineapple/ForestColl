"""E0: check that PyTorch symmetric memory works on this machine.

For each rank: allocate a symmetric-memory tensor, rendezvous, report whether
the handle has a multicast pointer, list the symm_mem ops present in this
build, and run each multimem op once with a correctness check.
Run with: torchrun --nproc-per-node <N> symm_mem_check.py
"""
import json
import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem


def listSymmMemOps():
    names = []
    for name in dir(torch.ops.symm_mem):
        if name.startswith("_"):
            continue
        names.append(name)
    return sorted(names)


def checkOp(opName, function):
    try:
        ok = function()
        return {"op": opName, "ran": True, "correct": bool(ok)}
    except Exception as error:  # record why an op is missing or fails
        return {"op": opName, "ran": False, "error": repr(error)[:300]}


def main():
    localRank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(localRank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    worldSize = dist.get_world_size()
    groupName = dist.group.WORLD.group_name

    elementCount = 1 << 20
    buffer = symm_mem.empty(elementCount, dtype=torch.bfloat16, device="cuda")
    handle = symm_mem.rendezvous(buffer, groupName)
    multicastPointer = int(getattr(handle, "multicast_ptr", 0) or 0)

    results = []

    def runMultimemAllReduce():
        buffer.fill_(rank + 1)
        torch.ops.symm_mem.multimem_all_reduce_(buffer, "sum", groupName)
        torch.cuda.synchronize()
        expected = worldSize * (worldSize + 1) / 2
        return torch.allclose(buffer.float(), torch.full_like(buffer.float(), expected))

    def runOneShot():
        buffer.fill_(rank + 1)
        output = torch.ops.symm_mem.one_shot_all_reduce(buffer, "sum", groupName)
        torch.cuda.synchronize()
        expected = worldSize * (worldSize + 1) / 2
        return torch.allclose(output.float(), torch.full_like(output.float(), expected))

    def runTwoShot():
        buffer.fill_(rank + 1)
        torch.ops.symm_mem.two_shot_all_reduce_(buffer, "sum", groupName)
        torch.cuda.synchronize()
        expected = worldSize * (worldSize + 1) / 2
        return torch.allclose(buffer.float(), torch.full_like(buffer.float(), expected))

    def runMultimemAllGather():
        shardElements = elementCount // worldSize
        shard = torch.full((shardElements,), rank + 1, dtype=torch.bfloat16, device="cuda")
        output = symm_mem.empty(elementCount, dtype=torch.bfloat16, device="cuda")
        symm_mem.rendezvous(output, groupName)
        torch.ops.symm_mem.multimem_all_gather_out(shard, groupName, output)
        torch.cuda.synchronize()
        expected = torch.arange(1, worldSize + 1, device="cuda").repeat_interleave(shardElements).float()
        return torch.allclose(output.float(), expected)

    for opName, function in [
        ("multimem_all_reduce_", runMultimemAllReduce),
        ("one_shot_all_reduce", runOneShot),
        ("two_shot_all_reduce_", runTwoShot),
        ("multimem_all_gather_out", runMultimemAllGather),
    ]:
        results.append(checkOp(opName, function))
        dist.barrier()

    record = {
        "rank": rank,
        "worldSize": worldSize,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "ncclVersion": ".".join(map(str, torch.cuda.nccl.version())),
        "multicastPointerNonNull": multicastPointer != 0,
        "results": results,
    }
    if rank == 0:
        record["symmMemOps"] = listSymmMemOps()
    allRecords = [None] * worldSize
    dist.all_gather_object(allRecords, record)
    if rank == 0:
        print(json.dumps(allRecords, indent=1))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
