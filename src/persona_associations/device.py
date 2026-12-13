"""Select exactly one physical Ada before importing a CUDA framework."""
import csv
import hashlib
import io
import os
import subprocess


def select(rows):
    matches = [row for row in rows if row[1].strip() == "NVIDIA RTX 5000 Ada Generation"
               and 31000 <= int(row[4]) <= 34000]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one RTX 5000 Ada with 32 GB, found {len(matches)}")
    return matches[0]


def isolate():
    fields = "index,name,uuid,pci.bus_id,memory.total,memory.free,driver_version"
    raw = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], text=True)
    _, name, uuid, bus, capacity, free, driver = select(csv.reader(io.StringIO(raw), skipinitialspace=True))
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA isolation failed")
    p = torch.cuda.get_device_properties(0)
    if p.name != name or abs(p.total_memory / 2**20 - int(capacity)) > 1024:
        raise RuntimeError("CUDA and NVML identities differ")
    cuda_uuid = str(getattr(p, "uuid", "")).lower().removeprefix("gpu-")
    if cuda_uuid and cuda_uuid != uuid.lower().removeprefix("gpu-"):
        raise RuntimeError("CUDA and NVML UUIDs differ")
    if p.major < 8 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 unavailable")
    x = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16, device="cuda:0")
    for _ in range(2):
        y = x @ x
        torch.cuda.synchronize()
        assert y.is_cuda and y.tolist() == [[7, 10], [15, 22]]
    torch.set_num_threads(1)
    return dict(device=name, device_id=hashlib.sha256(uuid.encode()).hexdigest()[:12],
                bus=bus, nvml_mib=int(capacity), free_at_launch_mib=int(free),
                runtime=torch.version.cuda, driver=driver, torch=torch.__version__, native_bf16=True)


def gpu_tree(tensors):
    if any(t.device.type != "cuda" or t.device.index != 0 for t in tensors):
        raise RuntimeError("A study tensor is off the isolated device")
