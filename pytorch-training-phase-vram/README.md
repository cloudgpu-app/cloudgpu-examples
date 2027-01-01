# Find the phase that runs out of VRAM in a PyTorch training job

On a rented GPU, run this inside your existing training process, in the same container and on the same device as the model. Use one representative batch and a disposable checkpoint. The optimizer step changes weights. For distributed jobs, collect a separate log on each rank.

```python
import torch

def measure(label, operation, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = torch.cuda.memory_allocated(device)
    try:
        result = operation()
        torch.cuda.synchronize(device)
        return result
    finally:
        peak = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        print(f"{device} {label}: start={start / 2**20:.1f} MiB "
              f"peak={peak / 2**20:.1f} MiB "
              f"rise={(peak-start) / 2**20:.1f} MiB "
              f"end_reserved={reserved / 2**20:.1f} MiB", flush=True)
```

For a single-device model whose forward returns a scalar loss in `.loss`, insert this in place of one ordinary training iteration. Preserve your existing precision context. If you use a gradient scaler or a sharded optimizer, wrap your actual backward and step calls instead.

```python
device = next(model.parameters()).device
optimizer.zero_grad(set_to_none=True)
loss = measure("forward", lambda: model(**batch).loss, device)
measure("backward", loss.backward, device)
measure("step", optimizer.step, device)
del loss
```

Repeat with a second batch of identical shape. Compare absolute peaks across phases. A small rise can still exceed available memory if the phase starts near capacity.

- Forward peaks first: halve sequence length while holding microbatch size fixed. For images, reduce resolution instead. Record the new peak.
- Backward peaks first: try activation checkpointing and compare the same batch. Keep the effective batch size fixed when comparing training runs.
- Only the first step jumps: check whether the optimizer allocates state lazily. Reducing sequence length may free activation memory while persistent state stays large.
- The starting allocation grows every iteration: check for retained outputs or loss tensors in logging lists. Store detached scalar values for metrics.

The peak covers successful allocations tracked by PyTorch. A failed request is absent from that peak. Keep the original error with its requested allocation size. Reserved memory includes cached blocks, so do not add it to allocated memory. Synchronization changes timing. Remove these probes before measuring throughput.

[PyTorch CUDA memory notes](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-memory-management)
