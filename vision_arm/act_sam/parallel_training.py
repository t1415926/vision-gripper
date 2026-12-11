"""Concurrent ACT heads with shared learner parameters and one backward graph.

The visual encoder keeps its full per-rank batch (including BatchNorm).
No separate optimizer or stale parameter copies are introduced.
"""
import copy
from concurrent.futures import ThreadPoolExecutor
import torch


class ParallelACTHeads:
    def __init__(self, head, replicas, device):
        if replicas < 2 or device.type != 'cuda':
            raise ValueError('Parallel ACT heads require CUDA and at least two replicas')
        if set(dict(head.named_buffers())) - {'posterior_position'}:
            raise ValueError('Parallel ACT heads allow only the immutable posterior position buffer')
        self.head = head
        self.device = device
        memo = {id(p): p for p in head.parameters()}
        self.replicas = [copy.deepcopy(head, memo.copy()) for _ in range(replicas)]
        self.streams = [torch.cuda.Stream(device=device) for _ in range(replicas)]
        self.pool = ThreadPoolExecutor(max_workers=replicas)
        original = dict(head.named_parameters())
        assert all(all(p is original[n] for n, p in h.named_parameters()) for h in self.replicas)

    def __call__(self, memory, valid, state, actions, is_pad):
        tensors = (memory, valid, state, actions, is_pad)
        batch = memory.shape[0]
        count = len(self.replicas)
        if batch % count:
            raise ValueError('Per-rank batch must be divisible by ACT replica count')
        current = torch.cuda.current_stream(self.device)
        enabled = torch.is_autocast_enabled('cuda')
        dtype = torch.get_autocast_dtype('cuda')
        grad_enabled = torch.is_grad_enabled()

        def work(i):
            h, stream = self.replicas[i], self.streams[i]
            h.train(self.head.training)
            with torch.cuda.device(self.device), torch.cuda.stream(stream), torch.set_grad_enabled(grad_enabled), torch.autocast('cuda', enabled=enabled, dtype=dtype, cache_enabled=False):
                stream.wait_stream(current)
                part = tuple(x[i * (batch // count):(i + 1) * (batch // count)] if x is not None else None for x in tensors)
                for x in part:
                    if x is not None:
                        x.record_stream(stream)
                return h(*part)

        futures = [self.pool.submit(work, i) for i in range(count)]
        outputs = [f.result() for f in futures]
        for stream in self.streams:
            current.wait_stream(stream)
        for output in outputs:
            for tensor in output:
                tensor.record_stream(current)
        # Autograd preserves each forward stream through the shared backward graph.
        return tuple(torch.cat(parts, dim=0) for parts in zip(*outputs))

    def close(self):
        self.pool.shutdown(wait=True)
