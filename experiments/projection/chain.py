"""Two consecutive projections with a private intermediate residual."""
import ctypes
import os
import torch


def build(state):
    assert state.dual and state.rows == 16384 and state.inner == 1024
    first = state.library.run
    last = ctypes.CDLL(os.environ['SINGLE_LIB']).run
    last.argtypes = first.argtypes
    last.restype = None
    new_a = torch.empty_like(state.a)
    new_b = torch.randn_like(state.b) / state.inner**0.25
    original = state.a, state.b, state.res
    view = state.y[:, state.rank*1024:(state.rank+1)*1024]
    middle = state.ref.bfloat16()[:, state.rank*1024:(state.rank+1)*1024].contiguous()
    ref = torch.mm(middle, new_b).float()
    state.dist.all_reduce(ref)
    ref += state.saved.bfloat16().float()
    ref *= torch.rsqrt(ref.square().mean(1, keepdim=True)+1e-5)
    ref *= state.weight.float()
    state.ref, state.denom = ref, ref.norm()
    execute = state.execute
    remote = state.hz.get_buffer((state.rank + 1) % 8, (state.rows, state.width), state.dtype)

    def pair(case):
        state.private = case in ('private', 'rotate')
        state.rotation = 0
        base = 'p4_32' if state.private else case
        state.native = first
        execute('ar80' if case == 'mixed' else base)
        new_a.copy_(view)
        state.rotation = int(case == 'rotate')
        state.a, state.b, state.res = new_a, new_b, remote if state.rotation else state.z
        state.native = last
        execute('p4_32' if case == 'mixed' else base)
        state.rotation = 0
        state.a, state.b, state.res = original

    def error():
        def owned(x):
            return x.view(4, 8, 512, 8192)[:, state.rank]
        ref_rows = owned(state.saved)
        return float((owned(state.z).float()-ref_rows).norm()/ref_rows.norm())

    return pair, error
