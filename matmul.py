import ctypes
import numpy as np

from metal import compiled
from mps_matmul import run_mps_matmul


def time_matmul(kernel,gridShape,threadShape,A,B,C,alpha,beta,samples=10,debug=False):
    n,k = A.shape
    assert B.shape[0] == k, f'inner dim missmatch: {B.shape[0]} vs. {k}'
    k,m = B.shape
    assert C.shape == (n,m), f'C dim missmatch: {C.shape} vs. ({n},{m})'
    A,B,C = A.astype(np.float32), B.astype(np.float32), C.astype(np.float32)
    goal = A@B*alpha+C*beta
    times = []
    for i in range(samples):
        res,time = kernel(
            lambda threadw,threadmax: gridShape(n,m,threadw,threadmax),
            lambda threadw,threadmax: threadShape(n,m,threadw,threadmax),
            False,
            ctypes.c_uint32(n),
            ctypes.c_uint32(k),
            ctypes.c_uint32(m),
            ctypes.c_float(alpha),
            ctypes.c_float(beta),
            A.ravel(),
            B.ravel(),
            C.ravel(),
        )
        res = res[-1]
        res = np.frombuffer(res.contents().as_buffer(res.length()),dtype=np.float32).reshape((n,m))
        if (not np.allclose(res,goal,rtol=1e-4)):
            print(res)
            print()
            print(goal)
            breakpoint()
            assert False, f'incorrect on iter ({i})'
        times += [time]
    return sum(times)/len(times)

def async_copy_config(SW=2,SIMD_TILE=4,TILE_K=2):
    def grid(n,m,tw,tmax):
        assert n%8==0 and m%8==0, 'non 8 multiples unsupported'
        assert SW*SW*tw<=tmax, 'too many simd tiles per threadgroup'
        assert m%(8*SIMD_TILE*SW)==0 and n%(8*SIMD_TILE*SW)==0, 'threadgroup must divide matrix shape'
        return (tw,m/(8*SIMD_TILE),n/(8*SIMD_TILE))
    def tg(n,m,tw,tmax):
        return (tw,SW,SW)
    return (grid,tg,{'SW': SW, 'SIMD_TILE': SIMD_TILE, 'TILE_K': TILE_K})
m = {
    'async_copy.metal': async_copy_config(),
}

dim = 4096

def measure(trials, dim):
    f = lambda: (np.ones(trials)*dim).astype(np.uint)
    ns,ms,ks = f(),f(),f()
    f = lambda rs,cs: [np.random.rand(r,c) for r,c in zip(rs,cs)]
    As,Bs,Cs = f(ns,ks),f(ks,ms),f(ns,ms)
    f = lambda: np.random.rand(trials)
    alphas,betas = f(),f()
    for kernelfile, (grid, thread, constants) in m.items():
        times = []
        kernel = compiled(open(kernelfile).read(),constants)('matmul')
        for A,B,C,alpha,beta in list(zip(As,Bs,Cs,alphas,betas)):
            times += [(C.shape, time_matmul(kernel, grid, thread, A, B, C, alpha, beta))]
        yield (kernelfile, times)
        times = []
    for A,B,C,alpha,beta in list(zip(As,Bs,Cs,alphas,betas)):
        times += [run_mps_matmul(A,B,C,alpha,beta)]
    yield ('Metal Performance Shaders',times)

for kernel,times in measure(3, dim):
    print(f'{kernel}:\n\t{dim}x{dim} matmul\n\taverage time (seconds): {sum([t[1] for t in times])/len(times)}')
