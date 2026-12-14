"""Benchmark flight Jacobians on a batch of observed edge inputs, in FP64.

This is a diagnostic for bulk evaluation after forward propagation. Pinned
switch equations and feedback curvature still use the reference solver.
"""

import argparse
import ctypes as ct
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from oslqg_bench.lq.flight_transition import _exp, _log, tracker


def _code(name, x, y):
    """Generate one elementary map and its directional derivative."""
    import casadi as ca

    d = ca.SX.sym("d", x.numel())
    f = ca.Function(name, [x, d], [ca.densify(y), ca.densify(ca.jtimes(y, x, d))])
    gen = ca.CodeGenerator("step.c")
    gen.add(f)
    src = gen.dump()
    # SX generates scalar straight-line code without auxiliary work arrays.
    # Reject incompatible generators instead of guessing the calling convention.
    start = src.index("static int casadi_f0(")
    body = src[src.index("{", start) + 1 : src.index("return 0;", start)]
    if "iw[" in body or "w[" in body or "casadi_f0(" in body:
        raise RuntimeError("Expected scalar SX operations")
    return f"DEV void {name}(const double** arg,double** res){{\n" + body + "\n}\n"


def source(*, guarded=False):
    import casadi as ca

    x = ca.SX.sym("x", 15)
    y = ca.SX.sym("y", 21)
    enter = ca.vertcat(x[:6], ca.vec(_exp(x[6:9])), x[9:])
    step = tracker(single_tick=True)(y[:18], y[18:])
    leave = ca.vertcat(y[:6], _log(ca.reshape(y[6:15], 3, 3)), y[15:18])
    extra = ""
    if guarded:
        from .flight_guarded import body

        pins = tracker(((0, 0), (0, 1), (0, 2)), single_tick=True)
        override, _ = pins(y[:18], y[18:], y[18:])
        extra = _code("override_map", y, override) + body
    return (
        r"""
#include <math.h>
#ifdef __CUDACC__
#define DEV static __host__ __device__ __forceinline__
#else
#define DEV static inline
#endif
#define casadi_real double
#define casadi_int long long
#define casadi_fabs fabs
#define casadi_fmax fmax
#define casadi_fmin fmin
DEV double casadi_sq(double x){return x*x;}
"""
        + _code("enter_map", x, enter)
        + _code("tick_map", y, step)
        + _code("leave_map", y, leave)
        + extra
        + r"""
DEV void column(const double* x, double* result, int j) {
    double dx[15], a[21], da[21], b[18], db[18], y[12], dy[12];
    for (int k=0;k<15;k++) dx[k]=(k==j);
    const double* in[2]={x,dx};
    double* out[2]={a,da};
    enter_map(in,out);
    in[0]=a;in[1]=da;
    out[0]=b;out[1]=db;
    #ifdef __CUDACC__
    #pragma unroll 1
    #endif
    for (int i=0;i<10;i++) {
        tick_map(in,out);
        for(int k=0;k<18;k++){a[k]=b[k];da[k]=db[k];}
    }
    out[0]=y;out[1]=dy;
    leave_map(in,out);
    for(int k=0;k<12;k++){
        if(j==0) result[k]=y[k];
        result[(j+1)*12+k]=dy[k];
    }
}
#ifdef __CUDACC__
__global__ void columns(const double* x,double* out,int n){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<15*n)column(x+(k/15)*15,out+(k/15)*192,k%15);
}
extern "C" int launch(const double* x,double* out,int n,cudaStream_t stream){
    columns<<<(15*n+127)/128,128,0,stream>>>(x,out,n);
    return (int)cudaGetLastError();
}
#else
int launch(const double* x,double* out,int n,void* stream){
    for(int i=0;i<n;i++)for(int j=0;j<15;j++)column(x+i*15,out+i*192,j);
    return 0;
}
#endif
"""
    )


class Tangents:
    def __init__(self, cuda=False, *, guarded=False):
        self.cuda = cuda
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / ("move.cu" if cuda else "move.c")
            src.write_text(source(guarded=guarded))
            lib = Path(folder) / "move.so"
            flags = (
                [
                    "nvcc",
                    "--fmad=false",
                    "-arch=sm_80",
                    "-Xcompiler=-fPIC,-ffp-contract=off",
                ]
                if cuda
                else [os.environ.get("CC", "cc"), "-ffp-contract=off", "-fPIC"]
            )
            subprocess.run(
                [*flags, "-shared", "-O3", str(src), "-o", str(lib)], check=True
            )
            self.library = ct.CDLL(str(lib))
        self.run = self.library.launch
        self.run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
        self.run.restype = ct.c_int

    def numpy(self, inputs):
        """Adapter for the CPU tree solver. Return values and all 15 columns."""
        import torch

        data = torch.from_numpy(np.ascontiguousarray(inputs))
        return self(data.cuda() if self.cuda else data).cpu().numpy()

    def __call__(self, inputs):
        import torch

        if (
            inputs.ndim != 2
            or inputs.shape[1] != 15
            or not 0 < len(inputs) < 2**27
            or inputs.dtype != torch.float64
            or inputs.is_cuda != self.cuda
            or not inputs.is_contiguous()
            or inputs.device.type not in ("cpu", "cuda")
            or inputs.requires_grad
        ):
            raise ValueError(
                "Expected a contiguous batch of 15 double inputs on the target device"
            )
        out = inputs.new_empty((len(inputs), 16, 12))
        if self.cuda and inputs.device.index != torch.cuda.current_device():
            raise ValueError("Unexpected CUDA device")
        stream = torch.cuda.current_stream().cuda_stream if self.cuda else None
        err = self.run(inputs.data_ptr(), out.data_ptr(), len(inputs), stream)
        if err:
            raise ArithmeticError(f"Kernel launch failed with status {err}")
        return out


def sample(seed):
    import torch

    from oslqg_bench.lq.binary_signals import BinarySignals
    from oslqg_bench.lq.flight_compiled import batch
    from oslqg_bench.lq.flight_history import FlightHistory, lifted
    from oslqg_bench.tasks import make_task

    from .flight_native import batch as starts

    t = FlightHistory(make_task("flight-bullet"), BinarySignals(30, seed, 0.03).paths)
    a = np.random.default_rng(seed).uniform(-0.8, 0.8, (len(t.edges), 6))
    states = np.empty((len(a) + 1, 24))
    states[-1] = lifted(starts(seed, 0)[0][0].numpy())
    for idx in t.levels:
        y, _ = batch(len(idx) * 2, monitor=True)(
            states[t.parent[idx]].reshape(-1, 12).T, a[idx].reshape(-1, 3).T
        )
        states[idx] = np.asarray(y).T.reshape(-1, 24)
    return torch.from_numpy(np.c_[states[t.parent].reshape(-1, 12), a.reshape(-1, 3)])


def reference(inputs):
    from oslqg_bench.lq.flight_compiled import batch

    x = inputs.numpy()
    y, J = batch(len(x))(x[:, :12].T, x[:, 12:].T)
    return np.concatenate(
        [np.asarray(y).T[:, None, :], np.asarray(J).T.reshape(-1, 15, 12)], axis=1
    )


def benchmark(seed, cuda):
    import torch

    torch.set_num_threads(1)
    inputs = sample(seed)
    expected = reference(inputs)
    target = Tangents(cuda)
    data = inputs.cuda() if cuda else inputs

    def check(out):
        np.testing.assert_allclose(out, expected, atol=1e-9, rtol=1e-9)
        return float(abs(out - expected).max())

    print(
        "seed",
        seed,
        "vehicles",
        len(inputs),
        "max error",
        check(target(data).cpu().numpy()),
        flush=True,
    )
    methods = {"reference": lambda: reference(inputs), "compiled": lambda: target(data)}
    if cuda:
        methods["transfer"] = lambda: target(inputs.cuda()).cpu()
    for name, fn in methods.items():
        result = fn()
        times = []
        for _ in range(10):
            if cuda:
                torch.cuda.synchronize()
            t0 = perf_counter()
            result = fn()
            if cuda:
                torch.cuda.synchronize()
            times.append(1000 * (perf_counter() - t0))
        err = check(result if isinstance(result, np.ndarray) else result.cpu().numpy())
        print(name, "median ms", np.median(times), "max error", err, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    benchmark(args.seed, args.cuda)
