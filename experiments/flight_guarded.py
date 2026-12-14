"""Experimental FP64 Jacobians for moves with pinned controller outputs."""

import ctypes as ct

import numpy as np

from .flight_tangents import Tangents

# One row holds the state, command, 30 optional controls, a scatter map
# to the original pin order, and a reset flag. j=-1 is the host forward pass.
body = r"""
DEV void guarded_column(const double* x, double* out, int j, int width){
    double dx[15], a[21], da[21], b[18], db[18], y[12], dy[12];
    for(int k=0;k<15;k++)dx[k]=(k==j);
    const double* in[2]={x,dx};
    double* res[2]={a,da};
    enter_map(in,res);
    in[0]=a;in[1]=da;
    res[0]=b;res[1]=db;
    #ifdef __CUDACC__
    #pragma unroll 1
    #endif
    for(int t=0;t<10;t++){
        for(int k=0;k<3;k++){
            int idx=3*t+k;
            int pin=(int)x[45+idx];
            double h=x[12+k]-a[3+k];
            double dh=dx[12+k]-da[3+k];
            if(pin>=0){
                if(j<=0)out[12+pin]=h;
                if(j>=0)out[(j+1)*width+12+pin]=dh;
                a[18+k]=x[15+idx];
                da[18+k]=(j==15+pin);
            }else{
                double scale=fabs(h)<1. ? 1. : 0.;
                if(fabs(h)==1.)scale=(x[75]!=0. && idx<5)?1.:0.5;
                a[18+k]=fmin(1.,fmax(-1.,h));
                da[18+k]=scale*dh;
            }
        }
        override_map(in,res);
        for(int k=0;k<18;k++){a[k]=b[k];da[k]=db[k];}
    }
    res[0]=y;res[1]=dy;
    leave_map(in,res);
    for(int k=0;k<12;k++){
        if(j<=0)out[k]=y[k];
        if(j>=0)out[(j+1)*width+k]=dy[k];
    }
}
#ifdef __CUDACC__
__global__ void guarded_columns(const double* x,double* out,int n,int m){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid<n*(15+m)){
        int row=tid/(15+m);
        guarded_column(x+row*76,out+row*(16+m)*(12+m),tid%(15+m),12+m);
    }
}
extern "C" int guards(const double* x,double* out,int n,int m,cudaStream_t stream){
    guarded_columns<<<(n*(15+m)+63)/64,64,0,stream>>>(x,out,n,m);
    return (int)cudaGetLastError();
}
extern "C"
#else
int guards(const double* x,double* out,int n,int m,void* stream){
    for(int i=0;i<n;i++)for(int j=0;j<15+m;j++)
        guarded_column(x+i*76,out+i*(16+m)*(12+m),j,12+m);
    return 0;
}
#endif
void propagate(const double* x,double* out,int n,int m){
    for(int i=0;i<n;i++)guarded_column(x+i*76,out+i*(12+m),-1,12+m);
}
"""


class GuardedTangents(Tangents):
    def __init__(self, cuda=False):
        super().__init__(cuda, guarded=True)
        self.forward = self.library.propagate
        self.forward.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
        self.forward.restype = None
        self.columns = self.library.guards
        self.columns.argtypes = [*self.forward.argtypes, ct.c_void_p]
        self.columns.restype = ct.c_int

    def special(self, data, m):
        import torch

        if (
            data.ndim != 2
            or data.shape[1] != 76
            or data.dtype != np.float64
            or not data.flags.c_contiguous
            or not 0 < len(data) < 1_000_000
            or not isinstance(m, int)
            or not 0 <= m <= 30
        ):
            raise ValueError("Invalid guarded inputs")
        ids = data[:, 45:75]
        if not ((ids >= -1) & (ids < m) & (ids == np.floor(ids))).all():
            raise ValueError("Invalid guard index")
        z = torch.from_numpy(data)
        if self.cuda:
            z = z.cuda()
        result = z.new_zeros((len(z), 16 + m, 12 + m))
        stream = torch.cuda.current_stream().cuda_stream if self.cuda else None
        status = self.columns(z.data_ptr(), result.data_ptr(), len(z), m, stream)
        if status:
            raise ArithmeticError("Failed controller derivative launch")
        return result.cpu().numpy()

    def prepare(self, switches):
        return GuardBatch(self, switches)


class GuardBatch:
    """Scatter only after checking the projected values against the host pass."""

    def __init__(self, kernel, sw):
        self.sw = sw
        self.kernel = kernel
        tree = sw.pattern.tree
        pairs = set(sw.groups)
        if tree.at_reset:
            pairs.update((e, v) for e in tree.levels[0] for v in (0, 1))
        self.pairs = sorted(pairs)
        n = len(pairs)
        self.m = max(map(len, sw.groups.values()), default=0)
        self.data = np.zeros((n, 76))
        self.data[:, 45:75] = -1
        self.results = np.empty((n, 12 + self.m))
        self.by_depth = {}
        self.controls = {}
        for row, (e, v) in enumerate(self.pairs):
            self.by_depth.setdefault(tree.depth[e], []).append(row)
            self.data[row, 75] = tree.at_reset and tree.parent[e] < 0
            for local, i in enumerate(sw.groups.get((e, v), ())):
                t, d = sw.spec[i][2:4]
                self.data[row, 45 + 3 * t + d] = local
                self.controls.setdefault(tree.depth[e], []).append(
                    (row, 15 + 3 * t + d, i)
                )

    def apply(self, idx, x, a):
        tree = self.sw.pattern.tree
        rows = self.by_depth.get(tree.depth[idx[0]])
        if not rows:
            return
        for row in rows:
            e, v = self.pairs[row]
            self.data[row, :12] = x[tree.parent[e], v]
            self.data[row, 12:15] = a[e, 3 * v : 3 * v + 3]
        for row, col, i in self.controls.get(tree.depth[idx[0]], ()):
            self.data[row, col] = self.sw.pinned[i]
        start = rows[0]
        if rows[-1] != start + len(rows) - 1:
            raise ValueError("Expected depth-ordered edges")
        self.kernel.forward(
            self.data[start:].ctypes.data,
            self.results[start:].ctypes.data,
            len(rows),
            self.m,
        )
        for row in rows:
            e, v = self.pairs[row]
            x[e, v] = self.results[row, :12]

    def finish(self, jac):
        if not self.pairs:
            return
        sw = self.sw
        out = self.kernel.special(self.data, self.m)
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite guarded projection")
        for row, (e, v) in enumerate(self.pairs):
            ids = sw.groups.get((e, v), [])
            k = len(ids)
            y = self.results[row, : 12 + k]
            if (
                not np.isfinite(y).all()
                or np.max(abs(out[row, 0, : 12 + k] - y)) > 1e-10
            ):
                raise ArithmeticError("Inconsistent guarded transition")
            D = out[row, 1 : 16 + k, : 12 + k].T
            jac[e, v] = D[:12, :15]
            if ids:
                sw.cache[e, v] = D
                sw.values[ids] = sw.sign[ids] * y[12:] - 1
