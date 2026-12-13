// Linear-storage Newton elimination. The root occupies index 0. Every other
// node stores its incoming controls, resulting state and conditional adjoint.
// The generated functions below are derivatives of the verified plant.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
#include "plant.h"

namespace {
using Row = std::array<double,10>;
struct Node {
    int parent;
    bool leaf = true;
    double mass[2]{}, weight, effort[2];
    double defect[4], jac[6][4], hessian[6][6];
    double adjoint_residual[4], action_residual[2];
    bool active[2];
    double b[2], K[2][4], p[4], P[4][4];
};
struct Residual {
    double max = 0, squared = 0;
    bool ambiguous = false;
    void add(double v) {
        if (!std::isfinite(v)) max = INFINITY;
        max = std::max(max,std::abs(v));
        squared += v*v;
    }
};

struct Tree {
    int count;
    std::vector<Node> nodes;
    bool native;
    const double *linear, *cost;
    double bound,tol;
    Tree(int n,bool native,const double *linear,const double *cost,double bound,double tol):
        count(n),nodes(n),native(native),linear(linear),cost(cost),bound(bound),tol(tol) {}

    // cost[0:4] is the terminal diagonal, followed by tau R_0,tau R_1,tau S.
    bool initialize(const int* parents,const double* masses) {
        for(int i=count-1;i>0;--i) {
            Node& e=nodes[i];
            e.parent=parents[i];
            if(e.parent<0 || e.parent>=i) return false;
            Node& h=nodes[e.parent];
            h.leaf=false;
            for(int k=0;k<2;++k) {
                if(e.leaf) e.mass[k]=masses[2*i+k];
                h.mass[k]+=e.mass[k];
            }
        }
        for(int i=1;i<count;++i) {
            Node& e=nodes[i]; const auto& h=nodes[e.parent];
            double m=e.mass[0]+e.mass[1];
            if(!(m>0)) return false;
            e.weight=m/(h.mass[0]+h.mass[1]);
            e.effort[0]=(e.mass[0]*cost[4]+e.mass[1]*cost[5])/m;
            e.effort[1]=-cost[6];
        }
        return true;
    }

    Residual evaluate(const std::vector<Row>& y) {
        Residual r;
        for(int i=1;i<count;++i) {
            auto& e=nodes[i];
            const auto& z=y[i];
            for(int j=0;j<4;++j)
                e.adjoint_residual[j]=(e.leaf ? cost[j]*z[j]:0)-z[6+j];
        }
        for(int i=1;i<count;++i) {
            auto& e=nodes[i]; auto& h=nodes[e.parent];
            const auto& z=y[i]; const auto& x=y[e.parent];
            double w[]={x[0],x[1],x[2],x[3],z[4],z[5]};
            if(native) {
                const double* in[]={w,z.data()+6};
                double* out[]={e.defect,e.jac[0],e.hessian[0]};
                transition(in,out,nullptr,nullptr,0);
            } else {
                for(int j=0;j<4;++j) {
                    double v=0;
                    for(int k=0;k<6;++k) {
                        e.jac[k][j]=linear[6*j+k];
                        v+=w[k]*e.jac[k][j];
                    }
                    e.defect[j]=v;
                }
            }
            for(int j=0;j<4;++j) {
                e.defect[j]-=z[j]; r.add(e.defect[j]);
            }
            for(int j=0;j<6;++j) {
                double f=0;
                for(int k=0;k<4;++k) f+=e.jac[j][k]*z[6+k];
                if(j<4) {
                    if(e.parent) h.adjoint_residual[j]+=e.weight*f;
                    continue;
                }
                int k=j-4;
                f+=e.effort[k]*z[j];
                double trial=z[j]-(k==0 ? f:-f);
                e.active[k]=std::abs(trial)>=bound;
                e.action_residual[k]=e.active[k] ? z[j]-std::copysign(bound,trial):f;
                if((e.active[k] ? std::abs(f):bound-std::abs(z[j]))<=10*tol)
                    r.ambiguous=true;
                r.add(e.action_residual[k]);
            }
        }
        for(int i=1;i<count;++i)
            for(double v:nodes[i].adjoint_residual) r.add(v);
        return r;
    }

    bool backward(const std::vector<Row>& y,double& margin) {
        margin=INFINITY;
        for(int i=0;i<count;++i) {
            auto& e=nodes[i];
            for(int a=0;a<4;++a) {
                e.p[a]=e.leaf ? cost[a]*y[i][a]:0;
                for(int b=0;b<4;++b) e.P[a][b]=e.leaf && a==b ? cost[a]:0;
            }
        }
        for(int i=count-1;i>0;--i) {
            auto& e=nodes[i]; auto& h=nodes[e.parent];
            double q[6],H[6][6];
            for(int j=0;j<6;++j) {
                double JP[4]{};
                q[j]=0;
                for(int a=0;a<4;++a) {
                    q[j]+=e.jac[j][a]*e.p[a];
                    for(int b=0;b<4;++b) JP[b]+=e.jac[j][a]*e.P[a][b];
                }
                for(int a=0;a<4;++a) q[j]+=JP[a]*e.defect[a];
                for(int k=0;k<6;++k) {
                    H[j][k]=e.hessian[j][k];
                    for(int a=0;a<4;++a) H[j][k]+=JP[a]*e.jac[k][a];
                }
                if(j>=4) {
                    H[j][j]+=e.effort[j-4];
                    q[j]+=e.effort[j-4]*y[i][j];
                }
            }
            // Binding rows prescribe the Newton displacement to the endpoint.
            for(int j=4;j<6;++j) {
                if(e.active[j-4]) {
                    for(double& v:H[j]) v=0;
                    H[j][j]=1;
                    q[j]=e.action_residual[j-4];
                } else margin=std::min(margin,j==4 ? H[j][j]:-H[j][j]);
            }
            double det=H[4][4]*H[5][5]-H[4][5]*H[5][4];
            if(!std::isfinite(det) || det==0) return false;
            for(int j=0;j<2;++j) {
                int k=5-j;
                double a=-H[k][k]/det, b=H[4+j][k]/det;
                e.b[j]=a*q[4+j]+b*q[k];
                for(int l=0;l<4;++l) e.K[j][l]=a*H[4+j][l]+b*H[k][l];
            }
            for(int j=0;j<4;++j) {
                h.p[j]+=e.weight*(q[j]+H[j][4]*e.b[0]+H[j][5]*e.b[1]);
                for(int k=0;k<4;++k)
                    h.P[j][k]+=e.weight*(H[j][k]+H[j][4]*e.K[0][k]+H[j][5]*e.K[1][k]);
            }
        }
        return true;
    }

    void forward(const std::vector<Row>& y,std::vector<Row>& dy) const {
        for(int i=1;i<count;++i) {
            const auto& e=nodes[i];
            auto& d=dy[i]; const auto& parent=dy[e.parent];
            for(int j=0;j<2;++j) {
                d[4+j]=e.b[j];
                for(int k=0;k<4;++k) d[4+j]+=e.K[j][k]*parent[k];
            }
            for(int a=0;a<4;++a) {
                d[a]=e.defect[a]+e.jac[4][a]*d[4]+e.jac[5][a]*d[5];
                for(int k=0;k<4;++k) d[a]+=e.jac[k][a]*parent[k];
            }
            for(int a=0;a<4;++a) {
                d[6+a]=e.p[a]-y[i][6+a];
                for(int k=0;k<4;++k) d[6+a]+=e.P[a][k]*d[k];
            }
        }
    }
};
} // namespace

extern "C" int solve_tree(int count,const int* parent,const double* masses,
        int native,const double* linear,const double* cost,double bound,
        double tol,int maxiter,double* data,double* gains,double* prices,double* info) {
    try {
        Tree tree(count,native,linear,cost,bound,tol);
        if(!tree.initialize(parent,masses)) return 1;
        std::vector<Row> y(count),dy(count),trial(count);
        for(int i=0;i<count;++i) std::copy_n(data+10*i,10,y[i].begin());
        auto residual=tree.evaluate(y);
        for(int it=0;it<=maxiter;++it) {
            info[0]=it; info[1]=residual.max;
            if(!std::isfinite(residual.squared)) return 2;
            if(!tree.backward(y,info[2])) return 3;
            if(residual.max<=tol) {
                if(residual.ambiguous) return 4;
                if(!(info[2]>0)) return 5;
                prices[0]=prices[1]=0;
                info[3]=0;
                for(int i=1;i<count;++i) {
                    const auto& e=tree.nodes[i];
                    const auto& z=y[i];
                    if(native && (std::abs(z[0])>=2.4 || std::abs(z[2])>=1.5707963267948966)) return 6;
                    for(int k=0;k<2;++k) {
                        if(std::abs(z[4+k])>bound+tol) return 7;
                        info[3]+=e.active[k];
                        double stage=cost[k+4]*z[4]*z[4]-cost[6]*z[5]*z[5];
                        if(e.leaf) for(int j=0;j<4;++j) stage+=cost[j]*z[j]*z[j];
                        prices[2*i+k]=prices[2*e.parent+k]+stage/2;
                        std::copy_n(e.K[k],4,gains+8*i+4*k);
                    }
                    std::copy(z.begin(),z.end(),data+10*i);
                }
                return 0;
            }
            if(it==maxiter) break;
            tree.forward(y,dy);
            bool accepted=false;
            for(double alpha=1;alpha>1e-8;alpha*=.5) {
                for(int i=0;i<count;++i)
                    for(int j=0;j<10;++j) trial[i][j]=y[i][j]+alpha*dy[i][j];
                auto next=tree.evaluate(trial);
                if(next.squared<residual.squared) {
                    residual=next;
                    y.swap(trial);
                    accepted=true;
                    break;
                }
            }
            if(!accepted) return 8;
        }
        return 9;
    } catch(...) {return 10;}
}
