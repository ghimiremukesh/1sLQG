// Ten-step planar homing. Both tracking problems use projected terminal
// position y; an acceleration u at depth k contributes b[k] u to y.
// Nodes are numbered breadth first, with three children per parent.
#include <vector>

namespace {
constexpr int depth = 10, leaves = 59049, parents = (leaves-1)/2;
constexpr double dt = 1.0/depth, r = .025*dt, w = .1*dt;
struct Vec {
    double x, y;
    Vec operator+(Vec b) const {return {x+b.x, y+b.y};}
    Vec operator-(Vec b) const {return {x-b.x, y-b.y};}
    Vec operator*(double a) const {return {a*x,a*y};}
    double dot(Vec b) const {return x*b.x+y*b.y;}
    double sq() const {return dot(*this);}
};
constexpr Vec goals[] = {{1,0},{-.5,.8660254037844386},{-.5,-.8660254037844386}};
struct Mat {
    double xx, xy, yy;
    Vec operator*(Vec a) const {return {xx*a.x+xy*a.y,xy*a.x+yy*a.y};}
    Mat operator*(double a) const {return {xx*a,xy*a,yy*a};}
    Mat operator+(Mat a) const {return {xx+a.xx,xy+a.xy,yy+a.yy};}
    Mat inv() const {return Mat{yy,-xy,xx}*(1./(xx*yy-xy*xy));}
};
struct Node {
    double mass[3], prob, cost[3];
    Vec mean, p, x, y;
    Mat P, Hinv;
};
}

extern "C" double gradient(const double *alpha, double *grad) {
    thread_local std::vector<Node> t(parents+leaves);
    for (auto &p : t[0].mass) p=1./3;
    t[0].prob=1.;
    double b[depth], gain[depth], tail=w;
    int start[depth+1]={};
    for(int k=0;k<depth;++k) start[k+1]=3*start[k]+1;
    for(int k=depth-1;k>=0;--k) {
        b[k]=(depth-k-.5)*dt*dt;
        tail+=b[k]*b[k];
        gain[k]=b[k]/tail;
    }
    for (int j=1;j<parents+leaves;++j) {
        auto &a=t[j];
        auto &parent=t[(j-1)/3];
        a.prob=0; a.mean={};
        for(int i=0;i<3;++i) {
            a.mass[i]=parent.mass[i]*alpha[9*((j-1)/3)+3*i+(j-1)%3];
            a.prob+=a.mass[i];
            a.mean=a.mean+goals[i]*a.mass[i];
        }
        a.mean=a.mean*(1./a.prob);
        if (j>=parents) {a.P={1,0,1}; a.p=a.mean;}
    }
    // P1 cost y' P y - 2 p' y + constant. Constants are recovered by rollout.
    for(int k=depth-1;k>=0;--k) for(int j=start[k];j<start[k+1];++j) {
        auto &a=t[j];
        a.P={}; a.p={};
        for(int l=1;l<=3;++l) {
            auto &c=t[3*j+l];
            Mat R{2*r,0,2*r};
            for(int i=0;i<3;++i) {
                Vec g=goals[i];
                R=R+Mat{g.x*g.x,g.x*g.y,g.y*g.y}*(-r*c.mass[i]/c.prob);
            }
            c.Hinv=(R+c.P*(b[k]*b[k])).inv();
            Vec e=c.Hinv*Vec{c.P.xx,c.P.xy}, f=c.Hinv*Vec{c.P.xy,c.P.yy};
            double q=c.prob/a.prob;
            a.P=a.P+Mat{(R*e).x,(R*e).y,(R*f).y}*q;
            a.p=a.p+(R*(c.Hinv*c.p))*q;
        }
    }
    // P2's isotropic tracking gain and conditional mean solve its Riccati pass.
    for(int k=0;k<depth;++k) for(int j=start[k];j<start[k+1];++j) {
        auto &a=t[j];
        for(int l=1;l<=3;++l) {
            auto &c=t[3*j+l];
            Vec u=(c.Hinv*(c.p-c.P*a.x))*b[k], v=(c.mean-a.y)*gain[k];
            c.x=a.x+u*b[k]; c.y=a.y+v*b[k];
            for(int i=0;i<3;++i) {
                double d=u.dot(goals[i]);
                c.cost[i]=r*(2*u.sq()-d*d)-w*v.sq();
                if (k==depth-1)
                    c.cost[i]+=(c.x-goals[i]).sq()-(c.y-goals[i]).sq();
            }
        }
    }
    // Envelope derivative for each type's softmax at each public history.
    for(int j=parents-1;j>=0;--j) for(int i=0;i<3;++i) {
        const int h=9*j+3*i;
        double avg=0;
        for(int l=0;l<3;++l) avg+=alpha[h+l]*t[3*j+l+1].cost[i];
        for(int l=0;l<3;++l) {
            auto &c=t[3*j+l+1];
            grad[h+l]=c.mass[i]*(c.cost[i]-avg);
        }
        t[j].cost[i]=(j?t[j].cost[i]:0.)+avg;
    }
    return (t[0].cost[0]+t[0].cost[1]+t[0].cost[2])/3.;
}
