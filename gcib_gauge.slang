#include "gcib_static.slang"

// Frozen flat conformal principal block, default Gamma-driver coefficient 1.
// Increasing radius goes from the hole into the computational domain.
void shiftPenalty(int row, int nx, int nz, double ih, double gain, double coupled, int localFit,
                  ITensor<int,1> points, ITensor<double,2> normals,
                  ITensor<double,2> target, int frame, double fraction,
                  ITensor<double,2> state, IRWTensor<double,2> rate)
{
    int p=points[row];
    double d[3];
    double dn=0;
    for (int i=0;i<3;i++) {
        d[i]=normals[row,0]*ctD(p,25+i,0,nx,nz,ih,ih,ctParity(25+i),state)
            +normals[row,2]*ctD(p,25+i,2,nx,nz,ih,ih,ctParity(25+i),state);
        dn+=d[i]*normals[row,i];
    }
    for (int j=0;j<3;j++) {
        double cd=d[j]+(sqrt(double(4)/3)-1)*dn*normals[row,j];
        double w=state[p,28+j]-cd;
        double want=target[frame,3*row+j]*(1-fraction)+target[frame+1,3*row+j]*fraction;
        if (localFit!=0) {
            double v=0;
            for (int k=4;k>=0;--k)
                v=v*(1-normals[row,3])*2+target[0,k];
            want=normals[row,j]*v;
        }
        double penalty=gain*ih*normals[row,3]*(w-want);
        rate[p,28+j]-=penalty;
        rate[p,21+j]-=coupled*penalty;
    }
}

// Spherical control only. Fit beta_r and B_r against (r-R)/h using
// retained cells, then form the coefficients of B_r - c_L d_r beta_r.
void fitIncoming(int k, int count, double ih, ITensor<double,2> pinv,
                 ITensor<int,1> donors, ITensor<double,2> radial,
                 ITensor<double,2> state, IRWTensor<double,2> coeff)
{
    double v=0;
    for (int i=0;i<count;i++) {
        int p=donors[i];
        double b=radial[i,0]*state[p,28]+radial[i,1]*state[p,30];
        double beta=radial[i,0]*state[p,25]+radial[i,1]*state[p,27];
        v+=pinv[k,i]*b;
        if (k<4) v-=sqrt(double(4)/3)*ih*(k+1)*pinv[k+1,i]*beta;
    }
    coeff[0,k]=v;
}

// Project the *measured* incoming mode onto a smooth spherical profile.
// Use the identical derivative as shiftPenalty, with no second extrapolation.
void measureShift(int row, int nx, int nz, double ih, ITensor<int,1> points,
                  ITensor<double,2> normals, ITensor<double,2> state,
                  IRWTensor<double,1> measured)
{
    int p=points[row];
    double v=0;
    for (int i=0;i<3;i+=2) {
        double d=normals[row,0]*ctD(p,25+i,0,nx,nz,ih,ih,ctParity(25+i),state)
                +normals[row,2]*ctD(p,25+i,2,nx,nz,ih,ih,ctParity(25+i),state);
        v+=normals[row,i]*(state[p,28+i]-sqrt(double(4)/3)*d);
    }
    measured[row]=v;
}
void projectShift(int k, int count, ITensor<double,2> fit, ITensor<double,1> measured,
                  IRWTensor<double,2> coeff)
{
    double v=0;
    for (int i=0;i<count;i++) v+=fit[k,i]*measured[i];
    coeff[0,k]=v;
}
