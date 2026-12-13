#include "ccz4_cartoon_fp64.slang"

// Donors are always exterior, so no read depends on another thread's write.
void fillShell(int row, ITensor<int,2> cells, ITensor<double,2> weights,
               ITensor<double,1> background, IRWTensor<double,2> field)
{
    for (int c=0; c<31; ++c) {
        double scale=(c==18 || c==24) ? 1.0 : 0.0;
        double v=scale*background[cells[row,0]];
        for (int k=0; k<12; ++k)
            v += weights[row,k]*(field[cells[row,k+1],c]-scale*background[cells[row,k+1]]);
        field[cells[row,0],c]=v;
    }
}

void maskRate(int row, ITensor<int,1> inactive, IRWTensor<double,2> rate)
{
    for (int c=0; c<31; ++c) rate[inactive[row],c]=0;
}

void gcProbe(int point, int nx, int nz, double ih, ITensor<double,2> state,
             IWTensor<double,2> result)
{
    result[point,0]=vtCCZ4Derivative(point,24,0,nx,1,nz,ih,ih,ih,4,state);
    result[point,1]=vtCCZ4SecondDerivative(point,24,2,2,nx,1,nz,ih,ih,ih,4,state);
    result[point,2]=vtCCZ4SecondDerivative(point,2,0,0,nx,1,nz,ih,ih,ih,4,state);
    result[point,3]=vtCCZ4Derivative(point,1,1,nx,1,nz,ih,ih,ih,4,state);
}
