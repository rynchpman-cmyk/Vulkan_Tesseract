#include "ccz4_cartoon.slang"

// Analytic probe, independent of SSP-RK and the projection.
void cartoonProbe(int point, int nx, int nz, float ih,
                  ITensor<float, 2> state, IWTensor<float, 2> result)
{
    result[point,0] = vtCCZ4Derivative(point,26,1,nx,1,nz,ih,ih,ih,4,state);
    result[point,1] = vtCCZ4Derivative(point,1,1,nx,1,nz,ih,ih,ih,4,state);
    result[point,2] = vtCCZ4SecondDerivative(point,24,1,1,nx,1,nz,ih,ih,ih,4,state);
    result[point,3] = vtCCZ4SecondDerivative(point,26,0,1,nx,1,nz,ih,ih,ih,4,state);
    result[point,4] = vtCCZ4SecondDerivative(point,25,1,1,nx,1,nz,ih,ih,ih,4,state);
    result[point,5] = vtCCZ4SecondDerivative(point,25,0,0,nx,1,nz,ih,ih,ih,4,state);
    result[point,6] = vtCCZ4Derivative(point,18,0,nx,1,nz,ih,ih,ih,4,state);
}
