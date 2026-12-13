// Keep the state and projected SSP-RK3 stages in double. The spatial
// operator sees a single rounded copy, never used as the next RK base.
#define VT_CARTOON_MIXED 1
#include "ccz4_cartoon.slang"

void cartoonRoundKernel(int point, ITensor<double, 2> source, IWTensor<float, 2> target)
{
    for (int c = 0; c < 31; ++c)
        target[point,c] = float(source[point,c]);
}

void cartoonMixedStageKernel(
    int point, double dt, double baseWeight, double evolvedWeight,
    ITensor<double, 2> baseState, ITensor<double, 2> stageState,
    ITensor<float, 2> rhs, IWTensor<double, 2> output)
{
    for (int c = 0; c < 31; ++c)
        output[point,c] = baseWeight * baseState[point,c]
            + evolvedWeight * (stageState[point,c] + dt * double(rhs[point,c]));
}

// For a symmetric metric, cofactors are symmetric too. Contracting them
// with A and dividing by det(g) gives the trace without a matrix solve.
double ctCofactors(in double g[9], out double co[9])
{
    co[0] = g[4]*g[8] - g[5]*g[5];
    co[4] = g[0]*g[8] - g[2]*g[2];
    co[8] = g[0]*g[4] - g[1]*g[1];
    co[1] = co[3] = g[2]*g[5] - g[1]*g[8];
    co[2] = co[6] = g[1]*g[5] - g[2]*g[4];
    co[5] = co[7] = g[1]*g[2] - g[0]*g[5];
    return g[0]*co[0] + g[1]*co[1] + g[2]*co[2];
}

void cartoonMixedProjectKernel(
    int point, ITensor<double, 2> stateInput,
    IWTensor<double, 2> stateOutput, IWTensor<double, 2> audit)
{
    double g[9] = {}, a[9] = {}, co[9] = {};
    for (int i = 0; i < 9; ++i)
    {
        int j = (i % 3)*3 + i/3;
        g[i] = 0.5*(stateInput[point,i] + stateInput[point,j]);
        a[i] = 0.5*(stateInput[point,9+i] + stateInput[point,9+j]);
    }
    double det = ctCofactors(g, co);
    // Vulkan pow supplies the FP32 seed. Refine det^(-1/3) in FP64.
    double scale = double(pow(float(max(det,1.e-12)), -1.0/3.0));
    for (int k = 0; k < 2; ++k)
        scale *= (4.0 - det*scale*scale*scale)/3.0;
    for (int i = 0; i < 9; ++i)
        g[i] *= scale;
    double projected = ctCofactors(g, co);
    double trace = 0.0;
    for (int i = 0; i < 9; ++i)
        trace += co[i]*a[i];
    double third = trace/(3.0*max(projected,1.e-12));
    double residual = 0.0;
    for (int i = 0; i < 9; ++i)
    {
        double value = a[i] - third*g[i];
        residual += co[i]*value;
        stateOutput[point,i] = g[i];
        stateOutput[point,9+i] = value;
    }
    for (int c = 18; c < 31; ++c)
    {
        double value = stateInput[point,c];
        stateOutput[point,c] = (c == 18 || c == 24) ? max(value,1.e-8) : value;
    }
    audit[point,0] = abs(projected-1.0);
    audit[point,1] = abs(residual)/max(projected,1.e-12);
    audit[point,2] = isfinite(projected) && det > 1.e-12 && projected > 1.e-12 ? 1.0 : 0.0;
}
