// Specialize the vacuum solver only. Grid is (rho, 1, z), rho=(i+1/2)h.
#define VT_CARTOON 1
#include "tesseract_nr_gpu.slang"

#if defined(VT_CARTOON_MIXED) || defined(VT_CARTOON_FP64)
typedef double AxisScalar;
#else
typedef float AxisScalar;
#endif

// T_xx-T_yy and T_xy are O(rho^2). Extrapolate their smooth
// coefficients in rho^2 to the first cell, preserving the xy trace.
// One thread per z row, after the stage and before projection.
void cartoonAxisKernel(int row, int nx, IRWTensor<AxisScalar, 2> field)
{
    int p = row*nx;
#if defined(VT_CARTOON_MIXED) || defined(VT_CARTOON_FP64)
    const double w[3] = {double(1)/5, -double(1)/25, double(1)/245};
#else
    const float w[3] = {1.8/9.0, -1.0/25.0, 0.2/49.0};
#endif
    for (int base=0; base<=9; base+=9)
    {
        AxisScalar delta = 0;
        AxisScalar xy = 0;
        for (int k=0; k<3; ++k)
        {
            int q = p+k+1;
            delta += w[k]*(field[q,base]-field[q,base+4]);
            xy += w[k]*field[q,base+1];
        }
        AxisScalar trace = field[p,base]+field[p,base+4];
        field[p,base] = 0.5*(trace+delta);
        field[p,base+4] = 0.5*(trace-delta);
        field[p,base+1] = xy;
        field[p,base+3] = xy;
    }
}
