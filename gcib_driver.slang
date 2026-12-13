#include "gcib_modes.slang"

// Auxiliary interior on the initial conformally flat slice. Lowest-order
// slow source model: K and traceless A advance with their initial rates.
// Gamma and B are driven by the existing live shift RHS.
void driverRates(int row, ITensor<int,1> inactive, ITensor<double,2> initial,
                 ITensor<double,2> linear, ITensor<double,2> quadratic, double tau, int model, IRWTensor<double,2> rate)
{
    int p=inactive[row];
    for (int c=0;c<21;c++) {
        if (model>=2 && (c<9 || c==18)) continue;
        double v=initial[row,c];
        if (model==3) v+=tau*(linear[row,c]+tau*quadratic[row,c]);
        rate[p,c] = (model==3 || (c>=9 && c<18) || c==19) ? v : 0;
    }
    if (model==1) rate[p,24]=0;
}


// Sample the auxiliary model only on the interior stencil shell.
void copyBand(int row, int frame, ITensor<int,1> idx, ITensor<double,2> field,
              IRWTensor<double,3> samples)
{
    for(int c=0;c<31;++c) samples[frame,row,c]=field[idx[row],c];
}

void imposeBand(int row, int frame, double x, ITensor<int,1> idx,
                ITensor<double,3> samples, IRWTensor<double,2> field)
{
    double a=-(x-1)*(x-2)*(x-3)/6;
    double b=x*(x-2)*(x-3)/2;
    double c=-x*(x-1)*(x-3)/2;
    double d=x*(x-1)*(x-2)/6;
    for(int k=0;k<31;++k)
        field[idx[row],k]=a*samples[frame,row,k]+b*samples[frame+1,row,k]
                          +c*samples[frame+2,row,k]+d*samples[frame+3,row,k];
}
