#include "gcib_driver.slang"

void keepRate(int point, ITensor<double,2> value, IWTensor<double,2> saved)
{
    for(int c=0;c<31;c++) saved[point,c]=value[point,c];
}

// Build both first-order probes and the pair shifted by eps^2 u''/2.
void probeState(int point, double delta, int second, ITensor<double,2> base,
                ITensor<double,2> a, ITensor<double,2> plusRate,
                ITensor<double,2> minusRate, IWTensor<double,2> output)
{
    for(int c=0;c<31;c++) {
        double v=base[point,c]+delta*a[point,c];
        if(second!=0) v+=abs(delta)*(plusRate[point,c]-minusRate[point,c])/4;
        output[point,c]=v;
    }
}

void localRates(int row, ITensor<int,1> idx, double eps, ITensor<double,2> a,
                ITensor<double,2> plusRate, ITensor<double,2> minusRate,
                ITensor<double,2> shiftedPlus, ITensor<double,2> shiftedMinus,
                IWTensor<double,2> initial, IWTensor<double,2> linear,
                IWTensor<double,2> quadratic)
{
    int p=idx[row];
    for(int c=0;c<21;c++) {
        initial[row,c]=a[p,c];
        linear[row,c]=(plusRate[p,c]-minusRate[p,c])/(2*eps);
        quadratic[row,c]=(shiftedPlus[p,c]+shiftedMinus[p,c]-2*a[p,c])/(2*eps*eps);
    }
}

void useStage(int row, int frame, ITensor<int,1> idx, ITensor<double,3> samples,
              IRWTensor<double,2> field)
{
    for(int c=0;c<31;c++) field[idx[row],c]=samples[frame,row,c];
}
