#include "gcib_gauge.slang"

// Columns with odd axis parity carry a factor of sin(theta).
void modalFill(int row, int count, ITensor<int,1> donors, ITensor<int,1> ghosts,
               ITensor<double,3> weights, ITensor<double,2> background,
               IRWTensor<double,2> state)
{
    int g=ghosts[row];
    for (int c=0;c<31;++c) {
        int odd=ctParity(c)<0 ? 1 : 0;
        int bg=(c==18 ? 1 : (c==24 ? 2 : 0));
        double v=background[g,bg];
        for (int k=0;k<count;k++) {
            int q=donors[k];
            v+=weights[odd,row,k]*(state[q,c]-background[q,bg]);
        }
        state[g,c]=v;
    }
}

void vectorMode(int row, int nx, int nz, double ih, ITensor<int,1> points,
                ITensor<double,2> normals, ITensor<double,2> state,
                IRWTensor<double,2> measured)
{
    int p=points[row];
    double d[3];
    double dn=0;
    for (int i=0;i<3;i++) {
        d[i]=normals[row,0]*ctD(p,25+i,0,nx,nz,ih,ih,ctParity(25+i),state)
            +normals[row,2]*ctD(p,25+i,2,nx,nz,ih,ih,ctParity(25+i),state);
        dn+=d[i]*normals[row,i];
    }
    for (int j=0;j<3;j++)
        measured[row,j]=state[p,28+j]-d[j]-(sqrt(double(4)/3)-1)*dn*normals[row,j];
}

void filterMode(int row, int count, double scale, ITensor<int,1> points,
                ITensor<double,2> normals, ITensor<double,3> projection,
                ITensor<double,2> measured, IRWTensor<double,2> rate)
{
    int p=points[row];
    for (int j=0;j<3;j++) {
        double v=0;
        for (int i=0;i<count;i++)
            v+=projection[j==2 ? 0 : 1,row,i]*measured[i,j];
        double pen=scale*normals[row,3]*(v-measured[row,j]);
        rate[p,28+j]+=pen;
        rate[p,21+j]+=pen;
    }
}
