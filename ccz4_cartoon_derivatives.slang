// Cartesian SO(2) generator J applied to each index. A half turn
// changes sign once for each transverse index, including upper ones.
float ctSign(int i) { return i == 2 ? 1.0 : -1.0; }
float ctJ(int i) { return i == 0 ? -1.0 : (i == 1 ? 1.0 : 0.0); }
int ctOther(int i) { return i == 0 ? 1 : 0; }
int ctVector(int c)
{
    if (c >= 21 && c < 24) return c - 21;
    return c >= 25 ? (c - 25) % 3 : 2;
}
float ctParity(int c)
{
    return c < 18 ? ctSign((c / 3) % 3) * ctSign(c % 3) : ctSign(ctVector(c));
}
float ctRotate(int p, int c, ITensor<float, 2> f)
{
    if (c < 18)
    {
        int i = (c / 3) % 3;
        int j = c % 3;
        return ctJ(i) * f[p, c + 3*(ctOther(i)-i)]
             + ctJ(j) * f[p, c + ctOther(j)-j];
    }
    int k = ctVector(c);
    return ctJ(k) * f[p, c + ctOther(k)-k];
}

// Shift the five-node stencil inward at physical edges. Across the
// axis use reflected cell centres. Subtract the centre before summing.
int ctStart(int p, int a, int nx, int nz)
{
    return a == 0 ? min(-2, nx-5-p%nx) : clamp(-2, -(p/nx), nz-5-p/nx);
}
float ctWeight(int start, int k)
{
    const float edge[5] = {-25,48,-36,16,-3};
    const float nearEdge[5] = {-3,-10,18,-6,1};
    const float mid[5] = {1,-8,0,8,-1};
    if (start == 0) return edge[k];
    if (start == -1) return nearEdge[k];
    if (start == -3) return -nearEdge[4-k];
    if (start == -4) return -edge[4-k];
    return mid[k];
}
int ctPoint(int p, int a, int d, int nx)
{
    if (a == 2) return p + d*nx;
    int r = p%nx + d;
    return r < 0 ? p - p%nx - 1 - r : p+d;
}
float ctD(int p, int c, int a, int nx, int nz, float ix, float iz,
          float parity, ITensor<float, 2> f)
{
    int start = ctStart(p,a,nx,nz);
    float center = f[p,c];
    float sum = 0;
    for (int k=0; k<5; ++k)
    {
        int d = start+k;
        float sign = (a == 0 && p%nx+d < 0) ? parity : 1.0;
        sum += ctWeight(start,k) * (sign*f[ctPoint(p,a,d,nx),c]-center);
    }
    return sum * (a == 0 ? ix : iz)/12.0;
}
float vtCCZ4Derivative(int p,int c,int a,int nx,int ny,int nz,
    float ix,float iy,float iz,int order,ITensor<float, 2> f)
{
    if (a == 1) return ctRotate(p,c,f)*ix/(float(p%nx)+0.5);
    return ctD(p,c,a,nx,nz,ix,iz,ctParity(c),f);
}

// Only lapse and shift Hessians occur in the vacuum RHS.
// d_yy = d_r/r + J^2/r^2, d_ay = J(d_a - delta_ar/r)/r.
float vtCCZ4SecondDerivative(int p,int c,int a,int b,int nx,int ny,int nz,
    float ix,float iy,float iz,int order,ITensor<float, 2> f)
{
    float ir = ix/(float(p%nx)+0.5);
    int i = ctVector(c);
    if (a == 1 && b == 1)
        return ir*(ctD(p,c,0,nx,nz,ix,iz,ctParity(c),f)
            - (i == 2 ? 0.0 : ir*f[p,c]));
    if (a == 1 || b == 1)
    {
        if (i == 2) return 0;
        int t = a == 1 ? b : a;
        int j = c + ctOther(i)-i;
        return ir*ctJ(i)*(ctD(p,j,t,nx,nz,ix,iz,ctParity(j),f)
            - (t == 0 ? ir*f[p,j] : 0.0));
    }
    // The radiative kernel replaces the outermost RHS.
    if (p%nx == nx-1 || p/nx == 0 || p/nx == nz-1) return 0;
    int start = ctStart(p,a,nx,nz);
    float sum = 0;
    // Compose first derivatives, as in the 3D solver. A radial
    // derivative reverses the parity of the inner field.
    for (int k=0; k<5; ++k)
    {
        int d = start+k;
        int q = ctPoint(p,a,d,nx);
        float parity = ctParity(c);
        float sign = (a == 0 && p%nx+d < 0) ? (b == 0 ? -parity : parity) : 1.0;
        sum += ctWeight(start,k)*sign*ctD(q,c,b,nx,nz,ix,iz,parity,f);
    }
    return sum*(a == 0 ? ix : iz)/12.0;
}

float vtCCZ4MetricDerivative(int p,int row,int col,int a,bool physical,
    int nx,int ny,int nz,float ix,float iy,float iz,int order,ITensor<float, 2> f)
{
    int c = row*3+col;
    // Differentiate W and g_tilde separately. Differencing g_tilde/W^2
    // directly samples the puncture singularity across the FD4 stencil.
    float dg = vtCCZ4Derivative(p,c,a,nx,ny,nz,ix,iy,iz,order,f);
    if (!physical) return dg;
    float w = max(f[p,18],1.e-8);
    float dw = vtCCZ4Derivative(p,18,a,nx,ny,nz,ix,iy,iz,order,f);
    return (dg - 2.0*f[p,c]*dw/w)/(w*w);
}

// The cached physical connection transforms as a rank-three tensor
// under a constant Cartesian rotation. Columns 27..29 hold Z_i.
float vtCCZ4ConnectionDerivative(int p,int a,int i,int j,int k,bool physical,
    int nx,int ny,int nz,float ix,float iy,float iz,int order,ITensor<float, 2> f)
{
    int c = i*9+j*3+k;
    if (a != 1) return ctD(p,c,a,nx,nz,ix,iz,ctSign(i)*ctSign(j)*ctSign(k),f);
    return (ctJ(i)*f[p,c+9*(ctOther(i)-i)] + ctJ(j)*f[p,c+3*(ctOther(j)-j)]
        + ctJ(k)*f[p,c+ctOther(k)-k])*ix/(float(p%nx)+0.5);
}
float vtCCZ4ZDerivative(int p,int a,int i,int nx,int ny,int nz,
    float ix,float iy,float iz,int order,ITensor<float, 2> f)
{
    if (a != 1) return ctD(p,27+i,a,nx,nz,ix,iz,ctSign(i),f);
    return ctJ(i)*f[p,27+ctOther(i)]*ix/(float(p%nx)+0.5);
}
