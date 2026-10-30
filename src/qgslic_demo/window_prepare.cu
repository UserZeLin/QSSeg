extern "C" __global__ void prepare_windows(const double* gray, const double* hann,
    const int* indices, double* patches, double* energy, double* gradient,
    int count, int width, int columns, int stride, int side, double flat_threshold) {
    int batch=blockIdx.x, lane=threadIdx.x;
    if(batch>=count)return;
    int window=indices[batch], y0=(window/columns)*stride, x0=(window%columns)*stride;
    __shared__ double sums[256];
    __shared__ double energies[256];
    __shared__ double histogram[9];
    if(lane<9)histogram[lane]=0;
    double sum=0, en=0;
    int pixels=side*side;
    for(int j=lane;j<pixels;j+=blockDim.x)sum+=gray[(y0+j/side)*width+x0+j%side];
    sums[lane]=sum;
    __syncthreads();
    for(int step=blockDim.x/2;step;step/=2){if(lane<step)sums[lane]+=sums[lane+step];__syncthreads();}
    double mean=sums[0]/pixels;
    for(int j=lane;j<pixels;j+=blockDim.x)patches[batch*pixels+j]=(gray[(y0+j/side)*width+x0+j%side]-mean)*hann[j];
    int span=side-1;
    for(int j=lane;j<span*span;j+=blockDim.x){
        int p=(y0+j/span)*width+x0+j%span;
        double dx=gray[p+1]-gray[p], dy=gray[p+width]-gray[p];
        double mag=hypot(dx,dy);en+=dx*dx+dy*dy;
        int bin=8;double weight=flat_threshold;
        if(mag>flat_threshold){
            double angle=atan2(dy,dx);if(angle<0)angle+=6.283185307179586476925286766559;
            bin=min((int)(angle/6.283185307179586476925286766559*8),7);weight=mag;
        }
        atomicAdd(histogram+bin,weight);
    }
    energies[lane]=en;__syncthreads();
    for(int step=blockDim.x/2;step;step/=2){if(lane<step)energies[lane]+=energies[lane+step];__syncthreads();}
    if(lane==0)energy[window]=energies[0]/(span*span);
    if(lane<9)gradient[window*9+lane]=histogram[lane];
}

