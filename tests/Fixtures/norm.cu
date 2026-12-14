static __device__ double photon_div(double x, double y, int* status)
{
    if (y == 0.0) {
        atomicExch(status, 1);
        return 0.0;
    }
    return x / y;
}

extern "C" __global__ void photon_map(
    const double* input0,
    const double* input1,
    double* out,
    unsigned long long n,
    int* status)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double v0 = input0[i];
    double v1 = input1[i];
    out[i] = sqrt(((v0 * v0) + (v1 * v1)));
}
