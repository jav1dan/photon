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
    const double* input2,
    double* out,
    unsigned long long n,
    int* status)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double v0 = input0[i];
    double v1 = input1[i];
    double v2 = input2[i];
    double v3;
    bool v4;
    long long v5;
    v3 = (-v0);
    v4 = ((v1 != __longlong_as_double(0x0000000000000000ULL)) && (!(v0 < v2)));
    if ((v0 == __longlong_as_double(0x0000000000000000ULL))) {
        v4 = false;
    }
    if ((v4 || (v2 > v0))) {
        v3 = photon_div(v3, v1, status);
    } else {
        if ((v1 <= v2)) {
            v3 = (v3 * static_cast<double>(2LL));
        } else {
            v3 = (v3 - __longlong_as_double(0x3ff0000000000000ULL));
        }
    }
    v5 = 2LL;
    for (int k = 0; k < 4; ++k, --v5) {
        v3 = (v3 + sin((v2 * static_cast<double>(v5))));
    }
    out[i] = (sqrt(v3) + pow(v0, static_cast<double>(2LL)));
}
