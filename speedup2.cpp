#include <iostream>
#include <vector>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

using namespace std;
using namespace std::chrono;

// ---- Flatten / Unflatten helpers ----

double *flatten2D(const vector<vector<double>> &mat)
{
    int rows = mat.size();
    int cols = mat[0].size();
    double *flat = new double[rows * cols];
    for (int i = 0; i < rows; i++)
        memcpy(flat + i * cols, mat[i].data(), cols * sizeof(double));
    return flat;
}

vector<vector<double>> unflatten2D(const double *flat, int rows, int cols)
{
    vector<vector<double>> mat(rows, vector<double>(cols));
    for (int i = 0; i < rows; i++)
        memcpy(mat[i].data(), flat + i * cols, cols * sizeof(double));
    return mat;
}

// ---- Convolution functions (all operate on flat arrays) ----

void convolve2D(const double *flat_image, const double *flat_kernel,
                double *flat_output, int n, int k)
{
    int pad = k / 2;
    memset(flat_output, 0, n * n * sizeof(double));

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            double sum = 0.0;

            for (int ki = 0; ki < k; ki++)
            {
                for (int kj = 0; kj < k; kj++)
                {
                    int ii = i + ki - pad;
                    int jj = j + kj - pad;

                    // zero padding
                    if (ii >= 0 && ii < n && jj >= 0 && jj < n)
                    {
                        sum += flat_image[ii * n + jj] * flat_kernel[ki * k + kj];
                    }
                }
            }

            flat_output[i * n + j] = sum;
        }
    }
}

// Register hint version
void convolve2D_with_registers(const double *flat_image, const double *flat_kernel,
                               double *flat_output, int n, int k)
{
    int pad = k / 2;
    memset(flat_output, 0, n * n * sizeof(double));

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            register double sum = 0.0;

            for (int ki = 0; ki < k; ki++)
            {
                for (int kj = 0; kj < k; kj++)
                {
                    register int ii = i + ki - pad;
                    register int jj = j + kj - pad;

                    if (ii >= 0 && ii < n && jj >= 0 && jj < n)
                    {
                        sum += flat_image[ii * n + jj] * flat_kernel[ki * k + kj];
                    }
                }
            }

            flat_output[i * n + j] = sum;
        }
    }
}

// Unrolled 3x3 kernel version
void convolve2D_for_k3(const double *flat_image, const double *flat_kernel,
                       double *flat_output, int n, int k)
{
    memset(flat_output, 0, n * n * sizeof(double));

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            double sum = 0.0;

            // Unrolled 3x3 kernel, pad=1
            if (i - 1 >= 0 && j - 1 >= 0)
                sum += flat_image[(i - 1) * n + (j - 1)] * flat_kernel[0 * k + 0];
            if (i - 1 >= 0)
                sum += flat_image[(i - 1) * n + j] * flat_kernel[0 * k + 1];
            if (i - 1 >= 0 && j + 1 < n)
                sum += flat_image[(i - 1) * n + (j + 1)] * flat_kernel[0 * k + 2];

            if (j - 1 >= 0)
                sum += flat_image[i * n + (j - 1)] * flat_kernel[1 * k + 0];
            sum += flat_image[i * n + j] * flat_kernel[1 * k + 1];
            if (j + 1 < n)
                sum += flat_image[i * n + (j + 1)] * flat_kernel[1 * k + 2];

            if (i + 1 < n && j - 1 >= 0)
                sum += flat_image[(i + 1) * n + (j - 1)] * flat_kernel[2 * k + 0];
            if (i + 1 < n)
                sum += flat_image[(i + 1) * n + j] * flat_kernel[2 * k + 1];
            if (i + 1 < n && j + 1 < n)
                sum += flat_image[(i + 1) * n + (j + 1)] * flat_kernel[2 * k + 2];

            flat_output[i * n + j] = sum;
        }
    }
}

// SIMD (AVX) version
// functions used : https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#
// https://acl.inf.ethz.ch/teaching/fastcode/2022/slides/07-simd-avx.pdf
void convolve2D_with_SIMD(const double *flat_image, const double *flat_kernel,
                          double *flat_output, int n, int k)
{
    const int pad = k / 2;
    memset(flat_output, 0, n * n * sizeof(double));

    // Interior pixels — vectorized across j with AVX (4 doubles at a time)
    for (int i = pad; i < n - pad; i++)
    {
        int j = pad;
        // Process 4 output columns at a time
        for (; j + 3 < n - pad; j += 4)
        {
            __m256d vsum = _mm256_setzero_pd();
            for (int ki = 0; ki < k; ki++)
            {
                const double *img_row = flat_image + (i + ki - pad) * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    // img[j], img[j+1], img[j+2], img[j+3]
                    __m256d vimg = _mm256_loadu_pd(&img_row[j + kj - pad]);
                    __m256d vker = _mm256_set1_pd(kern_row[kj]);
                    vsum = _mm256_add_pd(vsum, _mm256_mul_pd(vimg, vker));
                }
            }
            _mm256_storeu_pd(&flat_output[i * n + j], vsum);
        }
        // Scalar remainder for leftover interior columns
        for (; j < n - pad; j++)
        {
            double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *img_row = flat_image + (i + ki - pad) * n + (j - pad);
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                    sum += img_row[kj] * kern_row[kj];
            }
            flat_output[i * n + j] = sum;
        }
    }

    // Border pixels (scalar, with bounds checking)
    for (int i = 0; i < n; i++)
    {
        if (i >= pad && i < n - pad)
            continue; // already handled
        for (int j = 0; j < n; j++)
        {
            double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                int ii = i + ki - pad;
                if (ii < 0 || ii >= n)
                    continue;
                const double *img_row = flat_image + ii * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    int jj = j + kj - pad;
                    if (jj >= 0 && jj < n)
                        sum += img_row[jj] * kern_row[kj];
                }
            }
            flat_output[i * n + j] = sum;
        }
    }
    // Left/right border columns in interior rows
    for (int i = pad; i < n - pad; i++)
    {
        for (int jj = 0; jj < pad; jj++)
        {
            double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *img_row = flat_image + (i + ki - pad) * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    int col = jj + kj - pad;
                    if (col >= 0 && col < n)
                        sum += img_row[col] * kern_row[kj];
                }
            }
            flat_output[i * n + jj] = sum;
        }
        for (int jj = n - pad; jj < n; jj++)
        {
            double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *img_row = flat_image + (i + ki - pad) * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    int col = jj + kj - pad;
                    if (col >= 0 && col < n)
                        sum += img_row[col] * kern_row[kj];
                }
            }
            flat_output[i * n + jj] = sum;
        }
    }
}

// Maximum speedup: separated border/interior, loop reordering for cache, register variables
void convolve2D_optimized(const double *flat_image, const double *flat_kernel,
                          double *flat_output, int n, int k)
{
    const int pad = k / 2;
    memset(flat_output, 0, n * n * sizeof(double));

    // Interior pixels (no bounds checking needed)
    for (int i = pad; i < n - pad; i++)
    {
        double *out_row = flat_output + i * n;
        for (int j = pad; j < n - pad; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *img_row = flat_image + (i + ki - pad) * n + (j - pad);
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    sum += img_row[kj] * kern_row[kj];
                }
            }
            out_row[j] = sum;
        }
    }

    // Border pixels (with bounds checking)
    // Top rows
    for (int i = 0; i < pad; i++)
    {
        for (int j = 0; j < n; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                register int ii = i + ki - pad;
                if (ii < 0 || ii >= n)
                    continue;
                const double *img_row = flat_image + ii * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int jj = j + kj - pad;
                    if (jj >= 0 && jj < n)
                        sum += img_row[jj] * kern_row[kj];
                }
            }
            flat_output[i * n + j] = sum;
        }
    }
    // Bottom rows
    for (int i = n - pad; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                register int ii = i + ki - pad;
                if (ii < 0 || ii >= n)
                    continue;
                const double *img_row = flat_image + ii * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int jj = j + kj - pad;
                    if (jj >= 0 && jj < n)
                        sum += img_row[jj] * kern_row[kj];
                }
            }
            flat_output[i * n + j] = sum;
        }
    }
    // Left/right columns in interior rows
    for (int i = pad; i < n - pad; i++)
    {
        for (int j = 0; j < pad; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *img_row = flat_image + (i + ki - pad) * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int jj = j + kj - pad;
                    if (jj >= 0 && jj < n)
                        sum += img_row[jj] * kern_row[kj];
                }
            }
            flat_output[i * n + j] = sum;
        }
        for (int j = n - pad; j < n; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *img_row = flat_image + (i + ki - pad) * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int jj = j + kj - pad;
                    if (jj >= 0 && jj < n)
                        sum += img_row[jj] * kern_row[kj];
                }
            }
            flat_output[i * n + j] = sum;
        }
    }
}

// Software prefetch version
void convolve2D_with_prefetch(const double *flat_image, const double *flat_kernel,
                              double *flat_output, int n, int k)
{
    const int pad = k / 2;
    memset(flat_output, 0, n * n * sizeof(double));

    // Interior pixels — prefetch upcoming image rows
    for (int i = pad; i < n - pad; i++)
    {
        double *out_row = flat_output + i * n;

        // Prefetch all kernel-related image rows for the NEXT output row
        if (i + 1 < n - pad)
        {
            for (int ki = 0; ki < k; ki++)
            {
                const double *next_row = flat_image + (i + 1 + ki - pad) * n;
                // Prefetch the beginning and middle of the row into L1 cache
                _mm_prefetch(reinterpret_cast<const char *>(next_row), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(next_row + n / 2), _MM_HINT_T0);
            }
        }

        for (int j = pad; j < n - pad; j++)
        {
            // Prefetch image data a few columns ahead for the current row set
            if (j + 8 < n - pad)
            {
                for (int ki = 0; ki < k; ki++)
                {
                    const double *ahead = flat_image + (i + ki - pad) * n + (j + 8 - pad);
                    _mm_prefetch(reinterpret_cast<const char *>(ahead), _MM_HINT_T0);
                }
            }

            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *img_row = flat_image + (i + ki - pad) * n + (j - pad);
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    sum += img_row[kj] * kern_row[kj];
                }
            }
            out_row[j] = sum;
        }
    }

    // Border pixels (with bounds checking)
    for (int i = 0; i < pad; i++)
    {
        for (int j = 0; j < n; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                register int ii = i + ki - pad;
                if (ii < 0 || ii >= n)
                    continue;
                const double *img_row = flat_image + ii * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int jj = j + kj - pad;
                    if (jj >= 0 && jj < n)
                        sum += img_row[jj] * kern_row[kj];
                }
            }
            flat_output[i * n + j] = sum;
        }
    }
    for (int i = n - pad; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                register int ii = i + ki - pad;
                if (ii < 0 || ii >= n)
                    continue;
                const double *img_row = flat_image + ii * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int jj = j + kj - pad;
                    if (jj >= 0 && jj < n)
                        sum += img_row[jj] * kern_row[kj];
                }
            }
            flat_output[i * n + j] = sum;
        }
    }
    for (int i = pad; i < n - pad; i++)
    {
        for (int j = 0; j < pad; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *img_row = flat_image + (i + ki - pad) * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int jj = j + kj - pad;
                    if (jj >= 0 && jj < n)
                        sum += img_row[jj] * kern_row[kj];
                }
            }
            flat_output[i * n + j] = sum;
        }
        for (int j = n - pad; j < n; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *img_row = flat_image + (i + ki - pad) * n;
                const double *kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int jj = j + kj - pad;
                    if (jj >= 0 && jj < n)
                        sum += img_row[jj] * kern_row[kj];
                }
            }
            flat_output[i * n + j] = sum;
        }
    }
}

// Ultimate combined: SIMD (AVX) + prefetch + pointers + registers
void convolve2D_ultimate(const double *__restrict__ flat_image, const double *__restrict__ flat_kernel,
                         double *__restrict__ flat_output, int n, int k)
{
    const int pad = k / 2;
    memset(flat_output, 0, n * n * sizeof(double));

    // ---- Interior pixels: SIMD + prefetch + pointer arithmetic + registers ----
    for (int i = pad; i < n - pad; i++)
    {
        double *__restrict__ out_ptr = flat_output + i * n + pad;

        // Prefetch image rows for the NEXT output row into L1
        if (i + 1 < n - pad)
        {
            for (int ki = 0; ki < k; ki++)
            {
                const double *next_row = flat_image + (i + 1 + ki - pad) * n;
                _mm_prefetch(reinterpret_cast<const char *>(next_row), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(next_row + 64 / sizeof(double)), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(next_row + n / 2), _MM_HINT_T0);
            }
        }

        register int j = pad;
        const int j_end_simd = n - pad - 3; // last j where we can do a full AVX store
        const int j_end = n - pad;

        // Vectorized: 4 output columns at a time
        for (; j < j_end_simd; j += 4, out_ptr += 4)
        {
            __m256d vsum = _mm256_setzero_pd();

            // Prefetch image data a few columns ahead for each kernel row
            if (j + 8 < j_end)
            {
                for (int ki = 0; ki < k; ki++)
                {
                    const double *ahead = flat_image + (i + ki - pad) * n + (j + 8 - pad);
                    _mm_prefetch(reinterpret_cast<const char *>(ahead), _MM_HINT_T0);
                }
            }

            for (int ki = 0; ki < k; ki++)
            {
                const double *__restrict__ img_row = flat_image + (i + ki - pad) * n + (j - pad);
                const double *__restrict__ kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    __m256d vimg = _mm256_loadu_pd(img_row + kj);
                    __m256d vker = _mm256_set1_pd(kern_row[kj]);
                    vsum = _mm256_fmadd_pd(vimg, vker, vsum);
                }
            }
            _mm256_storeu_pd(out_ptr, vsum);
        }

        // Scalar remainder for leftover interior columns
        for (; j < j_end; j++, out_ptr++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *__restrict__ img_row = flat_image + (i + ki - pad) * n + (j - pad);
                const double *__restrict__ kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                    sum += img_row[kj] * kern_row[kj];
            }
            *out_ptr = sum;
        }
    }

    // ---- Border pixels (scalar with bounds checking) ----
    // Top rows
    for (int i = 0; i < pad; i++)
    {
        double *__restrict__ out_ptr = flat_output + i * n;
        for (int j = 0; j < n; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                register int ii = i + ki - pad;
                if (ii < 0 || ii >= n)
                    continue;
                const double *__restrict__ img_row = flat_image + ii * n;
                const double *__restrict__ kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int jj = j + kj - pad;
                    if (jj >= 0 && jj < n)
                        sum += img_row[jj] * kern_row[kj];
                }
            }
            out_ptr[j] = sum;
        }
    }
    // Bottom rows
    for (int i = n - pad; i < n; i++)
    {
        double *__restrict__ out_ptr = flat_output + i * n;
        for (int j = 0; j < n; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                register int ii = i + ki - pad;
                if (ii < 0 || ii >= n)
                    continue;
                const double *__restrict__ img_row = flat_image + ii * n;
                const double *__restrict__ kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int jj = j + kj - pad;
                    if (jj >= 0 && jj < n)
                        sum += img_row[jj] * kern_row[kj];
                }
            }
            out_ptr[j] = sum;
        }
    }
    // Left/right border columns in interior rows
    for (int i = pad; i < n - pad; i++)
    {
        // Left columns
        for (int j = 0; j < pad; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *__restrict__ img_row = flat_image + (i + ki - pad) * n;
                const double *__restrict__ kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int col = j + kj - pad;
                    if (col >= 0 && col < n)
                        sum += img_row[col] * kern_row[kj];
                }
            }
            flat_output[i * n + j] = sum;
        }
        // Right columns
        for (int j = n - pad; j < n; j++)
        {
            register double sum = 0.0;
            for (int ki = 0; ki < k; ki++)
            {
                const double *__restrict__ img_row = flat_image + (i + ki - pad) * n;
                const double *__restrict__ kern_row = flat_kernel + ki * k;
                for (int kj = 0; kj < k; kj++)
                {
                    register int col = j + kj - pad;
                    if (col >= 0 && col < n)
                        sum += img_row[col] * kern_row[kj];
                }
            }
            flat_output[i * n + j] = sum;
        }
    }
}

// ---- Random data generators ----

vector<vector<double>> generateRandomImage(int n)
{
    vector<vector<double>> image(n, vector<double>(n));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            image[i][j] = (double)(rand() % 256);
    return image;
}

vector<vector<double>> generateRandomKernel(int k)
{
    vector<vector<double>> kernel(k, vector<double>(k));
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++)
            kernel[i][j] = (double)(rand() % 10) / 10.0;
    return kernel;
}

// ---- Comparison utility ----

bool compareOutputs(const vector<vector<double>> &a,
                    const vector<vector<double>> &b,
                    const string &nameA, const string &nameB,
                    double tolerance = 1e-9)
{
    int n = a.size();
    if ((int)b.size() != n)
    {
        cout << "MISMATCH: " << nameA << " and " << nameB
             << " have different sizes (" << n << " vs " << b.size() << ")" << endl;
        return false;
    }
    int mismatches = 0;
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            double diff = abs(a[i][j] - b[i][j]);
            if (diff > tolerance)
            {
                if (mismatches < 5)
                    cout << "  Diff at (" << i << "," << j << "): "
                         << nameA << "=" << a[i][j] << "  "
                         << nameB << "=" << b[i][j]
                         << "  (diff=" << diff << ")" << endl;
                mismatches++;
            }
        }
    }
    if (mismatches == 0)
    {
        cout << "MATCH: " << nameA << " == " << nameB << endl;
        return true;
    }
    else
    {
        cout << "MISMATCH: " << nameA << " vs " << nameB
             << " — " << mismatches << " differing element(s)" << endl;
        return false;
    }
}

// ---- Main ----

int main(int argc, char *argv[])
{
    bool compare = false;
    int n = 1024;
    int k = 3;
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--compare") == 0 || strcmp(argv[i], "-c") == 0)
            compare = true;
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc)
        {
            n = atoi(argv[i + 1]);
            i++;
        }
        if (strcmp(argv[i], "-k") == 0 && i + 1 < argc)
        {
            k = atoi(argv[i + 1]);
            i++;
        }
    }

    // Generate random data
    vector<vector<double>> image = generateRandomImage(n);
    vector<vector<double>> kernel = generateRandomKernel(k);

    // ---- Flatten BEFORE timing (not counted in any benchmark) ----
    double *flat_image = flatten2D(image);
    double *flat_kernel = flatten2D(kernel);

    // Allocate output buffers once (reused per benchmark)
    double *flat_output_simple = new double[n * n];
    double *flat_output_unroll = new double[n * n];
    double *flat_output_register = new double[n * n];
    double *flat_output_simd = new double[n * n];
    double *flat_output_optimized = new double[n * n];
    double *flat_output_prefetch = new double[n * n];
    double *flat_output_ultimate = new double[n * n];

    // 1) Simple 2D convolution — time only the compute
    auto start_simple = high_resolution_clock::now();
    convolve2D(flat_image, flat_kernel, flat_output_simple, n, k);
    auto end_simple = high_resolution_clock::now();
    auto duration_simple = duration_cast<microseconds>(end_simple - start_simple);
    cout << "Time taken for simple 2D convolution: " << duration_simple.count() << " microseconds" << endl;

    // 2) Loop unrolling for k=3
    auto start_unroll = high_resolution_clock::now();
    convolve2D_for_k3(flat_image, flat_kernel, flat_output_unroll, n, k);
    auto end_unroll = high_resolution_clock::now();
    auto duration_unroll = duration_cast<microseconds>(end_unroll - start_unroll);
    cout << "Time taken for 2D convolution with loop unrolling (k=3): " << duration_unroll.count() << " microseconds" << endl;

    // 3) Register variables
    auto start_register = high_resolution_clock::now();
    convolve2D_with_registers(flat_image, flat_kernel, flat_output_register, n, k);
    auto end_register = high_resolution_clock::now();
    auto duration_register = duration_cast<microseconds>(end_register - start_register);
    cout << "Time taken for 2D convolution with register variables: " << duration_register.count() << " microseconds" << endl;

    // 4) SIMD (AVX) version
    auto start_simd = high_resolution_clock::now();
    convolve2D_with_SIMD(flat_image, flat_kernel, flat_output_simd, n, k);
    auto end_simd = high_resolution_clock::now();
    auto duration_simd = duration_cast<microseconds>(end_simd - start_simd);
    cout << "Time taken for SIMD (AVX) 2D convolution: " << duration_simd.count() << " microseconds" << endl;

    // 5) Optimized version
    auto start_optimized = high_resolution_clock::now();
    convolve2D_optimized(flat_image, flat_kernel, flat_output_optimized, n, k);
    auto end_optimized = high_resolution_clock::now();
    auto duration_optimized = duration_cast<microseconds>(end_optimized - start_optimized);
    cout << "Time taken for optimized 2D convolution: " << duration_optimized.count() << " microseconds" << endl;

    // 6) Prefetch version
    auto start_prefetch = high_resolution_clock::now();
    convolve2D_with_prefetch(flat_image, flat_kernel, flat_output_prefetch, n, k);
    auto end_prefetch = high_resolution_clock::now();
    auto duration_prefetch = duration_cast<microseconds>(end_prefetch - start_prefetch);
    cout << "Time taken for prefetch 2D convolution: " << duration_prefetch.count() << " microseconds" << endl;

    // 7) Ultimate combined version (SIMD + prefetch + pointers + registers)
    auto start_ultimate = high_resolution_clock::now();
    convolve2D_ultimate(flat_image, flat_kernel, flat_output_ultimate, n, k);
    auto end_ultimate = high_resolution_clock::now();
    auto duration_ultimate = duration_cast<microseconds>(end_ultimate - start_ultimate);
    cout << "Time taken for ultimate (SIMD+prefetch+ptr+reg) 2D convolution: " << duration_ultimate.count() << " microseconds" << endl;

    // Speedup summary
    cout << "\nSpeedup (unroll):    " << (double)duration_simple.count() / (double)duration_unroll.count() << "x" << endl;
    cout << "Speedup (register):  " << (double)duration_simple.count() / (double)duration_register.count() << "x" << endl;
    cout << "Speedup (SIMD/AVX):  " << (double)duration_simple.count() / (double)duration_simd.count() << "x" << endl;
    cout << "Speedup (optimized): " << (double)duration_simple.count() / (double)duration_optimized.count() << "x" << endl;
    cout << "Speedup (prefetch):  " << (double)duration_simple.count() / (double)duration_prefetch.count() << "x" << endl;
    cout << "Speedup (ultimate):  " << (double)duration_simple.count() / (double)duration_ultimate.count() << "x" << endl;

    // ---- Unflatten AFTER timing (not counted in any benchmark) ----
    if (compare)
    {
        auto result_simple = unflatten2D(flat_output_simple, n, n);
        auto result_unroll = unflatten2D(flat_output_unroll, n, n);
        auto result_register = unflatten2D(flat_output_register, n, n);
        auto result_simd = unflatten2D(flat_output_simd, n, n);
        auto result_optimized = unflatten2D(flat_output_optimized, n, n);
        auto result_prefetch = unflatten2D(flat_output_prefetch, n, n);
        auto result_ultimate = unflatten2D(flat_output_ultimate, n, n);

        cout << "\n--- Output Comparison ---" << endl;
        compareOutputs(result_simple, result_unroll, "simple", "unroll");
        compareOutputs(result_simple, result_register, "simple", "register");
        compareOutputs(result_simple, result_simd, "simple", "SIMD");
        compareOutputs(result_simple, result_optimized, "simple", "optimized");
        compareOutputs(result_simple, result_prefetch, "simple", "prefetch");
        compareOutputs(result_simple, result_ultimate, "simple", "ultimate");
        compareOutputs(result_unroll, result_register, "unroll", "register");
        compareOutputs(result_unroll, result_simd, "unroll", "SIMD");
        compareOutputs(result_unroll, result_optimized, "unroll", "optimized");
        compareOutputs(result_register, result_simd, "register", "SIMD");
        compareOutputs(result_register, result_optimized, "register", "optimized");
        compareOutputs(result_optimized, result_prefetch, "optimized", "prefetch");
        compareOutputs(result_optimized, result_ultimate, "optimized", "ultimate");
    }

    // Cleanup
    delete[] flat_image;
    delete[] flat_kernel;
    delete[] flat_output_simple;
    delete[] flat_output_unroll;
    delete[] flat_output_register;
    delete[] flat_output_simd;
    delete[] flat_output_optimized;
    delete[] flat_output_prefetch;
    delete[] flat_output_ultimate;

    return 0;
}
