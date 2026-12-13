// Compile only the shared vacuum subset. Keep the type substitution
// local to this translation unit so the original module keeps its FP32 ABI.
import "slangpy";

double ctInverseCubeRoot(double determinant)
{
    double d = max(determinant, 1.e-12);
    // Vulkan's FP32 pow seeds two double-precision Newton iterations.
    double x = double(pow(float(d), -1.0 / 3.0));
    for (int i = 0; i < 2; ++i)
        x *= (4.0 - d*x*x*x) / 3.0;
    return x;
}

#define VT_CARTOON_FP64 1
#define float double
#include "ccz4_cartoon.slang"
#undef float
