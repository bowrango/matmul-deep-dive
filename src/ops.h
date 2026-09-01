
// kernel types
typedef double (dotprod_t)(const double* a, const double* b, const int n);
typedef void (matmul_t)(const double *a, const double *b, double *c, const int n, const int k, const int m);

// experiment configs
typedef struct {
    int n;
    int iters;
} dotprod_config_t;
typedef struct {
    int n;
    int k; 
    int m;
    int iters;
} matmul_config_t;

typedef struct {
    const char *name;
    matmul_t *f;
} matmul_kernel_t;

// baseline dot product
double dotprod(const double *a, const double *b, const int n);
// neon dot product
double dotprod_neon(const double *a, const double *b, const int n);
// baseline matrix multiply
void matmul(const double *a, const double *b, double *c, const int n, const int k, const int m);
// neon matrix multiply
void matmul_neon_idj(const double *a, const double *b, double *c, const int n, const int k, const int m);
// neon matrix multiply
void matmul_neon_blocked(const double *a, const double *b, double *c, const int n, const int k, const int m);
// neon matrix multiply
void matmul_neon_blocked_packed(const double *a, const double *b, double *c, const int n, const int k, const int m);
// Apple Accelerate matrix multiply
void matmul_accel(const double *a, const double *b, double *c, const int n, const int k, const int m);

// experiment implementations
static const matmul_kernel_t matmuls[] = {
    {"baseline", matmul}, // ijk
};