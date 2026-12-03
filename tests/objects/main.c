/* Links against the object written by tests/objects/gen.zig and checks every symbol kind. */
#include <pthread.h>
#include <stdio.h>
#include <stdint.h>

extern long answer(long n);
extern float scale(float x, long k);
extern const void *const ptrs[2];
extern long counter;
struct pair { long q, r; };
struct big { long a, b, c, d; };
extern struct pair pairs(long a, long b);
extern struct big big(long a, long b);

struct pair divmod2(long a, long b) {
    struct pair p = { a / b, a % b };
    return p;
}
long twice(long x) { return 2 * x; }
int unwind_tests(void); /* unwind.cpp */
extern _Thread_local long tls_counter;
extern long tls_bump(void);
extern long tls_c(long x);
_Thread_local long c_tls = 7;

/* A new thread starts with its own copies. */
static void *tls_thread(void *out) {
    *(long *)out = tls_bump() * 100 + tls_c(1); /* 41 * 100 + 10 */
    return NULL;
}
static int tls_tests(void) {
    if (tls_bump() != 41 || tls_counter != 41) return 20;
    c_tls = 10;
    if (tls_c(5) != 25) return 21;
    long seen = 0;
    pthread_t th;
    if (pthread_create(&th, NULL, tls_thread, &seen) != 0 || pthread_join(th, NULL) != 0) return 22;
    if (seen != 4110) return 23;
    if (tls_bump() != 42 || tls_c(0) != 10) return 24;
    return 0;
}
struct big fill(long a, long b, long c, long d, long e, long f, long g, long h, long i) {
    struct big r = { a + b, c + d + e, f + g, h * i };
    return r;
}

#if defined(__APPLE__) && defined(__aarch64__)
typedef uint64_t Q __attribute__((vector_size(16)));
extern Q vector_add(Q a, Q b);
extern Q vector_stack(Q a, Q b, Q c, Q d, Q e, Q f, Q g, Q h, float x, Q i, uint64_t k);
extern Q vector_call(Q a, Q b, Q c, Q d, Q e, Q f, Q g, Q h, float x, Q i, uint64_t k);
Q vector_stock(Q a, Q b, Q c, Q d, Q e, Q f, Q g, Q h, float x, Q i, uint64_t k) {
    uint64_t v = (uint64_t)x + k;
    return a + b + c + d + e + f + g + h + i + (Q){v, v};
}
static int same_q(Q a, Q b) { return a[0] == b[0] && a[1] == b[1]; }
static int vector_tests(void) {
    Q a = { UINT64_C(0xFEDCBA9876543210), 3 }, b = { 2, UINT64_C(0xABCD0123456789EF) };
    Q c = { 5, 7 }, d = { 11, 13 }, e = { 17, 19 }, f = { 23, 29 }, g = { 31, 37 }, h = { 41, 43 };
    Q i = { 47, UINT64_C(0x8765432101234567) };
    if (!same_q(vector_add(a, b), a + b)) return 25;
    Q expected = vector_stock(a, b, c, d, e, f, g, h, 9.5f, i, 53);
    if (!same_q(vector_stack(a, b, c, d, e, f, g, h, 9.5f, i, 53), expected)) return 26;
    if (!same_q(vector_call(a, b, c, d, e, f, g, h, 9.5f, i, 53), expected + a)) return 27;
    return 0;
}
#endif

int main(void) {
    long r = answer(10); /* prints the message; 40 + 10 * 0.5 */
    if (r != 45) return 1;
    if (scale(1.5f, -4) != -6.0f) return 2;
    if (puts((const char *)ptrs[0]) < 0) return 3;
    if (ptrs[1] != (const void *)&answer) return 4;
    if (counter != 0) return 5;
    counter += 1;
    struct pair p = pairs(47, 5); /* (2 * 9, 2) */
    if (p.q != 18 || p.r != 2) return 6;
    struct big g = big(3, 4); /* fill(3, 4, 3, 4, 3, 4, 3, 4, 3) */
    if (g.a != 7 || g.b != 10 || g.c != 7 || g.d != 12) return 7;
    int u = unwind_tests();
    if (u != 0) return u;
    int tl = tls_tests();
    if (tl != 0) return tl;
#if defined(__APPLE__) && defined(__aarch64__)
    int v = vector_tests();
    if (v != 0) return v;
#endif
    printf("ok %ld %ld\n", r, counter);
    return 0;
}
