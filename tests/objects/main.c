/* Links against the object written by tests/objects/gen.zig and checks every symbol kind. */
#include <pthread.h>
#include <stdio.h>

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
    printf("ok %ld %ld\n", r, counter);
    return 0;
}
