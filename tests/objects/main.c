/* Links against the object written by tests/objects/gen.zig and checks every symbol kind. */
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
    printf("ok %ld %ld\n", r, counter);
    return 0;
}
