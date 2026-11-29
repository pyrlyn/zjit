/* Links against the object written by tests/objects/gen.zig and checks every symbol kind. */
#include <stdio.h>

extern long answer(long n);
extern float scale(float x, long k);
extern const void *const ptrs[2];
extern long counter;

int main(void) {
    long r = answer(10); /* prints the message; 40 + 10 * 0.5 */
    if (r != 45) return 1;
    if (scale(1.5f, -4) != -6.0f) return 2;
    if (puts((const char *)ptrs[0]) < 0) return 3;
    if (ptrs[1] != (const void *)&answer) return 4;
    if (counter != 0) return 5;
    counter += 1;
    printf("ok %ld %ld\n", r, counter);
    return 0;
}
