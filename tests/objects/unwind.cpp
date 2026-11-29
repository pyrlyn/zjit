// Exceptions through the compiled functions of tests/objects/gen.zig (`guarded`, `catcher`,
// `relay`, `keep`): their unwind tables, landing pads and LSDAs with the C++ runtime.
extern "C" {
long guarded(long (*f)(long), long *count, long x);
long catcher(long (*f)(long), long *count, long x);
long relay(long (*f)(long), long *count, long x);
long keep(long (*f)(long), long x);
int unwind_tests(void);
}

// Throws its argument when positive.
static long thrower(long x) {
    if (x > 0) throw x;
    return -x;
}

// `keep`'s result: the values it holds across the call, plus the call's result `r`.
static long kept(long x, long r) {
    long v3 = 3 * x, v4 = v3 + x, v5 = 3 * v4, v6 = v5 - x, v7 = v6 ^ v3, v8 = v7 + v4;
    return r + v3 + v4 + v5 + v6 + v7 + v8;
}

// Values live across the throwing call stay in callee-saved registers (-O2): the unwinder
// restores them through `keep`'s frame.
__attribute__((noinline)) static long regs(long seed) {
    long a = seed * 3 + 1, b = seed * 5 + 2, c = seed * 7 + 3, d = seed * 11 + 4, e = seed * 13 + 5;
    long r;
    try {
        r = keep(thrower, seed);
    } catch (long v) {
        r = v;
    }
    return r + a * b + c * d + e;
}

int unwind_tests(void) {
    long count = 0;
    // No exception: no pad runs.
    if (guarded(thrower, &count, -5) != 5 || count != 0) return 10;
    // The cleanup pad runs and resumes into the C++ handler.
    try {
        guarded(thrower, &count, 3);
        return 11;
    } catch (long v) {
        if (v != 3 || count != 1) return 12;
    }
    // A catch-all pad stops it (after the inner cleanup).
    if (catcher(thrower, &count, 4) != -1 || count != 2) return 13;
    if (catcher(thrower, &count, -4) != 4 || count != 2) return 14;
    // A call without a pad in a function with a personality: passes through.
    try {
        relay(thrower, &count, 6);
        return 15;
    } catch (long v) {
        if (v != 6 || count != 3) return 16;
    }
    // Callee-saved registers survive the unwinding through `keep`.
    if (keep(thrower, -2) != kept(-2, 2)) return 17;
    const long seed = 2;
    const long want = seed + (seed * 3 + 1) * (seed * 5 + 2) + (seed * 7 + 3) * (seed * 11 + 4) + seed * 13 + 5;
    if (regs(seed) != want) return 18;
    return 0;
}
