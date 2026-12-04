/* Links against the object written by tests/objects/gen.zig and checks every symbol kind. */
#include <pthread.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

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
typedef uint8_t D8 __attribute__((vector_size(8)));
typedef uint64_t D1 __attribute__((vector_size(8)));
typedef uint8_t Q8 __attribute__((vector_size(16)));
typedef uint16_t Q16 __attribute__((vector_size(16)));

/* Stock Clang ABI oracle; real external relocations plus indirect C calls. */
#define OPAQUE_CASE(V, NAME) \
    extern V opaque_turn_##NAME(uint8_t *, V); \
    extern V opaque_call_##NAME(V (*)(V, V), V, V); \
    V opaque_stock_##NAME(V a, V b) { return a ^ b; } \
    static int opaque_test_##NAME(void) { \
        V a, b; \
        uint8_t raw[sizeof(V)], storage[40]; \
        for (size_t j = 0; j < sizeof(V); ++j) raw[j] = (uint8_t)(0xF1u - j * 11u); \
        memcpy(&a, raw, sizeof(V)); \
        memset(&b, 0x39, sizeof(V)); \
        memset(storage, 0xA5, sizeof(storage)); \
        V got = opaque_turn_##NAME(storage, a); \
        if (memcmp(&got, &a, sizeof(V)) || memcmp(storage + 8, &a, sizeof(V))) return 28; \
        for (size_t j = 0; j < sizeof(storage); ++j) \
            if ((j < 8 || j >= 8 + sizeof(V)) && storage[j] != 0xA5) return 29; \
        got = opaque_call_##NAME(opaque_stock_##NAME, a, b); \
        if (memcmp(&got, &b, sizeof(V))) return 30; \
        return 0; \
    }
OPAQUE_CASE(D8, i8x8)
OPAQUE_CASE(D1, i64x1)
OPAQUE_CASE(Q8, i8x16)
OPAQUE_CASE(Q16, i16x8)
#undef OPAQUE_CASE

/* Stock C operations, independently compare each intermediate and D sentinels. */
#define OPAQUE_OPS(V, L, NAME) \
    extern V opaque_ops_##NAME(uint8_t *, uint64_t, V, V); \
    static int opaque_ops_test_##NAME(void) { \
        V a, b; uint8_t ar[sizeof(V)], br[sizeof(V)], storage[64]; \
        const uint64_t raw[] = {0, 1, 0x80, 0xFF, 0x8000, 0xFFFF, UINT64_C(0xFEDCBA9876543210), UINT64_MAX}; \
        for (unsigned k = 0; k < sizeof(raw)/sizeof(raw[0]); ++k) { \
            for (size_t j = 0; j < sizeof(V); ++j) { ar[j] = (uint8_t)(0xF1u-j*11u-k); br[j] = (uint8_t)(7u+j*19u+k); } \
            memcpy(&a, ar, sizeof(V)); memcpy(&b, br, sizeof(V)); \
            V v; for (size_t j = 0; j < sizeof(V)/sizeof(L); ++j) v[j] = (L)raw[k]; \
            const V expected[] = { v, a & b, a | b, v ^ (a | b) }; \
            memset(storage, 0xA5, sizeof(storage)); \
            V got = opaque_ops_##NAME(storage, raw[k], a, b); \
            if (memcmp(&got, &expected[3], sizeof(V))) return 33; \
            for (size_t j = 0; j < 4; ++j) { \
                if (memcmp(storage + j*16, &expected[j], sizeof(V))) return 34; \
                for (size_t i = sizeof(V); i < 16; ++i) if (storage[j*16+i] != 0xA5) return 35; \
            } \
        } \
        return 0; \
    }
OPAQUE_OPS(D8, uint8_t, i8x8)
OPAQUE_OPS(D1, uint64_t, i64x1)
OPAQUE_OPS(Q8, uint8_t, i8x16)
OPAQUE_OPS(Q16, uint16_t, i16x8)
#undef OPAQUE_OPS

/* Real C lane comparisons independently verify each all-bits mask and D sentinels. */
#define OPAQUE_EQ(V, L, NAME) \
    extern V opaque_eq_##NAME(uint8_t *, V, V); \
    static int opaque_eq_test_##NAME(void) { \
        V a, b, expected; uint8_t raw[sizeof(V)], storage[32]; \
        const size_t lanes = sizeof(V)/sizeof(L); \
        for (size_t k = 0; k < lanes+2; ++k) { \
            for (size_t j = 0; j < sizeof(V); ++j) raw[j]=(uint8_t)(0xE9u-j*19u-k); \
            memcpy(&a,raw,sizeof(V)); b=a; \
            if(k<lanes) b[k] ^= (L)(UINT64_C(1)<<(sizeof(L)*8-1)); \
            else if(k==lanes) b=~a; \
            for(size_t j=0;j<lanes;++j) expected[j]=a[j]==b[j]?(L)~(L)0:0; \
            memset(storage,0xA5,sizeof(storage)); \
            V got=opaque_eq_##NAME(storage,a,b); \
            if(memcmp(&got,&expected,sizeof(V))||memcmp(storage,&expected,sizeof(V))) return 36; \
            for(size_t j=0;j<sizeof(V);++j) if(storage[16+j]!=0xFF) return 37; \
            for(size_t j=sizeof(V);j<16;++j) if(storage[j]!=0xA5||storage[16+j]!=0xA5) return 38; \
        } \
        return 0; \
    }
OPAQUE_EQ(D8,uint8_t,i8x8)
OPAQUE_EQ(D1,uint64_t,i64x1)
OPAQUE_EQ(Q8,uint8_t,i8x16)
OPAQUE_EQ(Q16,uint16_t,i16x8)
#undef OPAQUE_EQ

/* Sign-bit truth: noncanonical negatives are true and positive nonzero false. */
#define OPAQUE_REDUCE(V, L, NAME) \
    extern uint64_t opaque_reduce_##NAME(uint8_t *, V); \
    static int opaque_reduce_test_##NAME(void) { \
        const size_t lanes=sizeof(V)/sizeof(L); \
        const L sign=(L)(UINT64_C(1)<<(sizeof(L)*8-1)); \
        V x; uint8_t raw[sizeof(V)], storage[24]; \
        for(size_t k=0;k<lanes+3;++k) { \
            for(size_t j=0;j<sizeof(V);++j) raw[j]=(uint8_t)(0xE9u-j*19u-k); \
            memcpy(&x,raw,sizeof(V)); \
            for(size_t j=0;j<lanes;++j) x[j]|=sign; \
            if(k<lanes) x[k]=(L)~sign; \
            else if(k==lanes) for(size_t j=0;j<lanes;++j) x[j]=sign; \
            else if(k==lanes+1) memset(&x,0,sizeof(V)); \
            uint64_t expected=1; \
            for(size_t j=0;j<lanes;++j) expected&=(x[j]&sign)!=0; \
            memset(storage,0xA5,sizeof(storage)); \
            if(opaque_reduce_##NAME(storage,x)!=expected||memcmp(storage,&x,sizeof(V))) return 39; \
            for(size_t j=sizeof(V);j<sizeof(storage);++j) if(storage[j]!=0xA5) return 40; \
        } \
        return 0; \
    }
OPAQUE_REDUCE(D8,uint8_t,i8x8)
OPAQUE_REDUCE(D1,uint64_t,i64x1)
OPAQUE_REDUCE(Q8,uint8_t,i8x16)
OPAQUE_REDUCE(Q16,uint16_t,i16x8)
#undef OPAQUE_REDUCE

/* Scalar return boundaries are unchanged; only local D/Q operations use SIMD ABI. */
struct opaque_big { uint64_t lo,hi,tail,all; };
extern struct pair opaque_local_pair(const uint8_t *, long);
extern struct opaque_big opaque_local_big(const uint8_t *, uint64_t);
extern struct pair opaque_local_pair_ind(const uint8_t *, long, D8 (*)(D8));
extern struct opaque_big opaque_local_big_ind(const uint8_t *, uint64_t, Q8 (*)(Q8));
D8 opaque_flip_d(D8 a) { for (size_t i=0;i<8;++i) a[i]^=0x80; return a; }
Q8 opaque_flip_q(Q8 a) { for (size_t i=0;i<16;++i) a[i]^=0x80; return a; }
static int opaque_local_results_test(void) {
    const uint64_t tail=UINT64_C(0xFEDCBA9876543210);
    const long signed_tail=-1234567890123456789L;
    uint8_t raw[16];
    for(size_t pos=0;pos<=16;++pos) {
        for(size_t i=0;i<16;++i) raw[i]=(uint8_t)(i*7u)^(pos==i?0x80u:0);
        Q8 q;memcpy(&q,raw,sizeof(q));
        Q8 flipped=opaque_flip_q(q);uint64_t expected[2];memcpy(expected,&flipped,sizeof(flipped));
        struct opaque_big got=opaque_local_big(raw,tail);
        if(got.lo!=expected[0]||got.hi!=expected[1]||got.tail!=tail||got.all!=(pos==16)) return 41;
        struct pair p=opaque_local_pair(raw,signed_tail);
        if(p.q!=(pos>=8)||p.r!=signed_tail) return 42;
        got=opaque_local_big_ind(raw,tail,opaque_flip_q);
        if(got.lo!=expected[0]||got.hi!=expected[1]||got.tail!=tail||got.all!=(pos==16)) return 43;
        p=opaque_local_pair_ind(raw,signed_tail,opaque_flip_d);
        if(p.q!=(pos>=8)||p.r!=signed_tail) return 44;
    }
    return 0;
}





#define STACK_ARGS float a,float b,float c,float d,float e,float f,float g,float h,float x,D1 y,Q8 z,float zz,uint8_t *out
extern D1 opaque_stack(STACK_ARGS);
extern D1 opaque_stack_call(STACK_ARGS);
D1 opaque_stack_stock(STACK_ARGS) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h;
    memcpy(out, &x, 4);
    memcpy(out + 8, &y, 8);
    memcpy(out + 16, &z, 16);
    memcpy(out + 32, &zz, 4);
    return y;
}
#undef STACK_ARGS

static int opaque_stack_test(void) {
    D1 y = { UINT64_C(0xFEDCBA9876543210) };
    Q8 z;
    memset(&z, 0x91, sizeof(z));
    uint8_t expected[40], actual[40];
    memset(expected, 0xA5, sizeof(expected));
    D1 want = opaque_stack_stock(0,1,2,3,4,5,6,7,8.25f,y,z,9.5f,expected);
    memset(actual, 0xA5, sizeof(actual));
    D1 got = opaque_stack(0,1,2,3,4,5,6,7,8.25f,y,z,9.5f,actual);
    if (memcmp(&got, &want, sizeof(got)) || memcmp(actual, expected, sizeof(actual))) return 31;
    memset(actual, 0xA5, sizeof(actual));
    got = opaque_stack_call(0,1,2,3,4,5,6,7,8.25f,y,z,9.5f,actual);
    if (memcmp(&got, &want, sizeof(got)) || memcmp(actual, expected, sizeof(actual))) return 32;
    return 0;
}
static int vector_tests(void) {
    Q a = { UINT64_C(0xFEDCBA9876543210), 3 }, b = { 2, UINT64_C(0xABCD0123456789EF) };
    Q c = { 5, 7 }, d = { 11, 13 }, e = { 17, 19 }, f = { 23, 29 }, g = { 31, 37 }, h = { 41, 43 };
    Q i = { 47, UINT64_C(0x8765432101234567) };
    if (!same_q(vector_add(a, b), a + b)) return 25;
    Q expected = vector_stock(a, b, c, d, e, f, g, h, 9.5f, i, 53);
    if (!same_q(vector_stack(a, b, c, d, e, f, g, h, 9.5f, i, 53), expected)) return 26;
    if (!same_q(vector_call(a, b, c, d, e, f, g, h, 9.5f, i, 53), expected + a)) return 27;
    int op;
    if ((op = opaque_test_i8x8()) != 0) return op;
    if ((op = opaque_test_i64x1()) != 0) return op;
    if ((op = opaque_test_i8x16()) != 0) return op;
    if ((op = opaque_test_i16x8()) != 0) return op;
    if ((op = opaque_ops_test_i8x8()) != 0) return op;
    if ((op = opaque_ops_test_i64x1()) != 0) return op;
    if ((op = opaque_ops_test_i8x16()) != 0) return op;
    if ((op = opaque_ops_test_i16x8()) != 0) return op;
    if ((op = opaque_eq_test_i8x8()) != 0) return op;
    if ((op = opaque_eq_test_i64x1()) != 0) return op;
    if ((op = opaque_eq_test_i8x16()) != 0) return op;
    if ((op = opaque_eq_test_i16x8()) != 0) return op;
    if ((op = opaque_reduce_test_i8x8()) != 0) return op;
    if ((op = opaque_reduce_test_i64x1()) != 0) return op;
    if ((op = opaque_reduce_test_i8x16()) != 0) return op;
    if ((op = opaque_reduce_test_i16x8()) != 0) return op;
    if ((op = opaque_local_results_test()) != 0) return op;
    return opaque_stack_test();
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
