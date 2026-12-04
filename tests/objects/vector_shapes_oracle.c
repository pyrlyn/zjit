/* Independent Clang ABI oracle; this is not linked into the ZJIT tests yet.
 * clang -target arm64-apple-macos -O2 -S tests/objects/vector_shapes_oracle.c -o -
 */
typedef unsigned char u8x8 __attribute__((vector_size(8)));
typedef unsigned char u8x16 __attribute__((vector_size(16)));
typedef unsigned short u16x8 __attribute__((vector_size(16)));
typedef unsigned long long u64x1 __attribute__((vector_size(8)));

__attribute__((noinline)) u64x1 shape_d1(u64x1 a) { return a + (u64x1){1}; }
__attribute__((noinline)) u8x8 shape_d8(u8x8 a) { return a + (u8x8){1,2,3,4,5,6,7,8}; }
__attribute__((noinline)) u8x16 shape_q16(u8x16 a) { return a + (u8x16){1}; }
__attribute__((noinline)) u16x8 shape_q8(u16x8 a) { return a + (u16x8){1}; }

__attribute__((noinline)) u64x1 shape_spill(
    float a, float b, float c, float d, float e, float f, float g, float h,
    float x, u64x1 y, u8x16 z, float zz
) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h;
    return y + (u64x1){(unsigned long long)x + z[0] + (unsigned long long)zz};
}

u64x1 shape_call(u64x1 y, u8x16 z) {
    return shape_spill(0,1,2,3,4,5,6,7,8,y,z,9);
}
