// Scalar programs: loops, calls, division, byte and halfword accesses, recursion.
#include <stdint.h>

extern "C" {
void gcd(const uint32_t *__restrict in, uint32_t *__restrict out, int n)
{
    for (int i = 0; i < n; i++) {
        uint32_t a = in[2 * i] & 0xffff, b = (in[2 * i + 1] & 0xff) | 1;
        for (int k = 0; k < 8; k++) {
            const uint32_t t = a % b;
            a = b;
            b = t | 1;
        }
        out[i] = a * 3 + b;
    }
}

void crc(const uint8_t *__restrict in, uint32_t *__restrict out, int n)
{
    uint32_t c = 0xffffffff;
    for (int i = 0; i < n; i++) {
        c ^= in[i];
        for (int k = 0; k < 8; k++)
            c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1)));
        out[i & 63] = ~c;
    }
}

__attribute__((noinline)) static int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

void recurse(const int32_t *__restrict in, int32_t *__restrict out, int n)
{
    for (int i = 0; i < n; i++)
        out[i] = fib(i) + in[i];
}

void bytes(const int8_t *__restrict in, int16_t *__restrict out, int n)
{
    for (int i = 0; i < n; i++)
        out[i] = (int16_t)(in[i] * in[(i * 7) % n] + (in[i] >> 2));
    int8_t *b = (int8_t *)(out + n);
    for (int i = 0; i < n; i++)
        b[i] = (int8_t)(in[i] - in[n - 1 - i]);
}
}
