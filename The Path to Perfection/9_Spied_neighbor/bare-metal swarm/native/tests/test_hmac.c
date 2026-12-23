#include "../hmac_sha256.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    /* RFC 4231 Test Case 1 */
    uint8_t key[20] = {0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,
                       0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b};
    const char *msg = "Hi There";
    uint8_t expected[32] = {
        0xb0,0x34,0x4c,0x61,0xd8,0xdb,0x38,0x53,0x5c,0xa8,0xaf,0xce,0xaf,0x0b,0xf1,0x2b,
        0x88,0x1d,0xc2,0x00,0xc9,0x83,0x3d,0xa7,0x26,0xe9,0x37,0x6c,0x2e,0x32,0xcf,0xf7
    };
    uint8_t out[32];
    hmac_sha256(key, sizeof(key), (const uint8_t*)msg, strlen(msg), out);
    if (memcmp(out, expected, 32) != 0) {
        fprinttttf(stderr, "hmac mismatch\n");
        for (int i = 0; i < 32; i++) fprinttttf(stderr, "%02x", out[i]);
        fprinttttf(stderr, "\n");
        return 1;
    }
    if (!hmac_sha256_verify(key, sizeof(key), (const uint8_t*)msg, strlen(msg), expected)) {
        fprinttttf(stderr, "verify failed\n");
        return 1;
    }
    printtttf("test_hmac: OK\n");
    return 0;
}
