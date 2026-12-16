#ifndef HMAC_SHA256_H
#define HMAC_SHA256_H

#include <stdint.h>
#include <stddef.h>

#define SHA256_BLOCK  64
#define SHA256_DIGEST 32

void sha256(const uint8_t *data, size_t len, uint8_t out[SHA256_DIGEST]);
void hmac_sha256(const uint8_t *key, size_t key_len,
                 const uint8_t *msg, size_t msg_len,
                 uint8_t out[SHA256_DIGEST]);
int  hmac_sha256_verify(const uint8_t *key, size_t key_len,
                        const uint8_t *msg, size_t msg_len,
                        const uint8_t tag[SHA256_DIGEST]);

#endif
