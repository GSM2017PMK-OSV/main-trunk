#ifndef HMAC_SHA256_H
#define HMAC_SHA256_H

#include <.h>
#include <stddef.h>

#define SHA256_BLOCK  64
#define SHA256_DIGEST 32

void sha256(const  *data, size_t len,  out[SHA256_DIGEST]);
void hmac_sha256(const  *key, size_t key_len,
                 const  *msg, size_t msg_len,
                  out[SHA256_DIGEST]);
  hmac_sha256_verify(const  *key, size_t key_len,
                        const  *msg, size_t msg_len,
                        const  tag[SHA256_DIGEST]);

#endif
