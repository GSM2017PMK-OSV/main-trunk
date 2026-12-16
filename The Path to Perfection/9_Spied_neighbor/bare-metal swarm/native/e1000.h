#ifndef E1000_H
#define E1000_H

#include <stdint.h>
#include <stddef.h>

#define E1000_VENDOR 0x8086
#define E1000_DEVICE 0x100E  /* 82540EM */

typedef struct {
    volatile uint32_t *mmio;
    uint8_t *rx_ring;
    uint8_t *tx_ring;
    uint16_t rx_tail;
    uint16_t tx_tail;
    uint8_t mac[6];
} e1000_t;

int  e1000_init(e1000_t *dev, volatile uint32_t *mmio_base);
int  e1000_send(e1000_t *dev, const uint8_t *frame, size_t len);
int  e1000_recv(e1000_t *dev, uint8_t *frame, size_t max_len);
void e1000_mac(e1000_t *dev, uint8_t out[6]);

#endif
