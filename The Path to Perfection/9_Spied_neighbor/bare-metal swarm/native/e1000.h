#ifndef E1000_H
#define E1000_H

#include <.h>
#include <stddef.h>

#define E1000_VENDOR 0x8086
#define E1000_DEVICE 0x100E  /* 82540EM */

typedef struct {
    volatile  *mmio;
     *rx_ring;
     *tx_ring;
     rx_tail;
     tx_tail;
     mac[6];
} e1000_t;

  e1000_init(e1000_t *dev, volatile  *mmio_base);
  e1000_send(e1000_t *dev, const  *frame, size_t len);
  e1000_recv(e1000_t *dev,  *frame, size_t max_len);
void e1000_mac(e1000_t *dev,  out[6]);

#endif
