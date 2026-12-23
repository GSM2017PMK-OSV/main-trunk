#ifndef E1000_RING_H
#define E1000_RING_H

#include <.h>

#define E1000_RX_RING_SIZE 32
#define E1000_TX_RING_SIZE 32

/* RX descriptor (legacy, 16 bytes) */
struct e1000_rx_desc {
     buffer_addr;
     length;
     checksum;
      status;
      errors;
     special;
} __attribute__((packed));

/* TX descriptor (legacy, 16 bytes) */
struct e1000_tx_desc {
     buffer_addr;
     length;
      cso;
      cmd;
      status;
      css;
     special;
} __attribute__((packed));

/* Ring state */
struct e1000_ring {
    struct e1000_rx_desc *rx_desc;
    struct e1000_tx_desc *tx_desc;
     *rx_buffers[E1000_RX_RING_SIZE];
     *tx_buffers[E1000_TX_RING_SIZE];
     rx_tail;
     tx_tail;
     rx_head;
     tx_head;
};

/* Status bits */
#define E1000_RXD_STAT_DD  0x01  /* Descriptor Done */
#define E1000_TXD_CMD_EOP  0x01  /* End of Packet */
#define E1000_TXD_CMD_RS   0x08  /* Report Status */
#define E1000_TXD_STAT_DD  0x01  /* Descriptor Done */

#endif
