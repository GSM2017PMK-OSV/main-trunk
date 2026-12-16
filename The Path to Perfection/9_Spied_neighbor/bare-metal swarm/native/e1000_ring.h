#ifndef E1000_RING_H
#define E1000_RING_H

#include <stdint.h>

#define E1000_RX_RING_SIZE 32
#define E1000_TX_RING_SIZE 32

/* RX descriptor (legacy, 16 bytes) */
struct e1000_rx_desc {
    uint64_t buffer_addr;
    uint16_t length;
    uint16_t checksum;
    uint8_t  status;
    uint8_t  errors;
    uint16_t special;
} __attribute__((packed));

/* TX descriptor (legacy, 16 bytes) */
struct e1000_tx_desc {
    uint64_t buffer_addr;
    uint16_t length;
    uint8_t  cso;
    uint8_t  cmd;
    uint8_t  status;
    uint8_t  css;
    uint16_t special;
} __attribute__((packed));

/* Ring state */
struct e1000_ring {
    struct e1000_rx_desc *rx_desc;
    struct e1000_tx_desc *tx_desc;
    uint8_t *rx_buffers[E1000_RX_RING_SIZE];
    uint8_t *tx_buffers[E1000_TX_RING_SIZE];
    uint16_t rx_tail;
    uint16_t tx_tail;
    uint16_t rx_head;
    uint16_t tx_head;
};

/* Status bits */
#define E1000_RXD_STAT_DD  0x01  /* Descriptor Done */
#define E1000_TXD_CMD_EOP  0x01  /* End of Packet */
#define E1000_TXD_CMD_RS   0x08  /* Report Status */
#define E1000_TXD_STAT_DD  0x01  /* Descriptor Done */

#endif
