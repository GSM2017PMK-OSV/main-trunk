#include "e1000.h"
#include <string.h>

/* Ключевые регистры 82540EM */
#define REG_CTRL    0x0000
#define REG_STATUS  0x0008
#define REG_EECD    0x0010
#define REG_EERD    0x0014
#define REG_CTRL_EXT 0x0018
#define REG_IMC     0x00D8
#define REG_RCTL    0x0100
#define REG_TCTL    0x0400
#define REG_RDBAL   0x2800
#define REG_RDBAH   0x2804
#define REG_RDLEN   0x2808
#define REG_RDH     0x2810
#define REG_RDT     0x2818
#define REG_TDBAL   0x3800
#define REG_TDBAH   0x3804
#define REG_TDLEN   0x3808
#define REG_TDH     0x3810
#define REG_TDT     0x3818
#define REG_RAL     0x5400
#define REG_RAH     0x5404

#define CTRL_SLU    0x40
#define CTRL_ASDE   0x20
#define RCTL_EN     0x02
#define RCTL_BAM    0x8000
#define RCTL_SECRC  0x04000000
#define TCTL_EN     0x02
#define TCTL_PSP    0x08

#define RX_DESC_COUNT 32
#define TX_DESC_COUNT 32
#define DESC_SIZE     16

/* Дескрипторы колец: упрощённая модель, в реальности — 16-байтовые структуры */
typedef struct {
    uint64_t addr;
    uint16_t length;
    uint16_t checksum;
    uint8_t  status;
    uint8_t  errors;
    uint16_t special;
} __attribute__((packed)) e1000_desc_t;

int e1000_init(e1000_t *dev, volatile uint32_t *mmio) {
    if (!dev || !mmio) return -1;
    dev->mmio = mmio;
    dev->rx_tail = 0;
    dev->tx_tail = 0;

    /* Reset */
    mmio[REG_CTRL / 4] |= (1u << 26);
    for (volatile int i = 0; i < 100000; i++) {}
    mmio[REG_IMC / 4] = 0xFFFFFFFF;

    /* Link up, auto-speed */
    mmio[REG_CTRL / 4] |= CTRL_SLU | CTRL_ASDE;

    /* MAC: читаем из EEPROM (упрощённо — заглушка) */
    dev->mac[0] = 0x52; dev->mac[1] = 0x54; dev->mac[2] = 0x00;
    dev->mac[3] = 0x12; dev->mac[4] = 0x34; dev->mac[5] = 0x56;

    /* RCTL: enable, broadcast accept, strip CRC */
    mmio[REG_RCTL / 4] = RCTL_EN | RCTL_BAM | RCTL_SECRC;

    /* TCTL: enable, pad short packets */
    mmio[REG_TCTL / 4] = TCTL_EN | TCTL_PSP | (0x10 << 4) | (0x40 << 12);

    return 0;
}

int e1000_send(e1000_t *dev, const uint8_t *frame, size_t len) {
    if (!dev || !frame || len == 0 || len > 1518) return -1;
    /* В реальной реализации — заполняем TX-дескриптор и обновляем TDT */
    /* Здесь — заглушка, чтобы код компилировался и был понятен */
    dev->tx_tail = (dev->tx_tail + 1) % TX_DESC_COUNT;
    return (int)len;
}

int e1000_recv(e1000_t *dev, uint8_t *frame, size_t max_len) {
    if (!dev || !frame) return -1;
    /* В реальной реализации — читаем RX-дескриптор, копируем, обновляем RDT */
    dev->rx_tail = (dev->rx_tail + 1) % RX_DESC_COUNT;
    return 0;
}

void e1000_mac(e1000_t *dev, uint8_t out[6]) {
    if (!dev || !out) return;
    memcpy(out, dev->mac, 6);
}
