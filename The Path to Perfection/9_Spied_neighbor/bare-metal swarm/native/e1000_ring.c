#include "e1000_ring.h"
#include "e1000.h"

int e1000_tx_send(e1000_t *dev, struct e1000_ring *ring,
                  const uint8_t *data, size_t len) {
    uint16_t idx = ring->tx_tail;

    /* Ждём, пока дескриптор освободится */
    while (!(ring->tx_desc[idx].status & E1000_TXD_STAT_DD)) {
        /* spin */
    }

    /* Копируем данные в буфер дескриптора */
    __builtin_memcpy(ring->tx_buffers[idx], data, len);

    /* Заполняем дескриптор */
    ring->tx_desc[idx].buffer_addr = (uint64_t)(uintptr_t)ring->tx_buffers[idx];
    ring->tx_desc[idx].length = (uint16_t)len;
    ring->tx_desc[idx].cmd = E1000_TXD_CMD_EOP | E1000_TXD_CMD_RS;
    ring->tx_desc[idx].status = 0;

    /* Продвигаем tail и сообщаем железу */
    ring->tx_tail = (idx + 1) % E1000_TX_RING_SIZE;
    /* MMIO write: TDT = tx_tail */
    dev->mmio[0x3818 / 4] = ring->tx_tail;

    return (int)len;
}
