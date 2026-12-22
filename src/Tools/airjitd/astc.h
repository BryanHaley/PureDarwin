#ifndef PD_ASTC_H
#define PD_ASTC_H

#include <stdint.h>

// a 16 byte ASTC 4x4 block's texels, row by row, a block that is invalid or HDR in magenta
void pd_astc_block(const uint8_t *data, int srgb, uint8_t out[16][4]);

#endif
