// astc.c - ASTC 4x4 LDR blocks, decoded on the CPU
// Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: MPL-2.0 OR BSD-2-Clause

#include "astc.h"

#include <string.h>

struct bits {
  uint64_t lo, hi;
};

static unsigned get(const struct bits *b, unsigned at, unsigned n) {
  uint64_t v = at >= 128 ? 0 : at >= 64 ? b->hi >> (at - 64) : at ? b->lo >> at | b->hi << (64 - at) : b->lo;
  return (unsigned)(v & ((1ull << n) - 1));
}

static uint64_t reversed(uint64_t v) {
  uint64_t r = 0;
  for (unsigned i = 0; i < 64; i++) {
    r = r << 1 | (v >> i & 1);
  }
  return r;
}

// integer sequence ranges: values 0 to levels - 1 as bits, or as a trit or quint above bits
struct range {
  uint8_t levels, trit, quint, bits;
};

static const struct range ranges[] = {
  { 2, 0, 0, 1 },   { 3, 1, 0, 0 },   { 4, 0, 0, 2 },   { 5, 0, 1, 0 },   { 6, 1, 0, 1 },   { 8, 0, 0, 3 },  { 10, 0, 1, 1 },
  { 12, 1, 0, 2 },  { 16, 0, 0, 4 },  { 20, 0, 1, 2 },  { 24, 1, 0, 3 },  { 32, 0, 0, 5 },  { 40, 0, 1, 3 }, { 48, 1, 0, 4 },
  { 64, 0, 0, 6 },  { 80, 0, 1, 4 },  { 96, 1, 0, 5 },  { 128, 0, 0, 7 }, { 160, 0, 1, 5 }, { 192, 1, 0, 6 }, { 0, 0, 0, 8 },
};

static unsigned ise_bits(const struct range *r, unsigned n) {
  return n * r->bits + (r->trit ? (8 * n + 4) / 5 : r->quint ? (7 * n + 2) / 3 : 0);
}

static void trits(unsigned t, unsigned *v) {
  unsigned c;

  if ((t >> 2 & 7) == 7) {
    c = (t >> 5 & 7) << 2 | (t & 3), v[4] = v[3] = 2;
  } else {
    c = t & 31;
    if ((t >> 5 & 3) == 3)
      v[4] = 2, v[3] = t >> 7 & 1;
    else
      v[4] = t >> 7 & 1, v[3] = t >> 5 & 3;
  }
  if ((c & 3) == 3)
    v[2] = 2, v[1] = c >> 4 & 1, v[0] = (c >> 3 & 1) << 1 | ((c >> 2 & 1) & ~(c >> 3 & 1));
  else if ((c >> 2 & 3) == 3)
    v[2] = 2, v[1] = 2, v[0] = c & 3;
  else
    v[2] = c >> 4 & 1, v[1] = c >> 2 & 3, v[0] = (c >> 1 & 1) << 1 | ((c & 1) & ~(c >> 1 & 1));
}

static void quints(unsigned q, unsigned *v) {
  unsigned c;

  if ((q >> 1 & 3) == 3 && !(q >> 5 & 3)) {
    v[2] = (q & 1) << 2 | ((q >> 4 & 1) & ~(q & 1)) << 1 | ((q >> 3 & 1) & ~(q & 1));
    v[1] = v[0] = 4;
    return;
  }
  if ((q >> 1 & 3) == 3)
    v[2] = 4, c = (q >> 3 & 3) << 3 | (~(q >> 5) & 3) << 1 | (q & 1);
  else
    v[2] = q >> 5 & 3, c = q & 31;
  if ((c & 7) == 5)
    v[1] = 4, v[0] = c >> 3 & 3;
  else
    v[1] = c >> 3 & 3, v[0] = c & 7;
}

// n values from bit at on: each one's bits, its trit or quint above them
static void ise(const struct bits *b, unsigned at, const struct range *r, unsigned n, uint8_t *low, uint8_t *high) {
  static const uint8_t tbits[5] = { 2, 2, 1, 2, 1 }, qbits[3] = { 3, 2, 2 };
  unsigned group = r->trit ? 5 : r->quint ? 3 : 1, end = at + ise_bits(r, n);

  for (unsigned i = 0; i < n; i += group) {
    unsigned packed = 0, shift = 0, v[5] = { 0 }, k;

    for (k = 0; k < group; k++) {
      unsigned part = r->trit ? tbits[k] : r->quint ? qbits[k] : 0, have;
      unsigned m = at < end ? get(b, at, r->bits) : 0;

      at += r->bits;
      if (i + k < n)
        low[i + k] = (uint8_t)m;
      // a short last group's missing bits are zeros
      have = at >= end ? 0 : end - at < part ? end - at : part;
      packed |= get(b, at, have) << shift;
      at += part, shift += part;
    }
    if (r->trit)
      trits(packed, v);
    else if (r->quint)
      quints(packed, v);
    for (k = 0; k < group && i + k < n; k++) {
      high[i + k] = (uint8_t)v[k];
    }
  }
}

static unsigned spread(unsigned v, unsigned from, unsigned to) {
  unsigned r = 0;
  int s;

  for (s = (int)(to - from); s > -(int)from; s -= (int)from) {
    r |= s >= 0 ? v << s : v >> -s;
  }
  return r & ((1u << to) - 1);
}

static unsigned colour_value(const struct range *r, unsigned m, unsigned d) {
  // the multiplier and the places the bits above the lowest go, by trit or quint and bit count
  static const uint8_t ct[7] = { 0, 204, 93, 44, 22, 11, 5 }, cq[6] = { 0, 113, 54, 26, 13, 6 };
  unsigned a = m & 1 ? 511 : 0, x = m >> 1, b = 0, t;

  if (!r->trit && !r->quint)
    return spread(m, r->bits, 8);
  if (r->trit) {
    switch (r->bits) {
    case 2: b = x * 0x116; break;
    case 3: b = x << 7 | x << 2 | x; break;
    case 4: b = x << 6 | x; break;
    case 5: b = x << 5 | x >> 2; break;
    case 6: b = x << 4 | x >> 4; break;
    }
  } else {
    switch (r->bits) {
    case 2: b = x * 0x10c; break;
    case 3: b = x << 7 | x << 1 | x >> 1; break;
    case 4: b = x << 6 | x >> 1; break;
    case 5: b = x << 5 | x >> 3; break;
    }
  }
  t = d * (r->trit ? ct[r->bits] : cq[r->bits]) + b;
  t ^= a;
  return (a & 0x80) | t >> 2;
}

static unsigned weight_value(const struct range *r, unsigned m, unsigned d) {
  static const uint8_t t0[3] = { 0, 32, 63 }, q0[5] = { 0, 16, 32, 47, 63 }, ct[4] = { 0, 50, 23, 11 }, cq[3] = { 0, 28, 13 };
  unsigned a = m & 1 ? 127 : 0, x = m >> 1, b = 0, v;

  if (!r->trit && !r->quint) {
    v = spread(m, r->bits, 6);
  } else if (!r->bits) {
    v = r->trit ? t0[d] : q0[d];
  } else {
    if (r->trit)
      b = r->bits == 2 ? x * 0x45 : r->bits == 3 ? x << 5 | x : 0;
    else
      b = r->bits == 2 ? x * 0x42 : 0;
    v = d * (r->trit ? ct[r->bits] : cq[r->bits]) + b;
    v ^= a;
    v = (a & 0x20) | v >> 2;
  }
  return v > 32 ? v + 1 : v;
}

// the partition texel (x, y) of a 4x4 block is in
static unsigned partition_of(unsigned seed, unsigned x, unsigned y, unsigned parts) {
  unsigned s[8], i, sh1, sh2, v[4];
  uint32_t r;

  x <<= 1, y <<= 1;
  seed += (parts - 1) * 1024;
  r = seed;
  r ^= r >> 15, r -= r << 17, r += r << 7, r += r << 4, r ^= r >> 5, r += r << 16, r ^= r >> 7, r ^= r >> 3, r ^= r << 6, r ^= r >> 17;
  for (i = 0; i < 8; i++) {
    s[i] = r >> (4 * i) & 15, s[i] *= s[i];
  }
  if (seed & 1)
    sh1 = seed & 2 ? 4 : 5, sh2 = parts == 3 ? 6 : 5;
  else
    sh1 = parts == 3 ? 6 : 5, sh2 = seed & 2 ? 4 : 5;
  for (i = 0; i < 8; i++) {
    s[i] >>= i & 1 ? sh2 : sh1;
  }
  v[0] = (s[0] * x + s[1] * y + (r >> 14)) & 63, v[1] = (s[2] * x + s[3] * y + (r >> 10)) & 63;
  v[2] = parts < 3 ? 0 : (s[4] * x + s[5] * y + (r >> 6)) & 63, v[3] = parts < 4 ? 0 : (s[6] * x + s[7] * y + (r >> 2)) & 63;
  return v[0] >= v[1] && v[0] >= v[2] && v[0] >= v[3] ? 0 : v[1] >= v[2] && v[1] >= v[3] ? 1 : v[2] >= v[3] ? 2 : 3;
}

static int clamp8(int v) {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

static void set4(int *e, int r, int g, int b, int a) {
  e[0] = clamp8(r), e[1] = clamp8(g), e[2] = clamp8(b), e[3] = clamp8(a);
}

static void contract4(int *e, int r, int g, int b, int a) {
  set4(e, (r + b) >> 1, (g + b) >> 1, b, a);
}

static void transfer(int *a, int *b) {
  *b = *b >> 1 | (*a & 0x80), *a = *a >> 1 & 0x3f;
  if (*a & 0x20)
    *a -= 0x40;
}

// -1 for the HDR modes
static int endpoints(unsigned mode, const uint8_t *c, int *e0, int *e1) {
  int v[8], i;

  for (i = 0; i < 8; i++) {
    v[i] = c[i];
  }
  switch (mode) {
  case 0:
    set4(e0, v[0], v[0], v[0], 255), set4(e1, v[1], v[1], v[1], 255);
    return 0;
  case 1:
    i = v[0] >> 2 | (v[1] & 0xc0);
    set4(e0, i, i, i, 255);
    i += v[1] & 0x3f;
    set4(e1, i, i, i, 255);
    return 0;
  case 4:
    set4(e0, v[0], v[0], v[0], v[2]), set4(e1, v[1], v[1], v[1], v[3]);
    return 0;
  case 5:
    transfer(&v[1], &v[0]), transfer(&v[3], &v[2]);
    set4(e0, v[0], v[0], v[0], v[2]), set4(e1, v[0] + v[1], v[0] + v[1], v[0] + v[1], v[2] + v[3]);
    return 0;
  case 6:
  case 10:
    set4(e0, v[0] * v[3] >> 8, v[1] * v[3] >> 8, v[2] * v[3] >> 8, mode == 6 ? 255 : v[4]);
    set4(e1, v[0], v[1], v[2], mode == 6 ? 255 : v[5]);
    return 0;
  case 8:
  case 12:
    if (mode == 8)
      v[6] = v[7] = 255;
    if (v[1] + v[3] + v[5] >= v[0] + v[2] + v[4])
      set4(e0, v[0], v[2], v[4], v[6]), set4(e1, v[1], v[3], v[5], v[7]);
    else
      contract4(e0, v[1], v[3], v[5], v[7]), contract4(e1, v[0], v[2], v[4], v[6]);
    return 0;
  case 9:
  case 13:
    transfer(&v[1], &v[0]), transfer(&v[3], &v[2]), transfer(&v[5], &v[4]);
    if (mode == 9)
      v[6] = 255, v[7] = 0;
    else
      transfer(&v[7], &v[6]);
    if (v[1] + v[3] + v[5] >= 0)
      set4(e0, v[0], v[2], v[4], v[6]), set4(e1, v[0] + v[1], v[2] + v[3], v[4] + v[5], v[6] + v[7]);
    else
      contract4(e0, v[0] + v[1], v[2] + v[3], v[4] + v[5], v[6] + v[7]), contract4(e1, v[0], v[2], v[4], v[6]);
    return 0;
  }
  return -1;
}

// a block's weight grid and weight range, 0 when the mode is reserved or does not fit a 4x4 block
static int block_mode(unsigned m, unsigned *w, unsigned *h, const struct range **r, unsigned *planes) {
  unsigned a = m >> 5 & 3, b, rr = m >> 4 & 1, hp = m >> 9 & 1, dual = m >> 10 & 1;

  if (m & 3) {
    rr |= (m & 3) << 1;
    b = m >> 7 & 3;
    switch (m >> 2 & 3) {
    case 0: *w = b + 4, *h = a + 2; break;
    case 1: *w = b + 8, *h = a + 2; break;
    case 2: *w = a + 2, *h = b + 8; break;
    default:
      if (b & 2)
        *w = (b & 1) + 2, *h = a + 2;
      else
        *w = a + 2, *h = (b & 1) + 6;
    }
  } else {
    if (!(m >> 2 & 3))
      return 0;
    rr |= (m >> 2 & 3) << 1;
    switch (m >> 7 & 3) {
    case 0: *w = 12, *h = a + 2; break;
    case 1: *w = a + 2, *h = 12; break;
    case 2: *w = a + 6, *h = (m >> 9 & 3) + 6, hp = dual = 0; break;
    default:
      if (a > 1)
        return 0;
      *w = a ? 10 : 6, *h = a ? 6 : 10;
    }
  }
  *r = &ranges[rr - 2 + (hp ? 6 : 0)], *planes = 1 + dual;
  return *w <= 4 && *h <= 4;
}

static const uint8_t error[4] = { 255, 0, 255, 255 };

static int decode(const uint8_t *data, int srgb, uint8_t out[16][4]) {
  struct bits b, rev;
  const struct range *wr, *cr = 0;
  unsigned mode, w, h, planes, parts, n, wbits, below, cem[4], values = 0, i, at, ccs = 4, avail;
  uint8_t low[64], high[64], weights[32], colours[18 + 8] = { 0 };
  int e[4][2][4], hdr[4];

  memcpy(&b.lo, data, 8), memcpy(&b.hi, data + 8, 8);
  mode = get(&b, 0, 11);
  if ((mode & 0x1ff) == 0x1fc) {
    // one colour for the block, bit 9 set for half floats
    unsigned x0 = get(&b, 12, 13), x1 = get(&b, 25, 13), y0 = get(&b, 38, 13), y1 = get(&b, 51, 13);

    if (mode & 0x200 || get(&b, 10, 2) != 3 || ((x0 & x1 & y0 & y1) != 0x1fff && (x0 >= x1 || y0 >= y1)))
      return -1;
    for (i = 0; i < 16; i++) {
      for (n = 0; n < 4; n++) {
        out[i][n] = data[9 + 2 * n];
      }
    }
    return 0;
  }
  if (!block_mode(mode, &w, &h, &wr, &planes))
    return -1;
  n = w * h * planes, wbits = ise_bits(wr, n), parts = get(&b, 11, 2) + 1;
  if (n > 64 || wbits < 24 || wbits > 96 || (parts == 4 && planes == 2))
    return -1;

  // the colour endpoint modes: one for all partitions, or a base class and a bit and a mode for each, which
  // continue below the weights
  below = 128 - wbits;
  if (parts == 1) {
    cem[0] = get(&b, 13, 4), at = 17;
  } else {
    unsigned all = get(&b, 23, 6);

    at = 29;
    if (!(all & 3)) {
      for (i = 0; i < parts; i++) {
        cem[i] = all >> 2;
      }
    } else {
      unsigned extra = 3 * parts - 4, bits = all >> 2;

      below -= extra;
      bits |= get(&b, below, extra) << 4;
      for (i = 0; i < parts; i++) {
        cem[i] = ((all & 3) - 1 + (bits >> i & 1)) << 2 | (bits >> (parts + 2 * i) & 3);
      }
    }
  }
  if (planes == 2)
    below -= 2, ccs = get(&b, below, 2);
  for (i = 0; i < parts; i++) {
    values += 2 * ((cem[i] >> 2) + 1);
  }
  if (values > 18 || below < at)
    return -1;
  avail = below - at;
  if (avail < (13 * values + 4) / 5)
    return -1;
  for (i = 4; i < sizeof(ranges) / sizeof(ranges[0]); i++) {
    if (ise_bits(&ranges[i], values) <= avail)
      cr = &ranges[i];
  }
  ise(&b, at, cr, values, low, high);
  for (i = 0; i < values; i++) {
    colours[i] = (uint8_t)colour_value(cr, low[i], high[i]);
  }
  for (i = 0, at = 0; i < parts; i++) {
    hdr[i] = endpoints(cem[i], colours + at, e[i][0], e[i][1]) != 0;
    at += 2 * ((cem[i] >> 2) + 1);
  }

  rev.lo = reversed(b.hi), rev.hi = reversed(b.lo);
  ise(&rev, 0, wr, n, low, high);
  for (i = 0; i < n; i++) {
    weights[i] = (uint8_t)weight_value(wr, low[i], high[i]);
  }
  for (i = 0; i < 16; i++) {
    unsigned x = i & 3, y = i >> 2, part = parts > 1 ? partition_of(get(&b, 13, 10), x, y, parts) : 0, c, p, wt[2] = { 0 };
    unsigned gx = (x * 342 * (w - 1) + 32) >> 6, gy = (y * 342 * (h - 1) + 32) >> 6, fx = gx & 15, fy = gy & 15;
    unsigned w11 = (fx * fy + 8) >> 4, w10 = fy - w11, w01 = fx - w11, w00 = 16 - fx - fy + w11, v0 = (gx >> 4) + (gy >> 4) * w;

    if (hdr[part]) {
      memcpy(out[i], error, 4);
      continue;
    }
    for (p = 0; p < planes; p++) {
      unsigned sum = 8 + weights[v0 * planes + p] * w00;

      if (w01)
        sum += weights[(v0 + 1) * planes + p] * w01;
      if (w10)
        sum += weights[(v0 + w) * planes + p] * w10;
      if (w11)
        sum += weights[(v0 + w + 1) * planes + p] * w11;
      wt[p] = sum >> 4;
    }
    for (c = 0; c < 4; c++) {
      unsigned c0 = (unsigned)e[part][0][c], c1 = (unsigned)e[part][1][c], t = wt[planes == 2 && c == ccs];

      c0 = c0 << 8 | (srgb ? 0x80 : c0), c1 = c1 << 8 | (srgb ? 0x80 : c1);
      out[i][c] = (uint8_t)((c0 * (64 - t) + c1 * t + 32) >> 6 >> 8);
    }
  }
  return 0;
}

void pd_astc_block(const uint8_t *data, int srgb, uint8_t out[16][4]) {
  if (decode(data, srgb, out)) {
    for (unsigned i = 0; i < 16; i++) {
      memcpy(out[i], error, 4);
    }
  }
}
