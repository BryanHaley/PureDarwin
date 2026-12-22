// raster.c - the CPU rasterizer: vertex and fragment stages into the target
// Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: MPL-2.0 OR BSD-2-Clause

#include "raster.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "airjitd.h"
#include "blend.h"
#include "probe.h"
#include "runtime.h"
#include "stage.h"
#include "texture.h"

#define PD_MAX_FLOATS (PD_MAX_RESULTS * 16)
// a batch whose triangles' bounds add up to this many pixels or more shades in tiles across the cores
#define PD_RASTER_MIN_PIXELS 4096
#define PD_RASTER_TILE 64
#define PD_MAX_WORKERS 128
// triangles set up before they are rastered, in order
#define PD_PRIM_BATCH 4096

// where a fragment stage-in parameter comes from: a float offset into the varyings, its lanes and interpolation
struct pd_fin {
  int16_t at;
  uint8_t count, interp;
};

struct pd_draw {
  struct PDDrawRequest *r;
  // the request's extension, NULL when the sender left it out
  const struct PDDrawExt *x;
  uint8_t *base, *target;
  uint32_t bsize;
  const struct StageInfo *vs, *fs;
  struct PDTex texs[PD_DRAW_TEXS], vtexs[PD_DRAW_TEXS];
  struct PDSampler samp[PD_DRAW_TEXS], vsamp[PD_DRAW_TEXS];
  // the depth/stencil attachment, and the tests that use it
  uint8_t *zs;
  uint32_t zbpr, zfmt, zw, zh;
  int ztest, stest;
  // the stencil's texture when it is not the depth's
  uint8_t *ss;
  uint32_t sbpr;
  // culling: 1 front, 2 back, counter-clockwise front faces, set while triangles of a triangle primitive
  // are set up
  unsigned cull;
  int ccw, culling;
  // for each viewport: its six numbers, and the pixels its primitives may touch
  double viewport[PD_DRAW_VIEWPORTS][6];
  struct { int x0, y0, x1, y1; } bounds[PD_DRAW_VIEWPORTS];
  // the primitive being set up: its viewport and layer
  unsigned vp, layer, nviewports, nlayers;
  // samples per pixel, and how many passed the tests
  unsigned samples;
  uint64_t visible;
  // the fragment's derivative passes also serve implicit levels of detail
  int lod;
  uint8_t args[PD_ARG_BYTES] __attribute__((aligned(16))), out[PD_OUT_BYTES] __attribute__((aligned(16)));
  float vpos[3][4], vvar[3][PD_MAX_VARYINGS];
  // varyings every pixel takes from the primitive's first vertex
  uint8_t vflat[PD_MAX_VARYINGS];
  // a vertex's clip distances, point size, layer and viewport
  float vclip[3][PD_MAX_CLIPS], vsize[3];
  unsigned vlayer[3], vvp[3], nclip;
  unsigned nvar, prim;
  // the point being set up, 0 for other primitives
  float psize;
  struct pd_fin fin[PD_MAX_PARAMS];
  // fragment arguments every pixel shares (buffers, textures, samplers), and the slots set per pixel
  uint8_t ftmpl[PD_ARG_BYTES];
  uint8_t fslots[PD_MAX_PARAMS];
  unsigned nfslots;
  // varyings interpolated per pixel: the fragment's inputs and the probe's four, all when watching
  unsigned ninterp;
  // a fragment buffer the encoder left unbound fails the draw at its first pixel
  int ferr;
  unsigned ferr_loc;
  // the batch of set-up triangles and the tiles they are binned into
  unsigned nprims;
  uint32_t ntiles, tile, tiles_x, tile_x0, tile_y0;
  volatile int stop;
  // the first triangle's clip positions, logged when a traced draw covers nothing
  float first[3][4];
  uint32_t first_vid[3];
  int have_first;
  struct pd_probe probe;
};

// a triangle in target pixels: x, y, depth, 1/w per vertex
struct pd_tri {
  float sx[3], sy[3], sz[3], sw[3];
  float area;
  // facing the viewer: points and lines always are
  int front;
  // depth bias for this triangle, window depth units
  float bias;
  // the vertices' w differ, so perspective inputs need the correction
  int persp;
  // positions snapped to 1/256 pixel, so a shared edge's two triangles get exactly negated edge values
  int64_t fx[3], fy[3], farea;
  // which edges own the pixels exactly on them, and the vertices' varyings
  int own[3];
  unsigned vp, layer, prim;
  // a point's top left corner and size
  float px, py, psize;
  const float (*vvar)[PD_MAX_VARYINGS];
};

// a triangle waiting in the batch, with its clipped pixel bounds
struct pd_prim {
  struct pd_tri t;
  int minx, maxx, miny, maxy;
  float vvar[3][PD_MAX_VARYINGS];
};

static struct pd_prim prims[PD_PRIM_BATCH];

#define PD_SUBPIXEL 256

static float min3(const float *v) {
  return v[0] < v[1] ? (v[0] < v[2] ? v[0] : v[2]) : (v[1] < v[2] ? v[1] : v[2]);
}

static float max3(const float *v) {
  return v[0] > v[1] ? (v[0] > v[2] ? v[0] : v[2]) : (v[1] > v[2] ? v[1] : v[2]);
}

static uint8_t *arg_slot(struct pd_draw *d, unsigned i) {
  return d->args + i * PD_ARG_SLOT;
}

static void put_ptr(uint8_t *slot, const void *p) {
  uint64_t v = (uint64_t)(uintptr_t)p;

  memcpy(slot, &v, 8);
}

// one float lane of a slot, as half or float
static void put_lane(uint8_t *slot, unsigned c, int half, float v) {
  if (half) {
    uint16_t h = float_to_half(v);
    memcpy(slot + c * 2, &h, 2);
  } else {
    memcpy(slot + c * 4, &v, 4);
  }
}

// metal leaves a buffer the shader reads but the encoder never bound undefined, here it reads zeros, so a draw
// that forgets one (Apple's OpenGL-to-Metal sample, its reflection pass) still runs
static const uint8_t unbound_zeros[65536] __attribute__((aligned(16)));

static const void *bound_buffer(struct pd_draw *d, const struct PDDrawBuffer *bufs, unsigned loc) {
  const struct PDDrawBuffer *b;

  if (loc >= PD_METAL_BUFS)
    return 0;
  if (loc < PD_DRAW_BUFS)
    b = &bufs[loc];
  else {
    const struct PDDrawBuffer *high = pd_draw_high_buffers(d->x, bufs == d->r->vbuf);
    b = high ? &high[loc - PD_DRAW_BUFS] : 0;
  }
  if (!b || !b->size)
    return unbound_zeros;
  return b->off <= d->bsize && b->size <= d->bsize - b->off ? d->base + b->off : 0;
}

// 0 with the vertex id, 1 at a strip restart. The id counts from the draw's first vertex, an index adds
// its base vertex
static int fetch_vertex_id(struct pd_draw *d, uint32_t i, uint32_t *vid) {
  struct PDDrawRequest *r = d->r;
  int wide = d->x && r->indexBytes == 4;

  if (r->indexed) {
    uint32_t ix = 0;
    unsigned n = wide ? 4 : 2;

    if ((uint64_t)r->indexOff + (uint64_t)i * n + n > d->bsize)
      return PD_ERR_OUT_OF_RANGE;

    memcpy(&ix, d->base + r->indexOff + (uint64_t)i * n, n);
    if ((r->prim == PD_PRIM_TRIANGLE_STRIP || r->prim == PD_PRIM_LINE_STRIP) && ix == (wide ? 0xffffffffu : 0xffffu))
      return 1;
    i = ix + (d->x ? (uint32_t)d->x->baseVertex : 0);
  } else if (d->x) {
    i += d->x->firstVertex;
  }

  *vid = i;
  return 0;
}

// the MTLVertexFormat description: lanes, bytes per lane, kind ('u' 's' unsigned or signed integer, 'U' 'S' normalized,
// 'h' half, 'f' float, special packed ones by their own letter)
static const struct {
  uint8_t n, bytes;
  char kind;
} vfmts[56] = {
  [1] = { 2, 1, 'u' },  [2] = { 3, 1, 'u' },  [3] = { 4, 1, 'u' },  [4] = { 2, 1, 's' },  [5] = { 3, 1, 's' },
  [6] = { 4, 1, 's' },  [7] = { 2, 1, 'U' },  [8] = { 3, 1, 'U' },  [9] = { 4, 1, 'U' },  [10] = { 2, 1, 'S' },
  [11] = { 3, 1, 'S' }, [12] = { 4, 1, 'S' }, [13] = { 2, 2, 'u' }, [14] = { 3, 2, 'u' }, [15] = { 4, 2, 'u' },
  [16] = { 2, 2, 's' }, [17] = { 3, 2, 's' }, [18] = { 4, 2, 's' }, [19] = { 2, 2, 'U' }, [20] = { 3, 2, 'U' },
  [21] = { 4, 2, 'U' }, [22] = { 2, 2, 'S' }, [23] = { 3, 2, 'S' }, [24] = { 4, 2, 'S' }, [25] = { 2, 2, 'h' },
  [26] = { 3, 2, 'h' }, [27] = { 4, 2, 'h' }, [28] = { 1, 4, 'f' }, [29] = { 2, 4, 'f' }, [30] = { 3, 4, 'f' },
  [31] = { 4, 4, 'f' }, [32] = { 1, 4, 's' }, [33] = { 2, 4, 's' }, [34] = { 3, 4, 's' }, [35] = { 4, 4, 's' },
  [36] = { 1, 4, 'u' }, [37] = { 2, 4, 'u' }, [38] = { 3, 4, 'u' }, [39] = { 4, 4, 'u' }, [40] = { 4, 4, 'A' },
  [41] = { 4, 4, 'B' }, [42] = { 4, 1, 'C' }, [45] = { 1, 1, 'u' }, [46] = { 1, 1, 's' }, [47] = { 1, 1, 'U' },
  [48] = { 1, 1, 'S' }, [49] = { 1, 2, 'u' }, [50] = { 1, 2, 's' }, [51] = { 1, 2, 'U' }, [52] = { 1, 2, 'S' },
  [53] = { 1, 2, 'h' },
};

unsigned pd_vertex_bytes(unsigned fmt) {
  if (fmt >= PD_ARRAY_LEN(vfmts))
    return 0;
  return vfmts[fmt].kind == 'A' || vfmts[fmt].kind == 'B' ? 4 : vfmts[fmt].n * vfmts[fmt].bytes;
}

// lane k of an attribute as a float (f) and as integer bits (u)
void pd_vertex_lanes(unsigned fmt, const uint8_t *p, float *f, uint32_t *u) {
  unsigned k, n = vfmts[fmt].n, b = vfmts[fmt].bytes;
  char kind = vfmts[fmt].kind;

  f[0] = f[1] = f[2] = 0, f[3] = 1;
  u[0] = u[1] = u[2] = 0, u[3] = 1;
  if (kind == 'A' || kind == 'B') {
    uint32_t w;
    memcpy(&w, p, 4);
    for (k = 0; k < 4; k++) {
      uint32_t bits = k < 3 ? (w >> (10 * k)) & 0x3ff : w >> 30;
      if (kind == 'B') {
        f[k] = bits / (k < 3 ? 1023.0f : 3.0f);
      } else {
        int32_t s = k < 3 ? (int32_t)(bits << 22) >> 22 : (int32_t)(bits << 30) >> 30;
        float v = s / (k < 3 ? 511.0f : 1.0f);
        f[k] = v < -1 ? -1 : v;
      }
      u[k] = bits;
    }
    return;
  }
  if (kind == 'C') {
    f[0] = p[2] / 255.0f, f[1] = p[1] / 255.0f, f[2] = p[0] / 255.0f, f[3] = p[3] / 255.0f;
    u[0] = p[2], u[1] = p[1], u[2] = p[0], u[3] = p[3];
    return;
  }
  for (k = 0; k < n; k++) {
    const uint8_t *q = p + k * b;
    uint32_t v = 0;
    float x;

    memcpy(&v, q, b);
    switch (kind) {
    case 'h': x = half_to_float((uint16_t)v); break;
    case 'f': memcpy(&x, &v, 4); break;
    case 's':
    case 'S': {
      int32_t s = b == 1 ? (int8_t)v : b == 2 ? (int16_t)v : (int32_t)v;
      x = kind == 'S' ? s / (b == 1 ? 127.0f : 32767.0f) : (float)s;
      if (x < -1 && kind == 'S')
        x = -1;
      v = (uint32_t)s;
      break;
    }
    case 'U': x = v / (b == 1 ? 255.0f : 65535.0f); break;
    default: x = (float)v; break;
    }
    f[k] = x, u[k] = v;
  }
}

// a stage_in attribute through the draw's vertex descriptor into its argument slot
static int fetch_attribute(struct pd_draw *d, unsigned slot, uint32_t vid, uint32_t inst) {
  const struct StageInfo *vs = d->vs;
  unsigned loc = vs->ploc[slot], k, n = vs->pcount[slot] < 4 ? vs->pcount[slot] : 4;
  const struct PDVertexAttr *at;
  const struct PDVertexLayout *l;
  const struct PDDrawBuffer *b;
  uint8_t *s = arg_slot(d, slot);
  uint64_t idx, addr;
  uint32_t u[4];
  float f[4];

  memset(s, 0, PD_ARG_SLOT);
  if (!d->x || loc >= PD_VERTEX_ATTRS || !(at = &d->x->attr[loc])->format || !pd_vertex_bytes(at->format))
    return 0;
  l = &d->x->layout[at->buffer < PD_VERTEX_ATTRS ? at->buffer : 0];
  if (at->buffer >= PD_DRAW_BUFS || !(b = &d->r->vbuf[at->buffer])->size) {
    logmsg("AIRJITD: vertex attribute %u reads unbound buffer %u", loc, at->buffer);
    return PD_ERR_BUFFER;
  }
  idx = l->step == 0 ? 0 : l->step == 2 ? d->x->baseInstance + (inst - d->x->baseInstance) / (l->rate ? l->rate : 1) : vid;
  addr = idx * l->stride + at->offset;
  // past the buffer's end reads zeros
  if (addr + pd_vertex_bytes(at->format) > b->size)
    return 0;
  pd_vertex_lanes(at->format, d->base + b->off + addr, f, u);

  for (k = 0; k < n; k++) {
    if (vs->pint[slot])
      memcpy(s + k * vs->pwidth[slot], &u[k], vs->pwidth[slot] < 4 ? vs->pwidth[slot] : 4);
    else
      put_lane(s, k, vs->pwidth[slot] == 2, f[k]);
  }
  return 0;
}

// a lane alone in its simdgroup
static const uint32_t simd_width = 32;

// vertex params: air.buffer(location N) is bound buffer N of this stage, vertex_id the index
static int shade_vertex(struct pd_draw *d, uint32_t vid, uint32_t iid, unsigned t) {
  const struct StageInfo *vs = d->vs;
  float vals[PD_MAX_FLOATS];
  unsigned n, i;

  pd_job_blame(d->r->vfn);

  memset(d->args, 0, sizeof(d->args));

  for (i = 0; i < vs->nparams && i < PD_MAX_PARAMS; i++) {
    const void *p = 0;
    int rc;

    if (vs->pkind[i] == PK_VERTEX_ID) {
      memcpy(arg_slot(d, i), &vid, 4);
      continue;
    }

    if (vs->pkind[i] == PK_INSTANCE_ID) {
      memcpy(arg_slot(d, i), &iid, 4);
      continue;
    }

    if (vs->pkind[i] == PK_BASE_INSTANCE || vs->pkind[i] == PK_BASE_VERTEX) {
      uint32_t v = !d->x ? 0 : vs->pkind[i] == PK_BASE_INSTANCE ? d->x->baseInstance : (uint32_t)d->x->baseVertex;
      memcpy(arg_slot(d, i), &v, 4);
      continue;
    }

    if (vs->pkind[i] == PK_SIMD_WIDTH) {
      memcpy(arg_slot(d, i), &simd_width, 4);
      continue;
    }

    if (vs->pkind[i] == PK_VERTEX_INPUT) {
      if ((rc = fetch_attribute(d, i, vid, iid)))
        return rc;
      continue;
    }

    // the vertex stage's own textures and samplers, when the request has them
    if (vs->pkind[i] == PK_TEXTURE && d->x) {
      unsigned loc = vs->ploc[i];
      if (loc + vs->pcount[i] > PD_DRAW_TEXS)
        return PD_ERR_BAD_FUNCTION;
      put_ptr(arg_slot(d, i), vs->pcount[i] > 1 || d->vtexs[loc].data ? &d->vtexs[loc] : 0);
      continue;
    }

    if (vs->pkind[i] == PK_SAMPLER && d->x) {
      if (vs->ploc[i] + vs->pcount[i] > PD_DRAW_TEXS)
        return PD_ERR_BAD_FUNCTION;
      put_ptr(arg_slot(d, i), &d->vsamp[vs->ploc[i]]);
      continue;
    }

    if (vs->pkind[i] == PK_BUFFER) {
      p = bound_buffer(d, d->r->vbuf, vs->ploc[i]);

      if (!p) {
        logmsg("AIRJITD: vertex buffer %u not bound", vs->ploc[i]);
        return PD_ERR_BUFFER;
      }
    }

    put_ptr(arg_slot(d, i), p);
  }

  pd_stage_run(vs, d->args, d->out);
  n = unpack_result(vs, d->out, vals);

  // no position: the draw is for what its vertices write
  if (n < 4)
    memset(vals, 0, sizeof(vals)), n = 4;

  // AIRJITD_DUMP_VS=1 logs what the first vertices come out as
  {
    static int dump = -1, shown;

    if (dump < 0)
      dump = getenv("AIRJITD_DUMP_VS") != NULL;
    if (dump && shown++ < 24) {
      char line[512];
      int len = snprintf(line, sizeof(line), "AIRJITD: vertex %u of %s:", vid, d->r->vfn ? "the draw" : "?");

      for (i = 0; i < n && i < 12 && len < (int)sizeof(line) - 16; i++)
        len += snprintf(line + len, sizeof(line) - len, " %g", vals[i]);
      logmsg("%s", line);
    }
  }

  {
    unsigned at = 0, k, var = 4;
    float v[16];

    d->vsize[t] = 1, d->vlayer[t] = d->vvp[t] = d->nclip = 0;
    for (i = 0; i < vs->nelems; at += vs->elemBytes[i], i++) {
      if (!vs->elemSkip[i] && i != vs->elemPos) {
        // integers go to the fragment stage as their bits
        for (k = 0; k < vs->elemCount[i] && vs->elemInt[i]; k++) {
          uint32_t bits = 0;
          memcpy(&bits, d->out + at + k * vs->elemInt[i], vs->elemInt[i] < 4 ? vs->elemInt[i] : 4);
          memcpy(&vals[var + k], &bits, 4);
        }
        var += vs->elemCount[i];
      }
      if (vs->elemSkip[i] < PD_SKIP_POINT_SIZE)
        continue;
      pd_unpack_elem(vs, i, d->out + at, v);
      if (vs->elemSkip[i] == PD_SKIP_POINT_SIZE)
        d->vsize[t] = v[0];
      else if (vs->elemSkip[i] == PD_SKIP_LAYER)
        d->vlayer[t] = (unsigned)v[0];
      else if (vs->elemSkip[i] == PD_SKIP_VIEWPORT)
        d->vvp[t] = (unsigned)v[0];
      else
        for (k = 0; k < vs->elemCount[i] && d->nclip < PD_MAX_CLIPS; k++) {
          d->vclip[t][d->nclip++] = v[k];
        }
    }
  }

  memcpy(d->vpos[t], vals, 16);
  d->nvar = n - 4 > PD_MAX_VARYINGS ? PD_MAX_VARYINGS : n - 4;
  memcpy(d->vvar[t], vals + 4, d->nvar * 4);
  return 0;
}

// clip space to the viewport, Metal's y points down
static void project(struct pd_draw *d, struct pd_tri *tri) {
  const double *vp = d->viewport[d->vp];
  unsigned t;

  for (t = 0; t < 3; t++) {
    float w = d->vpos[t][3] != 0 ? d->vpos[t][3] : 1;
    tri->sx[t] = (float)(vp[0] + (d->vpos[t][0] / w + 1) * 0.5 * vp[2]);
    tri->sy[t] = (float)(vp[1] + (1 - d->vpos[t][1] / w) * 0.5 * vp[3]);
    tri->sz[t] = d->vpos[t][2] / w;
    tri->sw[t] = 1 / w;
  }

  // both of a point's triangles have its top right and bottom left corners
  if (d->psize > 0)
    tri->px = min3(tri->sx), tri->py = min3(tri->sy);
  tri->persp = tri->sw[0] != tri->sw[1] || tri->sw[1] != tri->sw[2];
  tri->front = 1, tri->bias = 0;
  tri->vp = d->vp, tri->layer = d->layer, tri->prim = d->prim, tri->psize = d->psize;

  tri->area = (tri->sx[1] - tri->sx[0]) * (tri->sy[2] - tri->sy[0]) -
              (tri->sx[2] - tri->sx[0]) * (tri->sy[1] - tri->sy[0]);

  for (t = 0; t < 3; t++) {
    tri->fx[t] = (int64_t)llroundf(tri->sx[t] * PD_SUBPIXEL);
    tri->fy[t] = (int64_t)llroundf(tri->sy[t] * PD_SUBPIXEL);
  }
  tri->farea = (tri->fx[1] - tri->fx[0]) * (tri->fy[2] - tri->fy[0]) -
               (tri->fx[2] - tri->fx[0]) * (tri->fy[1] - tri->fy[0]);
}

// in doubles, so the two triangles of a quad agree on the pixels they share
static void barycentric(const struct pd_tri *t, float px, float py, double u[3]) {
  double x0 = (double)t->sx[0] - px, x1 = (double)t->sx[1] - px, x2 = (double)t->sx[2] - px;
  double y0 = (double)t->sy[0] - py, y1 = (double)t->sy[1] - py, y2 = (double)t->sy[2] - py, sum;

  // each its own edge function, so a pixel exactly on an edge gets an exact 0 for the fill rule
  u[0] = x1 * y2 - x2 * y1, u[1] = x2 * y0 - x0 * y2, u[2] = x0 * y1 - x1 * y0;
  sum = u[0] + u[1] + u[2];
  u[0] /= sum, u[1] /= sum, u[2] /= sum;
}

// fill rule: a pixel exactly on a shared edge goes to the triangle Metal picks (checked against M1). Edge i
// runs from vertex i+1 to i+2 in one winding, so the pair walks it in opposite directions
static void edge_owners(const struct pd_tri *t, int own[3]) {
  unsigned i;

  for (i = 0; i < 3; i++) {
    unsigned a = (i + 1) % 3, b = (i + 2) % 3;
    int64_t dx = t->fx[b] - t->fx[a], dy = t->fy[b] - t->fy[a];

    if (t->farea < 0)
      dx = -dx, dy = -dy;

    own[i] = dy < 0 || (dy == 0 && dx > 0);
  }
}

// in: position x, y, depth, 1/w, then each varying
static void interpolate(struct pd_draw *d, const struct pd_tri *t, const double u[3], float qx, float qy, float *in) {
  unsigned i;

  in[0] = qx, in[1] = qy;
  in[2] = (float)(u[0] * t->sz[0] + u[1] * t->sz[1] + u[2] * t->sz[2]);
  in[3] = (float)(u[0] * t->sw[0] + u[1] * t->sw[1] + u[2] * t->sw[2]);

  for (i = 0; i < d->nvar && i < d->ninterp; i++) {
    in[4 + i] = (float)(u[0] * t->vvar[0][i] + u[1] * t->vvar[1][i] + u[2] * t->vvar[2][i]);
  }

  // the probe logs four varyings
  for (; i < 4; i++) {
    in[4 + i] = 0;
  }
}

// one lane of a fragment input: in[] is already the screen-linear value
static float varying(const struct pd_tri *t, const double u[3], const float *in, unsigned at, unsigned interp) {
  double w0, w1, w2;

  if (interp == PD_INTERP_FLAT)
    return t->vvar[0][at];

  if (interp == PD_INTERP_LINEAR || !t->persp)
    return in[4 + at];

  w0 = u[0] * t->sw[0], w1 = u[1] * t->sw[1], w2 = u[2] * t->sw[2];
  return (float)((w0 * t->vvar[0][at] + w1 * t->vvar[1][at] + w2 * t->vvar[2][at]) / (w0 + w1 + w2));
}

// the lane at another point of the pixel, u its weights
static float varying_at(const struct pd_tri *t, const double u[3], unsigned at, unsigned interp) {
  double w[3] = { u[0], u[1], u[2] };

  if (interp == PD_INTERP_FLAT)
    return t->vvar[0][at];
  if (interp == PD_INTERP_PERSPECTIVE)
    w[0] *= t->sw[0], w[1] *= t->sw[1], w[2] *= t->sw[2];
  return (float)((w[0] * t->vvar[0][at] + w[1] * t->vvar[1][at] + w[2] * t->vvar[2][at]) / (w[0] + w[1] + w[2]));
}

// pairs each fragment stage-in parameter with the vertex output of the same name, an unnamed
// one takes the next output in order
static void link_varyings(struct pd_draw *d) {
  const struct StageInfo *vs = d->vs, *fs = d->fs;
  int at[PD_MAX_RESULTS], used[PD_MAX_RESULTS] = { 0 };
  unsigned i, slot, off = 0, next = 0;

  // unpack_result puts the position first and the varyings after it, in their order
  for (i = 0; i < vs->nelems && i < PD_MAX_RESULTS; i++) {
    at[i] = -1;
    if (vs->elemSkip[i] || i == vs->elemPos)
      continue;
    at[i] = (int)off;
    off += vs->elemCount[i];
  }
  used[vs->elemPos < PD_MAX_RESULTS ? vs->elemPos : 0] = 1;
  memset(d->vflat, 0, sizeof(d->vflat));

  for (slot = 0; slot < fs->nparams && slot < PD_MAX_PARAMS; slot++) {
    struct pd_fin *b = &d->fin[slot];
    unsigned e = vs->nelems;

    b->count = 0;
    if (fs->pkind[slot] != PK_STAGE_IN)
      continue;

    for (i = 0; i < vs->nelems && fs->pvar[slot]; i++) {
      if (at[i] >= 0 && vs->elemVar[i] == fs->pvar[slot]) {
        e = i;
        break;
      }
    }

    if (e == vs->nelems) {
      while (next < vs->nelems && (at[next] < 0 || used[next]))
        next++;
      e = next;
      if (fs->pvar[slot])
        logv("AIRJITD:   %s input %u has no output of its name in %s", fs->name, slot, vs->name);
    }

    if (e >= vs->nelems || at[e] >= PD_MAX_VARYINGS)
      continue;

    used[e] = 1;
    b->at = (int16_t)at[e];
    unsigned lanes = PD_MAX_VARYINGS - (unsigned)at[e];
    if (lanes > vs->elemCount[e])
      lanes = vs->elemCount[e];
    b->count = (uint8_t)(lanes < fs->pcount[slot] ? lanes : fs->pcount[slot]);
    b->interp = fs->pint[slot] ? PD_INTERP_FLAT : fs->pinterp[slot];
    if (b->interp == PD_INTERP_FLAT)
      memset(d->vflat + b->at, 1, b->count);
  }
}

// one thread's pixel work: its own argument and result blocks and probe counters
struct pd_frag {
  struct pd_draw *d;
  uint8_t args[PD_ARG_BYTES] __attribute__((aligned(16))), out[PD_OUT_BYTES] __attribute__((aligned(16)));
  struct pd_probe probe;
  // the pixel's covered samples, and the one being shaded and stored
  unsigned cover, sample, layer;
  uint64_t visible;
};

// sample positions in sixteenths of a pixel, for 1, 2 and 4 samples
static const uint8_t sample_pos[3][4][2] = { { { 8, 8 } }, { { 12, 12 }, { 4, 4 } }, { { 6, 2 }, { 14, 6 }, { 2, 10 }, { 10, 14 } } };

static const uint8_t *sample_at(const struct pd_draw *d, unsigned s) {
  return sample_pos[d->samples > 2 ? 2 : d->samples - 1][s];
}

// layers past the pass's last draw into layer 0
static unsigned target_layer(const struct pd_draw *d, const struct pd_tri *t) {
  return t->layer < d->nlayers ? t->layer : 0;
}

// where the current sample of attachment k starts (4: depth), from the attachment's first byte
static size_t plane(const struct pd_draw *d, unsigned k, unsigned layer, unsigned sample) {
  return pd_draw_ext_full(d->x) ? (size_t)layer * d->x->layerBytes[k] + (size_t)sample * d->x->sampleBytes[k] : 0;
}

static const uint8_t unbound_texel[8];
static const struct PDTex unbound_tex = { unbound_texel, 1, 1, 8, PD_FMT_RGBA16F };

static uint8_t *frag_slot(struct pd_frag *f, unsigned i) {
  return f->args + i * PD_ARG_SLOT;
}

static void put_varying(struct pd_frag *f, unsigned slot, unsigned c, float v) {
  unsigned w = f->d->fs->pwidth[slot];

  if (f->d->fs->pint[slot])
    memcpy(frag_slot(f, slot) + c * w, &v, w < 4 ? w : 4);
  else
    put_lane(frag_slot(f, slot), c, w == 2, v);
}

// framebuffer fetch: the target's colour at (x, y) in the parameter's lane type
static void put_dest(struct pd_frag *f, unsigned slot, int x, int y) {
  const struct StageInfo *fs = f->d->fs;
  const struct PDDrawRequest *r = f->d->r;
  unsigned c, loc = fs->ploc[slot];
  const struct PDDrawTex *t = loc > 0 && loc < PD_DRAW_RTS ? pd_draw_rt(r, loc) : 0;
  unsigned fmt = loc == 0 ? r->tfmt : t ? t->fmt : 0;
  const uint8_t *px = 0;
  uint32_t bits[4];
  float dst[4] = { 0 };

  if (loc == 0)
    px = pd_texel_addr(f->d->target + plane(f->d, 0, f->layer, f->sample), r->tbpr, fmt, x, y);
  else if (t && (uint32_t)x < t->w && (uint32_t)y < t->h)
    px = pd_texel_addr(f->d->base + t->off + plane(f->d, loc, f->layer, f->sample), t->bpr, fmt, x, y);

  memset(frag_slot(f, slot), 0, PD_ARG_SLOT);
  if (px && fs->pint[slot]) {
    pd_texel_load_bits(fmt, px, bits);
    for (c = 0; c < fs->pcount[slot] && c < 4; c++) {
      memcpy(frag_slot(f, slot) + c * fs->pwidth[slot], &bits[c], fs->pwidth[slot] < 4 ? fs->pwidth[slot] : 4);
    }
    return;
  }
  if (px)
    pd_texel_load(fmt, px, dst);

  for (c = 0; c < fs->pcount[slot] && c < 4; c++) {
    put_lane(frag_slot(f, slot), c, fs->pwidth[slot] == 2, dst[c]);
  }
}

// fragment params by kind: positions and stage-in values per pixel, buffers, textures and samplers are the
// same for every pixel, so they live in the template
static void prepare_fragment(struct pd_draw *d) {
  const struct StageInfo *fs = d->fs;
  unsigned slot;

  memset(d->ftmpl, 0, sizeof(d->ftmpl));
  d->nfslots = 0;
  d->ferr = 0;
  d->ninterp = pd_watch_x >= 0 ? PD_MAX_VARYINGS : 4;

  for (slot = 0; slot < fs->nparams && slot < PD_MAX_PARAMS; slot++) {
    unsigned loc = fs->ploc[slot];
    const void *p = 0;

    switch (fs->pkind[slot]) {
    case PK_STAGE_IN:
      if (d->fin[slot].count && d->fin[slot].at + d->fin[slot].count > (int)d->ninterp)
        d->ninterp = (unsigned)(d->fin[slot].at + d->fin[slot].count);
      d->fslots[d->nfslots++] = (uint8_t)slot;
      continue;
    case PK_POSITION:
    case PK_DEST:
    case PK_FRONT_FACING:
    case PK_SAMPLE_ID:
    case PK_SAMPLE_MASK:
    case PK_LAYER:
    case PK_VIEWPORT:
    case PK_POINT_COORD:
    case PK_PRIMITIVE_ID:
      d->fslots[d->nfslots++] = (uint8_t)slot;
      continue;
    case PK_SIMD_WIDTH:
      memcpy(d->ftmpl + slot * PD_ARG_SLOT, &simd_width, 4);
      continue;
    case PK_BUFFER:
      p = bound_buffer(d, d->r->fbuf, loc);
      if (!p && !d->ferr)
        d->ferr = PD_ERR_FRAGMENT_BUFFER, d->ferr_loc = loc;
      break;
    case PK_TEXTURE:
      // a slot the encoder left empty reads as zeros, as on the GPU: a shader may sample it on a path
      // this draw never takes
      p = loc + fs->pcount[slot] <= PD_DRAW_TEXS && (fs->pcount[slot] > 1 || d->texs[loc].data) ? &d->texs[loc] : &unbound_tex;
      if (loc + fs->pcount[slot] > PD_DRAW_TEXS && fs->pcount[slot] > 1)
        d->ferr = PD_ERR_BAD_FUNCTION;
      break;
    case PK_SAMPLER:
      p = &d->samp[loc + fs->pcount[slot] <= PD_DRAW_TEXS ? loc : 0];
      if (loc + fs->pcount[slot] > PD_DRAW_TEXS)
        d->ferr = PD_ERR_BAD_FUNCTION;
      break;
    default:
      continue;
    }

    put_ptr(d->ftmpl + slot * PD_ARG_SLOT, p);
  }
}

static __thread float frag_info[3];

float pd_frag_info(uint32_t which) {
  return frag_info[which < 3 ? which : 0];
}

// the per-pixel slots on top of the template already in f->args
static int bind_fragment(struct pd_frag *f, const struct pd_tri *t, const double u[3], const float *in, int x, int y) {
  struct pd_draw *d = f->d;
  const struct StageInfo *fs = d->fs;
  unsigned i, c;

  if (d->ferr) {
    logmsg("AIRJITD: fragment buffer %u not bound", d->ferr_loc);
    return d->ferr;
  }

  frag_info[0] = in[3], frag_info[1] = frag_info[2] = 0.5f;
  if (d->samples > 1 && f->cover != (1u << d->samples) - 1) {
    const uint8_t *at = sample_at(d, (unsigned)__builtin_ctz(f->cover));
    frag_info[1] = at[0] / 16.0f, frag_info[2] = at[1] / 16.0f;
  }

  for (i = 0; i < d->nfslots; i++) {
    unsigned slot = d->fslots[i];
    const struct pd_fin *b = &d->fin[slot];
    uint32_t word = 0;

    switch (fs->pkind[slot]) {
    case PK_POSITION:
      memcpy(frag_slot(f, slot), in, 16);
      break;
    case PK_STAGE_IN:
      if (d->samples > 1 && fs->pat[slot] != PD_AT_CENTER && (fs->pat[slot] == PD_AT_SAMPLE || f->cover != (1u << d->samples) - 1)) {
        const uint8_t *at = sample_at(d, fs->pat[slot] == PD_AT_SAMPLE ? f->sample : (unsigned)__builtin_ctz(f->cover));
        double q[3];

        barycentric(t, in[0] + at[0] / 16.0f - 0.5f, in[1] + at[1] / 16.0f - 0.5f, q);
        for (c = 0; c < b->count; c++) {
          put_varying(f, slot, c, varying_at(t, q, b->at + c, b->interp));
        }
        break;
      }
      for (c = 0; c < b->count; c++) {
        put_varying(f, slot, c, varying(t, u, in, b->at + c, b->interp));
      }
      break;
    case PK_DEST:
      put_dest(f, slot, x, y);
      break;
    case PK_FRONT_FACING:
      *(uint8_t *)frag_slot(f, slot) = (uint8_t)t->front;
      break;
    case PK_POINT_COORD:
      put_lane(frag_slot(f, slot), 0, fs->pwidth[slot] == 2, t->psize > 0 ? (in[0] - t->px) / t->psize : 0);
      put_lane(frag_slot(f, slot), 1, fs->pwidth[slot] == 2, t->psize > 0 ? (in[1] - t->py) / t->psize : 0);
      break;
    case PK_SAMPLE_ID:
    case PK_SAMPLE_MASK:
    case PK_LAYER:
    case PK_VIEWPORT:
    case PK_PRIMITIVE_ID:
      word = fs->pkind[slot] == PK_SAMPLE_ID     ? f->sample
             : fs->pkind[slot] == PK_SAMPLE_MASK ? f->cover
             : fs->pkind[slot] == PK_LAYER       ? t->layer
             : fs->pkind[slot] == PK_VIEWPORT    ? t->vp
                                                 : t->prim;
      memcpy(frag_slot(f, slot), &word, 4);
      break;
    }
  }

  return 0;
}

// with derivatives: right neighbour, lower neighbour, then this pixel
static int next_pass(int pass) {
  return pass == PD_DERIV_RECORD_X ? PD_DERIV_RECORD_Y : pass == PD_DERIV_RECORD_Y ? PD_DERIV_USE : -1;
}

// leaves the stage's result in f->out and this pixel's inputs in in
static int shade_fragment(struct pd_frag *f, const struct pd_tri *t, int x, int y, float *in) {
  float px = x + 0.5f, py = y + 0.5f;
  double u[3];
  int pass, rc;

  // with mipmapped textures the neighbours are the pixel's quad partners, as a GPU takes them for the level
  // of detail, without, the pixels right and below as always
  int fx = f->d->lod && (x & 1), fy = f->d->lod && (y & 1);

  pd_deriv_flip(fx, fy);
  for (pass = f->d->fs->usesDeriv || f->d->lod ? PD_DERIV_RECORD_X : PD_DERIV_USE; pass >= 0; pass = next_pass(pass)) {
    float qx = px + (pass == PD_DERIV_RECORD_X ? (fx ? -1 : 1) : 0), qy = py + (pass == PD_DERIV_RECORD_Y ? (fy ? -1 : 1) : 0);

    barycentric(t, qx, qy, u);
    interpolate(f->d, t, u, qx, qy, in);

    if ((rc = bind_fragment(f, t, u, in, x, y)))
      return rc;

    pd_discard_reset();
    pd_deriv_mode(pass);
    pd_stage_run(f->d->fs, f->args, f->out);
    pd_deriv_mode(PD_DERIV_USE);
  }

  return 0;
}

// the derivative A/B probe: the same pixel again with derivatives zeroed
static void shade_ab(struct pd_frag *f, int x, int y) {
  float real[PD_MAX_FLOATS] = { 0 }, zero[PD_MAX_FLOATS] = { 0 };
  uint8_t save[PD_OUT_BYTES];

  unpack_result(f->d->fs, f->out, real);
  memcpy(save, f->out, sizeof(save));
  pd_deriv_mode(PD_DERIV_ZERO);
  pd_stage_run(f->d->fs, f->args, f->out);
  pd_deriv_mode(PD_DERIV_USE);
  pd_discard_reset();
  unpack_result(f->d->fs, f->out, zero);
  memcpy(f->out, save, sizeof(save));
  pd_probe_ab(&f->probe, x, y, real, zero);
}

// one output lane group padded like Metal does: green and blue 0, alpha 1
static void pad_output(float *col, unsigned n) {
  unsigned k;

  for (k = n; k < 4; k++) {
    col[k] = k == 3 ? 1 : 0;
  }

  // NaN (an edge's 0/0) is written as 0 rather than spreading through later blends
  for (k = 0; k < 4; k++) {
    if (col[k] != col[k])
      col[k] = 0;
  }
}

// integer output i of the stage, at out, through the write mask
static void store_integer(const struct StageInfo *fs, unsigned i, const uint8_t *out, unsigned fmt, uint32_t blend, uint8_t *px) {
  uint32_t u[4] = { 0, 0, 0, 1 }, cur[4];
  unsigned k;

  for (k = 0; k < fs->elemCount[i] && k < 4; k++) {
    u[k] = 0;
    memcpy(&u[k], out + k * fs->elemInt[i], fs->elemInt[i] < 4 ? fs->elemInt[i] : 4);
  }
  if ((blend & PD_BLEND_KNOWN) && PD_BLEND_MASK(blend) != PD_MASK_ALL) {
    pd_texel_load_bits(fmt, px, cur);
    for (k = 0; k < 4; k++) {
      if (!(PD_BLEND_MASK(blend) & (PD_MASK_RED >> k)))
        u[k] = cur[k];
    }
  }
  pd_texel_store_bits(fmt, px, u);
}

static int alpha_one(const struct pd_draw *d) {
  return pd_draw_ext_full(d->x) && (d->x->alpha & PD_ALPHA_ONE);
}

// the outputs for the attachments after the first
static void write_attachments(struct pd_frag *f, int x, int y, const float *all) {
  const struct StageInfo *fs = f->d->fs;
  const struct PDDrawRequest *r = f->d->r;
  unsigned i, at = 0, off = 0;

  for (i = 0; i < fs->nelems; off += fs->elemBytes[i], i++) {
    unsigned rt = fs->elemRT[i], n = fs->elemCount[i] < 4 ? fs->elemCount[i] : 4;
    const struct PDDrawTex *t = rt > 0 && rt < PD_DRAW_RTS ? pd_draw_rt(r, rt) : 0;

    if (t && (uint32_t)x < t->w && (uint32_t)y < t->h) {
      uint32_t blend = pd_draw_rt_blend(r, rt);
      uint8_t *px = pd_texel_addr(f->d->base + t->off + plane(f->d, rt, f->layer, f->sample), t->bpr, t->fmt, x, y);
      float col[4];

      if (fs->elemInt[i] && pd_fmt_is_int(t->fmt)) {
        store_integer(fs, i, f->out + off, t->fmt, blend, px);
        at += fs->elemCount[i];
        continue;
      }
      memcpy(col, all + at, n * sizeof(float));
      pad_output(col, n);
      if (alpha_one(f->d))
        col[3] = 1;

      // coverage and layers accumulate through their own blend states
      if (blend && !pd_fmt_is_int(t->fmt) && pd_blend_needs_dest(blend, col)) {
        float cur[4];

        pd_texel_load(t->fmt, px, cur);
        pd_blend_pixel(blend, col, col, cur);
      }

      pd_texel_store(t->fmt, px, col);
    }

    at += fs->elemCount[i];
  }
}

static int write_fragment(struct pd_frag *f, int x, int y, const float *in) {
  struct PDDrawRequest *r = f->d->r;
  const struct StageInfo *fs = f->d->fs;
  uint8_t *dst;
  float all[PD_MAX_FLOATS], col[4];
  unsigned n = unpack_result(fs, f->out, all), i, at = 0, cn = 0, off = 0;
  int has0 = 0;

  if (n == 0)
    return PD_ERR_SHORT_FRAGMENT;

  write_attachments(f, x, y, all);
  if (f->d->x && (f->d->x->raster & PD_RASTER_SET) && (f->d->x->raster & PD_RASTER_NOCOLOR))
    return 0;
  dst = pd_texel_addr(f->d->target + plane(f->d, 0, f->layer, f->sample), r->tbpr, r->tfmt, x, y);

  // attachment 0 takes the output marked for it; a stage writing only others leaves it alone
  for (i = 0; i < fs->nelems; off += fs->elemBytes[i], i++) {
    if (fs->elemRT[i] == 0) {
      if (fs->elemInt[i] && pd_fmt_is_int(r->tfmt)) {
        store_integer(fs, i, f->out + off, r->tfmt, r->blend, dst);
        return 0;
      }
      cn = fs->elemCount[i] < 4 ? fs->elemCount[i] : 4;
      memcpy(col, all + at, cn * sizeof(float));
      has0 = 1;
      break;
    }

    at += fs->elemCount[i];
  }

  if (!has0)
    return 0;

  pad_output(col, cn);
  if (alpha_one(f->d))
    col[3] = 1;

  pd_probe_pixel(&f->probe, x, y, in, col);

  if (x == pd_watch_x && y == pd_watch_y) {
    float cur[4];

    pd_texel_load(r->tfmt, dst, cur);
    logmsg("AIRJITD: watch %d,%d dest %g %g %g %g out %g %g %g %g reads dest %d", x, y, cur[0], cur[1], cur[2],
           cur[3], col[0], col[1], col[2], col[3], fs->readsDest);
    for (i = 0; i < f->d->nvar && i < 16; i += 4) {
      logmsg("AIRJITD: watch varyings %u: %g %g %g %g", i, in[4 + i], in[5 + i], in[6 + i], in[7 + i]);
    }
    for (i = 0; i < n && i < 16; i += 4) {
      logmsg("AIRJITD: watch result %u: %g %g %g %g", i, all[i], all[i + 1], all[i + 2], all[i + 3]);
    }
  }

  // a shader that read the destination blended itself
  if (!f->d->fs->readsDest && !pd_fmt_is_int(r->tfmt) && pd_blend_needs_dest(r->blend, col)) {
    float cur[4], s1[4];
    unsigned k;

    for (i = 0, at = 0; i < fs->nelems && fs->elemRT[i] != PD_RT_SRC1; at += fs->elemCount[i], i++) {
    }
    for (k = 0; k < 4; k++) {
      s1[k] = i < fs->nelems && k < fs->elemCount[i] ? all[at + k] : 0;
    }
    pd_texel_load(r->tfmt, dst, cur);
    pd_blend_pixel(r->blend, col, s1, cur);
  }

  pd_texel_store(r->tfmt, dst, col);
  return 0;
}

// the MTLCompareFunction values
static int compare(unsigned fn, float a, float b) {
  switch (fn & 7) {
  case 0: return 0;
  case 1: return a < b;
  case 2: return a == b;
  case 3: return a <= b;
  case 4: return a > b;
  case 5: return a != b;
  case 6: return a >= b;
  default: return 1;
  }
}

// the MTLStencilOperation applied to value s with reference ref
static uint8_t stencil_op(unsigned op, uint8_t s, uint8_t ref) {
  switch (op & 7) {
  case 1: return 0;
  case 2: return ref;
  case 3: return s == 255 ? 255 : s + 1;
  case 4: return s == 0 ? 0 : s - 1;
  case 5: return (uint8_t)~s;
  case 6: return (uint8_t)(s + 1);
  case 7: return (uint8_t)(s - 1);
  default: return s;
  }
}

// the window depth a fragment of t at (px, py) gets: the viewport's range over the clip z, with the bias
static float frag_depth(const struct pd_draw *d, const struct pd_tri *t, float px, float py) {
  const double *vp = d->viewport[t->vp];
  double u[3], z;

  barycentric(t, px, py, u);
  z = u[0] * t->sz[0] + u[1] * t->sz[1] + u[2] * t->sz[2];
  return (float)(vp[4] + z * (vp[5] - vp[4])) + t->bias;
}

// the depth and stencil tests at (x, y) for depth z and the stencil value the fragment wrote (or -1), with apply
// the stencil operations and the depth write happen too. Nonzero when the fragment passes
static int zs_test(struct pd_draw *d, const struct pd_tri *t, int x, int y, unsigned sample, float z, int wrote, int apply) {
  const struct PDDrawExt *e = d->x;
  uint8_t *px = d->zs + plane(d, PD_DRAW_RTS, target_layer(d, t), sample) + (uint64_t)y * d->zbpr + (uint64_t)x * tex_bpp(d->zfmt);
  uint8_t *spx = !d->ss ? px : d->ss + (size_t)target_layer(d, t) * e->stencilLayerBytes + (size_t)sample * e->stencilSampleBytes +
                                   (uint64_t)y * d->sbpr + (uint64_t)x;
  unsigned sfmt = d->ss ? PD_FMT_STENCIL8 : d->zfmt;
  const double *vp = d->viewport[t->vp];
  int front = t->front;
  float lo = (float)(vp[4] < vp[5] ? vp[4] : vp[5]), hi = (float)(vp[4] < vp[5] ? vp[5] : vp[4]);
  uint32_t st = e->stencil[front ? 0 : 1];
  uint8_t s = 0, ref = (uint8_t)(wrote >= 0 ? wrote : e->stencilRef >> (front ? 0 : 8)), rm = (uint8_t)(st >> 12), wm = (uint8_t)(st >> 20);
  int pass = 1;
  unsigned op = 0;

  z = z < lo ? lo : z > hi ? hi : z;
  if (d->stest) {
    s = pd_stencil_load(sfmt, spx);
    if (!compare(st, (float)(ref & rm), (float)(s & rm)))
      pass = 0, op = st >> 3;
  }
  if (pass && d->ztest) {
    uint8_t q[8];
    float cur = pd_depth_load(d->zfmt, px);

    // compared at the attachment's precision
    pd_depth_store(d->zfmt, q, z);
    if (!compare(e->depthState, pd_depth_load(d->zfmt, q), cur))
      pass = 0, op = st >> 6;
    else if (apply && (e->depthState & PD_DEPTH_WRITE))
      pd_depth_store(d->zfmt, px, z);
  }
  if (pass)
    op = st >> 9;
  if (d->stest && (apply || !pass)) {
    uint8_t n = stencil_op(op, s, ref);
    pd_stencil_store(sfmt, spx, (uint8_t)((s & ~wm) | (n & wm)));
  }
  return pass;
}

// where a fragment function wrote its depth or stencil (PD_RT_DEPTH, PD_RT_STENCIL)
static const uint8_t *written(struct pd_frag *f, unsigned rt) {
  const struct StageInfo *fs = f->d->fs;
  unsigned i, off = 0;

  for (i = 0; i < fs->nelems && fs->elemRT[i] != rt; i++) {
    off += fs->elemBytes[i];
  }
  return f->out + off;
}

static float written_depth(struct pd_frag *f, float z) {
  if (f->d->fs->writesDepth)
    memcpy(&z, written(f, PD_RT_DEPTH), 4);
  return z;
}

// the point (px, py), in subpixels, is inside the triangle or on an edge it owns
static int inside(const struct pd_tri *t, int64_t px, int64_t py) {
  int64_t s = t->farea > 0 ? 1 : -1, w[3];

  // edge i runs from vertex i+1 to i+2, w[i] / farea is the barycentric weight of vertex i
  w[0] = (t->fx[2] - t->fx[1]) * (py - t->fy[1]) - (t->fy[2] - t->fy[1]) * (px - t->fx[1]);
  w[1] = (t->fx[0] - t->fx[2]) * (py - t->fy[2]) - (t->fy[0] - t->fy[2]) * (px - t->fx[2]);
  w[2] = (t->fx[1] - t->fx[0]) * (py - t->fy[0]) - (t->fy[1] - t->fy[0]) * (px - t->fx[0]);

  if (w[0] * s < 0 || w[1] * s < 0 || w[2] * s < 0)
    return 0;
  return (w[0] != 0 || t->own[0]) && (w[1] != 0 || t->own[1]) && (w[2] != 0 || t->own[2]);
}

// the samples a shaded pixel leaves on: its sample mask output, then alpha to coverage
static unsigned output_mask(struct pd_frag *f) {
  const struct StageInfo *fs = f->d->fs;
  int coverage = pd_draw_ext_full(f->d->x) && (f->d->x->alpha & PD_ALPHA_COVERAGE);
  unsigned i, off = 0, mask = ~0u;
  float v[16];

  for (i = 0; i < fs->nelems && (fs->writesMask || coverage); off += fs->elemBytes[i], i++) {
    if (fs->elemRT[i] == PD_RT_MASK) {
      uint32_t m = 0;
      memcpy(&m, f->out + off, fs->elemBytes[i] < 4 ? fs->elemBytes[i] : 4);
      mask &= m;
    } else if (coverage && fs->elemRT[i] == 0 && fs->elemCount[i] == 4 && !fs->elemInt[i]) {
      pd_unpack_elem(fs, i, f->out + off, v);
      v[3] = v[3] > 0 ? (v[3] < 1 ? v[3] : 1) : 0;
      mask &= (1u << (unsigned)(v[3] * (float)f->d->samples + 0.5f)) - 1;
    }
  }
  return mask;
}

// pixels [x0, x1) x [y0, y1) of the triangle
static int raster_rows(struct pd_frag *f, const struct pd_tri *t, int x0, int x1, int y0, int y1) {
  struct pd_draw *d = f->d;
  const double *vp = d->viewport[t->vp];
  unsigned n = d->samples, s, all = (1u << n) - 1;
  int x, y, rc;
  float z[4] = { 0 };

  f->layer = target_layer(d, t);
  for (y = y0; y < y1; y++) {
    for (x = x0; x < x1; x++) {
      float in[4 + PD_MAX_VARYINGS];
      unsigned live = 0;

      f->cover = 0;
      for (s = 0; s < n; s++) {
        const uint8_t *at = sample_at(d, s);

        // a pixel is in or out of the viewport by its centre, a sample by itself
        if (n > 1 && (x + at[0] / 16.0 < fmin(vp[0], vp[0] + vp[2]) || x + at[0] / 16.0 >= fmax(vp[0], vp[0] + vp[2]) ||
                      y + at[1] / 16.0 < fmin(vp[1], vp[1] + vp[3]) || y + at[1] / 16.0 >= fmax(vp[1], vp[1] + vp[3])))
          continue;
        if (inside(t, (int64_t)x * PD_SUBPIXEL + at[0] * (PD_SUBPIXEL / 16), (int64_t)y * PD_SUBPIXEL + at[1] * (PD_SUBPIXEL / 16)))
          f->cover |= 1u << s;
      }
      if (!f->cover)
        continue;

      // early tests when the fragment function leaves the depth alone, it may still discard, so the
      // writes wait for its result
      for (s = 0; s < n; s++) {
        if (!(f->cover >> s & 1))
          continue;
        if (d->zs) {
          const uint8_t *at = sample_at(d, s);
          z[s] = frag_depth(d, t, x + at[0] / 16.0f, y + at[1] / 16.0f);
          if (!d->fs->writesDepth && !d->fs->writesStencil && !zs_test(d, t, x, y, s, z[s], -1, d->fs->early))
            continue;
        }
        live |= 1u << s;
      }

      while (live) {
        // a pixel's samples share one run of the shader, unless it asks for its own per sample
        unsigned run = d->fs->perSample ? live & -live : live;

        live &= ~run;
        f->sample = (unsigned)__builtin_ctz(run);
        if ((rc = shade_fragment(f, t, x, y, in)))
          return rc;

        if (f->probe.ab && !pd_discarded())
          shade_ab(f, x, y);

        if (pd_discarded())
          continue;

        run &= output_mask(f) & all;
        for (; run; run &= run - 1) {
          f->sample = s = (unsigned)__builtin_ctz(run);
          if (d->zs && !d->fs->early && !zs_test(d, t, x, y, s, written_depth(f, z[s]), d->fs->writesStencil ? *written(f, PD_RT_STENCIL) : -1, 1))
            continue;
          f->visible++;
          if ((rc = write_fragment(f, x, y, in)))
            return rc;
        }
      }
    }
  }

  return 0;
}

// a raster worker: its own argument block and probe, pulling tiles until none are left
struct pd_worker {
  struct pd_frag frag;
  int rc, sig;
};

static struct pd_worker workers[PD_MAX_WORKERS];
// tile k's triangles, in draw order, are bin_list[bin_start[k] .. bin_start[k + 1])
static uint32_t *bin_start, *bin_list;
static size_t bin_start_cap, bin_list_cap;

static void worker_begin(struct pd_worker *w, struct pd_draw *d, int quiet) {
  w->frag.d = d;
  memcpy(w->frag.args, d->ftmpl, sizeof(w->frag.args));
  pd_probe_worker(&w->frag.probe, &d->probe);
  w->frag.probe.quiet |= quiet;
  w->rc = w->sig = 0;
  w->frag.visible = 0;
}

// every triangle of a tile in order, so each pixel sees the draw's triangles in order
static void run_worker(void *arg) {
  struct pd_worker *w = arg;
  struct pd_draw *d = w->frag.d;

  pd_lod_active(d->lod);
  while (!d->stop) {
    uint32_t k = __atomic_fetch_add(&d->tile, 1, __ATOMIC_RELAXED), e;
    int tx0, ty0, tx1, ty1;

    if (k >= d->ntiles)
      break;

    tx0 = (int)(d->tile_x0 + k % d->tiles_x * PD_RASTER_TILE), tx1 = tx0 + PD_RASTER_TILE;
    ty0 = (int)(d->tile_y0 + k / d->tiles_x * PD_RASTER_TILE), ty1 = ty0 + PD_RASTER_TILE;

    for (e = bin_start[k]; e < bin_start[k + 1]; e++) {
      const struct pd_prim *p = &prims[bin_list[e]];
      int x0 = p->minx > tx0 ? p->minx : tx0, x1 = p->maxx < tx1 ? p->maxx : tx1;
      int y0 = p->miny > ty0 ? p->miny : ty0, y1 = p->maxy < ty1 ? p->maxy : ty1;

      if ((w->rc = raster_rows(&w->frag, &p->t, x0, x1, y0, y1))) {
        d->stop = 1;
        pd_lod_active(0);
        return;
      }
    }
  }
  pd_lod_active(0);
}

static void apply_worker(void *ctx, size_t i) {
  struct pd_worker *w = (struct pd_worker *)ctx + i;

  w->sig = pd_guarded(run_worker, w);
  if (w->sig) {
    w->rc = PD_ERR_FAULT;
    w->frag.d->stop = 1;
  }
}

static int grow(uint32_t **v, size_t *cap, size_t n) {
  uint32_t *m;

  if (n <= *cap)
    return 0;

  if (!(m = realloc(*v, n * sizeof(**v))))
    return -1;

  *v = m, *cap = n;
  return 0;
}

// the tile range a triangle's bounds touch, in tiles from the batch's origin
static void prim_tiles(const struct pd_prim *p, int x0, int y0, uint32_t c[4]) {
  c[0] = (uint32_t)(p->minx - x0) / PD_RASTER_TILE, c[1] = (uint32_t)(p->maxx - 1 - x0) / PD_RASTER_TILE;
  c[2] = (uint32_t)(p->miny - y0) / PD_RASTER_TILE, c[3] = (uint32_t)(p->maxy - 1 - y0) / PD_RASTER_TILE;
}

// bins the batch's triangles into the tiles their bounds touch, 0 tiles when it is not worth it
static uint32_t bin_prims(struct pd_draw *d) {
  int x0 = 1 << 30, y0 = 1 << 30, x1 = 0, y1 = 0;
  uint32_t i, k, tx, ty, ntiles, c[4], cx, cy;
  uint64_t pixels = 0, entries = 0;

  for (i = 0; i < d->nprims; i++) {
    const struct pd_prim *p = &prims[i];

    pixels += (uint64_t)(p->maxx - p->minx) * (uint64_t)(p->maxy - p->miny);
    x0 = p->minx < x0 ? p->minx : x0, x1 = p->maxx > x1 ? p->maxx : x1;
    y0 = p->miny < y0 ? p->miny : y0, y1 = p->maxy > y1 ? p->maxy : y1;
  }

  if (pixels < PD_RASTER_MIN_PIXELS || pd_cpus() < 2)
    return 0;

  tx = (uint32_t)(x1 - x0 + PD_RASTER_TILE - 1) / PD_RASTER_TILE;
  ty = (uint32_t)(y1 - y0 + PD_RASTER_TILE - 1) / PD_RASTER_TILE;
  ntiles = tx * ty;

  if (grow(&bin_start, &bin_start_cap, (size_t)ntiles + 1))
    return 0;

  memset(bin_start, 0, ((size_t)ntiles + 1) * sizeof(*bin_start));

  for (i = 0; i < d->nprims; i++) {
    prim_tiles(&prims[i], x0, y0, c);
    for (cy = c[2]; cy <= c[3]; cy++) {
      for (cx = c[0]; cx <= c[1]; cx++) {
        bin_start[cy * tx + cx + 1]++;
      }
    }

    entries += (uint64_t)(c[1] - c[0] + 1) * (c[3] - c[2] + 1);
  }

  if (entries > 0xffffffffu || grow(&bin_list, &bin_list_cap, (size_t)entries))
    return 0;

  for (k = 0; k < ntiles; k++) {
    bin_start[k + 1] += bin_start[k];
  }

  // each tile fills from its start, which leaves bin_start[k] at tile k + 1's start
  for (i = 0; i < d->nprims; i++) {
    prim_tiles(&prims[i], x0, y0, c);
    for (cy = c[2]; cy <= c[3]; cy++) {
      for (cx = c[0]; cx <= c[1]; cx++) {
        bin_list[bin_start[cy * tx + cx]++] = i;
      }
    }
  }

  for (k = ntiles; k > 0; k--) {
    bin_start[k] = bin_start[k - 1];
  }
  bin_start[0] = 0;

  d->tiles_x = tx, d->tile_x0 = (uint32_t)x0, d->tile_y0 = (uint32_t)y0;
  return ntiles;
}

// rasters the batch: a small one on this thread triangle by triangle, a big one tile by tile on
// every core. Either way each pixel sees the triangles in draw order
static int raster_prims(struct pd_draw *d) {
  uint32_t ntiles, i, n;
  int rc = 0;

  if (!d->nprims)
    return 0;

  pd_job_blame(d->r->ffn);
  ntiles = bin_prims(d);

  if (!ntiles) {
    struct pd_worker *w = &workers[0];

    worker_begin(w, d, 0);
    pd_lod_active(d->lod);
    for (i = 0; i < d->nprims && !rc; i++) {
      const struct pd_prim *p = &prims[i];

      rc = raster_rows(&w->frag, &p->t, p->minx, p->maxx, p->miny, p->maxy);
    }
    pd_lod_active(0);

    pd_probe_merge(&d->probe, &w->frag.probe);
    d->visible += w->frag.visible;
    d->nprims = 0;
    return rc;
  }

  n = pd_cpus();
  n = n < ntiles ? n : ntiles;
  n = n < PD_MAX_WORKERS ? n : PD_MAX_WORKERS;
  d->ntiles = ntiles, d->tile = 0, d->stop = 0;

  for (i = 0; i < n; i++) {
    worker_begin(&workers[i], d, i > 0);
  }

  dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), workers, apply_worker);
  d->nprims = 0;

  for (i = 0; i < n; i++) {
    pd_probe_merge(&d->probe, &workers[i].frag.probe);
    d->visible += workers[i].frag.visible;

    if (workers[i].sig)
      pd_job_abort(workers[i].sig, "fault on a raster worker");

    if (!rc)
      rc = workers[i].rc;
  }

  return rc;
}

// projects the shaded triangle and queues it for the next batch
static int setup_triangle(struct pd_draw *d, uint32_t index) {
  struct pd_prim *p;
  struct pd_tri t;
  int minx, miny, maxx, maxy, rc;

  project(d, &t);
  pd_probe_triangle(&d->probe, index, t.sx, t.sy, (const float(*)[4])d->vpos, d->vvar[0], d->nvar, t.area);

  if (t.area == 0 || t.farea == 0)
    return 0;

  // clockwise in the window (y down) faces the viewer unless the winding says counter-clockwise
  if (d->culling) {
    t.front = (t.area > 0) != d->ccw;
    if ((d->cull == 1 && t.front) || (d->cull == 2 && !t.front))
      return 0;
  } else if (!d->x) {
    t.front = t.area > 0;
  }

  if (d->x && d->zs && (d->x->depthBias != 0 || d->x->depthSlope != 0)) {
    const double *vp = d->viewport[d->vp];
    // the depth slope from the plane through the three window depths
    float z[3], ax, ay, b;
    unsigned k;

    for (k = 0; k < 3; k++) {
      z[k] = (float)(vp[4] + t.sz[k] * (vp[5] - vp[4]));
    }
    ax = fabsf(((z[1] - z[0]) * (t.sy[2] - t.sy[0]) - (z[2] - z[0]) * (t.sy[1] - t.sy[0])) / t.area);
    ay = fabsf(((z[2] - z[0]) * (t.sx[1] - t.sx[0]) - (z[1] - z[0]) * (t.sx[2] - t.sx[0])) / t.area);
    b = d->x->depthSlope * (ax > ay ? ax : ay) + d->x->depthBias * (d->zfmt == PD_FMT_DEPTH16 ? 1.0f / 65535 : 1.0f / 16777216);
    if (d->x->depthBiasClamp > 0 && b > d->x->depthBiasClamp)
      b = d->x->depthBiasClamp;
    if (d->x->depthBiasClamp < 0 && b < d->x->depthBiasClamp)
      b = d->x->depthBiasClamp;
    t.bias = b;
  }

  minx = (int)min3(t.sx), maxx = (int)max3(t.sx) + 1;
  miny = (int)min3(t.sy), maxy = (int)max3(t.sy) + 1;

  if (minx < d->bounds[d->vp].x0)
    minx = d->bounds[d->vp].x0;

  if (miny < d->bounds[d->vp].y0)
    miny = d->bounds[d->vp].y0;

  if (maxx > d->bounds[d->vp].x1)
    maxx = d->bounds[d->vp].x1;

  if (maxy > d->bounds[d->vp].y1)
    maxy = d->bounds[d->vp].y1;

  if (maxx <= minx || maxy <= miny)
    return 0;

  if (d->nprims == PD_PRIM_BATCH && (rc = raster_prims(d)))
    return rc;

  p = &prims[d->nprims++];
  p->t = t;
  edge_owners(&p->t, p->t.own);
  memcpy(p->vvar, d->vvar, sizeof(p->vvar));
  p->t.vvar = (const float(*)[PD_MAX_VARYINGS])p->vvar;
  p->minx = minx, p->maxx = maxx, p->miny = miny, p->maxy = maxy;
  return 0;
}

// a clip-space vertex with its varyings
struct pd_cvert {
  float pos[4], var[PD_MAX_VARYINGS], clip[PD_MAX_CLIPS];
};

static void keep_flat(const struct pd_draw *d, float *var, const float *first) {
  for (unsigned i = 0; i < PD_MAX_VARYINGS; i++) {
    if (d->vflat[i])
      var[i] = first[i];
  }
}

// metal clips to 0 <= z <= w (unless depth clamps) and w > 0: a triangle partly outside becomes the fan of
// its clipped polygon, varyings interpolated in clip space. Then to clip distances of 0 and more
static int clip_triangle(struct pd_draw *d, uint32_t index) {
  struct pd_cvert in[3 + 3 + PD_MAX_CLIPS], out[3 + 3 + PD_MAX_CLIPS];
  unsigned n = 3, i, k, plane, m, nv = d->nvar;
  int clamp = d->x && (d->x->raster & PD_RASTER_CLAMP), all = 1;
  float first[PD_MAX_VARYINGS];

  for (i = 0; i < 3; i++) {
    float z = d->vpos[i][2], w = d->vpos[i][3];
    if (!(w > 0 && (clamp || (z >= 0 && z <= w))))
      all = 0;
    for (k = 0; k < d->nclip; k++) {
      all &= d->vclip[i][k] >= 0;
    }
  }
  if (all)
    return setup_triangle(d, index);

  memcpy(first, d->vvar[0], sizeof(first));
  for (i = 0; i < 3; i++) {
    memcpy(in[i].pos, d->vpos[i], 16);
    memcpy(in[i].var, d->vvar[i], sizeof(in[i].var));
    memcpy(in[i].clip, d->vclip[i], sizeof(in[i].clip));
  }
  for (plane = clamp ? 2 : 0; plane < 3 + d->nclip && n; plane++) {
    m = 0;
    for (i = 0; i < n; i++) {
      const struct pd_cvert *v[2] = { &in[i], &in[(i + 1) % n] };
      float dist[2];

      // signed distances: near z, far w - z, and w itself kept above zero
      for (k = 0; k < 2; k++) {
        dist[k] = plane == 0   ? v[k]->pos[2]
                  : plane == 1 ? v[k]->pos[3] - v[k]->pos[2]
                  : plane == 2 ? v[k]->pos[3] - 1e-6f
                               : v[k]->clip[plane - 3];
      }
      if (dist[0] >= 0 && m < PD_ARRAY_LEN(out))
        out[m++] = *v[0];
      if ((dist[0] >= 0) != (dist[1] >= 0) && m < PD_ARRAY_LEN(out)) {
        float s = dist[0] / (dist[0] - dist[1]);
        for (k = 0; k < 4; k++) {
          out[m].pos[k] = v[0]->pos[k] + (v[1]->pos[k] - v[0]->pos[k]) * s;
        }
        for (k = 0; k < nv; k++) {
          out[m].var[k] = v[0]->var[k] + (v[1]->var[k] - v[0]->var[k]) * s;
        }
        for (k = 0; k < d->nclip; k++) {
          out[m].clip[k] = v[0]->clip[k] + (v[1]->clip[k] - v[0]->clip[k]) * s;
        }
        m++;
      }
    }
    memcpy(in, out, m * sizeof(in[0]));
    n = m;
  }

  for (i = 1; i + 1 < n; i++) {
    unsigned v[3] = { 0, i, i + 1 };
    int rc;

    for (k = 0; k < 3; k++) {
      memcpy(d->vpos[k], in[v[k]].pos, 16);
      memcpy(d->vvar[k], in[v[k]].var, sizeof(d->vvar[k]));
    }
    keep_flat(d, d->vvar[0], first);
    if ((rc = setup_triangle(d, index)))
      return rc;
  }
  return 0;
}

// slot dst becomes slot src's vertex, its clip position moved by (dx, dy) target pixels
static void nudge_slot(struct pd_draw *d, unsigned dst, const float *pos, const float *var, float dx, float dy) {
  float w = pos[3];

  memcpy(d->vvar[dst], var, sizeof(d->vvar[dst]));
  d->vpos[dst][0] = pos[0] + dx * 2.0f / d->viewport[d->vp][2] * w;
  d->vpos[dst][1] = pos[1] - dy * 2.0f / d->viewport[d->vp][3] * w;
  d->vpos[dst][2] = pos[2];
  d->vpos[dst][3] = w;
}

// a square of size pixels around clip position c (w in c[3]) with varyings var
static int pixel_square(struct pd_draw *d, uint32_t index, const float *c, const float *var, float size) {
  float h = size / 2;
  int rc;

  nudge_slot(d, 0, c, var, -h, -h);
  nudge_slot(d, 1, c, var, h, -h);
  nudge_slot(d, 2, c, var, -h, h);
  if ((rc = setup_triangle(d, index)))
    return rc;
  nudge_slot(d, 0, c, var, h, h);
  return setup_triangle(d, index);
}

// a point or a line's pixel at clip position c is inside the view volume and the clip distances
static int kept(const struct pd_draw *d, const float *c, const float *clip) {
  int clamp = d->x && (d->x->raster & PD_RASTER_CLAMP);
  unsigned k;

  for (k = 0; k < d->nclip; k++) {
    if (!(clip[k] >= 0))
      return 0;
  }
  return !d->x || (c[3] > 0 && (clamp || (c[2] >= 0 && c[2] <= c[3])));
}

// a point (slot 0) as a square, a line (slots 0, 1) one pixel per step of its major axis, start in
// and end out: the pixels Metal draws (checked against M1)
static int setup_point_or_line(struct pd_draw *d, uint32_t index, int line) {
  const double *vp = d->viewport[d->vp];
  float a[4], b[4], va[PD_MAX_VARYINGS], vb[PD_MAX_VARYINGS], clip[PD_MAX_CLIPS];
  float sa[2], sb[2], ddx, ddy;
  int rc, xmajor, n, k, start, end, dir;

  memcpy(a, d->vpos[0], sizeof(a));
  memcpy(va, d->vvar[0], sizeof(va));
  if (!line) {
    if (!kept(d, a, d->vclip[0]))
      return 0;
    d->psize = d->vsize[0] > 1 ? d->vsize[0] : 1;
    rc = pixel_square(d, index, a, va, d->psize);
    d->psize = 0;
    return rc;
  }

  memcpy(b, d->vpos[1], sizeof(b));
  memcpy(vb, d->vvar[1], sizeof(vb));
  if (a[3] == 0 || b[3] == 0)
    return 0;

  sa[0] = (float)(vp[0] + (a[0] / a[3] + 1) * 0.5 * vp[2]), sa[1] = (float)(vp[1] + (1 - a[1] / a[3]) * 0.5 * vp[3]);
  sb[0] = (float)(vp[0] + (b[0] / b[3] + 1) * 0.5 * vp[2]), sb[1] = (float)(vp[1] + (1 - b[1] / b[3]) * 0.5 * vp[3]);
  ddx = sb[0] - sa[0], ddy = sb[1] - sa[1];
  xmajor = fabsf(ddx) >= fabsf(ddy);
  if ((xmajor ? ddx : ddy) == 0)
    return 0;

  // pixel centres c + 0.5 along the major axis from the start up to the end (exclusive)
  {
    float s0 = xmajor ? sa[0] : sa[1], s1 = xmajor ? sb[0] : sb[1];
    dir = s1 > s0 ? 1 : -1;
    start = dir > 0 ? (int)ceilf(s0 - 0.5f) : (int)floorf(s0 - 0.5f);
    end = dir > 0 ? (int)ceilf(s1 - 0.5f) : (int)floorf(s1 - 0.5f);
    n = (end - start) * dir;
  }

  // diamond exit: a pixel counts when the line leaves its diamond |x - cx| + |y - cy| < 1/2, the start's
  // diamond counts, the end's does not
  for (k = -1; k < n; k++) {
    int m = start + k * dir;
    float centre = m + 0.5f, tt = (centre - (xmajor ? sa[0] : sa[1])) / (xmajor ? ddx : ddy), minor, c[4], var[PD_MAX_VARYINGS];
    float px, py;
    unsigned i;

    minor = (xmajor ? sa[1] : sa[0]) + tt * (xmajor ? ddy : ddx);
    px = xmajor ? centre : floorf(minor) + 0.5f;
    py = xmajor ? floorf(minor) + 0.5f : centre;
    if (k < 0) {
      px = floorf(sa[0]) + 0.5f, py = floorf(sa[1]) + 0.5f;
      if (fabsf(sa[0] - px) + fabsf(sa[1] - py) >= 0.5f || (xmajor ? px : py) != centre)
        continue;
    }
    if (fabsf(sb[0] - px) + fabsf(sb[1] - py) < 0.5f)
      continue;
    for (i = 0; i < 4; i++) {
      c[i] = a[i] + (b[i] - a[i]) * tt;
    }
    for (i = 0; i < PD_MAX_VARYINGS; i++) {
      var[i] = va[i] + (vb[i] - va[i]) * tt;
    }
    keep_flat(d, var, va);
    for (i = 0; i < d->nclip; i++) {
      clip[i] = d->vclip[0][i] + (d->vclip[1][i] - d->vclip[0][i]) * tt;
    }
    if (!kept(d, c, clip))
      continue;
    // the clip position of that pixel's centre at the interpolated w
    c[0] = (float)(((px - vp[0]) / vp[2] * 2 - 1) * c[3]);
    c[1] = (float)((1 - (py - vp[1]) / vp[3] * 2) * c[3]);
    if ((rc = pixel_square(d, index, c, var, 1)))
      return rc;
  }

  return 0;
}

// MTLTriangleFillModeLines: the triangle's three edges, unless it is culled
static int wire_triangle(struct pd_draw *d, uint32_t index) {
  float pos[3][4], var[3][PD_MAX_VARYINGS], clip[3][PD_MAX_CLIPS];
  struct pd_tri t;
  unsigned i;
  int rc, front;

  project(d, &t);
  front = (t.area > 0) != d->ccw;
  if (t.area == 0 || (d->cull == 1 && front) || (d->cull == 2 && !front))
    return 0;
  memcpy(pos, d->vpos, sizeof(pos)), memcpy(var, d->vvar, sizeof(var)), memcpy(clip, d->vclip, sizeof(clip));
  for (i = 0; i < 3; i++) {
    unsigned k, v[2] = { i, (i + 1) % 3 };

    for (k = 0; k < 2; k++) {
      memcpy(d->vpos[k], pos[v[k]], sizeof(pos[0]));
      memcpy(d->vvar[k], var[v[k]], sizeof(var[0]));
      memcpy(d->vclip[k], clip[v[k]], sizeof(clip[0]));
    }
    keep_flat(d, d->vvar[0], var[0]);
    if ((rc = setup_point_or_line(d, index, 1)))
      return rc;
  }
  return 0;
}

static int check_draw(struct pd_draw *d) {
  struct PDDrawRequest *r = d->r;

  if (r->prim > PD_PRIM_TRIANGLE_STRIP)
    return PD_ERR_BAD_REQUEST;

  if (r->count < 1 || r->targetOff >= d->bsize || (uint64_t)r->tbpr * r->th > d->bsize - r->targetOff)
    return PD_ERR_BAD_REQUEST;

  if (!d->vs->entry || !d->fs->entry)
    return PD_ERR_NOT_COMPILED;

  if (d->x && d->x->depth.w &&
      (d->x->depth.off >= d->bsize || (uint64_t)d->x->depth.bpr * d->x->depth.h > d->bsize - d->x->depth.off))
    return PD_ERR_BAD_REQUEST;

  // BC6H and BC7 have no CPU decoder: such a draw needs the Vulkan executor
  for (unsigned t = 0; t < PD_DRAW_TEXS; t++) {
    unsigned f[2] = { r->ftex[t].fmt, d->x ? d->x->vtex[t].fmt : 0 };
    unsigned w[2] = { r->ftex[t].w, d->x ? d->x->vtex[t].w : 0 };
    for (unsigned k = 0; k < 2; k++) {
      if (w[k] && pd_fmt_is_compressed(f[k]) && !pd_fmt_cpu_decodes(f[k])) {
        logmsg("AIRJITD: texture format %u has no CPU decoder", f[k]);
        return PD_ERR_TEXTURE;
      }
    }
  }

  return 0;
}

// the pixels viewport i's primitives may touch, scissor is NULL when it is off
static void set_bounds(struct pd_draw *d, unsigned i, const double *vp, const uint32_t *scissor) {
  double x0 = fmin(vp[0], vp[0] + vp[2]), y0 = fmin(vp[1], vp[1] + vp[3]);
  double x1 = fmax(vp[0], vp[0] + vp[2]), y1 = fmax(vp[1], vp[1] + vp[3]);
  int w = (int)d->r->tw, h = (int)d->r->th;

  if (d->zs && (int)d->zw < w)
    w = (int)d->zw;
  if (d->zs && (int)d->zh < h)
    h = (int)d->zh;
  memcpy(d->viewport[i], vp, sizeof(d->viewport[i]));
  if (x1 <= x0 || y1 <= y0)
    x0 = y0 = 0, x1 = w, y1 = h;
  // a pixel whose centre lies outside is never drawn, a multisampled one may still have samples inside
  if (d->samples == 1)
    x0 = ceil(x0 - 0.5), y0 = ceil(y0 - 0.5), x1 = ceil(x1 - 0.5), y1 = ceil(y1 - 0.5);
  if (scissor) {
    x0 = fmax(x0, scissor[0]), y0 = fmax(y0, scissor[1]);
    x1 = fmin(x1, (double)scissor[0] + scissor[2]), y1 = fmin(y1, (double)scissor[1] + scissor[3]);
  }
  d->bounds[i].x0 = (int)fmax(floor(x0), 0), d->bounds[i].y0 = (int)fmax(floor(y0), 0);
  d->bounds[i].x1 = (int)fmin(ceil(x1), w), d->bounds[i].y1 = (int)fmin(ceil(y1), h);
}

static void set_viewports(struct pd_draw *d) {
  const struct PDDrawExt *x = d->x;
  int scissor = x && (x->raster & PD_RASTER_SET) && (x->raster & PD_RASTER_SCISSOR);
  unsigned i;

  d->nviewports = d->nlayers = 1;
  if (pd_draw_ext_full(x)) {
    if (x->nviewports > 1)
      d->nviewports = x->nviewports < PD_DRAW_VIEWPORTS ? x->nviewports : PD_DRAW_VIEWPORTS;
    if (x->layers > 1)
      d->nlayers = x->layers;
  }
  set_bounds(d, 0, d->r->viewport, scissor ? x->scissor : 0);
  for (i = 1; i < d->nviewports; i++) {
    set_bounds(d, i, x->viewports[i - 1], !scissor ? 0 : i < x->nscissors ? x->scissors[i - 1] : x->scissor);
  }
}

// the extension's state: textures with their layouts, depth/stencil and culling
static void apply_ext(struct pd_draw *d) {
  const struct PDDrawExt *x = d->x;
  const struct PDDrawRequest *r = d->r;
  unsigned t;

  memset(pd_blend_constant, 0, sizeof(pd_blend_constant));
  if (!x)
    return;

  for (t = 0; t < PD_DRAW_TEXS; t++) {
    pd_tex_bind_layout(&d->texs[t], d->base, &r->ftex[t], &x->ftexLayout[t]);
    pd_tex_bind_layout(&d->vtexs[t], d->base, &x->vtex[t], &x->vtexLayout[t]);
    d->vsamp[t].magic = PD_SAMPLER_MAGIC;
    d->vsamp[t].flags = x->vsamp[t];
    if (d->fs->usesLod && d->texs[t].levels > 1)
      d->lod = 1;
  }
  memcpy(pd_blend_constant, x->blendColor, sizeof(pd_blend_constant));

  if (x->depth.w && (pd_fmt_is_depth(x->depth.fmt) || x->depth.fmt == PD_FMT_STENCIL8)) {
    d->zs = d->base + x->depth.off, d->zbpr = x->depth.bpr, d->zfmt = x->depth.fmt;
    d->zw = x->depth.w, d->zh = x->depth.h;
    // metal's default depth state compares always and writes nothing
    d->ztest = pd_fmt_is_depth(d->zfmt) && (x->depthState & PD_DEPTH_SET) &&
               ((x->depthState & 7) != 7 || (x->depthState & PD_DEPTH_WRITE));
    if (pd_draw_ext_full(x) && x->stencilTex.w && x->stencilTex.fmt == PD_FMT_STENCIL8)
      d->ss = d->base + x->stencilTex.off, d->sbpr = x->stencilTex.bpr;
    d->stest = (d->ss || pd_fmt_has_stencil(d->zfmt)) && ((x->stencil[0] | x->stencil[1]) & PD_STENCIL_ON);
    if (!d->ztest && !d->stest)
      d->zs = 0;
  }

  if (x->raster & PD_RASTER_SET)
    d->cull = x->raster & 3, d->ccw = (x->raster & PD_RASTER_CCW) != 0;
}

// shades every primitive's vertices and queues its triangles, rastering whenever the batch fills
static int setup_draw(struct pd_draw *d) {
  struct PDDrawRequest *r = d->r;
  // vertices per primitive and the step to the next one
  uint32_t nv = r->prim == PD_PRIM_POINTS ? 1 : r->prim <= PD_PRIM_LINE_STRIP ? 2 : 3;
  uint32_t step = r->prim == PD_PRIM_LINES ? 2 : r->prim == PD_PRIM_TRIANGLES ? 3 : 1;
  uint32_t tri, inst;
  uint32_t instances = r->instances ? r->instances : 1, base = d->x ? d->x->baseInstance : 0;
  unsigned t;
  int rc;

  for (inst = 0; inst < instances; inst++) {
    for (tri = 0; tri + nv <= r->count; tri += step) {
      int restart = 0;

      for (t = 0; t < nv; t++) {
        uint32_t vid;

        if ((rc = fetch_vertex_id(d, tri + t, &vid)) < 0)
          return rc;

        if (rc > 0) {
          restart = 1;
          break;
        }

        if (!d->have_first)
          d->first_vid[t] = vid;

        if ((rc = shade_vertex(d, vid, base + inst, t)))
          return rc;
      }

      if (restart)
        continue;

      if (!d->have_first) {
        memcpy(d->first, d->vpos, sizeof(d->first));
        d->have_first = 1;
      }

      // the first vertex picks the primitive's layer and viewport
      d->prim = tri / step, d->layer = d->vlayer[0], d->vp = d->vvp[0] < d->nviewports ? d->vvp[0] : 0;

      if (nv == 3 && d->x && (d->x->raster & PD_RASTER_SET) && (d->x->raster & PD_RASTER_LINES)) {
        rc = wire_triangle(d, tri);
      } else if (nv == 3) {
        d->culling = d->x && (d->x->raster & PD_RASTER_SET);
        rc = d->x ? clip_triangle(d, tri) : setup_triangle(d, tri);
        d->culling = 0;
      } else {
        rc = setup_point_or_line(d, tri, nv == 2);
      }
      if (rc)
        return rc;
    }
  }

  return 0;
}

static uint32_t draw_samples = 1;

uint32_t pd_num_samples(void) {
  return draw_samples;
}

int pd_run_draw(struct PDDrawRequest *r, uint8_t *base, uint32_t bsize, uint32_t serial) {
  static struct pd_draw d;
  unsigned t;
  int rc, frc;

  uint64_t t0 = pd_now_us(), t1, t2;

  memset(&d, 0, sizeof(d));
  d.r = r, d.base = base, d.bsize = bsize;
  d.vs = pd_stage(r->vfn), d.fs = pd_stage(r->ffn);
  d.target = base + r->targetOff;

  for (t = 0; t < PD_DRAW_TEXS; t++) {
    pd_tex_bind(&d.texs[t], base, &r->ftex[t]);
    d.samp[t].magic = PD_SAMPLER_MAGIC;
    d.samp[t].flags = r->samp[t];
  }

  d.x = pd_draw_ext(r);
  if ((rc = check_draw(&d)))
    return rc;

  d.samples = pd_draw_samples(d.x);
  if (d.samples > 4 || d.samples == 3)
    return PD_ERR_BAD_REQUEST;
  draw_samples = d.samples;
  apply_ext(&d);
  set_viewports(&d);
  link_varyings(&d);
  prepare_fragment(&d);

  pd_probe_begin(&d.probe, r, serial, d.fs->usesDeriv);
  t1 = pd_now_us();
  if (pd_log_verbose)
    pd_probe_textures(r, d.texs, serial);
  t2 = pd_now_us();

  rc = setup_draw(&d);
  // triangles set up before a failing vertex still draw, as they did one by one
  frc = raster_prims(&d);
  if (rc || (rc = frc))
    return rc;

  if (pd_draw_ext_full(d.x) && d.x->visibility && d.x->visibilityOff <= bsize && bsize - d.x->visibilityOff >= 8) {
    uint64_t v;

    memcpy(&v, base + d.x->visibilityOff, 8);
    v = d.x->visibility == 1 ? v || d.visible : v + d.visible;
    memcpy(base + d.x->visibilityOff, &v, 8);
  }

  d.probe.texs = d.texs;
  pd_probe_end(&d.probe);

  if (r->pad1 && !d.probe.covered)
    logmsg("AIRJITD: scan draw %u empty: prim %u count %u%s instances %u vp %.0f,%.0f %.0fx%.0f z %.2f-%.2f, vids %u %u "
           "%u first (%.3g %.3g %.3g %.3g) (%.3g %.3g %.3g %.3g) (%.3g %.3g %.3g %.3g)",
           serial, r->prim, r->count, r->indexed ? " indexed" : "", r->instances, r->viewport[0], r->viewport[1],
           r->viewport[2], r->viewport[3], r->viewport[4], r->viewport[5], d.first_vid[0], d.first_vid[1],
           d.first_vid[2], d.first[0][0], d.first[0][1],
           d.first[0][2], d.first[0][3], d.first[1][0], d.first[1][1], d.first[1][2], d.first[1][3], d.first[2][0],
           d.first[2][1], d.first[2][2], d.first[2][3]);
  logv("AIRJITD:   draw %u time stage %llu tex %llu raster %llu us, %u px covered, vids %u %u %u first (%.3g %.3g %.3g %.3g) "
       "(%.3g %.3g %.3g %.3g) (%.3g %.3g %.3g %.3g)", serial,
         (unsigned long long)(t1 - t0), (unsigned long long)(t2 - t1), (unsigned long long)(pd_now_us() - t2),
         d.probe.covered, d.first_vid[0], d.first_vid[1], d.first_vid[2], d.first[0][0], d.first[0][1], d.first[0][2],
         d.first[0][3], d.first[1][0], d.first[1][1], d.first[1][2], d.first[1][3], d.first[2][0], d.first[2][1],
         d.first[2][2], d.first[2][3]);
  return 0;
}
