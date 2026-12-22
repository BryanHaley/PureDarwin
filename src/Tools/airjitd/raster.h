// raster.h - runs a draw's vertex and fragment stages, blended into the target
// Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: MPL-2.0 OR BSD-2-Clause

#ifndef AIRJITD_RASTER_H
#define AIRJITD_RASTER_H

#include <stdint.h>

#include "bridge.h"

// runs a draw's vertex stage per index and its fragment stage per covered pixel,
// blended into the target
int pd_run_draw(struct PDDrawRequest *r, uint8_t *base, uint32_t bsize, uint32_t serial);

// the samples per pixel of the draw being run
uint32_t pd_num_samples(void);

// about the pixel being shaded: 1/w at its centre (0), the x (1) and y (2) of its centroid within it
float pd_frag_info(uint32_t which);

// an MTLVertexFormat's size, 0 for one that isn't handled, and its four lanes as floats and as integer bits
unsigned pd_vertex_bytes(unsigned fmt);
void pd_vertex_lanes(unsigned fmt, const uint8_t *p, float *f, uint32_t *u);

#endif
