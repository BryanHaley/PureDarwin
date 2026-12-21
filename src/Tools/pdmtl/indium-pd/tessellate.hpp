// Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: MPL-2.0 OR BSD-2-Clause
#pragma once

#include <cstdint>
#include <vector>

#include <indium/indium.hpp>

namespace IndiumPD {
	// what mslc's vertex functions with a [[patch]] read per vertex id
	struct PatchVertex {
		float u, v, w;
		uint32_t patch;
	};

	struct Tessellation {
		std::vector<PatchVertex> vertices;
		std::vector<uint32_t> indices;
	};

	// adds a patch: corners is 3 or 4, factors its edges then its insides
	void tessellate(Tessellation &out, unsigned corners, const float *factors, uint32_t id, Indium::TessellationPartitionMode mode,
	                float max, Indium::Winding winding);
};
