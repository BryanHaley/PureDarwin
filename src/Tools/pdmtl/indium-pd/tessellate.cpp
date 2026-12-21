// Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: MPL-2.0 OR BSD-2-Clause
// indium-pd: Metal's fixed-function tessellator on the CPU. A patch becomes indexed triangles, with rings of
// vertices stitched to each other from the edges in
#include "tessellate.hpp"

#include <algorithm>
#include <cmath>

namespace IndiumPD {
	using Mode = Indium::TessellationPartitionMode;

	// where an edge's vertices sit from 0 to 1. The first half mirrors the second exactly, so an edge two patches
	// share gets the same points from both sides
	struct Spacing {
		int n;

		Spacing(float level, Mode mode, float max) {
			bool odd = mode == Mode::FractionalOdd;

			level = level > 1 ? std::min(level, max) : 1;
			if (mode == Mode::FractionalEven)
				level = std::max(level, 2.0f);
			if (odd)
				level = std::min(level, 63.0f);
			_below = n = (int)std::ceil(level);
			if (mode == Mode::Pow2)
				for (_below = n = 1; n < level; _below = n *= 2) {
				}
			if (!odd && mode != Mode::FractionalEven)
				return;

			// a fractional level's points move from the level below's places to the level above's
			float half = level / 2 + (odd ? 0.5f : 0);
			int low = (int)half;
			_frac = half - low;
			_below = 2 * low - odd;
			n = _below + (_frac > 0 ? 2 : 0);
			// the point the level above adds to each half, in Direct3D's order
			int k = low - odd;
			if (k)
				_added = 2 * (k - (1 << (int)std::log2(k))) + 1;
		}

		float at(int i) const {
			if (2 * i > n)
				return 1 - at(n - i);
			if (2 * i == n)
				return 0.5f;
			float above = (float)i / n;
			return n == _below ? above : above * _frac + (float)(i > _added ? i - 1 : i) / _below * (1 - _frac);
		}

	private:
		int _below, _added = 0;
		float _frac = 0;
	};

	class Patch {
	public:
		Patch(Tessellation &out, uint32_t id, bool flip): _out(out), _id(id), _flip(flip) {}

		uint32_t vertex(float u, float v, float w) {
			_out.vertices.push_back({ u, v, w, _id });
			return (uint32_t)_out.vertices.size() - 1;
		}

		void triangle(uint32_t a, uint32_t b, uint32_t c) {
			_out.indices.insert(_out.indices.end(), { a, _flip ? c : b, _flip ? b : c });
		}

		// fills between two runs of vertices, the inner one on the left of the outer one
		void stitch(const std::vector<uint32_t> &outer, const std::vector<uint32_t> &inner) {
			size_t i = 0, j = 0, a = outer.size() - 1, b = inner.size() - 1;

			while (i < a || j < b) {
				if (j == b || (i < a && (2 * i + 1) * b <= (2 * j + 1) * a)) {
					triangle(outer[i], outer[i + 1], inner[j]);
					i++;
				} else {
					triangle(outer[i], inner[j + 1], inner[j]);
					j++;
				}
			}
		}

	private:
		Tessellation &_out;
		uint32_t _id;
		bool _flip;
	};

	// n vertices per side: the corners, with point(side, i) between them
	template <typename F>
	static std::vector<std::vector<uint32_t>> ring(const std::vector<uint32_t> &corners, const std::vector<int> &n, F point) {
		std::vector<std::vector<uint32_t>> sides(corners.size());

		for (size_t s = 0; s < corners.size(); s++) {
			sides[s].push_back(corners[s]);
			for (int i = 1; i < n[s]; i++)
				sides[s].push_back(point(s, i));
			sides[s].push_back(corners[(s + 1) % corners.size()]);
		}
		return sides;
	}

	static void quad(Patch &p, const float *edge, const float *inside, Mode mode, float max) {
		// sides counterclockwise from v = 0, Metal's edges start at u = 0
		Spacing side[4] = { { edge[1], mode, max }, { edge[2], mode, max }, { edge[3], mode, max }, { edge[0], mode, max } };
		Spacing iu(inside[0], mode, max), iv(inside[1], mode, max);
		std::vector<uint32_t> c = { p.vertex(0, 0, 0), p.vertex(1, 0, 0), p.vertex(1, 1, 0), p.vertex(0, 1, 0) };

		if (iu.n == 1 && iv.n == 1 && side[0].n == 1 && side[1].n == 1 && side[2].n == 1 && side[3].n == 1) {
			p.triangle(c[0], c[1], c[2]);
			p.triangle(c[0], c[2], c[3]);
			return;
		}
		// a side of one segment leaves no room inside: the next level up
		if (iu.n == 1)
			iu = Spacing(1.0001f, mode, 64);
		if (iv.n == 1)
			iv = Spacing(1.0001f, mode, 64);

		auto outer = ring(c, { side[0].n, side[1].n, side[2].n, side[3].n }, [&](size_t s, int i) {
			float t = side[s].at(s < 2 ? i : side[s].n - i);
			return s == 0 ? p.vertex(t, 0, 0) : s == 1 ? p.vertex(1, t, 0) : s == 2 ? p.vertex(t, 1, 0) : p.vertex(0, t, 0);
		});

		int w = iu.n - 1, h = iv.n - 1;
		std::vector<uint32_t> grid;
		for (int j = 1; j <= h; j++)
			for (int i = 1; i <= w; i++)
				grid.push_back(p.vertex(iu.at(i), iv.at(j), 0));
		auto g = [&](int i, int j) { return grid[j * w + i]; };

		std::vector<uint32_t> inner[4];
		for (int i = 0; i < w; i++)
			inner[0].push_back(g(i, 0)), inner[2].push_back(g(w - 1 - i, h - 1));
		for (int j = 0; j < h; j++)
			inner[1].push_back(g(w - 1, j)), inner[3].push_back(g(0, h - 1 - j));
		for (size_t s = 0; s < 4; s++)
			p.stitch(outer[s], inner[s]);
		for (int j = 0; j + 1 < h; j++) {
			for (int i = 0; i + 1 < w; i++) {
				p.triangle(g(i, j), g(i + 1, j), g(i + 1, j + 1));
				p.triangle(g(i, j), g(i + 1, j + 1), g(i, j + 1));
			}
		}
	}

	static void triangle(Patch &p, const float *edge, float inside, Mode mode, float max) {
		// sides from w = 1 to u = 1 to v = 1, Metal's edges are u = 0, v = 0, w = 0
		Spacing side[3] = { { edge[1], mode, max }, { edge[2], mode, max }, { edge[0], mode, max } };
		Spacing in(inside, mode, max);
		std::vector<uint32_t> c = { p.vertex(0, 0, 1), p.vertex(1, 0, 0), p.vertex(0, 1, 0) };
		// the point low away from a side, with prev and next the weights of the side's two corners
		auto at = [&](size_t s, float low, float next, float prev) {
			return s == 0 ? p.vertex(next, low, prev) : s == 1 ? p.vertex(prev, next, low) : p.vertex(low, prev, next);
		};

		if (in.n == 1 && side[0].n == 1 && side[1].n == 1 && side[2].n == 1) {
			p.triangle(c[0], c[1], c[2]);
			return;
		}
		if (in.n == 1)
			in = Spacing(1.0001f, mode, 64);

		auto outer = ring(c, { side[0].n, side[1].n, side[2].n }, [&](size_t s, int i) { return at(s, 0, side[s].at(i), side[s].at(side[s].n - i)); });

		for (int k = 1; 2 * k <= in.n; k++) {
			int m = in.n - 2 * k;
			float low = 2 * in.at(k) / 3;

			if (!m) {
				uint32_t mid = p.vertex(1 / 3.0f, 1 / 3.0f, 1 / 3.0f);
				for (auto &s: outer)
					p.stitch(s, { mid });
				return;
			}
			c = { at(0, low, low, 1 - 2 * low), at(1, low, low, 1 - 2 * low), at(2, low, low, 1 - 2 * low) };
			auto inner = ring(c, { m, m, m }, [&](size_t s, int i) {
				return at(s, low, in.at(k + i) - low / 2, in.at(in.n - k - i) - low / 2);
			});
			for (size_t s = 0; s < 3; s++)
				p.stitch(outer[s], inner[s]);
			if (m == 1)
				p.triangle(c[0], c[1], c[2]);
			outer = inner;
		}
	}

	void tessellate(Tessellation &out, unsigned corners, const float *factors, uint32_t id, Mode mode, float max,
	                Indium::Winding winding) {
		// an edge of 0, less or NaN drops the patch
		for (unsigned i = 0; i < corners; i++)
			if (!(factors[i] > 0))
				return;
		// the triangles above are counterclockwise with v upwards
		Patch p(out, id, winding == Indium::Winding::Clockwise);
		if (corners == 4)
			quad(p, factors, factors + 4, mode, max);
		else
			triangle(p, factors, factors[3], mode, max);
	}
};
