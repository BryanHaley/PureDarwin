// Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: MPL-2.0 OR BSD-2-Clause
// indium-pd: command queues, buffers and encoders. Encoders keep Metal's bound state and snapshot it
// into a PD request per draw or dispatch, which runs on the device's thread at commit
#include "pd.hpp"
#include "tessellate.hpp"

#include <indium/pd-sync.hpp>
#include <indium/pd-tile.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <set>
#include <vector>

extern "C" {
#include "raster.h"
#include "texture.h"
#include "vulkan/vk.h"
}

namespace IndiumPD {
	static std::shared_ptr<Buffer> asBuffer(const std::shared_ptr<Indium::Buffer> &b) {
		return std::dynamic_pointer_cast<Buffer>(b);
	}

	static std::shared_ptr<Texture> asTexture(const std::shared_ptr<Indium::Texture> &t) {
		return std::dynamic_pointer_cast<Texture>(t);
	}

	static void report(const char *what, int rc) {
		static int told;

		if (rc && told++ < 8)
			fprintf(stderr, "indium-pd: %s failed: %d\n", what, rc);
	}

	// INDIUM_PD_TRACE=1: one line per job
	static bool trace() {
		static int on = -1;

		if (on < 0)
			on = getenv("INDIUM_PD_TRACE") != nullptr;
		return on;
	}

	uint64_t nowUs() {
		struct timespec ts;

		clock_gettime(CLOCK_MONOTONIC, &ts);
		return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
	}

	bool profiling() {
		static int on = -1;

		if (on < 0)
			on = getenv("INDIUM_PD_PROFILE") != nullptr;
		return on;
	}

	// sums since the last line, all in microseconds
	static struct {
		std::mutex mu;
		uint64_t start, jobs_us, idle, acquire, present, finish, vk, gl, cpu, frames;
		struct pd_vk_stats s;
	} prof;

	void profileJob(uint64_t us, bool vulkan) {
		std::lock_guard<std::mutex> lock(prof.mu);
		auto &s = prof.s;
		const auto &l = pd_vk_last;

		prof.jobs_us += us;
		(vulkan ? prof.vk : pdmtl_last_on_opengl() ? prof.gl : prof.cpu)++;
		if (!vulkan)
			return;
		s.translate += l.translate, s.pipeline += l.pipeline, s.upload += l.upload, s.run += l.run, s.readback += l.readback;
		s.barrier_us += l.barrier_us, s.barriers += l.barriers;
		s.binds_skipped += l.binds_skipped;
		s.buffer_us += l.buffer_us, s.drawcmd_us += l.drawcmd_us;
		s.buffer_scan_us += l.buffer_scan_us, s.buffer_hash_us += l.buffer_hash_us, s.buffer_hash_bytes += l.buffer_hash_bytes;
		s.buffer_sync_us += l.buffer_sync_us, s.buffer_copy_us += l.buffer_copy_us;
		s.buffer_watch_us += l.buffer_watch_us, s.buffer_watch_checks += l.buffer_watch_checks;
		s.buffer_watch_fast += l.buffer_watch_fast, s.buffer_watch_pages += l.buffer_watch_pages;
		s.image_copy_us += l.image_copy_us, s.image_copy_bytes += l.image_copy_bytes;
		s.image_create_us += l.image_create_us, s.image_creates += l.image_creates;
		s.attachment_us += l.attachment_us, s.bind_us += l.bind_us;
		s.range_hash_calls += l.range_hash_calls, s.range_hash_hits += l.range_hash_hits;
		s.range_hash_misses += l.range_hash_misses, s.range_hash_collisions += l.range_hash_collisions;
		s.range_hash_stale += l.range_hash_stale, s.range_hash_bytes += l.range_hash_bytes;
		s.buffer_overlap_us += l.buffer_overlap_us, s.res_slot_us += l.res_slot_us;
		s.res_overlap_us += l.res_overlap_us, s.res_lru_us += l.res_lru_us;
		s.wait += l.wait, s.up_bytes += l.up_bytes, s.down_bytes += l.down_bytes, s.teardown += l.teardown;
		s.submits += l.submits, s.allocs += l.allocs, s.pipeline_cached += l.pipeline_cached;
	}

	void profileAcquire(uint64_t idleUs, uint64_t acquireUs) {
		std::lock_guard<std::mutex> lock(prof.mu);

		prof.idle += idleUs, prof.acquire += acquireUs;
	}

	void profilePresent(uint64_t us) {
		std::lock_guard<std::mutex> lock(prof.mu);
		uint64_t t = nowUs();

		prof.present += us, prof.frames++;
		if (!prof.start)
			prof.start = t;
		if (t - prof.start < 1000000)
			return;
		double sec = (t - prof.start) / 1e6, f = prof.frames ? (double)prof.frames : 1;
		auto &s = prof.s;
		fprintf(stderr,
		        "indium-pd: %.1f fps, per frame ms: jobs %.2f (%llu vk %llu gl %llu cpu) [translate %.2f pipeline %.2f upload %.2f run %.2f "
		        "readback %.2f teardown %.2f; buffers %.2f (scan %.2f hash %.2f/%.2fMB overlap %.2f watch %.2f %llu/%llu fast %llu pages sync %.2f copy %.2f; slot %.2f overlap %.2f LRU %.2f) drawcmd %.2f, barriers %.2f ms/%llu, %llu binds skipped, waits %.2f in %.1f submits, %.1f allocs, %.2f MB up %.2f MB back, %.1f pipelines cached] "
		        "idle-wait %.2f acquire %.2f present %.2f finish %.2f\n",
		        prof.frames / sec, prof.jobs_us / f / 1e3, (unsigned long long)prof.vk, (unsigned long long)prof.gl, (unsigned long long)prof.cpu, s.translate / f / 1e3,
		        s.pipeline / f / 1e3, s.upload / f / 1e3, s.run / f / 1e3, s.readback / f / 1e3, s.teardown / f / 1e3,
		        s.buffer_us / f / 1e3, s.buffer_scan_us / f / 1e3, s.buffer_hash_us / f / 1e3, s.buffer_hash_bytes / f / 1e6,
		        s.buffer_overlap_us / f / 1e3, s.buffer_watch_us / f / 1e3,
		        (unsigned long long)(s.buffer_watch_fast / f), (unsigned long long)(s.buffer_watch_checks / f),
		        (unsigned long long)(s.buffer_watch_pages / f), s.buffer_sync_us / f / 1e3, s.buffer_copy_us / f / 1e3,
		        s.res_slot_us / f / 1e3, s.res_overlap_us / f / 1e3, s.res_lru_us / f / 1e3,
		        s.drawcmd_us / f / 1e3, s.barrier_us / f / 1e3,
		        (unsigned long long)(s.barriers / f), (unsigned long long)(s.binds_skipped / f), s.wait / f / 1e3,
		        s.submits / f, s.allocs / f, s.up_bytes / f / 1e6, s.down_bytes / f / 1e6, s.pipeline_cached / f, prof.idle / f / 1e3,
		        prof.acquire / f / 1e3, prof.present / f / 1e3, prof.finish / f / 1e3);
		fprintf(stderr, "indium-pd: upload detail per frame ms: attachments %.2f bind %.2f image-create %.2f (%llu) image-copy %.2f ms / %.2f MB\n",
		        s.attachment_us / f / 1e3, s.bind_us / f / 1e3, s.image_create_us / f / 1e3,
		        (unsigned long long)(s.image_creates / f), s.image_copy_us / f / 1e3, s.image_copy_bytes / f / 1e6);
		fprintf(stderr, "indium-pd: range hashes per frame: %llu calls %llu hits %llu misses %llu collisions %llu stale / %.2f MB hashed\n",
		        (unsigned long long)(s.range_hash_calls / f), (unsigned long long)(s.range_hash_hits / f),
		        (unsigned long long)(s.range_hash_misses / f), (unsigned long long)(s.range_hash_collisions / f),
		        (unsigned long long)(s.range_hash_stale / f), s.range_hash_bytes / f / 1e6);
		prof.jobs_us = prof.idle = prof.acquire = prof.present = prof.finish = prof.vk = prof.gl = prof.cpu = prof.frames = 0;
		memset(&prof.s, 0, sizeof(prof.s));
		prof.start = t;
	}

	static void profileFinish(uint64_t us) {
		if (!profiling())
			return;
		std::lock_guard<std::mutex> lock(prof.mu);
		prof.finish += us;
	}

	void runDraw(struct PDDrawRequest &r) {
		uint64_t t0 = profiling() ? nowUs() : 0;
		int rc = pdmtl_exec_draw(&r);

		if (t0)
			profileJob(nowUs() - t0, pdmtl_last_on_vulkan());

		if (trace())
			fprintf(stderr, "indium-pd: draw prim %u count %u%s inst %u target %ux%u fmt %u vp %g,%g %gx%g -> %d (%s)\n", r.prim, r.count,
			        r.indexed ? " indexed" : "", r.instances, r.tw, r.th, r.tfmt, r.viewport[0], r.viewport[1], r.viewport[2], r.viewport[3], rc,
			        pdmtl_last_on_opengl() ? "opengl" : pdmtl_last_on_vulkan() ? "vulkan" : "cpu");
		report("draw", rc);
	}

	// an indirect draw's arguments (MTLDraw[Indexed]PrimitivesIndirectArguments) as the GPU left them when the draw
	// runs, false when they draw nothing
	static bool indirectDraw(struct PDDrawRequest &r, uint32_t off) {
		const uint32_t *a;

		pdmtl_sync(off, 20);
		a = (const uint32_t *)(pdmtl_arena() + off);
		if (!a[0] || !a[1])
			return false;
		r.count = a[0], r.instances = a[1];
		if (r.indexed) {
			r.indexOff += a[2] * r.indexBytes;
			r.ext.baseVertex = (int32_t)a[3], r.ext.baseInstance = a[4];
		} else {
			r.ext.firstVertex = a[2], r.ext.baseInstance = a[3];
		}
		return true;
	}

	static float halfToFloat(uint16_t h) {
		int e = h >> 10 & 31, m = h & 0x3ff;
		float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp((float)(m | 0x400), e - 25) : std::ldexp((float)m, -24);

		return h & 0x8000 ? -v : v;
	}

	// bytes a job makes for the GPU, kept until the command buffer is done
	static std::shared_ptr<Buffer> generated(CommandBuffer &cb, size_t size) {
		auto b = std::make_shared<Buffer>(std::dynamic_pointer_cast<Device>(cb.device()), size, 1);

		cb.keepResource(std::static_pointer_cast<void>(b));
		return b;
	}

	static struct PDDrawBuffer wholeBuffer(Buffer &b) {
		b.didModifyRange({ 0, b.length() });
		return { PD_STAGE_IN_BUF + 1, b.offset(), (uint32_t)b.length(), 0 };
	}

	struct PatchDraw {
		unsigned corners = 0;
		size_t start = 0, count = 0;
		// the tessellation factors, and the patch indices when set
		std::shared_ptr<Buffer> factors, indices;
		uint32_t factorOff = 0, indexOff = 0;
		Indium::RenderPipelineDescriptor pipeline;
	};

	// a patch draw as an indexed one, from the factors as the GPU left them when it runs. False when it draws nothing
	static bool patchDraw(CommandBuffer &cb, struct PDDrawRequest &r, const PatchDraw &p) {
		bool ix = p.indices && p.pipeline.tessellationControlPointIndexType != Indium::TessellationControlPointIndexType::None;
		bool wide = p.pipeline.tessellationControlPointIndexType == Indium::TessellationControlPointIndexType::UInt32;
		auto step = p.pipeline.tessellationFactorStepFunction;
		bool perPatch = step == Indium::TessellationFactorStepFunction::PerPatch ||
		                step == Indium::TessellationFactorStepFunction::PerPatchAndPerInstance;
		size_t halves = p.corners == 4 ? 6 : 4, end = p.factors->offset() + p.factors->length();
		Tessellation t;

		pdmtl_sync(p.factorOff, (uint32_t)(end - p.factorOff));
		if (ix)
			pdmtl_sync(p.indices->offset(), (uint32_t)p.indices->length());
		for (size_t i = 0; i < p.count; i++) {
			size_t id = p.start + i, off = p.factorOff + (perPatch ? id : 0) * halves * 2;
			uint16_t h[6];
			float f[6];

			if (off + halves * 2 > end)
				break;
			memcpy(h, pdmtl_arena() + off, halves * 2);
			for (size_t k = 0; k < halves; k++)
				f[k] = halfToFloat(h[k]);
			if (ix) {
				size_t at = p.indexOff + id * (wide ? 4 : 2);
				uint32_t w = 0;
				if (at + (wide ? 4 : 2) > p.indices->offset() + p.indices->length())
					break;
				memcpy(&w, pdmtl_arena() + at, wide ? 4 : 2);
				id = w;
			}
			tessellate(t, p.corners, f, (uint32_t)id, p.pipeline.tessellationPartitionMode, (float)p.pipeline.maxTessellationFactor,
			           p.pipeline.tessellationOutputWindingOrder);
		}
		if (t.indices.empty())
			return false;

		auto v = generated(cb, t.vertices.size() * sizeof(t.vertices[0])), i = generated(cb, t.indices.size() * 4);
		memcpy(v->contents(), t.vertices.data(), v->length());
		memcpy(i->contents(), t.indices.data(), i->length());
		r.ext.vbufHigh[PD_STAGE_IN_BUF - PD_DRAW_BUFS] = wholeBuffer(*v);
		wholeBuffer(*i);
		r.indexed = 1, r.indexBytes = 4, r.indexOff = i->offset(), r.count = (uint32_t)t.indices.size();
		return true;
	}

	// a kernel's stage_in: the region, then every attribute's float and integer lanes for each thread (mslc's
	// load_attribute reads them)
	struct StageIn {
		uint32_t origin[3], width, size[3], height;
		struct {
			uint32_t off, stride;
		} attr[PD_VERTEX_ATTRS];
		uint32_t pad[2];
	};

	static void stageIn(CommandBuffer &cb, struct PDComputeRequest &r, const Indium::StageInputOutputDescriptor *d, Indium::Region region) {
		static const Indium::BufferLayoutDescriptor none {};
		size_t grid[3], lane = 32, size = sizeof(StageIn) + lane;
		StageIn h = {};

		for (int k = 0; k < 3; k++)
			grid[k] = r.threads ? r.grid[k] : r.grid[k] * std::max<uint64_t>(r.tpg[k], 1);
		if (!region.size.width)
			region.size = { grid[0], grid[1], grid[2] };
		h.origin[0] = (uint32_t)region.origin.x, h.origin[1] = (uint32_t)region.origin.y, h.origin[2] = (uint32_t)region.origin.z;
		h.size[0] = (uint32_t)region.size.width, h.size[1] = (uint32_t)region.size.height, h.size[2] = (uint32_t)region.size.depth;
		h.width = (uint32_t)grid[0], h.height = (uint32_t)grid[1];

		auto layout = [&](const Indium::AttributeDescriptor &a) -> const Indium::BufferLayoutDescriptor & {
			auto l = d->layouts.find(a.bufferIndex);
			return l == d->layouts.end() ? none : l->second;
		};
		size_t threads = grid[0] * grid[1] * grid[2];
		// an attribute nothing describes reads as zeros
		for (auto &a: h.attr)
			a.off = sizeof(StageIn);
		for (auto &a: d ? d->attributes : std::unordered_map<size_t, Indium::AttributeDescriptor> {}) {
			if (a.first >= PD_VERTEX_ATTRS || a.second.bufferIndex >= PD_CS_BUFS || !pd_vertex_bytes((unsigned)a.second.format))
				continue;
			bool constant = layout(a.second).stepFunction == Indium::StepFunction::Constant;
			h.attr[a.first] = { (uint32_t)size, constant ? 0 : (uint32_t)lane };
			size += lane * (constant ? 1 : threads);
		}

		auto b = generated(cb, size);
		auto out = (uint8_t *)b->contents();
		memcpy(out, &h, sizeof(h));
		for (auto &a: d ? d->attributes : std::unordered_map<size_t, Indium::AttributeDescriptor> {}) {
			unsigned format = (unsigned)a.second.format, bytes = pd_vertex_bytes(format);
			if (a.first >= PD_VERTEX_ATTRS || a.second.bufferIndex >= PD_CS_BUFS || !bytes)
				continue;
			auto &l = layout(a.second);
			auto &src = r.buf[a.second.bufferIndex];
			const struct PDDrawBuffer *index = d->indexBufferIndex < PD_CS_BUFS ? &r.buf[d->indexBufferIndex] : nullptr;
			size_t indexBytes = d->indexType == Indium::IndexType::UInt32 ? 4 : 2, rate = std::max<size_t>(l.stepRate, 1);
			bool constant = l.stepFunction == Indium::StepFunction::Constant;
			bool alongX = l.stepFunction == Indium::StepFunction::ThreadPositionInGridX ||
			              l.stepFunction == Indium::StepFunction::ThreadPositionInGridXIndexed;
			bool indexed = index && (l.stepFunction == Indium::StepFunction::ThreadPositionInGridXIndexed ||
			                         l.stepFunction == Indium::StepFunction::ThreadPositionInGridYIndexed);

			if (src.size)
				pdmtl_sync(src.off, src.size);
			if (indexed && index->size)
				pdmtl_sync(index->off, index->size);
			for (size_t n = 0; n < (constant ? 1 : threads); n++) {
				uint64_t at = constant ? 0 : alongX ? n % grid[0] : n / grid[0] % grid[1], origin = alongX ? region.origin.x : region.origin.y;
				float f[4] = { 0, 0, 0, 1 };
				uint32_t u[4] = { 0, 0, 0, 1 }, i = 0;

				if (indexed) {
					if ((at + 1) * indexBytes <= index->size)
						memcpy(&i, pdmtl_arena() + index->off + at * indexBytes, indexBytes);
					at = i;
				}
				if (!constant)
					at += origin;
				at = at / rate * l.stride + a.second.offset;
				if (at + bytes <= src.size)
					pd_vertex_lanes(format, pdmtl_arena() + src.off + at, f, u);
				memcpy(out + h.attr[a.first].off + n * lane, f, 16);
				memcpy(out + h.attr[a.first].off + n * lane + 16, u, 16);
			}
		}
		r.ext.stageIn = wholeBuffer(*b);
	}

	// an indirect dispatch's threadgroupsPerGrid (MTLDispatchThreadgroupsIndirectArguments) when it runs
	static bool indirectDispatch(struct PDComputeRequest &r, uint32_t off) {
		const uint32_t *a;

		pdmtl_sync(off, 12);
		a = (const uint32_t *)(pdmtl_arena() + off);
		if (!a[0] || !a[1] || !a[2])
			return false;
		r.grid[0] = a[0], r.grid[1] = a[1], r.grid[2] = a[2];
		return true;
	}

	void runCompute(struct PDComputeRequest &r) {
		uint64_t t0 = profiling() ? nowUs() : 0;
		int rc = pdmtl_exec_compute(&r);

		if (t0)
			profileJob(nowUs() - t0, pdmtl_last_on_vulkan());
		report("dispatch", rc);
	}

	void runTile(struct PDTileRequest &r) {
		uint64_t t0 = profiling() ? nowUs() : 0;
		int rc = pdmtl_exec_tile(&r);

		if (t0)
			profileJob(nowUs() - t0, pdmtl_last_on_vulkan());
		report("tile dispatch", rc);
	}

	// bound buffers: arena offset and length, or bytes copied into the scratch ring
	struct Binding {
		std::shared_ptr<Buffer> buffer;
		uint32_t off = 0, size = 0;
		// the attributeStride a bind gave, for layouts whose stride is MTLBufferLayoutStrideDynamic
		uint32_t stride = 0;
	};

	static void bindBuffer(Binding *slots, size_t n, std::shared_ptr<Indium::Buffer> buffer, size_t offset, size_t index) {
		if (index >= n)
			return;
		auto b = asBuffer(buffer);
		slots[index].buffer = b;
		slots[index].stride = 0;
		slots[index].off = b ? b->offset() + (uint32_t)offset : 0;
		slots[index].size = b ? (uint32_t)(b->length() - offset) : 0;
	}

	static void bindBytes(Binding *slots, size_t n, const void *bytes, size_t length, size_t index) {
		if (index >= n)
			return;
		slots[index].buffer = nullptr;
		slots[index].stride = 0;
		slots[index].off = heap.scratch(bytes, length);
		slots[index].size = (uint32_t)length;
	}

	static void setOffset(Binding *slots, size_t n, size_t offset, size_t index) {
		if (index >= n || !slots[index].buffer)
			return;
		slots[index].off = slots[index].buffer->offset() + (uint32_t)offset;
		slots[index].size = (uint32_t)(slots[index].buffer->length() - offset);
	}

	// metal leaves a buffer the shader reads but the encoder never bound undefined, here it reads 64 KB of zeros,
	// so a draw that forgets one (Apple's OpenGL-to-Metal sample, its reflection pass) still runs
	static void fillBuffers(CommandBuffer &cb, struct PDDrawBuffer *out, const Binding *slots, size_t n, size_t first = 0) {
		for (size_t i = 0; i < n; i++) {
			const Binding &binding = slots[first + i];
			if (!binding.size)
				continue;
			cb.keepResource(binding.buffer);
			out[i].id = (uint32_t)(first + i) + 1, out[i].off = binding.off, out[i].size = binding.size;
		}
	}

	class RenderEncoder: public Indium::RenderCommandEncoder {
	public:
		RenderEncoder(std::shared_ptr<CommandBuffer> cb, const Indium::RenderPassDescriptor &pass): _cb(cb), _pass(pass) {
			auto &c = pass.colorAttachments;
			_width = pass.renderTargetWidth, _height = pass.renderTargetHeight;
			_layers = std::max<size_t>(pass.renderTargetArrayLength, 1);
			_samples = std::max<size_t>(pass.defaultRasterSampleCount, 1);
			for (size_t i = 0; i < c.size() && i < PD_DRAW_RTS; i++) {
				auto t = asTexture(c[i].texture);
				// a pass that only clears a surface still changes it
				cb->noteSurfaceWrite(t);
				Target g = target(c[i], t);
				if (!g.t.w)
					continue;
				_targets[i] = g;
				noteSize(t, g);
				if (c[i].loadAction != Indium::LoadAction::Clear)
					continue;
				Indium::ClearColor col = c[i].clearColor;
				cb->add([t, g, col] { clear(t, g, col); });
			}
			// a stencil attachment that isn't the depth's texture
			if (pass.stencilAttachment && pass.stencilAttachment->texture && pass.depthAttachment && pass.depthAttachment->texture &&
			    pass.stencilAttachment->texture != pass.depthAttachment->texture) {
				_stencil = asTexture(pass.stencilAttachment->texture);
				Target g = _stencilTarget = target(*pass.stencilAttachment, _stencil);
				if (g.t.w)
					noteSize(_stencil, g);
				if (g.t.w && pass.stencilAttachment->loadAction == Indium::LoadAction::Clear)
					cb->add([g, s = pass.stencilAttachment->clearStencil] {
						g.each([=](const struct PDDrawTex &t) { pdmtl_fill_depth(&t, 1, s, PDMTL_CLEAR_STENCIL); });
					});
			}
			const Indium::RenderPassAttachmentDescriptor *z = nullptr;
			if (pass.depthAttachment && pass.depthAttachment->texture)
				z = &*pass.depthAttachment;
			else if (pass.stencilAttachment && pass.stencilAttachment->texture)
				z = &*pass.stencilAttachment;
			if (z) {
				int which = (pass.depthAttachment && pass.depthAttachment->loadAction == Indium::LoadAction::Clear ? PDMTL_CLEAR_DEPTH : 0) |
				            (pass.stencilAttachment && pass.stencilAttachment->loadAction == Indium::LoadAction::Clear ? PDMTL_CLEAR_STENCIL : 0);
				float d = pass.depthAttachment ? (float)pass.depthAttachment->clearDepth : 1.0f;
				unsigned s = pass.stencilAttachment ? pass.stencilAttachment->clearStencil : 0;

				_depth = asTexture(z->texture);
				Target g = _targets[PD_DRAW_RTS] = target(*z, _depth);
				if (g.t.w)
					noteSize(_depth, g);
				if (g.t.w && which)
					cb->add([g, d, s, which] { g.each([=](const struct PDDrawTex &t) { pdmtl_fill_depth(&t, d, s, which); }); });
			}
			_viewports.push_back({ 0, 0, (double)_width, (double)_height, 0, 1 });
		}

		// resolving attachments go to their resolve textures once the pass's draws have run
		void endEncoding() override {
			auto &c = _pass.colorAttachments;
			for (size_t i = 0; i < c.size() && i < PD_DRAW_RTS; i++)
				resolve(c[i], _targets[i], PDMTL_RESOLVE_AVERAGE);
			if (_pass.depthAttachment)
				resolve(*_pass.depthAttachment, _targets[PD_DRAW_RTS], PDMTL_RESOLVE_DEPTH + (int)_pass.depthAttachment->depthResolveFilter);
			if (_pass.stencilAttachment) {
				int filter = 0;
				if (_pass.stencilAttachment->stencilResolveFilter == Indium::MultisampleStencilResolveFilter::DepthResolvedSample && _pass.depthAttachment)
					filter = (int)_pass.depthAttachment->depthResolveFilter;
				resolve(*_pass.stencilAttachment, _stencil ? _stencilTarget : _targets[PD_DRAW_RTS], PDMTL_RESOLVE_STENCIL + filter);
			}
		}

		// metal's deferred store action: the one given at the pass's end replaces the descriptor's
		void setStoreAction(int attachment, Indium::StoreAction action) {
			if (attachment >= 0 && (size_t)attachment < _pass.colorAttachments.size())
				_pass.colorAttachments[attachment].storeAction = action;
			else if (attachment == storeDepth && _pass.depthAttachment)
				_pass.depthAttachment->storeAction = action;
			else if (attachment == storeStencil && _pass.stencilAttachment)
				_pass.stencilAttachment->storeAction = action;
		}

		void setRenderPipelineState(std::shared_ptr<Indium::RenderPipelineState> s) override {
			_pipeline = std::dynamic_pointer_cast<RenderPipelineState>(s);
		}
		void setFrontFacingWinding(Indium::Winding w) override { _ccw = w == Indium::Winding::CounterClockwise; }
		void setCullMode(Indium::CullMode m) override { _cull = (uint32_t)m & 3; }
		void setDepthBias(float bias, float slope, float clamp) override { _bias[0] = bias, _bias[1] = slope, _bias[2] = clamp; }
		void setDepthClipMode(Indium::DepthClipMode m) override { _clamp = m == Indium::DepthClipMode::Clamp; }
		void setViewport(const Indium::Viewport &v) override { _viewports.assign(1, v); }
		void setViewports(const Indium::Viewport *v, size_t count) override {
			if (count)
				_viewports.assign(v, v + std::min<size_t>(count, PD_DRAW_VIEWPORTS));
		}
		void setViewports(const std::vector<Indium::Viewport> &v) override { setViewports(v.data(), v.size()); }
		void setScissorRect(const Indium::ScissorRect &r) override { _scissors.assign(1, r); }
		void setScissorRects(const Indium::ScissorRect *r, size_t count) override {
			if (count)
				_scissors.assign(r, r + std::min<size_t>(count, PD_DRAW_VIEWPORTS));
		}
		void setScissorRects(const std::vector<Indium::ScissorRect> &r) override { setScissorRects(r.data(), r.size()); }
		void setBlendColor(float r, float g, float b, float a) override { _blendColor[0] = r, _blendColor[1] = g, _blendColor[2] = b, _blendColor[3] = a; }
		void setDepthStencilState(std::shared_ptr<Indium::DepthStencilState> s) override { _ds = std::dynamic_pointer_cast<DepthStencilState>(s); }
		void setTriangleFillMode(Indium::TriangleFillMode m) override { _lines = m == Indium::TriangleFillMode::Lines; }
		void setStencilReferenceValue(uint32_t v) override { _sref[0] = _sref[1] = v; }
		void setStencilReferenceValue(uint32_t front, uint32_t back) override { _sref[0] = front, _sref[1] = back; }
		void setVisibilityResultMode(Indium::VisibilityResultMode mode, size_t offset) override {
			auto b = asBuffer(_pass.visibilityResultBuffer);
			auto cb = _cb.lock();

			_visibility = b && offset + 8 <= b->length() ? (uint32_t)mode : 0;
			if (!_visibility || !cb)
				return;
			_visibilityOff = b->offset() + (uint32_t)offset;
			// a pass starts each count it writes at 0
			if (_counted.insert(_visibilityOff).second)
				cb->add([b, off = _visibilityOff] {
					pdmtl_sync(off, 8);
					memset(pdmtl_arena() + off, 0, 8);
					pdmtl_modified(off, 8);
				});
		}

		void drawPrimitives(Indium::PrimitiveType type, size_t start, size_t count, size_t instances, size_t baseInstance) override {
			draw(type, count, instances, 0, false, 2, (uint32_t)start, 0, (uint32_t)baseInstance);
		}
		void drawPrimitives(Indium::PrimitiveType type, size_t start, size_t count, size_t instances) override {
			drawPrimitives(type, start, count, instances, 0);
		}
		void drawPrimitives(Indium::PrimitiveType type, size_t start, size_t count) override {
			drawPrimitives(type, start, count, 1, 0);
		}

		void drawIndexedPrimitives(Indium::PrimitiveType type, size_t count, Indium::IndexType indexType, std::shared_ptr<Indium::Buffer> indexBuffer,
		                           size_t offset, size_t instances, int64_t baseVertex, size_t baseInstance) override {
			auto b = asBuffer(indexBuffer);

			if (!b)
				return;
			draw(type, count, instances, b->offset() + (uint32_t)offset, true, indexType == Indium::IndexType::UInt32 ? 4 : 2, 0,
			     (int32_t)baseVertex, (uint32_t)baseInstance, nullptr, 0, b);
		}
		void drawIndexedPrimitives(Indium::PrimitiveType type, size_t count, Indium::IndexType indexType, std::shared_ptr<Indium::Buffer> indexBuffer,
		                           size_t offset, size_t instances) override {
			drawIndexedPrimitives(type, count, indexType, indexBuffer, offset, instances, 0, 0);
		}
		void drawIndexedPrimitives(Indium::PrimitiveType type, size_t count, Indium::IndexType indexType, std::shared_ptr<Indium::Buffer> indexBuffer,
		                           size_t offset) override {
			drawIndexedPrimitives(type, count, indexType, indexBuffer, offset, 1, 0, 0);
		}

		void setVertexBytes(const void *bytes, size_t length, size_t index) override { bindBytes(_vbuf, PD_METAL_BUFS, bytes, length, index); }
		void setVertexBuffer(std::shared_ptr<Indium::Buffer> buffer, size_t offset, size_t index) override {
			bindBuffer(_vbuf, PD_METAL_BUFS, buffer, offset, index);
		}
		void setVertexBuffers(const std::vector<std::shared_ptr<Indium::Buffer>> &b, const std::vector<size_t> &o, Indium::Range<size_t> r) override {
			for (size_t i = 0; i < r.length; i++) {
				bindBuffer(_vbuf, PD_METAL_BUFS, b[i], o[i], r.start + i);
			}
		}
		void setVertexBufferOffset(size_t offset, size_t index) override { setOffset(_vbuf, PD_METAL_BUFS, offset, index); }
		// the attributeStride variants: the stride a dynamic-stride layout reads at the next draw
		void setVertexStride(size_t stride, size_t index) {
			if (index < PD_METAL_BUFS)
				_vbuf[index].stride = (uint32_t)stride;
		}
		void setVertexSamplerState(std::shared_ptr<Indium::SamplerState> s, size_t index) override {
			auto p = std::dynamic_pointer_cast<SamplerState>(s);
			if (index < 16)
				_vsamp[index] = p ? p->flags() : 0;
		}
		void setVertexSamplerState(std::shared_ptr<Indium::SamplerState> s, float, float, size_t index) override { setVertexSamplerState(s, index); }
		void setVertexSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &s, Indium::Range<size_t> r) override {
			for (size_t i = 0; i < r.length; i++) {
				setVertexSamplerState(s[i], r.start + i);
			}
		}
		void setVertexSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &s, const std::vector<float> &, const std::vector<float> &,
		                            Indium::Range<size_t> r) override {
			setVertexSamplerStates(s, r);
		}
		void setVertexTexture(std::shared_ptr<Indium::Texture> t, size_t index) override {
			if (index < PD_DRAW_TEXS)
				_vtex[index] = asTexture(t);
		}
		void setVertexTextures(const std::vector<std::shared_ptr<Indium::Texture>> &t, Indium::Range<size_t> r) override {
			for (size_t i = 0; i < r.length; i++) {
				setVertexTexture(t[i], r.start + i);
			}
		}

		void setFragmentBytes(const void *bytes, size_t length, size_t index) override { bindBytes(_fbuf, PD_METAL_BUFS, bytes, length, index); }
		void setFragmentBuffer(std::shared_ptr<Indium::Buffer> buffer, size_t offset, size_t index) override {
			bindBuffer(_fbuf, PD_METAL_BUFS, buffer, offset, index);
		}
		void setFragmentBuffers(const std::vector<std::shared_ptr<Indium::Buffer>> &b, const std::vector<size_t> &o, Indium::Range<size_t> r) override {
			for (size_t i = 0; i < r.length; i++) {
				bindBuffer(_fbuf, PD_METAL_BUFS, b[i], o[i], r.start + i);
			}
		}
		void setFragmentBufferOffset(size_t offset, size_t index) override { setOffset(_fbuf, PD_METAL_BUFS, offset, index); }
		void setFragmentSamplerState(std::shared_ptr<Indium::SamplerState> s, size_t index) override {
			auto p = std::dynamic_pointer_cast<SamplerState>(s);
			if (index < 16)
				_samp[index] = p ? p->flags() : 0;
		}
		void setFragmentSamplerState(std::shared_ptr<Indium::SamplerState> s, float, float, size_t index) override { setFragmentSamplerState(s, index); }
		void setFragmentSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &s, Indium::Range<size_t> r) override {
			for (size_t i = 0; i < r.length; i++) {
				setFragmentSamplerState(s[i], r.start + i);
			}
		}
		void setFragmentSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &s, const std::vector<float> &, const std::vector<float> &,
		                              Indium::Range<size_t> r) override {
			setFragmentSamplerStates(s, r);
		}
		void setFragmentTexture(std::shared_ptr<Indium::Texture> t, size_t index) override {
			if (index < PD_DRAW_TEXS)
				_ftex[index] = asTexture(t);
		}
		void setFragmentTextures(std::vector<std::shared_ptr<Indium::Texture>> &t, Indium::Range<size_t> r) override {
			for (size_t i = 0; i < r.length; i++) {
				setFragmentTexture(t[i], r.start + i);
			}
		}
		void useResource(std::shared_ptr<Indium::Resource>, Indium::ResourceUsage, Indium::RenderStages) override {}
		void useResources(const std::vector<std::shared_ptr<Indium::Resource>> &, Indium::ResourceUsage, Indium::RenderStages) override {}
		void useResource(std::shared_ptr<Indium::Resource>, Indium::ResourceUsage) override {}
		void useResources(const std::vector<std::shared_ptr<Indium::Resource>> &, Indium::ResourceUsage) override {}

	private:
		// a level of an attachment, and the distances to its other samples and layers
		struct Target {
			struct PDDrawTex t = {};
			uint32_t samples = 1, layers = 1, sampleBytes = 0, layerBytes = 0;

			struct PDDrawTex at(uint32_t layer, uint32_t sample) const {
				struct PDDrawTex p = t;

				p.off += layer * layerBytes + sample * sampleBytes;
				return p;
			}
			template <class F> void each(F f) const {
				for (uint32_t i = 0; i < layers * samples; i++)
					f(at(i / samples, i % samples));
			}
		};

		Target target(const Indium::RenderPassAttachmentDescriptor &a, const std::shared_ptr<Texture> &t) const {
			Target g;
			size_t slice = a.slice + a.depthPlane;

			if (!t || !t->describe(a.level, slice, &g.t, &g.sampleBytes, &g.layerBytes))
				return Target();
			g.samples = (uint32_t)t->samples();
			g.layers = (uint32_t)std::min(_layers, t->slices(a.level) - slice);
			return g;
		}

		// the pass is as large as its smallest attachment
		void noteSize(const std::shared_ptr<Texture> &t, const Target &g) {
			_width = _width ? std::min<size_t>(_width, g.t.w) : g.t.w, _height = _height ? std::min<size_t>(_height, g.t.h) : g.t.h;
			_samples = t->samples();
		}

		// LoadAction::Clear, before the pass's first draw
		static void clear(std::shared_ptr<Texture> t, const Target &g, Indium::ClearColor c) {
			double v[4] = { c.red, c.green, c.blue, c.alpha };

			if (t->drawable()) {
				pdmtl_clear(t->drawable(), (float)v[0], (float)v[1], (float)v[2], (float)v[3]);
				return;
			}
			g.each([&](const struct PDDrawTex &p) { pdmtl_fill(&p, v); });
		}

		void resolve(const Indium::RenderPassAttachmentDescriptor &a, const Target &from, int how) {
			auto s = asTexture(a.texture), d = asTexture(a.resolveTexture);
			auto cb = _cb.lock();
			Target to;
			size_t slice = a.resolveSlice + a.resolveDepthPlane;

			if ((a.storeAction != Indium::StoreAction::MultisampleResolve && a.storeAction != Indium::StoreAction::StoreAndMultisampleResolve) ||
			    !cb || !s || !d || s == d || !from.t.w || formatBytes(s->pixelFormat()) != formatBytes(d->pixelFormat()) ||
			    !d->describe(a.resolveLevel, slice, &to.t, &to.sampleBytes, &to.layerBytes))
				return;
			to.layers = (uint32_t)std::min<size_t>(from.layers, d->slices(a.resolveLevel) - slice);
			cb->noteSurfaceWrite(d);
			cb->add([s, d, from, to, how] {
				s->pullSurface(), d->pullSurface();
				for (uint32_t i = 0; i < to.layers; i++) {
					auto src = from.at(i, 0), dst = to.at(i, 0);
					pdmtl_resolve(&src, from.samples, from.sampleBytes, &dst, how);
				}
			});
		}

	public:
		// arguments read from args at argOff when the draw runs, the index buffer as for drawIndexedPrimitives
		void drawIndirect(Indium::PrimitiveType type, bool indexed, Indium::IndexType indexType, std::shared_ptr<Indium::Buffer> indexBuffer,
		                  size_t indexOffset, std::shared_ptr<Indium::Buffer> args, size_t argOff) {
			auto a = asBuffer(args), b = indexed ? asBuffer(indexBuffer) : nullptr;

			if (!a || (indexed && !b))
				return;
			draw(type, 1, 1, indexed ? b->offset() + (uint32_t)indexOffset : 0, indexed,
			     indexType == Indium::IndexType::UInt32 ? 4 : 2, 0, 0, 0, a, a->offset() + (uint32_t)argOff, b);
		}

		void setTessellationFactors(std::shared_ptr<Indium::Buffer> buffer, size_t offset) {
			_factors = asBuffer(buffer), _factorOff = (uint32_t)offset;
		}

		void drawPatches(size_t start, size_t count, std::shared_ptr<Indium::Buffer> indexBuffer, size_t indexOffset, size_t instances,
		                 size_t baseInstance) {
			auto f = _pipeline ? std::dynamic_pointer_cast<Function>(_pipeline->descriptor().vertexFunction) : nullptr;
			auto p = std::make_shared<PatchDraw>();

			if (!f || !_factors || !(p->corners = f->patch()))
				return report("patch draw without a patch function or factors", -1);
			p->start = start, p->count = count, p->factors = _factors, p->factorOff = _factors->offset() + _factorOff;
			p->indices = asBuffer(indexBuffer), p->pipeline = _pipeline->descriptor();
			p->indexOff = p->indices ? p->indices->offset() + (uint32_t)indexOffset : 0;
			draw(Indium::PrimitiveType::Triangle, count, instances, 0, false, 4, 0, 0, (uint32_t)baseInstance, nullptr, 0, nullptr, p);
		}

	private:
		std::shared_ptr<Buffer> _factors;
		uint32_t _factorOff = 0;

		void draw(Indium::PrimitiveType type, size_t count, size_t instances, uint32_t indexOff, bool indexed, uint32_t indexBytes,
		          uint32_t firstVertex, int32_t baseVertex, uint32_t baseInstance, std::shared_ptr<Buffer> args = nullptr,
		          uint32_t argOff = 0, std::shared_ptr<Buffer> indices = nullptr, std::shared_ptr<PatchDraw> patches = nullptr) {
			struct PDDrawRequest r;
			auto cb = _cb.lock();

			if (!_pipeline || !cb || !count)
				return;
			auto &desc = _pipeline->descriptor();
			auto vf = std::dynamic_pointer_cast<Function>(desc.vertexFunction), ff = std::dynamic_pointer_cast<Function>(desc.fragmentFunction);
			if (!vf || !ff)
				return;

			memset(&r, 0, sizeof(r));
			// the functions' bytes and stage ids stay until the command buffer is done
			cb->keepResource(_pipeline);
			pdmtl_fn_ref(vf->fn(), &r.vfn, &r.vmOff, &r.vmSize);
			pdmtl_fn_ref(ff->fn(), &r.ffn, &r.fmOff, &r.fmSize);
			r.prim = (uint32_t)type, r.count = (uint32_t)count, r.instances = (uint32_t)instances;
			r.indexed = indexed, r.indexOff = indexOff, r.indexBytes = indexBytes;
			fillBuffers(*cb, r.vbuf, _vbuf, PD_DRAW_BUFS);
			fillBuffers(*cb, r.fbuf, _fbuf, PD_DRAW_BUFS);
			fillBuffers(*cb, r.ext.vbufHigh, _vbuf, PD_DRAW_HIGH_BUFS, PD_DRAW_BUFS);
			fillBuffers(*cb, r.ext.fbufHigh, _fbuf, PD_DRAW_HIGH_BUFS, PD_DRAW_BUFS);
			for (size_t i = 0; i < PD_DRAW_TEXS; i++) {
				if (_ftex[i] && _ftex[i]->describe(&r.ftex[i])) {
					_ftex[i]->layout(&r.ext.ftexLayout[i]);
					cb->keepResource(_ftex[i]);
				}
				if (_vtex[i] && _vtex[i]->describe(&r.ext.vtex[i])) {
					_vtex[i]->layout(&r.ext.vtexLayout[i]);
					cb->keepResource(_vtex[i]);
				}
			}
			memcpy(r.samp, _samp, sizeof(r.samp));
			memcpy(r.ext.vsamp, _vsamp, sizeof(r.ext.vsamp));

			// what Metal keeps on the encoder and the pipeline, in the request's extension
			{
				struct PDDrawExt *x = &r.ext;

				x->magic = PD_EXT_MAGIC, x->size = sizeof(*x);
				if (_targets[PD_DRAW_RTS].t.w && _depth->describe(&x->depth)) {
					x->depth = _targets[PD_DRAW_RTS].t;
					cb->keepResource(_depth);
				}
				x->depthState = _ds ? _ds->depthWord() : 0;
				x->stencil[0] = _ds ? _ds->stencilWord(false) : 0, x->stencil[1] = _ds ? _ds->stencilWord(true) : 0;
				x->stencilRef = (_sref[0] & 0xff) | (_sref[1] & 0xff) << 8;
				x->raster = PD_RASTER_SET | _cull | (_ccw ? PD_RASTER_CCW : 0) | (_lines ? PD_RASTER_LINES : 0) | (_clamp ? PD_RASTER_CLAMP : 0) |
				            (_scissors.empty() ? 0 : PD_RASTER_SCISSOR);
				for (size_t i = 0; i < _scissors.size(); i++) {
					uint32_t *q = i ? x->scissors[i - 1] : x->scissor;
					q[0] = (uint32_t)_scissors[i].x, q[1] = (uint32_t)_scissors[i].y;
					q[2] = (uint32_t)_scissors[i].width, q[3] = (uint32_t)_scissors[i].height;
				}
				for (size_t i = 0; i < _viewports.size(); i++) {
					auto &v = _viewports[i];
					double q[6] = { v.originX, v.originY, v.width, v.height, v.znear, v.zfar };
					memcpy(i ? x->viewports[i - 1] : r.viewport, q, sizeof(q));
				}
				x->nviewports = (uint32_t)_viewports.size(), x->nscissors = (uint32_t)_scissors.size();
				x->samples = (uint32_t)_samples, x->layers = (uint32_t)_layers;
				x->alpha = (desc.alphaToCoverageEnabled ? PD_ALPHA_COVERAGE : 0) | (desc.alphaToOneEnabled ? PD_ALPHA_ONE : 0);
				for (size_t i = 0; i <= PD_DRAW_RTS; i++)
					x->sampleBytes[i] = _targets[i].sampleBytes, x->layerBytes[i] = _targets[i].layerBytes;
				if (_stencilTarget.t.w && ((x->stencil[0] | x->stencil[1]) & PD_STENCIL_ON)) {
					auto &g = _stencilTarget;
					cb->keepResource(_stencil);
					// alone it can take the depth's place, which Vulkan draws with
					if (!(x->depthState & PD_DEPTH_SET) || (x->depthState & (7 | PD_DEPTH_WRITE)) == 7)
						x->depth = g.t, x->sampleBytes[PD_DRAW_RTS] = g.sampleBytes, x->layerBytes[PD_DRAW_RTS] = g.layerBytes;
					else
						x->stencilTex = g.t, x->stencilSampleBytes = g.sampleBytes, x->stencilLayerBytes = g.layerBytes;
				}
				x->visibility = _visibility, x->visibilityOff = _visibilityOff;
				memcpy(x->blendColor, _blendColor, sizeof(x->blendColor));
				x->depthBias = _bias[0], x->depthSlope = _bias[1], x->depthBiasClamp = _bias[2];
				x->firstVertex = firstVertex, x->baseInstance = baseInstance, x->baseVertex = baseVertex;
				if (desc.vertexDescriptor) {
					for (auto &a: desc.vertexDescriptor->attributes) {
						if (a.first >= PD_VERTEX_ATTRS)
							continue;
						x->attr[a.first].format = (uint8_t)a.second.format, x->attr[a.first].buffer = (uint8_t)a.second.bufferIndex;
						x->attr[a.first].offset = (uint16_t)a.second.offset;
					}
					for (auto &l: desc.vertexDescriptor->layouts) {
						if (l.first >= PD_VERTEX_ATTRS)
							continue;
						// MTLBufferLayoutStrideDynamic (all ones): the stride bound with the buffer, so every executor sees a fixed one
						uint32_t stride = l.second.stride >= UINT32_MAX ? _vbuf[l.first].stride : (uint32_t)l.second.stride;
						x->layout[l.first].stride = stride, x->layout[l.first].step = (uint8_t)l.second.stepFunction;
						x->layout[l.first].rate = (uint32_t)l.second.stepRate;
					}
					remapVertexBuffers(r, x);
				}
			}

			// colour attachment 0 is the target, the others ride in rt[] and rtHigh[]
			auto &c = _pass.colorAttachments;
			for (size_t i = 0; i < c.size() && i < PD_DRAW_RTS; i++) {
				auto t = asTexture(c[i].texture);
				struct PDDrawTex d;
				if (!_targets[i].t.w || !t->describe(&d))
					continue;
				d = _targets[i].t;
				cb->keepResource(t);
				if (i == 0) {
					r.targetOff = d.off, r.tw = d.w, r.th = d.h, r.tbpr = d.bpr, r.tfmt = d.fmt;
					r.blend = _pipeline->blend(0);
				} else {
					(i < 4 ? r.rt[i] : r.ext.rtHigh[i - 4]) = d;
					(i < 4 ? r.rtBlend[i] : r.ext.rtBlendHigh[i - 4]) = _pipeline->blend(i);
				}
			}
			// without attachment 0 the pass's size is the draw's
			if (!r.tw) {
				r.tw = (uint32_t)_width, r.th = (uint32_t)_height;
				r.ext.raster |= PD_RASTER_NOCOLOR;
			}
			if (!r.tw || !r.th)
				return report("draw in a pass without a size", -1);
			// the index and argument buffers live until the draw has run, as a command buffer keeps what it uses
			if (patches)
				cb->add([r, patches, buffer = cb.get()]() mutable {
					if (patchDraw(*buffer, r, *patches))
						runDraw(r);
				});
			else if (args)
				cb->add([r, args, argOff, indices]() mutable {
					if (indirectDraw(r, argOff))
						runDraw(r);
				});
			else
				cb->add([r, indices]() mutable { runDraw(r); });
		}

	public:
		// tile shading (pd-tile.hpp): its own bindings, run in order with the draws
		void setTileFunction(std::shared_ptr<Function> f) { _tileFn = f; }
		void setTileBuffer(std::shared_ptr<Indium::Buffer> b, size_t offset, size_t index) { bindBuffer(_tbuf, PD_CS_BUFS, b, offset, index); }
		void setTileBytes(const void *bytes, size_t length, size_t index) { bindBytes(_tbuf, PD_CS_BUFS, bytes, length, index); }
		void setTileTexture(std::shared_ptr<Indium::Texture> t, size_t index) {
			if (index < PD_DRAW_TEXS)
				_ttex[index] = asTexture(t);
		}
		void setTileSamplerState(std::shared_ptr<Indium::SamplerState> s, size_t index) {
			auto p = std::dynamic_pointer_cast<SamplerState>(s);
			if (index < 16)
				_tsamp[index] = p ? p->flags() : 0;
		}
		void setTileThreadgroupMemoryLength(size_t length, size_t index) {
			if (index < 4)
				_ttgmem[index] = (uint32_t)length;
		}
		void dispatchThreadsPerTile(Indium::Size tpt) {
			struct PDTileRequest r;
			auto cb = _cb.lock();
			auto &c = _pass.colorAttachments;

			if (!_tileFn || !cb)
				return;
			memset(&r, 0, sizeof(r));
			cb->keepResource(_tileFn);
			pdmtl_fn_ref(_tileFn->fn(), &r.fn, &r.mOff, &r.mSize);
			r.tpt[0] = (uint32_t)tpt.width, r.tpt[1] = (uint32_t)tpt.height, r.tpt[2] = (uint32_t)(tpt.depth ? tpt.depth : 1);
			memcpy(r.tgmem, _ttgmem, sizeof(r.tgmem));
			fillBuffers(*cb, r.buf, _tbuf, PD_CS_BUFS);
			r.ext.magic = PD_EXT_MAGIC, r.ext.size = sizeof(r.ext);
			for (size_t i = 0; i < PD_DRAW_TEXS; i++) {
				if (_ttex[i] && _ttex[i]->describe(&r.tex[i])) {
					_ttex[i]->layout(&r.ext.texLayout[i]);
					cb->keepResource(_ttex[i]);
				}
			}
			memcpy(r.samp, _tsamp, sizeof(r.samp));
			// the implicit imageblock: the pass's colour attachments, tiled from attachment 0's size
			for (size_t i = 0; i < c.size() && i < 4; i++) {
				auto t = asTexture(c[i].texture);
				if (!_targets[i].t.w || !t->describe(&r.rt[i]))
					continue;
				r.rt[i] = _targets[i].t;
				cb->keepResource(t);
				if (i == 0) {
					r.tilesX = (r.rt[0].w + PD_TILE_SIZE - 1) / PD_TILE_SIZE;
					r.tilesY = (r.rt[0].h + PD_TILE_SIZE - 1) / PD_TILE_SIZE;
				}
			}
			cb->add([r]() mutable { runTile(r); });
		}

	private:
		std::shared_ptr<Function> _tileFn;
		Binding _tbuf[PD_CS_BUFS];
		std::shared_ptr<Texture> _ttex[PD_DRAW_TEXS];
		uint32_t _tsamp[16] = {}, _ttgmem[4] = {};

		std::weak_ptr<CommandBuffer> _cb;
		Indium::RenderPassDescriptor _pass;
		std::shared_ptr<RenderPipelineState> _pipeline;
		std::vector<Indium::Viewport> _viewports;
		std::vector<Indium::ScissorRect> _scissors;
		Target _targets[PD_DRAW_RTS + 1]; // the last one is depth and stencil
		Target _stencilTarget; // the stencil's when it isn't the depth's texture
		size_t _width = 0, _height = 0, _layers = 1, _samples = 1;
		uint32_t _visibility = 0, _visibilityOff = 0;
		std::set<uint32_t> _counted;
		// vertex buffers only the vertex descriptor reads (stage_in) may sit above the request's slots (sokol puts
		// them at 23 up): each moves to a free low slot, with its attributes and layout
		void remapVertexBuffers(struct PDDrawRequest &r, struct PDDrawExt *x) {
			for (unsigned b = PD_DRAW_BUFS; b < PD_METAL_BUFS && b < PD_VERTEX_ATTRS; b++) {
				bool used = false;
				for (unsigned a = 0; a < PD_VERTEX_ATTRS; a++)
					used |= x->attr[a].format && x->attr[a].buffer == b;
				if (!used || !_vbuf[b].size)
					continue;
				unsigned s = 0;
				while (s < PD_DRAW_BUFS && (r.vbuf[s].size || x->layout[s].stride))
					s++;
				if (s == PD_DRAW_BUFS)
					return;
				r.vbuf[s].id = s + 1, r.vbuf[s].off = _vbuf[b].off, r.vbuf[s].size = _vbuf[b].size;
				x->layout[s] = x->layout[b];
				memset(&x->layout[b], 0, sizeof(x->layout[b]));
				for (unsigned a = 0; a < PD_VERTEX_ATTRS; a++) {
					if (x->attr[a].format && x->attr[a].buffer == b)
						x->attr[a].buffer = (uint8_t)s;
				}
			}
		}

		Binding _vbuf[PD_METAL_BUFS], _fbuf[PD_METAL_BUFS];
		std::shared_ptr<Texture> _ftex[PD_DRAW_TEXS], _vtex[PD_DRAW_TEXS], _depth, _stencil;
		uint32_t _samp[16] = {}, _vsamp[16] = {};
		std::shared_ptr<DepthStencilState> _ds;
		uint32_t _cull = 0, _sref[2] = {};
		bool _ccw = false, _clamp = false, _lines = false;
		float _blendColor[4] = {}, _bias[3] = {};
	};

	class ComputeEncoder: public Indium::ComputeCommandEncoder {
	public:
		ComputeEncoder(std::shared_ptr<CommandBuffer> cb, Indium::DispatchType type): _cb(cb), _type(type) {}

		void endEncoding() override {}
		void setComputePipelineState(std::shared_ptr<Indium::ComputePipelineState> s) override {
			_pipeline = std::dynamic_pointer_cast<ComputePipelineState>(s);
		}
		void setBuffer(std::shared_ptr<Indium::Buffer> buffer, size_t offset, size_t index) override { bindBuffer(_buf, PD_CS_BUFS, buffer, offset, index); }
		void setBuffers(const std::vector<std::shared_ptr<Indium::Buffer>> &b, const std::vector<size_t> &o, Indium::Range<size_t> r) override {
			for (size_t i = 0; i < r.length; i++) {
				bindBuffer(_buf, PD_CS_BUFS, b[i], o[i], r.start + i);
			}
		}
		void setBufferOffset(size_t offset, size_t index) override { setOffset(_buf, PD_CS_BUFS, offset, index); }
		void setBytes(const void *bytes, size_t length, size_t index) override { bindBytes(_buf, PD_CS_BUFS, bytes, length, index); }
		void setSamplerState(std::shared_ptr<Indium::SamplerState> s, size_t index) override {
			auto p = std::dynamic_pointer_cast<SamplerState>(s);
			if (index < 16)
				_samp[index] = p ? p->flags() : 0;
		}
		void setSamplerState(std::shared_ptr<Indium::SamplerState> s, float, float, size_t index) override { setSamplerState(s, index); }
		void setSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &s, Indium::Range<size_t> r) override {
			for (size_t i = 0; i < r.length; i++) {
				setSamplerState(s[i], r.start + i);
			}
		}
		void setSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &s, const std::vector<float> &, const std::vector<float> &,
		                      Indium::Range<size_t> r) override {
			setSamplerStates(s, r);
		}
		void setTexture(std::shared_ptr<Indium::Texture> t, size_t index) override {
			if (index < PD_DRAW_TEXS)
				_tex[index] = asTexture(t);
		}
		void setTextures(const std::vector<std::shared_ptr<Indium::Texture>> &t, Indium::Range<size_t> r) override {
			for (size_t i = 0; i < r.length; i++) {
				setTexture(t[i], r.start + i);
			}
		}
		void setThreadgroupMemoryLength(size_t length, size_t index) override {
			if (index < 4)
				_tgmem[index] = (uint32_t)length;
		}
		void dispatchThreadgroups(Indium::Size groups, Indium::Size tpg) override { dispatch(groups, tpg, false); }
		// threadgroupsPerGrid read from args at argOff when the dispatch runs
		void dispatchIndirect(std::shared_ptr<Indium::Buffer> args, size_t argOff, Indium::Size tpg) {
			if (auto a = asBuffer(args))
				dispatch({ 1, 1, 1 }, tpg, false, a, a->offset() + (uint32_t)argOff);
		}
		void dispatchThreads(Indium::Size threads, Indium::Size tpg) override { dispatch(threads, tpg, true); }
		void setImageblockSize(size_t width, size_t height) override { _ib[0] = (uint32_t)width, _ib[1] = (uint32_t)height; }
		void setStageInRegion(Indium::Region region) override { _region = region, _regionSet = true; }
		Indium::DispatchType dispatchType() override { return _type; }

	private:
		void dispatch(Indium::Size grid, Indium::Size tpg, bool threads, std::shared_ptr<Buffer> args = nullptr, uint32_t argOff = 0) {
			struct PDComputeRequest r;
			auto cb = _cb.lock();

			if (!_pipeline || !cb)
				return;
			memset(&r, 0, sizeof(r));
			cb->keepResource(_pipeline);
			pdmtl_fn_ref(_pipeline->function()->fn(), &r.fn, &r.mOff, &r.mSize);
			r.threads = threads;
			r.grid[0] = grid.width, r.grid[1] = grid.height, r.grid[2] = grid.depth;
			r.tpg[0] = tpg.width, r.tpg[1] = tpg.height, r.tpg[2] = tpg.depth;
			memcpy(r.tgmem, _tgmem, sizeof(r.tgmem));
			r.imageblock[0] = _ib[0], r.imageblock[1] = _ib[1];
			fillBuffers(*cb, r.buf, _buf, PD_CS_BUFS);
			r.ext.magic = PD_EXT_MAGIC, r.ext.size = sizeof(r.ext);
			for (size_t i = 0; i < PD_DRAW_TEXS; i++) {
				if (_tex[i] && _tex[i]->describe(&r.tex[i])) {
					_tex[i]->layout(&r.ext.texLayout[i]);
					cb->keepResource(_tex[i]);
				}
			}
			memcpy(r.samp, _samp, sizeof(r.samp));
			// the job runs inside the command buffer, which keeps it
			auto run = [buffer = cb.get(), pipeline = _pipeline, region = _region, stage = _regionSet || _pipeline->stageInput()](
			               struct PDComputeRequest &q) {
				if (stage)
					stageIn(*buffer, q, pipeline->stageInput() ? &*pipeline->stageInput() : nullptr, region);
				runCompute(q);
			};
			if (args)
				cb->add([r, args, argOff, run]() mutable {
					if (indirectDispatch(r, argOff))
						run(r);
				});
			else
				cb->add([r, run]() mutable { run(r); });
		}

		std::weak_ptr<CommandBuffer> _cb;
		Indium::DispatchType _type;
		std::shared_ptr<ComputePipelineState> _pipeline;
		Binding _buf[PD_CS_BUFS];
		std::shared_ptr<Texture> _tex[PD_DRAW_TEXS];
		uint32_t _samp[16] = {}, _tgmem[4] = {}, _ib[2] = {};
		Indium::Region _region {};
		bool _regionSet = false;
	};

	// blits are byte copies in the arena, done in order with the other jobs
	class BlitEncoder: public Indium::BlitCommandEncoder {
	public:
		BlitEncoder(std::shared_ptr<CommandBuffer> cb): _cb(cb) {}

		void endEncoding() override {}
		void copy(std::shared_ptr<Indium::Buffer> src, size_t srcOff, std::shared_ptr<Indium::Buffer> dst, size_t dstOff, size_t size) override {
			auto s = asBuffer(src), d = asBuffer(dst);
			add([=] {
				size_t n = size;

				// a copy past either buffer is what Metal's validation refuses, here it would run off the arena
				if (srcOff > s->length() || dstOff > d->length() || n > s->length() - srcOff || n > d->length() - dstOff) {
					static int reported;

					n = srcOff > s->length() || dstOff > d->length() ? 0 : std::min(s->length() - srcOff, d->length() - dstOff);
					if (reported++ < 4)
						fprintf(stderr, "indium-pd: blit of %zu bytes at %zu to %zu runs past a buffer (%zu, %zu bytes), cut to %zu\n", (size_t)size,
						        (size_t)srcOff, (size_t)dstOff, (size_t)s->length(), (size_t)d->length(), n);
				}
				// blits run on the CPU against the arena: what the GPU wrote comes back first
				pdmtl_sync(s->offset() + (uint32_t)srcOff, (uint32_t)n);
				pdmtl_sync(d->offset() + (uint32_t)dstOff, (uint32_t)n);
				memmove((uint8_t *)d->contents() + dstOff, (uint8_t *)s->contents() + srcOff, n);
				pdmtl_modified(d->offset() + (uint32_t)dstOff, (uint32_t)n);
			});
		}
		void copy(std::shared_ptr<Indium::Buffer> src, size_t srcOff, size_t srcBpr, size_t srcBpi, Indium::Size size,
		          std::shared_ptr<Indium::Texture> dst, size_t slice, size_t level, Indium::Origin origin, Indium::BlitOption options) override {
			auto s = asBuffer(src);
			auto d = asTexture(dst);
			if (combinedDepth(d->pixelFormat()) && options != Indium::BlitOption::None)
				return add([=] {
					if (level >= d->levels())
						return;
					pdmtl_sync(s->offset(), (uint32_t)s->length());
					pdmtl_sync(d->offset(), d->totalBytes());
					copyPlane(d, slice, level, origin, size, (uint8_t *)s->contents() + srcOff, srcBpr, options, true);
					pdmtl_dirty(d->offset(), d->totalBytes());
				}, d);
			add([=] {
				pdmtl_sync(s->offset(), (uint32_t)s->length());
				d->pullSurface();
				if (getenv("PD_INDIUM_TRACE")) {
					static int shown;

					if (shown++ < 60)
						fprintf(stderr, "PD-INDIUM blit buffer->texture fmt %d %zux%zux%zu at %zu,%zu off %zu bpr %zu bpi %zu buffer %zu bytes\n", (int)d->pixelFormat(),
						        (size_t)size.width, (size_t)size.height, (size_t)size.depth, (size_t)origin.x, (size_t)origin.y, (size_t)srcOff, (size_t)srcBpr,
						        (size_t)srcBpi, (size_t)s->length());
				}
				d->replaceRegion(Indium::Region { origin, size }, level, slice, (uint8_t *)s->contents() + srcOff, srcBpr, srcBpi);
			}, d);
		}
		void copy(std::shared_ptr<Indium::Texture> src, size_t slice, size_t level, Indium::Origin origin, Indium::Size size, std::shared_ptr<Indium::Buffer> dst,
		          size_t dstOff, size_t dstBpr, size_t dstBpi, Indium::BlitOption options) override {
			auto s = asTexture(src);
			auto d = asBuffer(dst);
			if (combinedDepth(s->pixelFormat()) && options != Indium::BlitOption::None)
				return add([=] {
					if (level >= s->levels())
						return;
					pdmtl_sync(s->offset(), s->totalBytes());
					pdmtl_sync(d->offset(), (uint32_t)d->length());
					copyPlane(s, slice, level, origin, size, (uint8_t *)d->contents() + dstOff, dstBpr, options, false);
					if (dstOff < d->length())
						pdmtl_modified(d->offset() + (uint32_t)dstOff, (uint32_t)std::min(size.height * dstBpr, d->length() - dstOff));
				});
			add([=] {
				// in blocks for a compressed format: the buffer's rows are then rows of blocks
				auto pf = s->pixelFormat();
				size_t bpp = formatBytes(pf), blk = formatBlock(pf), depth = size.depth ? size.depth : 1;
				size_t rows = formatRows(pf, size.height), row = formatRowBytes(pf, size.width);
				size_t image = dstBpi ? dstBpi : dstBpr * rows;
				bool is3d = s->textureType() == Indium::TextureType::e3D;
				if (level >= s->levels())
					return;
					s->pullSurface();
					pdmtl_sync(s->offset(), s->totalBytes());
				pdmtl_sync(d->offset(), (uint32_t)d->length());
				// a 3D region's depth slices are the texture's slices, bytesPerImage apart in the buffer
				for (size_t z = 0; z < depth; z++) {
					const uint8_t *from = s->levelBytes(level, is3d ? origin.z + z : slice);

					for (size_t y = 0; y < rows; y++) {
						memcpy((uint8_t *)d->contents() + dstOff + z * image + y * dstBpr,
						       from + (origin.y / blk + y) * s->levelBytesPerRow(level) + origin.x / blk * bpp, row);
					}
				}
				if (dstOff < d->length())
					pdmtl_modified(d->offset() + (uint32_t)dstOff, (uint32_t)std::min(depth * image, d->length() - dstOff));
			});
		}
		void copy(std::shared_ptr<Indium::Texture> src, std::shared_ptr<Indium::Texture> dst) override {
			auto s = asTexture(src), d = asTexture(dst);
			add([=] {
					s->pullSurface();
					pdmtl_sync(s->offset(), s->totalBytes());
				d->pullSurface();
				pdmtl_sync(d->offset(), d->totalBytes());
				memcpy(d->bytes(), s->bytes(), std::min(s->totalBytes(), d->totalBytes()));
				pdmtl_dirty(d->offset(), d->totalBytes());
			}, d);
		}
		// whole levels and slices: each one a region the size of the source level
		void copy(std::shared_ptr<Indium::Texture> src, size_t sslice, size_t slevel, std::shared_ptr<Indium::Texture> dst, size_t dslice,
		          size_t dlevel, size_t sliceCount, size_t levelCount) override {
			for (size_t k = 0; k < levelCount; k++) {
				size_t w = std::max<size_t>(src->width() >> (slevel + k), 1), h = std::max<size_t>(src->height() >> (slevel + k), 1);
				size_t z = src->textureType() == Indium::TextureType::e3D ? std::max<size_t>(src->depth() >> (slevel + k), 1) : 1;
				for (size_t i = 0; i < sliceCount; i++)
					copy(src, sslice + i, slevel + k, Indium::Origin { 0, 0, 0 }, Indium::Size { w, h, z }, dst, dslice + i, dlevel + k,
					     Indium::Origin { 0, 0, 0 });
			}
		}
		void copy(std::shared_ptr<Indium::Texture> src, size_t sslice, size_t slevel, Indium::Origin so, Indium::Size size, std::shared_ptr<Indium::Texture> dst,
		          size_t dslice, size_t dlevel, Indium::Origin dorg) override {
			auto s = asTexture(src), d = asTexture(dst);
			add([=] {
				// in blocks for a compressed format
				auto pf = s->pixelFormat();
				size_t bpp = formatBytes(pf), blk = formatBlock(pf), rows = formatRows(pf, size.height), row = formatRowBytes(pf, size.width);
				if (slevel >= s->levels() || dlevel >= d->levels())
					return;
					s->pullSurface();
					pdmtl_sync(s->offset(), s->totalBytes());
				d->pullSurface();
				pdmtl_sync(d->offset(), d->totalBytes());
				// the region has to lie inside both levels, as Metal's validation insists: a larger one would run off the arena
				size_t sh = formatRows(pf, std::max<size_t>(s->height() >> slevel, 1)), dh = formatRows(pf, std::max<size_t>(d->height() >> dlevel, 1));
				size_t sw = formatRowBytes(pf, std::max<size_t>(s->width() >> slevel, 1)), dw = formatRowBytes(pf, std::max<size_t>(d->width() >> dlevel, 1));
				size_t sx = so.x / blk * bpp, dx = dorg.x / blk * bpp, sy = so.y / blk, dy = dorg.y / blk;
				size_t n = sx >= sw || dx >= dw ? 0 : std::min({ row, sw - sx, dw - dx });
				size_t r = sy >= sh || dy >= dh ? 0 : std::min({ rows, sh - sy, dh - dy });

				if (n != row || r != rows) {
					static int reported;

					if (reported++ < 4)
						fprintf(stderr, "indium-pd: texture copy of %zux%zu rows at %zu,%zu to %zu,%zu is not inside both levels (%zux%zu to %zux%zu), cut to %zux%zu\n",
						        row, rows, sx, sy, dx, dy, sw, sh, dw, dh, n, r);
				}
				// a 3D texture's slices are its depth
				size_t sz = sslice + so.z, dz = dslice + dorg.z, depth = size.depth ? size.depth : 1;
				for (size_t z = 0; z < depth && sz + z < s->slices(slevel) && dz + z < d->slices(dlevel); z++) {
					for (size_t k = 0; k < s->samples() && k < d->samples(); k++) {
						for (size_t y = 0; y < r; y++) {
							memcpy(d->levelBytes(dlevel, dz + z, k) + (dy + y) * d->levelBytesPerRow(dlevel) + dx,
							       s->levelBytes(slevel, sz + z, k) + (sy + y) * s->levelBytesPerRow(slevel) + sx, n);
						}
					}
				}
				pdmtl_dirty(d->offset(), d->totalBytes());
			}, d);
		}
		void fillBuffer(std::shared_ptr<Indium::Buffer> buffer, Indium::Range<size_t> range, uint8_t value) override {
			auto b = asBuffer(buffer);
			add([=] {
				pdmtl_sync(b->offset() + (uint32_t)range.start, (uint32_t)range.length);
				memset((uint8_t *)b->contents() + range.start, value, range.length);
				pdmtl_modified(b->offset() + (uint32_t)range.start, (uint32_t)range.length);
			});
		}
		void generateMipmapsForTexture(std::shared_ptr<Indium::Texture> texture) override {
			auto t = asTexture(texture);
			struct PDDrawTex d;
			struct PDTexLayout l;

			if (!t || !t->describe(&d))
				return;
			t->layout(&l);
			add([d, l] { pdmtl_generate_mipmaps(&d, &l); });
		}

	private:
		static bool combinedDepth(Indium::PixelFormat f) {
			return f == Indium::PixelFormat::Depth32Float_Stencil8 || f == Indium::PixelFormat::Depth24Unorm_Stencil8;
		}

		// one plane of a combined depth and stencil texture, to or from a buffer: depth as float32, stencil as a byte
		static void copyPlane(const std::shared_ptr<Texture> &t, size_t slice, size_t level, Indium::Origin origin, Indium::Size size,
		                      uint8_t *buffer, size_t bpr, Indium::BlitOption options, bool toTexture) {
			bool depth = (options & Indium::BlitOption::DepthFromDepthStencil) == Indium::BlitOption::DepthFromDepthStencil;
			size_t bpp = formatBytes(t->pixelFormat());
			unsigned fmt = (unsigned)pdFormat(t->pixelFormat());

			for (size_t y = 0; y < size.height; y++) {
				uint8_t *row = t->levelBytes(level, slice) + (origin.y + y) * t->levelBytesPerRow(level) + origin.x * bpp;

				for (size_t x = 0; x < size.width; x++) {
					uint8_t *px = row + x * bpp, *b = buffer + y * bpr + x * (depth ? 4 : 1);
					float v;

					if (!depth && toTexture)
						pd_stencil_store(fmt, px, *b);
					else if (!depth)
						*b = pd_stencil_load(fmt, px);
					else if (toTexture)
						memcpy(&v, b, 4), pd_depth_store(fmt, px, v);
					else
						v = pd_depth_load(fmt, px), memcpy(b, &v, 4);
				}
			}
		}

		void add(Job job, std::shared_ptr<Texture> written = nullptr) {
			if (auto cb = _cb.lock()) {
				cb->add(std::move(job));
				cb->noteSurfaceWrite(written);
			}
		}

		std::weak_ptr<CommandBuffer> _cb;
	};

	std::shared_ptr<Indium::CommandBuffer> CommandQueue::commandBuffer() {
		return std::make_shared<CommandBuffer>(_device.lock(), shared_from_this());
	}

	std::shared_ptr<Indium::RenderCommandEncoder> CommandBuffer::renderCommandEncoder(const Indium::RenderPassDescriptor &descriptor) {
		return std::make_shared<RenderEncoder>(shared_from_this(), descriptor);
	}

	std::shared_ptr<Indium::BlitCommandEncoder> CommandBuffer::blitCommandEncoder() {
		return std::make_shared<BlitEncoder>(shared_from_this());
	}

	std::shared_ptr<Indium::BlitCommandEncoder> CommandBuffer::blitCommandEncoder(const Indium::BlitPassDescriptor &) {
		return blitCommandEncoder();
	}

	std::shared_ptr<Indium::ComputeCommandEncoder> CommandBuffer::computeCommandEncoder() {
		return computeCommandEncoder(Indium::DispatchType::Serial);
	}

	std::shared_ptr<Indium::ComputeCommandEncoder> CommandBuffer::computeCommandEncoder(const Indium::ComputePassDescriptor &descriptor) {
		return computeCommandEncoder(descriptor.dispatchType);
	}

	std::shared_ptr<Indium::ComputeCommandEncoder> CommandBuffer::computeCommandEncoder(Indium::DispatchType type) {
		return std::make_shared<ComputeEncoder>(shared_from_this(), type);
	}

	void CommandBuffer::commit() {
		auto d = _device.lock();

		if (d)
			d->submit(shared_from_this());
	}

	void CommandBuffer::presentDrawable(std::shared_ptr<Indium::Drawable> drawable) {
		_present.push_back(drawable);
	}

	void CommandBuffer::addScheduledHandler(Handler handler) {
		_scheduled.push_back(std::move(handler));
	}

	void CommandBuffer::noteSurfaceWrite(std::shared_ptr<Texture> texture) {
		auto owner = texture ? texture->surfaceOwner() : nullptr;
		if (owner && std::find(_surfaceWrites.begin(), _surfaceWrites.end(), owner) == _surfaceWrites.end())
			_surfaceWrites.push_back(std::move(owner));
	}

	void CommandBuffer::keepResource(const std::shared_ptr<Texture> &texture) {
		if (!texture)
			return;
		_resources.insert(texture);
		auto owner = texture->surfaceOwner();
		if (owner && std::find(_surfaceUses.begin(), _surfaceUses.end(), owner) == _surfaceUses.end())
			_surfaceUses.push_back(std::move(owner));
	}

	void CommandBuffer::addCompletedHandler(Handler handler) {
		_completed.push_back(std::move(handler));
	}

	void CommandBuffer::waitUntilCompleted() {
		std::unique_lock<std::mutex> lock(_mu);

		_cv.wait(lock, [this] { return _done; });
	}

	void CommandBuffer::execute() {
		auto self = shared_from_this();

		for (auto &h: _scheduled) {
			h(self);
		}
		// surfaces are read now rather than at encoding, when work queued before this buffer had yet to change them
		for (auto &t: _surfaceUses)
			t->pullSurface();
		for (auto &t: _surfaceWrites)
			t->pullSurface();
		for (auto &j: _jobs) {
			j();
		}
		for (auto &d: _present) {
			d->present();
		}
		// the batch goes to the GPU, buffers it wrote come back for the CPU
		uint64_t finishStart = profiling() ? nowUs() : 0;
		pdmtl_finish();
		if (finishStart)
			profileFinish(nowUs() - finishStart);
		// what it rendered into surfaces goes back to them, before anyone is told the work completed
		for (auto &t: _surfaceWrites) {
			if (auto link = t->surfaceLink(); link && link->push) {
				pdmtl_sync(t->offset(), t->totalBytes());
				link->push(t->bytes(), t->bytesPerRow());
			}
		}
		_surfaceWrites.clear();
		_surfaceUses.clear();
		_jobs.clear();
		_resources.clear();
		_present.clear();
		for (auto &h: _completed) {
			h(self);
		}
		{
			std::lock_guard<std::mutex> lock(_mu);
			_done = true;
		}
		_cv.notify_all();
	}
};

namespace IndiumPD {
	bool addStep(std::shared_ptr<Indium::CommandBuffer> commandBuffer, std::function<void()> step) {
		auto cb = std::dynamic_pointer_cast<CommandBuffer>(commandBuffer);

		if (cb)
			cb->add(std::move(step));
		return cb != nullptr;
	}

	void finishSubmitted() {
		pdmtl_finish();
	}

	void setStoreAction(std::shared_ptr<Indium::RenderCommandEncoder> encoder, int attachment, Indium::StoreAction action) {
		if (auto r = dynamic_cast<RenderEncoder *>(encoder.get()))
			r->setStoreAction(attachment, action);
	}

	void setVertexStride(std::shared_ptr<Indium::RenderCommandEncoder> encoder, size_t stride, size_t index) {
		if (auto r = dynamic_cast<RenderEncoder *>(encoder.get()))
			r->setVertexStride(stride, index);
	}

	static RenderEncoder *tileEncoder(const std::shared_ptr<Indium::RenderCommandEncoder> &e) {
		return dynamic_cast<RenderEncoder *>(e.get());
	}

	bool setTileFunction(std::shared_ptr<Indium::RenderCommandEncoder> e, std::shared_ptr<Indium::Function> f) {
		auto r = tileEncoder(e);
		if (r)
			r->setTileFunction(std::dynamic_pointer_cast<Function>(f));
		return r != nullptr;
	}

	void setTileBuffer(std::shared_ptr<Indium::RenderCommandEncoder> e, std::shared_ptr<Indium::Buffer> b, size_t offset, size_t index) {
		if (auto r = tileEncoder(e))
			r->setTileBuffer(b, offset, index);
	}

	void setTileBytes(std::shared_ptr<Indium::RenderCommandEncoder> e, const void *bytes, size_t length, size_t index) {
		if (auto r = tileEncoder(e))
			r->setTileBytes(bytes, length, index);
	}

	void setTileTexture(std::shared_ptr<Indium::RenderCommandEncoder> e, std::shared_ptr<Indium::Texture> t, size_t index) {
		if (auto r = tileEncoder(e))
			r->setTileTexture(t, index);
	}

	void setTileSamplerState(std::shared_ptr<Indium::RenderCommandEncoder> e, std::shared_ptr<Indium::SamplerState> s, size_t index) {
		if (auto r = tileEncoder(e))
			r->setTileSamplerState(s, index);
	}

	void setTileThreadgroupMemoryLength(std::shared_ptr<Indium::RenderCommandEncoder> e, size_t length, size_t index) {
		if (auto r = tileEncoder(e))
			r->setTileThreadgroupMemoryLength(length, index);
	}

	void dispatchThreadsPerTile(std::shared_ptr<Indium::RenderCommandEncoder> e, Indium::Size tpt) {
		if (auto r = tileEncoder(e))
			r->dispatchThreadsPerTile(tpt);
	}

	void drawIndirect(std::shared_ptr<Indium::RenderCommandEncoder> e, Indium::PrimitiveType type, bool indexed, Indium::IndexType indexType,
	                  std::shared_ptr<Indium::Buffer> indexBuffer, size_t indexOffset, std::shared_ptr<Indium::Buffer> args, size_t argOff) {
		if (auto r = tileEncoder(e))
			r->drawIndirect(type, indexed, indexType, indexBuffer, indexOffset, args, argOff);
	}

	void setTessellationFactors(std::shared_ptr<Indium::RenderCommandEncoder> e, std::shared_ptr<Indium::Buffer> buffer, size_t offset) {
		if (auto r = tileEncoder(e))
			r->setTessellationFactors(buffer, offset);
	}

	void drawPatches(std::shared_ptr<Indium::RenderCommandEncoder> e, size_t start, size_t count, std::shared_ptr<Indium::Buffer> indexBuffer,
	                 size_t indexOffset, size_t instances, size_t baseInstance) {
		if (auto r = tileEncoder(e))
			r->drawPatches(start, count, indexBuffer, indexOffset, instances, baseInstance);
	}

	void dispatchIndirect(std::shared_ptr<Indium::ComputeCommandEncoder> e, std::shared_ptr<Indium::Buffer> args, size_t argOff, Indium::Size tpg) {
		if (auto c = dynamic_cast<ComputeEncoder *>(e.get()))
			c->dispatchIndirect(args, argOff, tpg);
	}
};
