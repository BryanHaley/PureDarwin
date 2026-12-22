#!/bin/sh
# mslc.sh - MSL source to AIR through clang, the mslc plugin and airify
# Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: MPL-2.0 OR BSD-2-Clause
# mslc IN.metal -o OUT.metallib [-e ENTRY] [-S OUT.ll] [-D NAME[=V]]... [-I DIR]... [-include F]: MSL source to AIR for air2spv, through
# clang (C++ for OpenCL, the mslc plugin, PD's metal_stdlib) and airify. CLANG, PLUGIN, AIRIFY from the environment
# -math safe|relaxed|fast: MTLMathMode, fast without it
# without -e the output is an MTLB library of every entry, with -e the one function blob air2spv reads
set -e
here=${0%/*}
in= out= entry= ll= math=-cl-fast-relaxed-math
remaining=$#
# Keep forwarded Clang arguments in the positional parameters after the unread options.
while [ "$remaining" -gt 0 ]; do
  option=$1
  shift
  remaining=$((remaining - 1))
  case $option in
    -o|-e|-S|-D|-I|-include|-math)
      if [ "$remaining" -eq 0 ]; then
        echo "mslc: $option requires an argument" >&2
        exit 2
      fi
      case $option in
        -o) out=$1 ;;
        -e) entry=$1 ;;
        -S) ll=$1 ;;
        -math)
          case $1 in
            safe) math= ;;
            relaxed) math=-cl-unsafe-math-optimizations ;;
          esac ;;
        *) set -- "$@" "$option" "$1" ;;
      esac
      shift
      remaining=$((remaining - 1)) ;;
    -D*|-I*) set -- "$@" "$option" ;;
    *) in=$option ;;
  esac
done
[ -n "$in" ] && [ -n "$out" ] || { echo "usage: mslc IN.metal -o OUT.metallib [-e ENTRY] [-S OUT.ll] [-D N=V]" >&2; exit 2; }
# the source is compiled from a rewritten copy, so its own directory is searched for its quoted includes
case $in in */*) source_dir=${in%/*} ;; *) source_dir=. ;; esac
# shared headers test __METAL_VERSION__ to tell shader code from host code, mslc reports Metal 3.1
set -- "$@" -iquote "$source_dir" -D__METAL_VERSION__=310 -D__METAL_MACOS__
inc=${MSLC_INCLUDE:-$here/include}
[ -d "$inc" ] || inc=/usr/share/mslc/include
# the PureDarwin install, when the environment names nothing
: "${CLANG:=/usr/libexec/mslc-clang}" "${PLUGIN:=/usr/lib/mslc-plugin.dylib}" "${AIRIFY:=/usr/libexec/mslc-airify}"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/mslc.XXXXXX") || exit 1
trap 'rm -rf "$tmp"' EXIT

# [[threadgroup(n)]] would expand the threadgroup address space macro,
# constexpr sampler takes the literal sampler type, which converts to sampler where one is used,
# boolN x = e; goes through boolN(e) as a short or char compare gives a mask of its own lane width
# static_cast<float2>(v) and an indented float2 v(a, b); go through the float2(...) constructor macros
# vec<bool, 4> is bool4, and with a size from a template a vector no other vec<T, N> is
# a bool vector behind a buffer pointer or reference is bytes
# a bare coherent goes: buffers are coherent across the device already
# unsuffixed float literals get an f: clang still makes them double inside a template instantiation
sed -E -e 's/\[\[[[:space:]]*threadgroup[[:space:]]*\(/[[threadgroup_buffer(/g' \
  -e 's/constexpr([[:space:]]+)(metal::)?sampler([[:space:]])/constexpr\1::metal::__pd_csampler\3/g' \
  -e 's/(^|[^[:alnum:]_])(bool[234])([[:space:]]+[[:alpha:]_][[:alnum:]_]*[[:space:]]*=[[:space:]]*)([^{;][^;]*);/\1\2\3\2(\4);/' \
  -e 's/static_cast<[[:space:]]*((u?(char|short|int|long)|float|half|bool)[234])[[:space:]]*>[[:space:]]*\(/\1(/g' \
  -e 's/^([[:space:]]+)((u?(char|short|int|long)|float|half|bool)[234])[[:space:]]+([[:alpha:]_][[:alnum:]_]*)\(([^;]*)\);[[:space:]]*$/\1\2 \5 = \2(\6);/' \
  -e 's/vec<[[:space:]]*bool[[:space:]]*,[[:space:]]*([234])[[:space:]]*>/bool\1/g' \
  -e 's/vec<[[:space:]]*bool[[:space:]]*,/vec<signed char,/g' \
  -e 's/(^|[^[:alnum:]_])coherent([[:space:]]+[^([:space:]])/\1\2/g' \
  -e 's/((constant|device)[[:space:]]+(const[[:space:]]+)?)bool([234])([[:space:]]*[&*])/\1::metal::__pd_bool\4\5/g' \
  -e ':f' -e 's/(^|[^[:alnum:]_.])([0-9]+\.[0-9]*|\.[0-9]+)([eE][-+]?[0-9]+)?([^[:alnum:]_.]|$)/\1\2\3f\4/' -e 'tf' \
  "$in" > "$tmp/in.metal"
front() {
  "$CLANG" -x clcpp -cl-std=clc++2021 -cl-no-stdinc -target spirv64 -Xclang -cl-ext=-cl_khr_fp64,-__opencl_c_fp64 \
    $math -cl-single-precision-constant -ffp-contract=off -fplugin="$PLUGIN" -I"$inc" "$@" -O0 \
    -Xclang -disable-O0-optnone -S -emit-llvm -Wno-ignored-attributes -Wno-unknown-attributes \
    -fno-strict-return -Wno-unused-command-line-argument -Wno-duplicate-decl-specifier -fdiagnostics-print-source-range-info \
    -fno-crash-diagnostics "$tmp/in.metal" -o "$tmp/front.ll" 2> "$tmp/err"
}
# what clang rejects and MSL takes, fixed at the place each error names and compiled again:
# - a vector op with a scalar of higher rank (int4 / uint): the scalar goes in __pd_sw()
# - c ? a : b with a class value and one in an address space: that one goes in __pd_rv()
# - T(a, b, c, d) for a T that turns out to be a vector: __pd_make<T>(a, b, c, d)
fixable='error: (scalar operand type has greater rank|incompatible operand types|excess elements in scalar initializer)'
tries=0
until front "$@"; do
  tries=$((tries + 1))
  [ "$tries" -le 4 ] && grep -qE "$fixable" "$tmp/err" || { cat "$tmp/err" >&2; exit 1; }
  awk -v src="$tmp/in.metal" '
    function add(line, col, text) {
      if ((line SUBSEP col) in seen) return
      seen[line, col] = 1
      cnt[line]++; at[line, cnt[line]] = col; ins[line, cnt[line]] = text
    }
    function wrap(range, name,   ab, s, e) {
      split(range, ab, "-"); split(ab[1], s, ":"); split(ab[2], e, ":")
      if (s[1] != e[1] || (s[1] SUBSEP s[2]) in seen) return
      add(s[1], s[2], "::metal::" name "("); add(e[1], e[2], ")")
    }
    FNR == NR {
      if (index($0, src ":") != 1) next
      r = substr($0, length(src) + 2)
      split(r, part, /[{}]/)
      a = index($0, " and ")
      if ($0 ~ /error: scalar operand type has greater rank/) {
        # the vector side is named first when its type is followed by its vector description
        v = index($0, " (vector of")
        if (part[4] != "") wrap((v && v < a) ? part[4] : part[2], "__pd_sw")
      } else if ($0 ~ /error: incompatible operand types \(.__/) {
        wrap(part[2], "__pd_rv")
      } else if ($0 ~ /error: incompatible operand types .* and .__/) {
        wrap(part[4], "__pd_rv")
      } else if ($0 ~ /error: excess elements in scalar initializer/) {
        split(r, s, ":"); make[s[1], s[2]] = 1; makes[s[1]] = makes[s[1]] " " s[2]
      }
      next
    }
    FNR in makes {
      n = split(makes[FNR], m, " ")
      for (i = 1; i <= n; i++) {
        depth = 0
        for (j = m[i]; j <= length($0); j++) {
          ch = substr($0, j, 1)
          if (ch == "<") depth++
          else if (ch == ">") depth--
          else if (ch == "(" && !depth) break
        }
        if (j > m[i] && j <= length($0)) { add(FNR, m[i], "::metal::__pd_make<"); add(FNR, j, ">") }
      }
    }
    FNR in cnt {
      # right to left so earlier columns stay valid
      for (i = 1; i <= cnt[FNR]; i++) for (j = i + 1; j <= cnt[FNR]; j++) if (at[FNR, j] + 0 > at[FNR, i] + 0) {
        t = at[FNR, i]; at[FNR, i] = at[FNR, j]; at[FNR, j] = t; t = ins[FNR, i]; ins[FNR, i] = ins[FNR, j]; ins[FNR, j] = t
      }
      for (i = 1; i <= cnt[FNR]; i++)
        $0 = substr($0, 1, at[FNR, i] - 1) ins[FNR, i] substr($0, at[FNR, i])
    }
    { print }' "$tmp/err" "$tmp/in.metal" > "$tmp/in2.metal"
  mv "$tmp/in2.metal" "$tmp/in.metal"
done
cat "$tmp/err" >&2
if [ -n "$entry" ]; then
  "$AIRIFY" "$tmp/front.ll" -m "$out" -e "$entry" ${ll:+-S "$ll"}
else
  "$AIRIFY" "$tmp/front.ll" -L "$out" ${ll:+-S "$ll"}
fi
