#!/bin/sh
# Check the spin-wait loops of the kernels one translation unit holds.
#
#   BUILD=... spin.sh r4d_hc_bf16 hc_one_      # every kernel whose mangled name holds hc_one_
#
# A spin-wait loop is the innermost backward branch around an s_sleep: what a waiting wave repeats
# every poll (an outer branch can span several waits and the barriers between them). In each one,
# an instruction that every waiting wave would repeat on every poll is reported:
#   - a cache invalidate (global_inv, buffer_gl0_inv, buffer_gl1_inv, s_dcache_inv). An acquire
#     load compiles to one; on gfx12 global_inv at SCOPE_DEV invalidates the CU's vector L0 in order
#     with the CU's memory stream, so a poll should be relaxed with one acquire after the loop;
#   - a clock read (s_sendmsg_rtn, s_memrealtime, s_memtime, s_getreg of SHADER_CYCLES): a message
#     round trip a poll, and a deadline on time traps on time spent descheduled. Bound a wait by
#     its poll count instead.
# hc_read in one launch traps here on gfx1201 at eight rows (mainlobe/HCREAD.md, "2026-10-25 GPU
# fault and fix"): 184 of its 192 resident workgroups were waiting, each polling this way.
#
# Exit 0 when the matched kernels hold at least one spin loop and none of them a reported
# instruction; 1 otherwise (and when nothing matched, so the check cannot pass on nothing).
: "${ROCM:=/opt/rocm}"
: "${BUILD:=build}"
: "${ISA_OUT:=/tmp/r4disa}"
TU="$1"; PAT="$2"
[ -n "$TU" ] && [ -n "$PAT" ] || { echo "usage: spin.sh TRANSLATION_UNIT KERNEL_SUBSTRING" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
O=$(find "$BUILD" -name "$TU.hip.o" | head -1)
[ -n "$O" ] || { echo "spin.sh: no translation unit $TU under $BUILD" >&2; exit 1; }
CO=$("$here/co.sh" "$O") || exit 1
"$ROCM/llvm/bin/llvm-objdump" -d --symbolize-operands --no-show-raw-insn "$CO" > "$ISA_OUT/$TU.spin.s" || exit 1
awk -v pat="$PAT" '
  function flush(   i, k, s, b, best, lo, hi, bad) {
      if (kern == "") return
      for (s = 1; s <= nl; ++s) {
          if (op[s] !~ /^s_sleep/) continue
          best = -1
          for (i = 1; i <= nbr; ++i) {
              if (!(btgt[i] in line)) continue
              b = line[btgt[i]]
              if (b < bline[i] && b <= s && s <= bline[i] && (best < 0 || bline[i] - b < hi - lo)) {
                  best = i; lo = b; hi = bline[i]
              }
          }
          if (best < 0 || (lo SUBSEP hi) in seen) continue
          seen[lo SUBSEP hi] = 1
          if (!(lo in head)) { head[lo] = 1; loops++ }       # an unrolled poll: one loop, many ends
          bad = ""
          for (k = lo; k <= hi; ++k)
              if (op[k] ~ /^(global_inv|buffer_gl0_inv|buffer_gl1_inv|s_dcache_inv|s_sendmsg_rtn|s_memrealtime|s_memtime)/ ||
                  (op[k] ~ /^s_getreg/ && txt[k] ~ /SHADER_CYCLES/))
                  bad = bad sprintf("\n      %s", txt[k])
          if (bad != "") { fails++; printf "FAIL %s: spin loop at %s polls with:%s\n", kern, btgt[best], bad }
      }
      kerns++
  }
  /^[0-9a-f]+ <.*>:$/ {
      if ($2 ~ /^<L[0-9]+>:$/) { if (kern != "") { l = $2; gsub(/[<>:]/, "", l); line[l] = nl + 1 } next }
      flush(); kern = ""; nl = 0; nbr = 0; delete line; delete op; delete txt; delete seen; delete head
      if (index($0, pat) > 0) { kern = $2; gsub(/[<>:]/, "", kern) }
      next
  }
  kern != "" && /^[ \t]+[a-z]/ {
      t = $0; sub(/^[ \t]+/, "", t); sub(/[ \t]+\/\/.*$/, "", t)
      nl++; split(t, w, /[ \t,]+/); op[nl] = w[1]; txt[nl] = t
      if (w[1] ~ /^s_(cbranch|branch)/) for (j = 2; j in w; ++j) if (w[j] ~ /^L[0-9]+$/) { nbr++; btgt[nbr] = w[j]; bline[nbr] = nl }
  }
  END {
      flush()
      if (kerns == 0) { print "spin.sh: no kernel matched " pat > "/dev/stderr"; exit 1 }
      printf "spin.sh: %d kernel(s) matching %s, %d spin loop(s), %d poll path(s) with a cache invalidate or clock read\n", kerns, pat, loops, fails
      exit (fails > 0 || loops == 0) ? 1 : 0
  }' "$ISA_OUT/$TU.spin.s"
