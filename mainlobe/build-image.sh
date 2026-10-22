#!/bin/sh
# mainlobe/build-image.sh -- build a MAINLOBE image from a commit, the same way docker/build.sh does
# (git archive of the commit as the context, the repo's Dockerfile, BuildKit), but:
#   * on the resource-capped builder "mainlobe" (docker-container driver: 40 GiB RAM, CPUs
#     16-23,48-55, cpu-shares 2), so a serving host keeps its CPUs and memory;
#   * tagged radiance-mainlobe:<tag> instead of radiance:<version>.
#
#   mainlobe/build-image.sh -r v1.10.0 -T base                      runtime image -> radiance-mainlobe:base
#   mainlobe/build-image.sh -r v1.10.0 -T build --target build      build stage   -> radiance-mainlobe:build
#   mainlobe/build-image.sh -r mainlobe/sampled-drafts -T sd-build --target build
#
# Host tests run 4 at a time with every CPU budget doubled (-J, -B): the capped cpuset is 8 cores
# with their SMT siblings, and the suites' CPU-time budgets (tests/rad_test.h) were set on an
# uncontended core; at 12 at a time arch_test, gbnf_test and tokenizer_test exceed them.
#
# Create the builder once:
#   docker buildx create --name mainlobe --driver docker-container --driver-opt memory=40g \
#     --driver-opt memory-swap=40g --driver-opt '"cpuset-cpus=16-23,48-55"' --driver-opt cpu-shares=2
set -e
cd "$(dirname "$0")/.."
REV=HEAD; TAG=; STAGE=; JOBS=12; TJOBS=4; BSCALE=2; TARGETS=gfx1201; EXCL=
while [ $# -gt 0 ]; do
    case "$1" in
        -r) shift; REV="$1" ;;
        -T) shift; TAG="$1" ;;
        -j) shift; JOBS="$1" ;;
        -E) shift; EXCL="$1" ;;
        -J) shift; TJOBS="$1" ;;
        -B) shift; BSCALE="$1" ;;
        --target) shift; STAGE="$1" ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac; shift
done
[ -n "$TAG" ] || { echo "need -T tag" >&2; exit 2; }
SHA=$(git rev-parse --short=12 "$REV^{commit}")
VERSION=$(git show "$SHA:CMakeLists.txt" | sed -n 's/^project(radiance VERSION \([0-9.]*\).*/\1/p')
echo "radiance-mainlobe:$TAG from $REV ($SHA, version $VERSION)${STAGE:+, stage $STAGE}, jobs $JOBS"
git archive --format=tar "$SHA" | nice -n 19 docker buildx build --builder mainlobe --load --progress plain \
    --build-arg GPU_TARGETS="$TARGETS" --build-arg JOBS="$JOBS" --build-arg TEST_JOBS="$TJOBS" \
    --build-arg TEST_CPU_BUDGET_SCALE="$BSCALE" --build-arg TEST_EXCLUDE="$EXCL" \
    --build-arg VERSION="$VERSION" --build-arg REVISION="$SHA" \
    -t "radiance-mainlobe:$TAG" ${STAGE:+--target $STAGE} -
