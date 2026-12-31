#!/bin/bash
# Builds omnet/src/sfcpools. Run it in an environment with OMNeT++ 6.1 on the path.
set -e
cd "$(dirname "$0")/src"
opp_makemake -f --deep -O ../out -o sfcpools
make MODE=release -j"${JOBS:-4}"
