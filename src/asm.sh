#!/usr/bin/env bash

SRC=${1:-matmuls.cpp}
BIN=${SRC%.cpp}

clang++ -std=c++17 -DNDEBUG -O3 -march=native -ffast-math $SRC -o $BIN
objdump -d $BIN | c++filt > "${BIN}.asm"