// src/gemma4/g4_main.cpp - strata-gemma4: the Gemma 4 26B-A4B engine on its own (opt-in, -DSTRATA_BUILD_GEMMA4=ON).
#include "strata/gemma4/engine.hpp"

int main(int argc, char** argv) { return strata::gemma4::run(argc, argv); }
