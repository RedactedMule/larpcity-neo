# LarpCity Neo

LarpCity Neo is an experimental C++ compatibility layer for Windows. Use your own game files. This repository includes no game content and has no affiliation with the game's developer or publisher.

## Test 9

[Download a FULL package for AMD or NVIDIA](https://github.com/larpcity/larpcity-neo/releases/tag/neo-t9). Both builds use the C++ renderer and shader translator. The loader, system services and launcher are C++ as well. Opus decoding and memory allocation use libopus and mimalloc. The Rust graphics backend is optional in the source tree and disabled in both packages.

The AMD build uses AMD thread placement, device checks and matching replacement shaders. Radeon gameplay validation is pending. The legacy Anti-Lag 2 integration is unavailable. Experimental shader optimizations remain off by default. Frame rates vary with the scene and hardware.

## Install

1. Check the ZIP against its matching SHA-256 file. Extract into a new folder separate from earlier installs and your game files.
2. Open `LarpNeo` and run `configure.cmd` to select your files.
3. Start `LarpNeo.exe` or use `series-x.cmd` or `series-s.cmd`. Initial shader compilation can take 30 minutes or longer. Loading cached pipelines on later starts also takes time.

Keep the original installation and saves. For regular releases see [LarpCity](https://github.com/larpcity/larp/releases).

## Build the native executables

Use an x64 Native Tools command prompt for Visual Studio 2022 with MSVC 14.44 or newer, a Windows SDK, CMake 3.28 or newer and Ninja. Run from the repository root. These configurations need no Cargo toolchain.

```bat
cmake -S . -B build/nvidia -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DLARP_CPP_GPU=ON -DLARP_RUST_GPU=OFF -DNEO_RELEASE=ON -DNEO_TEST=9
cmake --build build/nvidia
ctest --test-dir build/nvidia --output-on-failure

cmake -S . -B build/amd -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DLARP_CPP_GPU=ON -DLARP_RUST_GPU=OFF -DLARP_RUST_SRC=amd -DLARP_BUILD=neo-t9-amd -DNEO_RELEASE=ON -DNEO_TEST=9
cmake --build build/amd
ctest --test-dir build/amd --output-on-failure
```

The historical `LARP_RUST_SRC=amd` selector also selects native AMD placement when the Rust backend is disabled. Use the corresponding FULL ZIP for runtime libraries, launch scripts and shader replacements.

## Reporting issues

[Open a Neo issue](https://github.com/larpcity/larpcity-neo/issues) with the build, GPU, driver, CPU, settings and steps to reproduce. Review logs and crash reports for private information before attaching them.


## Licence and credits

LarpCity Neo is licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)), as LarpCity is. Notices for the third-party code in this tree are in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Neo is a port of LarpCity and owes everything to it and to its foundations: CNF's original `larp`, [VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors, [Darner](https://github.com/tyr0nsur/Darner) and contributors, and every contributor listed in the [LarpCity credits](https://github.com/larpcity/larp#credits-contributors--license).

