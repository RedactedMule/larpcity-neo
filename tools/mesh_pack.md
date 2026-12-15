# Offline mesh and pixel specialization

The optional Windows tool builds a private cache from a local snapshot. It trims unused mesh outputs and can compact live columns. It never changes the generic shader translations. There is no work on the draw thread to produce the pairs.

## Prepare

Build the optional CMake target `mesh_pack` in a Windows build configured with tests. Use the same revision and translator configuration as the executable. The builder uses the DXIL validator. Verification uses the Windows SDK's matching x64 dxc.exe and Python with the blake3 package. The priority tool uses only the Python standard library.

Take a consistent offline snapshot of the pipelines directory, including created-pipelines.bin, created-shaders.bin and drawn-pipelines.txt. Keep the snapshot and outputs private. Do not distribute user data or translated programs.

Use the exact host profile from the run. The arguments after the output path are the vendor (amd or nvidia), view count, title end, maximum wave lanes, native 16-bit support (0 or 1), packing mode (fields or columns), maximum attempts and an optional priority file. Use the original environment, including the SDK layout and the same shader switches as the planned run. The example shows one historical NVIDIA configuration. AMD needs its own recorded limits and options.

```powershell
$env:LARP_DXIL_LAYOUT = 'sdk'
$env:LARP_SHADER_OPT = 'combined'
$env:LARP_NATIVE_F16 = 'convert'
$env:LARP_FAST_MINMAX = '1'
$env:LARP_TABLE_BOUNDS = '1'
$env:LARP_WIDE_SMEM = '1'
python -B tools/mesh_priority.py $timingLog $priority
if ($LASTEXITCODE) { throw 'Timing index failed' }
& $builder $snapshot $staging nvidia 1000000 606782 32 1 columns 32 $priority
if ($LASTEXITCODE) { throw 'No usable candidate batch' }
python -B tools/verify_mesh_pack.py $staging $checked --dxc $dxc
if ($LASTEXITCODE) { throw 'No checked pairs' }
```

Use fresh paths for the priority file, staging directory and checked directory. For runs without saved GPU passes records, omit the priority command and the final builder argument. That fallback ranks by distinct drawn pipeline keys. GPU time is a much stronger signal when available. The timing reader uses complete direct-queue windows with at least 800 pass labels and 30 ms of GPU work per frame. Only exact pairs from local draw history qualify.

## Verify and try

The builder validates both shaders and rejects changes to resource bindings. Its .candidate and .original files cannot be loaded as .pair files. The verifier checks BLAKE3 hashes, interface changes and dependencies of observable DXIL instructions after mapping retained columns to their original positions. An unsupported pattern or a mismatch excludes that pair. This is a conservative structural check. Hardware rendering and image comparisons remain necessary.

For an opt-in comparison, set `LARP_MESH_LINK_DIR` to the absolute path of the checked directory in the test process environment. Keep graphics settings, translator switches, driver and history identical. Compare with the variable unset. Original translations determine the exact pair filename. The runtime already bypasses replacements, limited stages and quad variants. It tries the original shaders on a driver refusal. Changed pipelines can incur first-run driver compilation. Measure cold startup separately from warmed frames.

For rollback remove LARP_MESH_LINK_DIR from the test environment. Keep caches separate. Rebuild the private pack after translator, vendor or layout changes. Run `python -B tests/test_mesh_pack.py` with blake3 installed for all four checks.
