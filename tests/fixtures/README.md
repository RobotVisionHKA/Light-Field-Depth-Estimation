# Test fixtures — CPU golden dumps

This directory holds **golden intermediate buffers dumped from the CPU reference**
(`LfDepthEstimation`) in the `DMP1` binary format (see `src/utils/DumpBuffer.h`). They
are the ground truth the CUDA kernels are verified against.

The dumps are large (~40 MB each) and are **not committed** (see `.gitignore`).
Regenerate them with:

```sh
tests/fixtures/regenerate.sh
```

This builds the CPU project with `-DDUMP_INTERMEDIATES=ON`, runs it on a sample
plenoptic image with `$CDE_DUMP_EXIT` set (so it dumps and exits before the expensive
depth pipeline), and writes the dumps here.

Current dumps:

| file | contents | stage |
|---|---|---|
| `image.dmp` | CPU float intensity image (post grayscale conversion) — the kernel input | gradient |
| `gradientX.dmp` | CPU `gradientX` (central difference, interior only) | gradient |
| `gradientY.dmp` | CPU `gradientY` | gradient |
| `absGradient_2.dmp` | CPU `gradientX^2 + gradientY^2` | gradient |
| `mapMlId.dmp` | covering microlens id per pixel (int, -1 if none) | grid |
| `mapMlType.dmp` | covering lens type per pixel (int, -1 if none) | grid |
| `mapValidMlPixel.dmp` | 1 if pixel is within a lens validity radius (uint8) | grid |
| `mapNextMlId.dmp` | nearest lens id per pixel (int) | grid |
| `epiweb_ringOffsets.dmp` | epipolar-web CSR ring offsets (int, nRings+1) | epipolar web |
| `epiweb_epx/epy.dmp` | epipolar line directions (double, flat) | epipolar web |
| `epiweb_baseLineDist.dmp` | epipolar line baselines (double, flat) | epipolar web |
| `epiweb_minVirtualDepth.dmp` | epipolar line min virtual depth (double, flat) | epipolar web |

| `raw_isValid.dmp` | raw depth map: per-pixel valid flag (uint8) | raw depth |
| `raw_invVirtualDepth.dmp` | raw depth map: inverse virtual depth (float) | raw depth |
| `raw_invVirtualDepthVar.dmp` | raw depth map: variance (float) | raw depth |
| `raw_validityCounter.dmp` | raw depth map: validity counter (int) | raw depth |
| `raw_longestBaseLine.dmp` | raw depth map: longest baseline (float) | raw depth |

Note: the CPU epipolar web is **doubled** (inverse lines) due to a CPU bug — it reads
`useModel_3_0` uninitialized in `defineEpiPolarLines` (UB). The port generates the intended
non-doubled set; the epiweb test verifies the line *set* (port + negations == CPU set), not
ring grouping (which is FP-fragile). The stereo test (`raw_*` dumps) feeds the kernel the
**doubled** web to match the CPU's actual computation.

| `rawf_isValid.dmp` | raw depth map AFTER filtering: valid flag (uint8) | raw filtering |
| `rawf_invVirtualDepth.dmp` | raw filtered inverse virtual depth (float) | raw filtering |
| `rawf_invVirtualDepthVar.dmp` | raw filtered variance (float) | raw filtering |
| `rawf_invVirtualDepthSmoothed.dmp` | raw filtered smoothed inverse depth (float) | raw filtering |
| `rawf_validityCounter.dmp` | raw filtered validity counter (int) | raw filtering |

| `cp_isValid.dmp` | central-perspective map: valid flag (uint8) | CP projection |
| `cp_invVirtualDepth.dmp` | CP inverse virtual depth (float) | CP projection |
| `cp_invVirtualDepthVar.dmp` | CP variance (float) | CP projection |
| `cp_validityCounter.dmp` | CP validity counter (int) | CP projection |
| `cp_observationCounter.dmp` | CP observation counter (int) | CP projection |

| `cpf_isValid.dmp` | CP map AFTER filtering: valid flag (uint8) | CP filtering |
| `cpf_invVirtualDepthSmoothed.dmp` | CP filtered smoothed inverse depth (synthesis input) | CP filtering |
| `cpf_invVirtualDepth.dmp` | CP filtered inverse depth (float) | CP filtering |

| `tf_focus.dmp` | totally-focused (all-in-focus) grayscale image (uint8) | synthesis |

The staged dumps are produced by running the CPU with `CDE_DUMP_STAGE=<stage>`:
`rawdepth` (after estimateVirtualDepth), `rawfiltered` (after raw outlier removal + hole
fill + smoothed), `cp` (after central-perspective projection), `cpfiltered` (after CP
outlier removal + hole fill + regularize + dense fill), or `tf` (after totally-focused
synthesis — the full pipeline). `regenerate.sh` produces the gradient/grid/epiweb dumps;
pass `STAGE=rawdepth|rawfiltered|cp|cpfiltered|tf` to additionally produce those.

Note: grid-map comparison uses a tiny mismatch budget (~1e-4 of pixels) because a few
validity-boundary pixels differ from floating-point contraction (FMA) between the CPU's
`-O3 -march=haswell` build and other build configs; with matching FP flags the maps are
bit-identical.

If the dumps are absent, the gradient test (`*_gradient_tests`) **skips** rather than
fails.
