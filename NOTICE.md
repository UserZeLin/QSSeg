# Attribution and scope

This repository contains the project's own Python/PyTorch implementation of
adaptive quadtree decomposition, variable-scale SLIC assignment, connectivity
post-processing, graph construction, and semantic fusion.

The pixel-parallel local-candidate design was informed by the gSLICr paper and
related public implementations:

- C. Y. Ren and I. Reid, “gSLICr: SLIC superpixels at over 250 Hz,” 2015.
- <https://github.com/carlren/gSLICr>

No gSLICr source files, CUDA kernels, binaries, or Git history are included in
this repository. The implementation here uses native PyTorch tensor operations
and project-specific nonuniform quadtree centers and scales.

Model checkpoints, AlphaEarth embeddings, source imagery, labels, and paper
results are not distributed in this code-only repository.
