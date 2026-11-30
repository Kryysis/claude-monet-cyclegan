# Architecture and experiment audit

Source archives inspected:
- `Claude monet v2 backup.zip`
- `claude monet.zip`

Findings:
1. `models/generator_v1.py` is identical in both archives. It implements three encoder downsampling convolutions (256 -> 128 -> 64 -> 32 for 256px input) and three decoder upsampling stages, with nine residual blocks at the 32x32 bottleneck.
2. `models/generator.py` is identical in both archives. It implements two downsampling stages (256 -> 128 -> 64), nine residual blocks at 64x64, and two upsampling stages.
3. V3 archive's `models/generator.py` is byte-identical to the V2-backup archive's `models/generator.py`. Thus V3 does not supply a third distinct generator topology.
4. V3 differs primarily in training pipeline: 90/10 deterministic split, training-only resize/crop/flip augmentation, 50-image replay pools, and a V3-specific 40-epoch LR schedule.
5. The V2-backup archive has the earlier training implementation; the later archive adds the V3 training protocol, validation-aware evaluation, and related tests.
6. Existing V1/V2/V3 histories are retained. They are historical results from differing protocols and should not be treated as a fully controlled architecture ablation.

This package provides three explicit model-version names for reproducibility, with V3 transparently documented as the V2 topology under the V3 training protocol. For a scientifically interpretable architecture comparison, V1 vs V2 is the true topology comparison; V2 vs V3 is not an architecture comparison.
