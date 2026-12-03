# BVR extra blue TIFF timing comparison

Extra: /Users/anniepflaum/Downloads/ARI260210_09125495_16bit.tif
Compared with both local reference stacks in /Users/anniepflaum/lab317/data/raw/asi/images/blue/BVR (same filenames, sizes and timing logs as the mounted archive).

The extra contains 100 512x512 uint16 frames, exposure 0.900020 s, cadence 0.90119499 s, and no absolute timestamp tags. First-to-last frame separation is 89.2183 s.

All 7,982 reference frames were checked against all extra-frame SHA256 hashes: no exact duplicates. For spatial similarity, each frame was block-averaged to 64x64, filtered with a difference of Gaussian smoothings (sigma 0.6 and 4 pixels), and normalized in a central radius-25-pixel circle. Scores were averaged across the 100 extra frames. Best reference: index 2 (zero based) of ARI260210_09143016_16bit.tif, 09:20:01.804390 UTC, mean correlation 0.669. At the final pre-gap frame and first post-gap frame correlations are 0.132 and 0.100. These are similarity scores, not probabilities or exact timing matches.

Star timing: average extra frames, track bright-star centroids in the first seven 100-frame reference means, fit each detector trajectory linearly against known time, and extrapolate to extra-star positions. Eleven of twelve candidate tracks passed a perpendicular residual <0.6 pixel; one mismatched neighboring star was rejected. Median estimated midpoint: 09:13:43 UTC, between-star standard deviation 10.25 s. Approximate coverage: 09:12:59–09:14:28 UTC on 2026-02-10. The scatter is not a calibrated uncertainty: extrapolation, centroid bias and curved star trajectories introduce systematic error. This supports an early acquisition consistent with the filename, not the 10:20 gap. Absolute timing requires the original sidecar log.

Reference sidecar logs report stop 10:19:56.730 and next start 10:20:00.006. The last frame start inferred from start + 3990*cadence is 10:19:55.770050; acquisition stop is not the last frame start.

Artifacts: comparison.png (raw averages independently percentile scaled, fine-structure views, correlation timeline), results.json (all-frame comparison summary), star_timing.json (individual star estimates). bvr_full.py and bvr_stars.py reproduce the analysis using local source paths and /tmp/bvr_extra_comparison for intermediate data. Run with the shared lab317 Python. No acquisition timestamps or inversion inputs were changed.
