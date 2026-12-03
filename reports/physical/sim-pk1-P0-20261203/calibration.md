# Capture-statistics calibration from sim-pk1-P0-20261203

> SIMULATED source: this exercises the calibration code only.

Real samples used for fitting: 20 (still; 40 measured) · simulator samples: fit 113, base 57, calibrated 80 · proposed config: `reports/physical/sim-pk1-P0-20261203/calibrated_from_sim-pk1-P0-20261203.yaml` (default.yaml unchanged).

Video frames are reported below for information only: the generator simulates still JPEG captures, not video compression or rescaling.

## Proposed parameters

| parameter | base | proposed | identifiability | validation KS base → calibrated | conditioned on | decision |
|---|---|---|---|---|---|---|
| screen_frac | [0.5, 0.92] | [0.5791, 0.6362] | Spearman 0.951 | 0.632 → 0.163 |  | measured directly: [P5, P95] of the real values; shifted by the measurement bias |
| yaw | [-35, 35] | [-3.2865, 0.3945] | Spearman 0.996 | 0.439 → 0.188 |  | measured directly: [P5, P95] of the real values |
| pitch | [-25, 25] | [-1.341, 3.0225] | Spearman 0.989 | 0.476 → 0.275 |  | measured directly: [P5, P95] of the real values; shifted by the measurement bias |
| roll | [-8, 8] | [-5.207, -3.0975] | Spearman 0.999 | 0.614 → 0.325 |  | measured directly: [P5, P95] of the real values |
| jpeg_quality | [40, 95] | [92, 93] | Spearman 1.0 | 0.895 → 0.0 |  | measured directly: [P5, P95] of the real values |
| lens_k1 | [-0.12, 0.12] | [-0.0051, 0.0006] | Spearman 0.995 | 0.511 → 0.262 |  | measured directly: [P5, P95] of the real values; shifted by the measurement bias |
| moire | {'p': 0.5, 'strength': [0.2, 0.9]} | {'p': 0.13, 'strength': [0.2, 0.9]} | balanced acc. 0.885 | 0.847 → 0.262 |  | p = fraction above the presence threshold; strength kept (not identifiable or no presence) |
| glare | {'p': 0.4, 'n': [1, 2], 'sigma': [0.05, 0.25], 'intensity': [0.15, 0.7]} | (base) |  |  | moire | kept base range (too few samples) |
| motion | {'p': 0.4, 'length': [1, 10]} | {'p': 0.0, 'length': [1, 10]} | balanced acc. 0.889 | 0.386 → 0.162 | defocus, moire | p = fraction above the presence threshold; length kept (not identifiable or no presence) |
| defocus | {'p': 0.3, 'radius': [0.5, 2.5]} | (base) |  |  | motion, moire | kept base range (simulator batch lacks presence/absence samples) |
| noise_sigma | [0.5, 7] | [1.34, 3.1552] | Spearman 0.774 | 0.409 → 0.35 | moire, motion, defocus | moderately identifiable: simulator sub-range closest to the real statistic (KS) |
| gain | [0.6, 1.5] | (base) |  |  | glare, moire | kept base range (too few samples) |
| gamma | [0.8, 1.25] | (base) |  |  | glare, moire | kept base range (too few samples) |
| wb | [0.8, 1.2] | [0.852, 1.142] |  |  |  | [P5, P95] of per-channel gains measured against the known render |

## Real vs synthetic distributions (P5 / P50 / P95; KS = Kolmogorov-Smirnov distance to real)

| statistic | real | synthetic (base) | KS | synthetic (calibrated) | KS |
|---|---|---|---|---|---|
| text_px | 6.4341 / 10.4432 / 20.0794 (n=20) | 4.8202 / 13.8278 / 22.5621 (n=57) | 0.249 | 4.3445 / 11.9045 / 18.1107 (n=80) | 0.175 |
| screen_frac | 0.5782 / 0.6056 / 0.6353 (n=20) | 0.5147 / 0.6705 / 0.829 (n=57) | 0.632 | 0.5638 / 0.6087 / 0.6545 (n=80) | 0.163 |
| view_angle_deg | 0.369 / 1.96 / 3.787 (n=20) | 7.298 / 19.34 / 35.218 (n=57) | 1.0 | 0.808 / 2.795 / 5.701 (n=80) | 0.325 |
| yaw_deg | -3.2865 / -1.115 / 0.3945 (n=20) | -30.0 / -0.55 / 32.152 (n=57) | 0.439 | -4.856 / -1.575 / 1.3285 (n=80) | 0.188 |
| pitch_deg | -1.526 / 0.25 / 2.8375 (n=20) | -22.238 / -2.36 / 19.498 (n=57) | 0.476 | -2.313 / 0.725 / 4.6125 (n=80) | 0.275 |
| roll_deg | -5.207 / -3.87 / -3.0975 (n=20) | -7.048 / -1.73 / 7.94 (n=57) | 0.614 | -6.0235 / -4.435 / -2.426 (n=80) | 0.325 |
| defocus_px | 0.475 / 0.5904 / 0.692 (n=20) | 0.715 / 1.0619 / 1.6134 (n=57) | 0.93 | 0.4749 / 0.6308 / 1.3823 (n=80) | 0.338 |
| motion_px | 0.2727 / 0.4731 / 0.5997 (n=20) | 0.1357 / 0.4867 / 1.2438 (n=57) | 0.386 | 0.107 / 0.4475 / 0.6899 (n=80) | 0.162 |
| rel_sharpness | 0.4772 / 0.8674 / 1.5179 (n=20) | 0.0497 / 0.4622 / 3.8195 (n=57) | 0.509 | 0.1442 / 0.7156 / 4.7774 (n=80) | 0.3 |
| gain | 0.7852 / 0.8254 / 0.8614 (n=6) | 0.376 / 0.9062 / 2.8896 (n=17) | 0.529 | 0.3145 / 0.8615 / 3.18 (n=29) | 0.483 |
| gamma | 0.8897 / 0.914 / 0.9399 (n=6) | 0.5972 / 0.8741 / 1.263 (n=17) | 0.529 | 0.4355 / 0.8789 / 1.1342 (n=29) | 0.517 |
| wb_b | 1.1126 / 1.1291 / 1.1432 (n=6) | 0.6335 / 1.0072 / 1.4392 (n=17) | 0.529 | 0.6695 / 1.1132 / 1.8115 (n=29) | 0.483 |
| wb_g | 1.0055 / 1.0089 / 1.0226 (n=6) | 0.7248 / 0.9634 / 1.2013 (n=17) | 0.706 | 0.8659 / 1.0287 / 1.1739 (n=29) | 0.517 |
| wb_r | 0.8513 / 0.8617 / 0.8665 (n=6) | 0.4041 / 0.9919 / 1.4227 (n=17) | 0.706 | 0.0554 / 0.8649 / 1.3607 (n=29) | 0.483 |
| clip_frac | 0.0 / 0.0 / 0.0 (n=20) | 0.0 / 0.0 / 0.0194 (n=57) | 0.491 | 0.0 / 0.0 / 0.0637 (n=80) | 0.438 |
| glare_max | 0.01 / 0.0157 / 0.0296 (n=6) | 0.0203 / 0.1325 / 0.4369 (n=17) | 0.824 | 0.0169 / 0.0439 / 0.5235 (n=29) | 0.695 |
| glare_area | 0.0 / 0.0 / 0.0 (n=6) | 0.0 / 0.0159 / 0.4523 (n=17) | 0.647 | 0.0 / 0.0 / 0.4616 (n=29) | 0.483 |
| noise | 0.5789 / 1.344 / 2.1332 (n=20) | 0.0894 / 1.1568 / 15.137 (n=57) | 0.409 | 0.5593 / 1.4459 / 9.6423 (n=80) | 0.35 |
| moire_peak | 11.3475 / 14.4441 / 27.7657 (n=20) | 15.5028 / 78.5509 / 1010.5989 (n=57) | 0.847 | 11.5069 / 13.7565 / 172.8948 (n=80) | 0.262 |
| jpeg_quality | 92.0 / 92.0 / 92.0 (n=20) | 43.8 / 66.0 / 93.0 (n=57) | 0.895 | 92.0 / 92.0 / 92.0 (n=80) | 0.0 |
| lens_k1 | 0.0026 / 0.0042 / 0.0083 (n=20) | -0.0987 / 0.0123 / 0.1117 (n=57) | 0.511 | 0.0001 / 0.0042 / 0.0104 (n=80) | 0.262 |

## Real statistics by media

| statistic | still | video |
|---|---|---|
| text_px | 6.4341 / 10.4432 / 20.0794 (n=20) | 7.5131 / 10.5389 / 24.0205 (n=20) |
| screen_frac | 0.5782 / 0.6056 / 0.6353 (n=20) | 0.5841 / 0.597 / 0.6104 (n=20) |
| view_angle_deg | 0.369 / 1.96 / 3.787 (n=20) | 1.392 / 2.8 / 5.136 (n=20) |
| yaw_deg | -3.2865 / -1.115 / 0.3945 (n=20) | 0.3455 / 2.45 / 4.814 (n=20) |
| pitch_deg | -1.526 / 0.25 / 2.8375 (n=20) | -2.8265 / -0.365 / 1.3345 (n=20) |
| roll_deg | -5.207 / -3.87 / -3.0975 (n=20) | -1.24 / -1.145 / -1.07 (n=20) |
| defocus_px | 0.475 / 0.5904 / 0.692 (n=20) | 0.8275 / 0.9395 / 1.0418 (n=20) |
| motion_px | 0.2727 / 0.4731 / 0.5997 (n=20) | 0.8376 / 0.9469 / 1.0496 (n=20) |
| rel_sharpness | 0.4772 / 0.8674 / 1.5179 (n=20) | 0.046 / 0.1738 / 0.7668 (n=20) |
| gain | 0.7852 / 0.8254 / 0.8614 (n=6) | 0.7266 / 0.7442 / 0.8245 (n=5) |
| gamma | 0.8897 / 0.914 / 0.9399 (n=6) | 0.883 / 0.897 / 0.9546 (n=5) |
| wb_b | 1.1126 / 1.1291 / 1.1432 (n=6) | 1.0013 / 1.0613 / 1.099 (n=5) |
| wb_g | 1.0055 / 1.0089 / 1.0226 (n=6) | 0.8231 / 0.8646 / 0.9048 (n=5) |
| wb_r | 0.8513 / 0.8617 / 0.8665 (n=6) | 0.9988 / 1.1087 / 1.1465 (n=5) |
| clip_frac | 0.0 / 0.0 / 0.0 (n=20) | 0.0 / 0.0 / 0.0 (n=20) |
| glare_max | 0.01 / 0.0157 / 0.0296 (n=6) | 0.0206 / 0.0318 / 0.0564 (n=5) |
| glare_area | 0.0 / 0.0 / 0.0 (n=6) | 0.0 / 0.0 / 0.0 (n=5) |
| noise | 0.5789 / 1.344 / 2.1332 (n=20) | 0.0027 / 0.053 / 0.3418 (n=20) |
| moire_peak | 11.3475 / 14.4441 / 27.7657 (n=20) | 41.0236 / 73.6503 / 179.41 (n=20) |
| jpeg_quality | 92.0 / 92.0 / 92.0 (n=20) | — |
| lens_k1 | 0.0026 / 0.0042 / 0.0083 (n=20) | 0.0008 / 0.0041 / 0.0102 (n=20) |

Statistics are computed at a 2000 px image diagonal. Occlusion, frame jitter and the glare spot size are not measured and keep their base values.
