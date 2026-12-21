# Final aggregate results

Main comparisons use disjoint train/eval/probe pools and 2000 optimization steps; scale runs use their stated budget.

## Path-Star, 2-layer, 5 seeds

| Method | First step | Exact | Token | Local move | Paired goal | L1 first-step probe | Last-layer probe |
|---|---:|---:|---:|---:|---:|---:|---:|
| NTP | 0.496 ± 0.009 | 0.496 ± 0.009 | 0.874 ± 0.002 | 0.999 ± 0.001 | 0.000 ± 0.000 | 0.096 ± 0.006 | 0.496 ± 0.007 |
| MTP | 0.404 ± 0.149 | 0.376 ± 0.210 | 0.769 ± 0.219 | 0.816 ± 0.296 | 0.059 ± 0.067 | 0.135 ± 0.013 | 0.392 ± 0.148 |

## Orbit, 2-layer, 3 seeds

| Method | Exact AR | MTP x2 head | L1 x2 probe | Last-layer x2 probe |
|---|---:|---:|---:|---:|
| NTP | 1.000 ± 0.000 | — | 0.085 ± 0.003 | 0.105 ± 0.011 |
| MTP | 1.000 ± 0.000 | 0.989 ± 0.016 | 0.097 ± 0.005 | 0.985 ± 0.022 |
| MTP 1.25M | 1.000 ± 0.000 | — | 0.080 ± 0.001 | 1.000 ± 0.001 |

113.8M orbit scale: MTP exact=0.998 ± 0.003, L1 x2=0.089 ± 0.001, final x2=0.908 ± 0.099; NTP exact=0.995 ± 0.007, L1 x2=0.084 ± 0.003, final x2=0.121 ± 0.014.

MTP reached the local-action basin in 3/5 seeds (60%). The arm comparison uses converged two-arm runs.

## Arm sweep

| Arms | Exact | Theory 1/A | Token | Theory token |
|---:|---:|---:|---:|---:|
| 2 | 0.481 | 0.500 | 0.870 | 0.875 |
| 3 | 0.336 ± 0.009 | 0.333 | 0.834 ± 0.002 | 0.833 |
| 4 | 0.257 ± 0.001 | 0.250 | 0.814 ± 0.000 | 0.812 |

## Depth transition

| Layers | MTP paired goal seeds | NTP paired goal |
|---:|---|---:|
| 2 | 0.002 | 0.000 |
| 3 | 0.121 | — |
| 4 | 0.616 / 0.146 / 0.107 | 0.000 |

## 1.2M scaling

| Method | First step | Exact | Paired goal | L1 probe | Last-layer probe |
|---|---:|---:|---:|---:|---:|
| MTP | 0.493 | 0.492 | 0.074 | 0.099 | 0.498 |
| NTP | 0.169 | 0.002 | 0.000 | — | — |

## Corrected RITF-style baseline

| First step | Exact | Paired goal | L1 arm probe |
|---:|---:|---:|---:|
| 0.492 | 0.492 | 0.003 | 0.502 |

## Route inertia after MTP removal

| Step | First step | Paired goal | Valid-minus-random sensitivity | Last-layer frozen probe |
|---:|---:|---:|---:|---:|
| 2000, pre-removal | 0.933 | 0.563 | 0.331 | — |
| 2500, post-removal | 0.952 | 0.599 | 0.351 | 0.917 |

## 124M-scale attempts (inconclusive)

| Task | Examples | First step | Exact | Paired goal | L1 probe |
|---|---:|---:|---:|---:|---:|
| 4-hop | 38.4K | 0.141 | 0.002 | 0.006 | 0.066 |
| 2-hop | 19.2K | 0.342 | 0.342 | 0.047 | 0.113 |
| 2-hop clean GPU | 76.8K | 0.260 | 0.260 | 0.004 | 0.135 |

The listed Path-Star 100M+ runs were underfit and are excluded from the Path-Star mechanism claim. The separate 113.8M orbit comparison did converge and is reported above.
