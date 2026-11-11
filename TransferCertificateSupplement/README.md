# Transfer-certificate supplementary material

This package recomputes Table A-XXIV and the Eq. (14) screening result from the saved diagnostic statistics. The equations and deterministic direction corrections are defined in Appendix A.5. Appendix G.2 describes the experiment.

## Run

Python 3.9+ and NumPy are sufficient. The package is self-contained and can be run from any directory.

```sh
python3 -m pip install -r requirements.txt
python3 recompute.py
```

The script recomputes the confidence bounds, applies the direction corrections, checks every state against the supplied results, verifies the two-stage sampling decisions, and prints the table. To also write the recomputed CSV files:

```sh
python3 recompute.py --output-dir results
```

## Expected results

| Instance | Checkpoint | Active | Path, Eq. (20) | Endpoint |
|---|---|---:|---:|---:|
| CEC19-MaTSO1 | 20% | 12 | 12 | 12 |
| CEC19-MaTSO1 | 50% | 15 | 1 | 2 |
| CEC19-MaTSO1 | Total | 27 | 13 | 14 |
| WCCI22-MaTSO10 | 20% | 9 | 8 | 8 |
| WCCI22-MaTSO10 | 50% | 12 | 12 | 12 |
| WCCI22-MaTSO10 | Total | 21 | 20 | 20 |

The 60 preselected states include 48 active and 12 zero-rate states. The corrected path margins certify 33 active states. The endpoint lower bounds certify 34. The uniform Eq. (14) point-estimate screen yields zero passing updates among 1,500 states.

## Files

| File | Contents |
|---|---|
| `recompute.py` | Gaussian moment bounds, confidence bounds, direction corrections, and table reconstruction. |
| `protocol.json` | Sampling settings and the 60 states, including scales, learned rates, reconstructed directions, and directions computed directly from saved gradients. |
| `batch_statistics.npz` | Batch-level derivative, endpoint-gain, and alignment statistics for all 48 active states. |
| `statewise_certificates.csv` | All 60 states, with corrected margins, endpoint lower bounds, error corrections, and pass flags. |
| `eq14_screen_inputs.csv` | Minimum scales, update norms, learned rates, and 20 reference-alignment projections for each of the 1,500 screened states. |
| `requirements.txt` | NumPy dependency. |

## Sampling and directions

The two instances each have five independent training trajectories. The certificate subset uses tasks 1, 25, and 50 at the 20% and 50% checkpoints. Trajectories are numbered 1–5 consistently within each instance. `state_id` joins the metadata, statistics, and results.

Each vector is ordered as `(mean coordinates, log-scale coordinates)`, with the step sizes absorbed. In `protocol.json`, `p_reconstructed` and `d_reconstructed` are the directions used for diagnostic sampling. `p_actual` and `d_actual` were computed directly from the saved update gradients. The scalar `rho` is the learned transfer rate. The script computes their residuals and the deterministic corrections using the minimum scales over both transfer segments.

For each active state `sNNN`, `batch_statistics.npz` contains:

- `sNNN_derivative`: one row per independent batch and nine columns for rates `rho × [0, 1/8, ..., 1]`. Each entry is the batch sum of the rank weight, density ratio, and directional score.
- `sNNN_gain`: the batch utility difference between the learned-rate and zero-transfer updated distributions.
- `sNNN_alignment`: the reference-state batch alignment with the reconstructed transfer direction.

Each batch contains 50 antithetic samples. Ranks and sample-dependent shaping are retained at the reference state. The statistics are inputs to the finite-sample confidence calculation. Each active state has 4,096 batches initially. The 16 states whose first-stage corrected path margin was nonpositive were extended to 16,384 batches. For these states, the first 4,096 rows retain the initial stage.

The per-bound error allocation is `0.05 / (60 × 11 × 2)`. It covers nine path nodes, one endpoint gain, and one reference alignment at both prespecified stages, giving at least 95% simultaneous coverage over the tested active subset. The analytic constants are `B = 7.10`, `c_w = 0.122`, and `rho_max = 0.5`.

## Statewise results

`path_margin_before_correction` equals the minimum node derivative lower bound minus the between-node curvature penalty. Subtracting `path_error_correction` gives `path_margin`. A positive corrected margin gives a path certificate and `path_gain_lower = rho × path_margin` at the learned rate.

`endpoint_lower_before_correction` is the direct endpoint-gain confidence bound. Subtracting `endpoint_error_correction` gives `endpoint_gain_lower`. Its positivity determines `endpoint_pass`.

`eq14_margin_lower` is the uniform Eq. (14) confidence screen in the active subset. The separate 1,500-state screen uses the mean of the 20 supplied alignment projections and recomputes the uniform curvature bound from `sigma_min`. This minimum is taken over the update region extending to `rho_max`.

Zero-rate states have zero diagnostic batches and blank bound fields. A lower bound of `-inf` denotes a failed finite-second-moment condition. All sampled states and outcomes are retained.
