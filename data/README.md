# Data

Licence: CC BY 4.0 (`LICENSE`). Times are in seconds. The service rates of every pool sum to the number of VNFs of the first pool of its SFC.

**Terms.** An *SFC* is a chain of pools (stages). A *cell* is an SFC, a location policy, a utilization `rho` and, for some cells, a `mechanism`. A *pool* is one stage of a cell; `stage` and `vnf` count from 0, `n` is the number of VNFs.

**Names of the SFCs:** `<design>_<structure><handoff>_n<VNFs>_K<stages>`, for example `mixed_Ewrandom_n10_K3`. Structure `E`: pools of equal size; `C`: decreasing sizes; `X`: the second pool is twice as large. Handoff: `wrandom` (weighted random), `random` (uniform), `lone` (all packets enter the next pool at one VNF). The designs are described in Table `designs` (`figures/tables.py`).

**Mechanisms:** empty (the model), `poll_r<round trip>`, `push_T<period>`, `annA_r<round trip>` and `annB_r<round trip>` (JIQ with announcements of idle VNFs, with and without a registry), `scv<100 x SCV of the service times>`.

## networks/
`vnfs.csv.gz`, one row per VNF: service rate `mu`, relative load `load` (the client traffic is `rho * load * mu`), keep probability `k`, threshold `theta`, and `lone` (1 if the stage hands all packets to one VNF of the next stage).

## runs/
Reduced output of every OMNeT++ run (`pipeline/extract_runs.py`), per campaign.
- `cells.csv.gz`: the simulated configurations, with run length, warm-up and number of runs. Input of `omnet/make_configs.py`. The campaigns `n1b`, `n2` and `n3` repeat configurations of the others, with more or longer runs, and are not listed.
- `*_runs.csv.gz`, one row per run. For every stage, the SFC (`e2e`) and the M/M/1 control queue (`control`): `_mean` delay, number of `_packets`, and mean delay in the `_first_half` and `_second_half` of the observed time (means of 50 batch means). `warmup`, `observed_time` (after the warm-up), `polls`, `replies`, `announcements` (messages), `events`, `cpu_seconds`.
- `*_delays.npz`: histograms of the delays. `counts[first[i] + s]` belongs to run `i` (row of `*_runs.csv.gz`) and series `s` (stages, e2e, control). Entry 0 counts delays below `exp(log_min)`, entry `b` the bin from `exp(log_min + (b - 1) log_step)` to `exp(log_min + b log_step)`, the last entry those above.
- `*_vnfs.npz`: entries `first[i]` to `first[i + 1]` are the VNFs of run `i`, by stage and VNF: time-average `occupancy`, and packets counted at the VNFM: `client`, `delegated_in`, `delegated_out`.
- `*_occupancies.npz` (campaigns `n1` and `n1b`): per run and stage (from 1), the time `T` and the integrals `area_S`, `area_S2` of the total occupancy and its square; per run, stage, VNF and occupancy `x`, the `time` spent there and the `delegated` packets received there.

## references/
- `pools.csv.gz`, `sfcs.csv.gz` (`pipeline/build_references.py`): mean `delay` over the `runs`, percentiles `p50` to `p99.9`, and the half-widths `_ci` of their 95% confidence intervals. `delegated_share`: delegated over client packets. `growing`: number of growing runs. `status`: `reference` if the pool is used in the comparisons, otherwise the reason why not (explained in the script). Pools with a `mechanism` are used only if the pools of the same cell without it are references too.
- `decisions.csv`: outcomes of longer simulations of the CTMC (`growing`, `steady` or `unsettled`). They are inputs, not computed here, and only remove cells: a stable cell that grows there, or a growing cell that does not, is `left out (CTMC)`.
- `stability_tests.csv`: used in Table `stability` only: cells that were not simulated in full, because a pool grew in a short test in OMNeT++, in a simulation of the CTMC (`growing (CTMC)`) or in a single run of OMNeT++ (`growing (one run)`). For one of them (`mixed_Ewrandom_n10_K5`, JIQ, utilization 0.9), longer simulations of the CTMC did not confirm the growth.

## estimates/
Computed by `pipeline/compute_estimates.py`.
- `pools.csv.gz`: `status` of the fixed point, `saturated_cluster` (n/a for JIQ and d = 1), and for FP and PCC the mean `_delay`, the cap `_N`, `_cap_ok` (false if the result depends on the cap), the iterations of Algorithm 1 (`fp_iterations`) and the percentiles of the delay (references only). RMF: `rmf_delay`, `rmf_valid`, `rmf_cutoff`.
- `vnfs.csv.gz`: mean occupancy `_E_n` and mean delay `_E_T` of every VNF, with 7 digits.
- `delegated_shares.csv.gz`: share of the client packets that are delegated, `pcc_` and `fp_`, for the pools simulated with polling and for JIQ with a registry.
- `convergence.csv.gz`: asymptotic convergence rate `alpha` of Algorithm 1.

## assumptions/
Tests of (A1) and (A3), errors in percent, and of the departures of a pool.
- `departures.csv` (`pipeline/check_departures.py`): departures of a pool with Poisson client traffic, compared with a Poisson process (value in parentheses): `scv` of the times between departures (1), `lag1`, the correlation of two consecutive times (0), and `idc10` and `idc100`, the variance of the number of departures in a window of 10 and 100 mean times, divided by its mean (1). `_ci`: half-width of the 95% confidence interval.
- `omnet.csv` (`pipeline/check_assumptions.py`): `misplaced_packets` (Omega in %, scaled fixed points at steps of 2% of the level; every level solved changes it by at most 0.3 points), measured variance `var_S` of the total occupancy, and its error with chi_i by (A3) (`var_error`) and with chi_i = 0 (`var_error_chi0`).
- `received_rate_exact.csv`, `variance_ctmc.csv`, `covariance_ctmc.csv`: the same kind of tests on solutions and simulations of the CTMC. The last two have one row per combination of pool, location policy and utilization, and `mean_error_other_rates` is the error of the mean with the second pair of rates of (A2). Left out: six combinations without a fixed point, one that grows and one with a half-width of 11%. Stored results; the scripts behind them are not part of this repository.

- `scaled_fixed_points.csv`, `fails.csv.gz` (`pipeline/check_pcc.py`): numerical properties of the PCC on 600 references, 120 per location policy, and the calls of ScaledFP that returned Fail on every reference, at the final cap. The columns are explained in the script.
- `slope.csv`: `change` (%) of the mean delay if the slope of the service rate is computed exactly instead of by finite differences, on 40 references per location policy. Stored results; the script is not part of this repository.
- `close_to_saturation.csv`: pools of identical VNFs (service rate 1, client traffic `rho`, k = 0) up to a utilization of 0.995. Mean total `occupancy` in simulations with `idealsim`, half-width of its 95% confidence interval in percent, cap `N`, and the estimates of PCC and FP. SED equals JSQ here, and PO2C equals JSQ for three VNFs.

## baselines/
Mean delay of the pools of the dispatching designs by two published methods, computed by `pipeline/published_methods.py`.
- `lin_raghavendra_1992.csv`: method of [Lin and Raghavendra (1992)](https://doi.org/10.1109/icdcs.1992.235020) for `JSQ` with equal service rates.
- `abdul_jaleel_2024.csv`: method of [Abdul Jaleel, Doroudi and Gardner (2024)](https://doi.org/10.1007/s11134-024-09918-x) for `PO2C`, with every VNF as its own class.

## timings/
Stored measurements, one thread of an Intel Xeon E5-2630 v3. They cannot be reproduced exactly on another machine.
- `pools.csv`: seconds per pool of FP, PCC, RMF (pools with up to 20 VNFs), idealsim (scaled to a half-width of 1%; `idealsim_reached` is false if it missed the precision of OMNeT++) and OMNeT++ (event loop of all runs over the number of pools).

- `percentiles.csv`: seconds for the mean delay by the PCC, and for the mean delay and the percentiles, on 40 references per location policy (Apple silicon, one thread; compare only the two columns).
- `idealsim_precision.csv`: simulations with `idealsim` of the length that the scaling of its run times gives for a required half-width (%), and their `error` (%) from the reference. `steps` is per replication (8 replications).

## raw_sample/
Complete output files (`.sca`) of three cells with 10 runs each, as written by the simulator except for the result folder. They show the original format, and `pipeline/extract_runs.py` can be run on them.
