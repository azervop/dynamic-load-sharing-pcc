# From the paper to the code

| Paper | Code |
|---|---|
| Location policies, pairs (d, f) | `estimators/policies.py` |
| CTMC of a pool | exact for small pools: `tests/exact.py`; simulated: `idealsim/simulator.py` |
| Received rates under independent VNFs (tie-breaking integral, Gauss-Legendre quadrature) | `estimators/received.py` |
| **Algorithm 1** (fixed point) | `estimators/fixed_point.py`: `fixed_point` |
| Delays by Little's Law | `solve_at_cap` in the same file |
| Condition for a saturated cluster | `estimators/existence.py`: `has_saturated_cluster` |
| Existence of the fixed point: theorem and test | `estimators/existence.py`: `existence_test` |
| Convergence rate alpha | `pipeline/compute_estimates.py`: `convergence_rate` |
| **Algorithm 2** (PCC) | `estimators/pcc.py`: `pcc`, `_pcc_at_cap` |
| **Algorithm S1**, ScaledFP | `ScaledFixedPoints.solve`; the scale: `_find_scale` |
| **Algorithm S1**, LevelDistribution | `_level_quantities` (service rate, covariances, recursion for H_i, correlation times) and `_level_distribution` (chi_i, V, rates, psi) |
| **Algorithm S2**, ExtendGrid | the loops "downward", "upward" and "refinement" in `_pcc_at_cap` |
| Distribution and percentiles of the delay | `estimators/delay.py` |
| Refined mean field | `estimators/refined_mean_field.py` |
| Worked example | `tests/test_estimators.py`: `test_worked_example`; `figures/fig_slow_example.py` |
| Simulated system, polling, push and announcements | `omnet/src/VnfManager.cc`, `omnet/src/Vnf.cc`, `omnet/src/ChainStats.cc` |
| Designs of the SFCs, service time distributions | `data/networks/`, `omnet/make_configs.py` |
| Simulation protocol, growing cells, references | `pipeline/build_references.py`, `data/README.md` |
| Numerical properties of the PCC, calls that return Fail (Supplementary Material, Section S4) | `pipeline/check_pcc.py`, `data/assumptions/scaled_fixed_points.csv`, `fails.csv.gz` |
| Departures of a pool (Supplementary Material, Section S4) | `pipeline/check_departures.py`, `data/assumptions/departures.csv` |
| Figures and tables of the results | `figures/fig_<label>.py`, `figures/tables.py` |
| Numbers in the text of the results | `tests/paper_numbers.py` |

## Where the code does more than the algorithms, or the same in another order
None of these changes a result beyond the stated size.
- **Start of Algorithm 1.** The paper starts from the empty pool; the code starts from every VNF with its client traffic alone, which needs fewer iterations, and increases the traffic in steps if that fails. The code stops when the distributions change by less than the tolerance, the paper also requires this of the tail ratios. On 421 test pools, Algorithm 1 as printed gives the same answer and the same cap, and mean delays within 0.007%.
- **No fixed point up to the largest cap.** The code returns the status "undecided" if the existence test has not excluded a fixed point, and also if a tail ratio is within 1e-5 of one, where the iteration cannot tell whether a fixed point exists. This occurs for no pool of the paper.
- **Scaled fixed point at the level of the fixed point.** It is solved again (tolerance 1e-5) rather than copied.
- **Rates of the level** smaller than 1e-12 are set to this value, which gives the limit described in the paper for pools in which both rates vanish.
- **Negligible terms.** Distributions are cut where they have fallen by a factor exp(-45), and, if every other VNF is a candidate, occupancies that at most one VNF exceeds with a probability above 1e-14 receive no delegated packets.
- **Identical VNFs** are computed once by the PCC if the score is the same for all candidates.
