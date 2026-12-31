# The estimators and the pool simulator

All functions take one value per VNF, as lists or NumPy arrays: `gamma`, `mu`, `k`, `theta` ([meaning](../README.md#the-model)). The VNFs may all differ.

## Which method to use
| | What it does | Use it |
|---|---|---|
| `pcc` | Pool-Congestion Chain: describes the pool by fixed points at different levels of congestion, and by how often each level occurs | by default |
| `fixed_point` | treats the VNFs as independent | for large pools with much spare capacity, or if speed matters most |
| `refined_mean_field` | corrects the fixed point by a term of order 1 / (number of VNFs) | for comparison; small pools at moderate utilization, `Random`, `JSQ` and `PO2C`, `PO3C`, ... only |
| `idealsim.simulate` | simulates the model | to check an estimate, or where the PCC is less accurate |

**Accuracy in the paper** (mean delay of the pool, against OMNeT++, 15,399 pools): the median absolute error of the PCC is 0.5% and its 95th percentile 3.3%. The fixed point is nearly as accurate at a utilization of 0.5, but underestimates more and more as the utilization grows: the median error is -4.5% at 0.9 and -36% at 0.99.

**Where the PCC is less accurate:**
- `JIQ` near saturation with different service rates or skewed client traffic: it underestimates, by up to 40%. Use the simulator there.
- `JIQ` with at most 5 VNFs: it overestimates, by up to 9%.
- `JSQ` in large pools at a utilization of 0.95 or more, and `PO2C` where a few VNFs are overloaded together: it underestimates, by up to 13%.
- Small pools: it overestimates, by a few percent for 4 or 5 VNFs. With only 2 VNFs, a delegated packet has a single possible destination, and near saturation the estimate can be far too high (twice the simulated delay in one test). Use the simulator there.
- Service times that are far from exponential: no method here accounts for this, and the errors are large (tens of percent).

**Run time** per pool, on one core of a server: the PCC takes 0.01 s for 5 VNFs to 1 s for 320 at a utilization of 0.5, and 0.4 s to 12 s at 0.99. The fixed point is about 3 times as fast. The first call in a new installation also compiles the code, which takes about half a minute.

## The PCC
```python
import numpy as np
from estimators import DelayDistribution, fixed_point, pcc

pool = dict(gamma=[0.9, 0.5, 1.4, 0.4], mu=[1, 1, 2, 0.5], k=[0.5, 0.3, 0.5, 0.2], theta=[2, 3, 2, 1])
r = pcc(**pool, policy="JSQ")
if r["status"] == "ok":
    print("mean delay %.2f, packets in the pool %.2f" % (r["mean_delay"], r["mean_occupancy"]))
    for i, (delay, idle) in enumerate(zip(r["E_T"], r["P_idle"])):
        print("VNF %d: mean delay %.2f, idle %.0f%% of the time" % (i, delay, 100 * idle))
else:
    print("no estimate:", r["status"])
```

| Result | |
|---|---|
| `status` | see the next table |
| `mean_delay` | mean time that a packet spends in the pool, waiting and in service |
| `mean_occupancy` | mean number of packets in the pool |
| `E_n`, `E_T`, `P_idle` | per VNF: mean number of packets, mean delay of the packets it serves, probability that it is idle |
| `N`, `cap_ok` | queue length up to which the distributions are computed exactly; if `cap_ok` is `False`, the estimate still depends on it and should not be trusted |
| `levels`, `psi` | values of the level of congestion (mean number of packets) and their probabilities |
| `B`, `V` | service rate of the pool and covariance within the level, at these values |
| `fp` | the result of `fixed_point`, which is computed on the way |

Arguments other than the pool: `N`, `N_max` and `eps_N` set the rule that chooses `N` (start, largest value, tolerance). The defaults are those of the paper. If the fixed point is already known, `pcc(..., fp=result)` saves computing it again.

| `status` | Meaning |
|---|---|
| `"ok"` | there is an estimate |
| `"no fixed point"` | the pool is overloaded, or some of its VNFs are overloaded together. In the paper, one cell with this result was stable in the simulations, and it grew in longer ones |
| `"undecided"` | no fixed point was found up to `N_max`, or the tail ratio of a VNF is within 1e-5 of one, and it was not proved that there is none: the pool is at the edge of existence of the fixed point |
| `"not converged"` | the iteration limit was reached |
| `"no scaled fixed point"` | a step of the PCC failed. This did not happen on any pool of the paper |

An estimate does not prove that the pool is stable: in the paper, 82 cells with an estimate had a pool with growing queues in the simulations, 69 of them under `JIQ` and 13 under `PO2C` and `SED-PO2C`, where some of the VNFs can be overloaded together.

## Percentiles of the delay
`DelayDistribution` takes the result of `pcc`. It first computes more levels, so the first use takes longer than the PCC itself (about 4 times in total).
```python
D = DelayDistribution(r)                       # of the PCC; DelayDistribution(r, "FP") for the fixed point
print("median and 99th percentile:", D.quantile([0.5, 0.99]))
print("probability that a packet takes longer than 10:", D.survival(10))
```

## Delegated packets
`delegated_share(r)` is the share of the client packets that are delegated under the PCC, and `delegated_share(r, "FP")` under the fixed point. If the candidates are polled with a round trip of `T_r` seconds, add `T_r * delegated_share(r)` to the mean delay.

## The fixed point
```python
f = fixed_point(**pool, policy="JSQ")
print("fixed point: %.2f" % f["mean_delay"])
```
It returns `status`, `mean_delay`, `mean_occupancy`, `E_n`, `E_T`, `P_idle`, `N` and `cap_ok` as the PCC, and also `p` (distribution of every queue on 0 to `N`), `t` (ratio of its geometric tail beyond `N`), `beyond` (largest probability of more than `N` packets) and `iterations`.

Two related functions answer questions of stability without solving for the delay: `existence_test(gamma, mu, k, theta, policy)` decides whether a fixed point exists, and `has_saturated_cluster(gamma, mu, k, policy)` whether a group of VNFs could be overloaded together.

## The refined mean field
The refined mean field is the method of [Gast and Van Houdt (2017)](https://doi.org/10.1145/3154491), in the form for heterogeneous systems of [Allmeier and Gast (2022)](https://doi.org/10.1145/3508033). Their own tool, [rmf_tool](https://github.com/ngast/rmf_tool), covers the delegation model only for one candidate (`Random`), so their formulas are implemented here separately for more candidates. For one candidate, the mean delays of both agree to within a relative 1e-13.
```python
from estimators import refined_mean_field

m = refined_mean_field(**pool, policy="JSQ", cutoff=60)
print("refined mean field: %.2f, valid: %s" % (m["mean_delay"], m["valid"]))
```
Queues are cut at `cutoff` packets, which must be large enough for the utilization; time and memory grow quickly with the number of VNFs times the cutoff. Check `valid`: at high utilization, the correction often gives negative probabilities, and the estimate is then useless. `diagnostics` tells which check failed.

## The pool simulator
`idealsim` simulates the Markov chain of one pool in compiled code.
```python
from idealsim import simulate, summary

s = summary(simulate(**pool, policy="JSQ", steps=5 * 10**6, replications=8, seed=1))
print("simulated: %.3f +- %.3f, PCC: %.3f" % (s["mean_delay"], s["ci_delay"], r["mean_delay"]))
```
- `steps` is the number of transitions per replication. They cover a simulated time of `steps / (sum(gamma) + sum(mu))`. Before them, a tenth as many steps are simulated and discarded (`warmup`).
- `summary` returns the means over the replications, with the half-width of their 95% confidence interval: `mean_occupancy` and `ci`, `mean_delay` and `ci_delay`. Four times as many steps halve it. The closer the utilization is to 1, the more steps are needed: the number grows roughly as 1 / (1 - utilization)².
- It also returns, per VNF, `E_n`, `P_idle` and `delegated_rate`; and for the pool, the `distribution` of the number of packets and the `service_rate` given this number.
- `beyond_max_total` is the share of time with more than `max_total` packets (default 4,000), which are counted as `max_total`. If it is not 0, increase `max_total`.
- The simulator does not notice an unstable pool. If the mean keeps growing when `steps` is increased, the pool is unstable.
