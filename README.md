# Dynamic load sharing in server pools: the Pool-Congestion Chain

Code and data of the paper *Dynamic Distributed Load Sharing in Heterogeneous Server Pools: Performance Analysis and Application to Service Function Chains* (A. Zervopoulos, K. Oikonomou).

In a pool of virtual network functions (VNFs), a VNF whose queue has reached a threshold delegates packets to other VNFs, chosen by a location policy such as JSQ or the power of two choices. The estimators predict the mean delay of the pool, the mean delay of every VNF and the percentiles of the delay, for pools in which all VNFs differ, without simulation.

## The model
A pool is a set of VNFs of the same type. VNF *i* is one server with an unlimited first-come-first-served queue, and it is described by four numbers:

| | Paper | Meaning |
|---|---|---|
| `gamma` | $\gamma_i$ | rate of the client traffic of the VNF, in packets per unit of time (Poisson) |
| `mu` | $\mu_i$ | service rate, in packets per unit of time (exponential service times) |
| `theta` | $\theta_i$ | threshold: a client packet that finds fewer than `theta` packets at the VNF (the one in service included) always stays |
| `k` | $k_i$ | keep probability: at or above the threshold, the packet stays with probability `k`, otherwise it is delegated |

Any unit of time can be used, as long as it is the same everywhere; the delays have the same unit. Choose it so that the rates are not extremely small (a service rate of about 1 is best): some tolerances are absolute, and the PCC is inaccurate if all rates are of order 1e-12 or less. A delegated packet goes to another VNF of the pool and stays there. The *location policy* chooses this VNF: it draws *d* candidates among the other VNFs and takes the one with the smallest score.

| Policy | Candidates | Chooses |
|---|---|---|
| `Random` | 1 | any other VNF |
| `JSQ` | all others | the shortest queue |
| `SED` | all others | the shortest expected delay, (packets + 1) / service rate |
| `JIQ` | all others | an idle VNF, or any VNF if none is idle |
| `PO2C`, `SED-PO2C`, `JIQ-PO2C`, also `PO3C` and so on | 2 (3, ...) | as `JSQ`, `SED` and `JIQ`, among the candidates drawn |

Ties are broken at random. The utilization of the pool is the sum of `gamma` over the sum of `mu`, and it must be less than 1.

## Example
```python
from estimators import DelayDistribution, pcc

# four VNFs: client traffic, service rates, keep probabilities, thresholds
r = pcc(gamma=[0.9, 0.5, 1.4, 0.4], mu=[1, 1, 2, 0.5], k=[0.5, 0.3, 0.5, 0.2], theta=[2, 3, 2, 1], policy="PO2C")

print(r["status"])                                # "ok", or the reason why there is no estimate
print(r["mean_delay"])                            # mean delay of the pool
print(r["E_T"])                                   # mean delay of every VNF
print(DelayDistribution(r).quantile([0.5, 0.99])) # median and 99th percentile of the delay
```
The fixed point (`fixed_point`), the refined mean field (`refined_mean_field`) and a simulator of the same model (`idealsim`) are called in almost the same way: see [the estimators and the pool simulator](docs/estimators.md).

## Installation
```
conda env create -f environment.yml
conda activate dynamic-load-sharing-pcc
python -m unittest discover -s tests -t .
```
Run everything from the main folder. The first run takes longer, because Numba compiles the code. Only the simulations of whole service function chains need OMNeT++ 6.1.

## Figures and tables
```
python figures/make_all.py
```
builds every figure and table of the results from `data/` into `figures/out/`.

## Documentation
- [The estimators and the pool simulator](docs/estimators.md): inputs, results, what each status means, which method to use, accuracy
- [The OMNeT++ simulator](omnet/README.md): network, parameters, recorded values, simulating your own chain
- [How to reproduce the results](docs/reproduce.md): the steps from the raw output to the figures, and what can go wrong
- [The data](data/README.md): every file and column
- [From the paper to the code](docs/paper_map.md)

## Contents
| Folder | |
|---|---|
| `estimators/` | fixed point (FP), Pool-Congestion Chain (PCC), refined mean field (RMF), percentiles of the delay |
| `idealsim/` | simulator of the Markov chain of one pool |
| `omnet/` | OMNeT++ simulator of service function chains, and the generator of its configurations |
| `data/` | networks, reduced output of every simulation run, references, estimates, run times |
| `pipeline/` | from the simulator output to the data behind the figures |
| `figures/` | one script per figure, and the tables |
| `tests/` | unit tests, and the check of the numbers in the text of the paper |
| `docs/` | documentation |

## Licence and citation
Code: MIT (`LICENSE`). Data: CC BY 4.0 (`data/LICENSE`). Please cite the paper (`CITATION.cff`).

The refined mean field is the method of S. Allmeier and N. Gast, [*Mean Field and Refined Mean Field Approximations for Heterogeneous Systems: It Works!*](https://doi.org/10.1145/3508033), Proc. ACM Meas. Anal. Comput. Syst. 6(1), 2022. If you use it, please cite their paper; their own tool is [rmf_tool](https://github.com/ngast/rmf_tool).

The comparison on the dispatching designs uses the methods of [Lin and Raghavendra (1992)](https://doi.org/10.1109/icdcs.1992.235020) and [Abdul Jaleel, Doroudi and Gardner (2024)](https://doi.org/10.1007/s11134-024-09918-x), implemented in `pipeline/published_methods.py`.
