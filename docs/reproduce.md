# Reproducing the results

Run the commands from the main folder. The times were measured on a laptop with 8 cores (Apple silicon).

The results are built in steps. Each step reads the files of the previous one from `data/`, and all of these files are included, so you can start at any step.

```
raw output of OMNeT++  --(extract_runs)-->  data/runs  --(build_references)-->  data/references --+
                                                                                                  +--> figures and tables
data/networks  --(compute_estimates)-->  data/estimates  ----------------------------------------+
```

| Step | Command | Time |
|---|---|---|
| 1. Figures and tables from the data | `python figures/make_all.py` | 30 s |
| Numbers in the text | `python tests/paper_numbers.py` | 5 s |
| 2. References from the single runs | `python pipeline/build_references.py` | 10 s |
| 3. Estimates from the network definitions, 100 random pools against the stored values | `python pipeline/compute_estimates.py --check 100` | 15 s |
| ... all pools (overwrites `data/estimates/`) | `python pipeline/compute_estimates.py --jobs 6` | hours |
| Tests of the assumptions in OMNeT++ | `python pipeline/check_assumptions.py` | 3 min |
| Departures of a pool, 6 random pools against the stored values | `python pipeline/check_departures.py --check 6` | 1 min |
| ... all pools | `python pipeline/check_departures.py --jobs 6` | 30 min |
| Numerical properties of the PCC, 600 pools | `python pipeline/check_pcc.py --jobs 4` | 1 min |
| ... calls that returned Fail, 100 random pools against the stored values | `python pipeline/check_pcc.py --fails 100` | 20 s |
| Published methods | `python pipeline/published_methods.py` | 1 min |
| 4. Simulator output | see the next section | one small cell: seconds; all cells: thousands of CPU hours |

Steps 2 and 3 and the lines after them overwrite files in `data/` with the same values, apart from rounding. `--check` writes nothing.

`tests/paper_numbers.py` ends with an error status if a number of the paper does not round to the value in the data. It lists such numbers.

## Figures and tables
Every script in `figures/` can also be run alone. The output is in `figures/out/`.

| Paper | Script | Data |
|---|---|---|
| Error by policy and utilization | `fig_accuracy_family.py` | references, estimates |
| Refined mean field | `fig_rmf.py` | references, estimates |
| Spare capacity and pool size | `fig_fp_spare.py` | references, estimates |
| Error per VNF | `fig_per_vnf.py` | runs, estimates (`vnfs.csv.gz`) |
| Percentiles | `fig_percentiles.py` | references, estimates |
| Polling, registry, push, service times | `fig_outside.py` | references, estimates |
| Run time | `fig_runtime.py` | timings |
| Tests of the assumptions | `fig_assumptions.py` | assumptions, references |
| Convergence of Algorithm 1 | `fig_fp_alpha.py` | estimates (`convergence.csv.gz`) |
| Dispatching designs | `fig_dispatch.py` | references, estimates, baselines |
| Worked example | `fig_slow_example.py` | none, computed directly |
| Tables: designs, stability, all errors, largest errors | `tables.py` | references, estimates, networks, runs |

The tables contain only the rows, as LaTeX. The worked example is TikZ code.

## Simulations
Build (OMNeT++ 6.1 on the path):
```
omnet/build.sh
```
Simulate one cell with two short runs. The shell of OMNeT++ can bring its own Python packages; run only the simulator in it, and the Python commands in the environment of this repository:
```
python omnet/make_configs.py --sfc mixed_Ewrandom_n10_K3 --policy PO2C --rho 0.9 --sim-time 4000 --warmup 1000 --replications 2 --out results/example
```
```
cd results/example
../../omnet/src/sfcpools -u Cmdenv -n ../../omnet/src:../../omnet/networks mixed_Ewrandom_n10_K3__PO2C__r900.ini \
    -c mixed_Ewrandom_n10_K3__PO2C__r900 --result-dir=raw
```
```
python pipeline/extract_runs.py results/example/raw --campaign example --out results/example
```
`python omnet/make_configs.py --campaign NAME` writes the configurations of a campaign of the paper (names in `data/runs/cells.csv.gz`). With the same configuration and run number, the simulator repeats the run of the paper ([details](../omnet/VERSIONS.md)).

## What is stored and cannot be recomputed here
- The run times (Fig. `runtime`) depend on the machine.
- `data/references/decisions.csv` and `stability_tests.csv`: outcomes of simulations of the CTMC, and of short tests and single runs in OMNeT++.
- Three tests of the assumptions on the Markov chain (`data/assumptions/*_ctmc.csv`, `received_rate_exact.csv`).
- `data/assumptions/slope.csv` and `close_to_saturation.csv`, and `data/timings/idealsim_precision.csv` and `percentiles.csv`.

## When something does not work
- **The first run is slow.** Numba compiles the code once per installation. The next runs are fast.
- **`ModuleNotFoundError: No module named 'estimators'`.** Run the command from the main folder of the repository.
- **`Error importing numpy` while working with OMNeT++.** The shell of OMNeT++ brings its own Python packages. Run only the simulator in it, and Python in the environment of this repository.
- **`Network ... not found` in OMNeT++.** Both `omnet/src` and `omnet/networks` must be given after `-n`, separated by a colon (a semicolon on Windows).
- **`no finished runs in ...` from `extract_runs.py`.** The names of the `.sca` files must be those given by the configurations of `make_configs.py`, and the runs must have reached their end.
- **`tests/paper_numbers.py` reports `DIFFERENT`.** The text of the paper and the data do not agree in the last digit printed, or the text is older than the data. It is not an error of the installation.
- **`compute_estimates.py --check` reports small differences.** Differences up to its limits come from rounding in other versions of the numerical libraries. It prints `DIFFERENT` if a limit is exceeded.

The repository was tested on macOS with the package versions in `environment.yml`.
