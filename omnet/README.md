# The OMNeT++ simulator

Packet-level simulation of service function chains (SFCs): several pools in a row, with the managers of the VNFs and the links between them. The estimators do not need it; it gives the measured delays with which they are compared. To simulate a single pool, `idealsim` is much faster ([description](../docs/estimators.md#the-pool-simulator)).

## Network
```
Source 0 --> VNFM 0 --> VNF 0 --+                  +--> VNFM 0 --> VNF 0 --> ...
Source 1 --> VNFM 1 --> VNF 1 --+--> handoff ------+--> VNFM 1 --> VNF 1 --> ...  --> sink
Source 2 --> VNFM 2 --> VNF 2 --+                  +--> VNFM 2 --> VNF 2 --> ...
                |  delegation  |
                +-- switch ----+
```
- Every VNF has its own manager (VNFM), which decides whether a packet stays or is delegated, and to which VNF of the pool. Delegated packets travel through a switch to the VNFM of their new VNF.
- Between two pools, the *handoff* is `weighted` (each packet goes to a VNF at random, with given weights) or `lone` (all packets go to VNF 0).
- `PoolChain3` and `PoolChain5` (`networks/PoolChain.ned`) have 3 and 5 pools. The pools may differ in size.
- A separate M/M/1 queue (`control...`) runs along. Its exact mean delay is known, so it shows whether the run and the warm-up are long enough.

| File in `src/` | |
|---|---|
| `FcfsQueue` | base of all nodes: one server and a queue |
| `Switch`, `HandoffSwitch` | routing, and the handoff between pools |
| `VnfManager` | thresholds, location policies, polling, push and announcements |
| `Vnf` | a VNF; sends finished packets to the next pool |
| `Source`, `Sink`, `AddressManager` | client traffic, end of the chain, addresses |
| `ChainStats` | statistics of the delays and, if wanted, of the occupancies; lists of idle VNFs |

## Build
Needs OMNeT++ 6.1 on the path:
```
omnet/build.sh
```
The program is `omnet/src/sfcpools`.

## Configurations
`make_configs.py` writes the configuration files; nothing needs to be written by hand. One cell of the paper:
```
python omnet/make_configs.py --sfc mixed_Ewrandom_n10_K3 --policy PO2C --rho 0.9 --sim-time 4000 --warmup 1000 --replications 2 --out results/example
```
All cells of a campaign (names in `data/runs/cells.csv.gz`): `python omnet/make_configs.py --campaign paper_h_20261111`. [How to run a configuration and read its output](../docs/reproduce.md#simulations).

| Option | |
|---|---|
| `--rho` | utilization: the client traffic of every VNF is `rho * load * mu` |
| `--sim-time`, `--warmup` | simulated seconds, warm-up included, and how many of them are discarded |
| `--replications` | number of runs with different seeds |
| `--mechanism` | one of the variants in the next table |
| `--vnfs` | file with other VNFs (see "Your own chain") |

| Mechanism | |
|---|---|
| (none) | a manager always knows the current occupancies |
| `poll_r0.5` | it asks the candidates, which answer after 0.25 s, and the packet leaves after 0.5 s. Not for `JSQ` with all candidates, or `Random` |
| `push_T1` | every VNF announces its occupancy every 1 s, and the managers use the last announcement. Only if all other VNFs are candidates |
| `annA_r0.5` | only for `JIQ`: every VNF announces to a registry when it becomes idle or busy, which takes 0.25 s. A manager asks the registry, which chooses a VNF listed as idle and marks it as busy, and the packet leaves after 0.5 s |
| `annB_r0.5` | the same without a registry: every manager keeps its own list of idle VNFs, chooses from it and sends the packet at once |
| `scv25`, `scv400` | service times with a squared coefficient of variation of 0.25 (Erlang) or 4 (hyperexponential), with the same mean |
| `occupancies` | also records the time that every VNF spends at every occupancy |

## Your own chain
Write a file with one row per VNF. The columns are those of `data/networks/vnfs.csv.gz`:
```
sfc,stage,vnf,mu,load,k,theta,lone
mine_Ewrandom_n3_K3,0,0,1.2,1,0.5,2,0
mine_Ewrandom_n3_K3,0,1,1,1,0.5,2,0
mine_Ewrandom_n3_K3,0,2,0.8,1,0.5,2,0
mine_Ewrandom_n3_K3,1,0,1,1,0.5,3,0
mine_Ewrandom_n3_K3,1,1,1,1,0.5,3,0
mine_Ewrandom_n3_K3,1,2,1,1,0.5,3,0
mine_Ewrandom_n3_K3,2,0,1.5,1,0.3,2,0
mine_Ewrandom_n3_K3,2,1,0.9,1,0.3,2,0
mine_Ewrandom_n3_K3,2,2,0.6,1,0.3,2,0
```
Then:
```
python omnet/make_configs.py --vnfs my_chain.csv --sfc mine_Ewrandom_n3_K3 --policy JSQ --rho 0.8 --sim-time 20000 --warmup 2000 --out results/mine
```
- The chain needs 3 or 5 stages, and its name must end in `_K3` or `_K5`.
- `load` sets the client traffic of the VNFs of the first stage. In later stages, the packets are split in proportion to `load * mu`.
- All stages receive the same number of packets per second, so the sum of `load * mu` should be the same in every stage. `rho` is the utilization of the pools if this sum also equals the sum of `mu`, as here.
- `lone = 1` in a stage sends all its packets to VNF 0 of the next stage.

## What is recorded
Every run writes a `.sca` file. `pipeline/extract_runs.py` reduces it to the tables described in `data/README.md`. The main values:

| Module | Name | |
|---|---|---|
| `chainStats` | `stage1:mean`, `stage1:count`, ... | mean delay and number of packets per pool, after the warm-up |
| | `e2e:...`, `control:...` | the same for the whole chain and for the M/M/1 queue |
| | `stage1:batchMean0` to `99` | means over 100 equal parts of the run; a steady increase is a sign of growing queues |
| | `stage1:hist0` to `101` | histogram of the delays, with logarithmic bins |
| | `ann.stage1:toListed`, `:listedBusy`, `:random` | with announcements: packets sent to a VNF listed as idle, those of them that found it busy, and packets sent to a random VNF because none was listed |
| `vnf1[0]` | `timeAvgQueue` | mean number of packets at VNF 0 of pool 1 |
| `vnfManager1[0]` | `freshArrivals`, `delegatedIn`, `delegatedOut` | packets that arrived at this VNF, and that were delegated to it and away from it |

Stages count from 1 in the names of the simulator, and from 0 in the data tables.

The relation to the simulator versions used for the paper is described in [VERSIONS.md](VERSIONS.md).
