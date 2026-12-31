# Simulator versions

The simulations of the paper used earlier builds of this simulator, which differ in the policies, options and recorders they contain. For the same configuration and seed, the version in this repository gives the same values for every recorded statistic, except the run time. This was tested on 31 configurations: all location policies, both handoffs, 3 and 5 stages, polling, push, announcements with and without a registry, service times that are not exponential, and the occupancy recorders.

Two details are kept only for this reason: every node draws 10,000 unused service times when it is initialized, and SED and JIQ shuffle their candidates even if all other VNFs are candidates.

`make_configs.py --campaign NAME` writes the configurations of a campaign, with the parameter and policy names of this version.
