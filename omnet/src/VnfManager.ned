// SPDX-License-Identifier: MIT
package sfcpools;

// VNF Manager (VNFM) of one VNF. A client packet that finds the VNF at or above its threshold is kept with probability keepProbability and
// delegated otherwise, at most once per stage. The location policy chooses its destination among the other VNFs of the stage.
simple VnfManager extends Switch
{
    parameters:
        @class(VnfManager);
        bool delegating = default(false);
        int threshold = default(0);
        double keepProbability = default(1.0);
        string locationPolicy = default("Random");         // Random, JSQ, SED or JIQ
        int numCandidates = default(0);                    // d, drawn at random without replacement; 0: all other VNFs
        // How the VNFMs learn the occupancies (0s: they know the current values).
        // Polling: the candidates are asked at time t, answer with their occupancy at t + pollDelay / 2, and the packet leaves at t + pollDelay.
        double pollDelay @unit(s) = default(0s);
        // Push: every VNFM announces the occupancy of its VNF every pushPeriod, from a random phase; JSQ, SED and JIQ with all candidates.
        double pushPeriod @unit(s) = default(0s);
        string delegationGateName = default("deleg_ports$o");
    gates:
        inout deleg_ports[];
}
