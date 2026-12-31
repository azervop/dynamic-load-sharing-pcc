// SPDX-License-Identifier: MIT
package sfcpools;

// Delays of the stages, of the whole SFC ("e2e") and of the M/M/1 control queue, over packets that complete after the warm-up: mean,
// variance, means of consecutive batches, and a histogram with logarithmic bins. Also the messages of polling and push, the announcements of idle
// VNFs, and the run time.
simple ChainStats
{
    parameters:
        double warmup @unit(s) = default(0s);
        double simEnd @unit(s);                 // = sim-time-limit; sets the length of the batches
        int numBatches = default(100);
        double histMin = default(0.001);
        double histMax = default(100000);
        int histBins = default(100);
        string stageTypes;                      // VNF types in the order of the stages
        string controlType = default("CONTROL");
        // Occupancies after the warm-up. Per stage: time integrals of S and S^2 (S = total occupancy of the stage). Per VNF: time integral
        // of its occupancy times S, time spent at every occupancy, and delegated packets received at every occupancy (up to maxOccupancy).
        bool recordOccupancies = default(false);
        int maxOccupancy = default(2000);
        // Announcements (JIQ with all other VNFs as candidates): every VNF announces when it becomes idle or busy, and the announcement arrives
        // announceDelay / 2 later; 0s: the VNFMs know the current values. With a registry (one per stage), the VNFM asks at time t, the registry
        // chooses at t + announceDelay / 2 a VNF that it lists as idle and marks it as busy, and the packet leaves at t + announceDelay. Without,
        // every VNFM keeps its own list, chooses from it at time t, marks the VNF as busy in this list only, and sends the packet at once.
        double announceDelay @unit(s) = default(0s);
        bool announceRegistry = default(true);
}
