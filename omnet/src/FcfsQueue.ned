// SPDX-License-Identifier: MIT
package sfcpools;

// Base of all network nodes: one server, an unlimited FCFS queue and the given service time.
simple FcfsQueue
{
    parameters:
        @signal[pktQueueingDelayMean](type=double);
        @statistic[pktQueueingDelayMean](record=vector);     // mean time in the node
        @signal[pktMeanInterarrivalTime](type=double);
        @statistic[pktMeanInterarrivalTime](record=vector);
        @signal[pktInterarrivalCount](type=long);
        @statistic[pktInterarrivalCount](record=vector);
        volatile double processingTime @unit(s) = default(1s);
        double warmup @unit(s) = default(0s);                // statistics start at this time
        int address = default(-1);                           // marks the node as addressable (see AddressManager)
    gates:
        inout ports[];
        input in_ports[];
        output out_ports[];
}
