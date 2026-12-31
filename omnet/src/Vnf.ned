// SPDX-License-Identifier: MIT
package sfcpools;

// A VNF. Completed packets go to the next stage, or to the sink after the last one.
// Recorded after the warm-up: time averages of the occupancy (timeAvgQueue) and of the event that it is at least the threshold
// (probQueueAtLeastTheta).
simple Vnf extends Switch
{
    parameters:
        @class(Vnf);
        string vnfServiceType;
        double serviceRate = default(1);      // mean service rate, read by SED only; the service times follow processingTime
}
