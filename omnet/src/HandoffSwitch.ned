// SPDX-License-Identifier: MIT
package sfcpools;

// Weighted random handoff between two stages: each packet goes on at once, without queueing or processing time, to VNFM j of the next
// stage with probability weights[j] / sum(weights). out_ports[j] must lead to VNFM j.
simple HandoffSwitch extends Switch
{
    parameters:
        @class(HandoffSwitch);
        routingGateName = default("out_ports");
        string weights;                 // one nonnegative number per out_ports gate
}
