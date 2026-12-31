// SPDX-License-Identifier: MIT
package sfcpools;

// Client traffic of one VNF of the first stage.
simple Source extends FcfsQueue
{
    parameters:
        @class(Source);
        volatile double sourcePacketInterarrival @unit(s) = default(1s);
        double sourcePacketInit @unit(s) = default(0s);      // packets are created from this time on
        double sourcePacketEnd @unit(s);                     // and until this time
        string sfcSequenceStr;                               // VNF types in the order of the SFC
}
