// SPDX-License-Identifier: MIT

// A packet of the SFC. Entry times are -1 until they are set.
packet SfcPacket
{
    int dstAddress;                // address of the VNF (or sink) the packet is going to
    int sinkAddress;
    int remainingTypes[];          // types of the VNFs still to be visited, the next one first
    bool toDelegate = false;
    int numDelegations = 0;        // at the current stage
    bool toListed = false;         // delegated after the warm-up to a VNF listed as idle (announcements)
    double stageEntryTime = -1;    // first arrival at a VNFM of the current stage
    double chainEntryTime = -1;    // first arrival at a VNFM of the first stage
}
