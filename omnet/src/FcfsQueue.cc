// SPDX-License-Identifier: MIT
#include "FcfsQueue.h"
#include "Packet_m.h"

Define_Module(FcfsQueue);

void FcfsQueue::initialize()
{
    warmup = par("warmup").doubleValue();
    delay = RunningStats(warmup);
    interarrival = RunningInterStats(warmup);
    // These draws have no use. The simulator of the paper made them, and without them the same seed gives another sample path.
    for (int i = 0; i < 10000; i++)
        par("processingTime").doubleValue();
}

void FcfsQueue::startService(cMessage *msg)
{
    busy = true;
    cMessage *completion = new cMessage("service completion");
    completion->setContextPointer(msg);
    scheduleAt(simTime() + par("processingTime").doubleValue(), completion);
}

void FcfsQueue::handleMessage(cMessage *msg)
{
    beforeOccupancyChange();
    if (msg->isSelfMessage()) {
        cMessage *packet = (cMessage *) msg->getContextPointer();
        delay.update(simTime().dbl(), (simTime() - packet->getTimestamp()).dbl());
        packet->setSchedulingPriority(0);
        served(packet);
        delete packet;
        delete msg;
        busy = false;
        if (!buffer.empty()) {
            cMessage *next = buffer.top();
            buffer.pop();
            startService(next);
        }
        afterOccupancyChange(false);
        return;
    }
    SfcPacket *packet = check_and_cast<SfcPacket *>(msg);
    bool delegated = packet->getNumDelegations() > 0;
    packet->setTimestamp(simTime());
    interarrival.update(simTime().dbl());
    if (busy)
        buffer.push(packet);
    else
        startService(packet);
    afterOccupancyChange(delegated);
}

void FcfsQueue::finish()
{
    emit(registerSignal("pktInterarrivalCount"), (intval_t) interarrival.count());
    emit(registerSignal("pktMeanInterarrivalTime"), interarrival.mean());
    emit(registerSignal("pktQueueingDelayMean"), delay.mean());
}
