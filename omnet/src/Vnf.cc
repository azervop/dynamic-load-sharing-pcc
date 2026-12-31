// SPDX-License-Identifier: MIT
#include "Vnf.h"
#include "Packet_m.h"

Define_Module(Vnf);

void Vnf::initialize(int stage)
{
    Switch::initialize(stage);
    if (stage == 0) {
        type = VNF_TYPES.at(par("vnfServiceType").stdstringValue());
        serviceRate = par("serviceRate").doubleValue();
        lastChange = warmup;
        addresses = check_and_cast<AddressManager *>(getParentModule()->getSubmodule("addressManager"));
        stats = check_and_cast<ChainStats *>(getParentModule()->getSubmodule("chainStats"));
    } else if (stage == 2) {
        stats->registerVnf(type, address);
    }
}

void Vnf::handleMessage(cMessage *msg)
{
    SfcPacket *packet = msg->isSelfMessage() ? nullptr : check_and_cast<SfcPacket *>(msg);
    if (packet != nullptr && packet->getToListed()) {
        stats->listedArrival(address);
        packet->setToListed(false);
    }
    Switch::handleMessage(msg);
}

void Vnf::served(cMessage *msg)
{
    SfcPacket *packet = check_and_cast<SfcPacket *>(msg)->dup();
    int remaining = packet->getRemainingTypesArraySize();
    double now = simTime().dbl();
    stats->recordCompletion(type, now - packet->getStageEntryTime(), remaining == 1 ? now - packet->getChainEntryTime() : -1);
    packet->setStageEntryTime(-1);
    if (remaining == 1) {
        packet->setDstAddress(packet->getSinkAddress());
        send(packet, "out_ports", 0);
        return;
    }
    for (int i = 1; i < remaining; i++)
        packet->setRemainingTypes(i - 1, packet->getRemainingTypes(i));
    packet->setRemainingTypesArraySize(remaining - 1);
    packet->setNumDelegations(0);
    packet->setDstAddress(addresses->closestVnf((VnfType) packet->getRemainingTypes(0), this));
    send(packet, "out_ports", portTo(packet->getDstAddress()));
}

void Vnf::beforeOccupancyChange()
{
    double t = simTime().dbl();
    if (t <= warmup)
        return;
    occupancyArea += occupancy() * (t - lastChange);
    if (threshold >= 0 && occupancy() >= threshold)
        timeAboveThreshold += t - lastChange;
    lastChange = t;
}

void Vnf::afterOccupancyChange(bool delegatedArrival)
{
    stats->occupancyChanged(type, address, occupancy(), delegatedArrival);
}

void Vnf::finish()
{
    beforeOccupancyChange();
    double T = simTime().dbl() - warmup;
    recordScalar("timeAvgQueue", T > 0 ? occupancyArea / T : NAN);
    recordScalar("probQueueAtLeastTheta", T > 0 && threshold >= 0 ? timeAboveThreshold / T : NAN);
    Switch::finish();
}
