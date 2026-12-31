// SPDX-License-Identifier: MIT
#include "AddressManager.h"
#include "Packet_m.h"

class Source : public FcfsQueue
{
  protected:
    void initialize() override;
    void handleMessage(cMessage *msg) override;
    void finish() override {}

  private:
    std::vector<VnfType> sequence;
    AddressManager *addresses;
    Switch *manager;
    double end;
};

Define_Module(Source);

void Source::initialize()
{
    FcfsQueue::initialize();
    for (const std::string &type : cStringTokenizer(par("sfcSequenceStr")).asVector())
        sequence.push_back(VNF_TYPES.at(type));
    addresses = check_and_cast<AddressManager *>(getParentModule()->getSubmodule("addressManager"));
    manager = check_and_cast<Switch *>(gate("out_ports", 0)->getNextGate()->getOwnerModule());
    end = par("sourcePacketEnd").doubleValue();
    double start = par("sourcePacketInit").doubleValue();
    if (start <= end)
        scheduleAt(start, new cMessage("start"));
}

void Source::handleMessage(cMessage *msg)
{
    if (!msg->isName("start")) {
        SfcPacket *packet = new SfcPacket("packet");
        packet->setSinkAddress(check_and_cast<FcfsQueue *>(getParentModule()->getSubmodule("sink"))->address);
        packet->setRemainingTypesArraySize(sequence.size());
        for (size_t i = 0; i < sequence.size(); i++)
            packet->setRemainingTypes(i, sequence[i]);
        packet->setDstAddress(addresses->closestVnf(sequence[0], manager));
        send(packet, "out_ports", 0);
    }
    delete msg;
    if (simTime().dbl() < end)
        scheduleAt(simTime() + par("sourcePacketInterarrival").doubleValue(), new cMessage("next packet"));
}
