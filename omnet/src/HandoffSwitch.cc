// SPDX-License-Identifier: MIT
#include <algorithm>
#include "Packet_m.h"
#include "Switch.h"

class HandoffSwitch : public Switch
{
  protected:
    void initialize(int stage) override;
    void handleMessage(cMessage *msg) override;
    std::vector<double> cumulative;      // cumulative weights, normalized
    std::vector<int> vnfAddress;         // address of the VNF behind out_ports[j]
};

Define_Module(HandoffSwitch);

void HandoffSwitch::initialize(int stage)
{
    Switch::initialize(stage);
    if (stage != 2)
        return;
    double total = 0;
    for (double w : cStringTokenizer(par("weights")).asDoubleVector()) {
        if (w < 0)
            error("negative weight");
        cumulative.push_back(total += w);
    }
    if ((int) cumulative.size() != gateSize("out_ports") || total <= 0)
        error("need one weight per out_ports gate and a positive sum");
    for (double &c : cumulative)
        c /= total;
    for (int j = 0; j < gateSize("out_ports"); j++) {
        cModule *manager = gate("out_ports", j)->getNextGate()->getOwnerModule();
        vnfAddress.push_back(((FcfsQueue *) manager->gate("out_ports", 0)->getNextGate()->getOwnerModule())->address);
    }
}

void HandoffSwitch::handleMessage(cMessage *msg)
{
    double u = uniform(0.0, 1.0);
    int j = std::upper_bound(cumulative.begin(), cumulative.end(), u) - cumulative.begin();
    j = std::min(j, (int) cumulative.size() - 1);
    check_and_cast<SfcPacket *>(msg)->setDstAddress(vnfAddress[j]);
    send(msg, "out_ports", j);
}
