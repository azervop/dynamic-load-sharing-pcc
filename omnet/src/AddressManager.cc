// SPDX-License-Identifier: MIT
#include "AddressManager.h"

Define_Module(AddressManager);

void AddressManager::initialize()
{
    cTopology topo;
    topo.extractByParameter("address");
    for (int i = 0; i < topo.getNumNodes(); i++)
        ((FcfsQueue *) topo.getNode(i)->getModule())->address = i;
}

int AddressManager::closestVnf(VnfType type, const Switch *from)
{
    auto key = std::make_pair((int) type, from);
    auto it = found.find(key);
    if (it != found.end())
        return it->second;
    cTopology topo;
    topo.extractByParameter("vnfServiceType");
    int best = -1;
    for (int i = 0; i < topo.getNumNodes(); i++) {
        cModule *vnf = topo.getNode(i)->getModule();
        int a = ((FcfsQueue *) vnf)->address;
        if (VNF_TYPES.at(vnf->par("vnfServiceType").stdstringValue()) != type)
            continue;
        if (best < 0 || from->hopsTo(a) < from->hopsTo(best) || (from->hopsTo(a) == from->hopsTo(best) && a < best))
            best = a;
    }
    if (best < 0)
        error("no VNF of the requested type");
    return found[key] = best;
}
