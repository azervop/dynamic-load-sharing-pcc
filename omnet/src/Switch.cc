// SPDX-License-Identifier: MIT
#include "Switch.h"
#include <algorithm>
#include "Packet_m.h"

Define_Module(Switch);

void Switch::initialize(int stage)
{
    if (stage == 0) {
        FcfsQueue::initialize();
        routingGate = par("routingGateName").stdstringValue();
    } else if (stage == 1) {                          // the addresses are assigned in stage 0
        for (int i = 0; i < gateSize(routingGate.c_str()); i++)
            neighbors.push_back(((FcfsQueue *) gate(routingGate.c_str(), i)->getNextGate()->getOwnerModule())->address);
    } else if (stage == 2) {
        routes = shortestPaths();
    }
}

void Switch::served(cMessage *msg)
{
    SfcPacket *packet = check_and_cast<SfcPacket *>(msg);
    send(packet->dup(), routingGate.c_str(), portTo(packet->getDstAddress()));
}

int Switch::portTo(int dst) const
{
    const std::vector<int> &route = routes.at(dst);
    auto port = std::find(neighbors.begin(), neighbors.end(), route[route.size() > 1 ? 1 : 0]);
    if (port == neighbors.end())
        throw cRuntimeError(this, "no route from %d to %d", address, dst);
    return port - neighbors.begin();
}

// Dijkstra's algorithm with the link delays as weights.
std::vector<std::vector<int>> Switch::shortestPaths() const
{
    cTopology topo;
    topo.extractByParameter("address");
    const int n = topo.getNumNodes();
    std::vector<std::vector<float>> weight(n, std::vector<float>(n, 0));
    for (int i = 0; i < n; i++) {
        FcfsQueue *node = (FcfsQueue *) topo.getNode(i)->getModule();
        for (cModule::GateIterator it(node); !it.end(); it++) {
            cGate *g = *it;
            if (g->getType() == cGate::INPUT || g->getNextGate() == nullptr)
                continue;
            cDelayChannel *link = dynamic_cast<cDelayChannel *>(g->getChannel());
            weight[node->address][((FcfsQueue *) g->getNextGate()->getOwnerModule())->address] = link ? (float) link->getDelay().dbl() : 1;
        }
    }
    const float infinite = (float) INT32_MAX;
    std::vector<float> dist(n, infinite);
    std::vector<int> previous(n, -1);
    std::vector<bool> done(n, false);
    dist[address] = 0;
    while (true) {
        int u = -1;
        for (int i = 0; i < n; i++)
            if (!done[i] && dist[i] < (u < 0 ? infinite : dist[u]))
                u = i;
        if (u < 0)
            break;
        done[u] = true;
        for (int v = 0; v < n; v++)
            if (weight[u][v] != 0 && dist[u] + weight[u][v] < dist[v]) {
                dist[v] = dist[u] + weight[u][v];
                previous[v] = u;
            }
    }
    std::vector<std::vector<int>> routes(n);
    for (int i = 0; i < n; i++) {
        for (int v = i; v != -1; v = previous[v])
            routes[i].push_back(v);
        std::reverse(routes[i].begin(), routes[i].end());
    }
    return routes;
}
