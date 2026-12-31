// SPDX-License-Identifier: MIT
#include <limits>
#include "Packet_m.h"
#include "Vnf.h"

class VnfManager : public Switch
{
  protected:
    void initialize(int stage) override;
    void handleMessage(cMessage *msg) override;
    void served(cMessage *msg) override;
    void finish() override;

  private:
    enum EventKind { POLL_READ = 1, POLL_SEND, PUSH, REGISTRY_READ, REGISTRY_SEND };
    struct Poll {                                    // or a query of the registry, without candidates
        SfcPacket *packet;
        std::vector<Vnf *> candidates;
        Vnf *chosen;
    };
    bool delegating;
    int threshold, numCandidates;
    double keepProbability, pollDelay, pushPeriod;
    std::string policy, delegationGate;
    Vnf *vnf = nullptr;                              // the managed VNF
    std::vector<Vnf *> others;                       // the other VNFs of the stage, by address
    ChainStats *stats = nullptr;
    long long clientPackets = 0, delegatedIn = 0, delegatedOut = 0;

    const std::vector<Vnf *> &otherVnfs();
    std::vector<Vnf *> drawCandidates(int d);
    double score(Vnf *candidate) const;
    Vnf *bestOf(const std::vector<Vnf *> &candidates);
    Vnf *chooseAnnounced(SfcPacket *packet);
    void delegate(SfcPacket *packet, Vnf *destination);
    void handleEvent(cMessage *msg);
};

Define_Module(VnfManager);

void VnfManager::initialize(int stage)
{
    Switch::initialize(stage);
    if (stage == 0) {
        delegating = par("delegating").boolValue();
        threshold = par("threshold").intValue();
        keepProbability = par("keepProbability").doubleValue();
        policy = par("locationPolicy").stdstringValue();
        numCandidates = par("numCandidates").intValue();
        pollDelay = par("pollDelay").doubleValue();
        pushPeriod = par("pushPeriod").doubleValue();
        delegationGate = par("delegationGateName").stdstringValue();
        stats = check_and_cast<ChainStats *>(getParentModule()->getSubmodule("chainStats"));
        if (policy != "Random" && policy != "JSQ" && policy != "SED" && policy != "JIQ")
            error("unknown location policy %s", policy.c_str());
        if (numCandidates < 0)
            error("numCandidates must not be negative");
        if (pollDelay > 0 && (pushPeriod > 0 || policy == "Random" || (policy == "JSQ" && numCandidates == 0)))
            error("polling needs SED, JIQ, or JSQ with numCandidates > 0, and no push");
        if (pushPeriod > 0 && (policy == "Random" || (policy == "JSQ" && numCandidates > 0)))
            error("push needs SED, JIQ, or JSQ with all other VNFs as candidates");
        if (delegating && stats->par("announceDelay").doubleValue() > 0 && (policy != "JIQ" || numCandidates > 0 || pollDelay > 0 || pushPeriod > 0))
            error("announcements need JIQ with all other VNFs as candidates, without polling and push");
    } else if (stage == 2) {
        vnf = check_and_cast<Vnf *>(gate(routingGate.c_str(), 0)->getNextGate()->getOwnerModule());
        vnf->threshold = threshold;
        if (pushPeriod > 0 && delegating)
            scheduleAt(simTime() + uniform(0.0, pushPeriod), new cMessage("push", PUSH));
    }
}

void VnfManager::handleMessage(cMessage *msg)
{
    if (msg->isSelfMessage()) {
        if (msg->getKind() != 0)
            handleEvent(msg);
        else
            Switch::handleMessage(msg);
        return;
    }
    SfcPacket *packet = check_and_cast<SfcPacket *>(msg);
    bool counted = simTime().dbl() >= stats->getWarmup();
    if (packet->getStageEntryTime() < 0) {
        packet->setStageEntryTime(simTime().dbl());
        if (packet->getChainEntryTime() < 0)
            packet->setChainEntryTime(simTime().dbl());
        clientPackets += counted;
    } else {
        delegatedIn += counted;
    }
    if (delegating && packet->getNumDelegations() == 0 && !otherVnfs().empty() && vnf->occupancy() >= threshold
            && uniform(0.0, 1.0) >= keepProbability) {
        packet->setToDelegate(true);
        packet->setSchedulingPriority(1);
    }
    Switch::handleMessage(msg);
}

void VnfManager::served(cMessage *msg)
{
    SfcPacket *packet = check_and_cast<SfcPacket *>(msg);
    if (!packet->getToDelegate()) {
        Switch::served(msg);
        return;
    }
    if (pollDelay > 0) {
        Poll *poll = new Poll{packet->dup(), drawCandidates(numCandidates), nullptr};
        stats->countMessages(poll->candidates.size(), 0, 0);
        cMessage *event = new cMessage("poll", POLL_READ);
        event->setContextPointer(poll);
        scheduleAt(simTime() + pollDelay / 2, event);
        return;
    }
    if (stats->getAnnounceDelay() > 0) {
        if (!stats->hasRegistry()) {
            SfcPacket *copy = packet->dup();
            delegate(copy, chooseAnnounced(copy));
            return;
        }
        cMessage *event = new cMessage("query", REGISTRY_READ);
        event->setContextPointer(new Poll{packet->dup(), {}, nullptr});
        scheduleAt(simTime() + stats->getAnnounceDelay() / 2, event);
        return;
    }
    Vnf *destination;
    if (policy == "Random")
        destination = others[intuniform(0, others.size() - 1)];
    else if (policy == "JSQ" && numCandidates == 0)
        destination = bestOf(others);
    else
        destination = bestOf(drawCandidates(numCandidates));
    delegate(packet->dup(), destination);
}

const std::vector<Vnf *> &VnfManager::otherVnfs()
{
    if (others.empty()) {
        cTopology topo;
        topo.extractByParameter("vnfServiceType");
        for (int i = 0; i < topo.getNumNodes(); i++) {
            Vnf *other = check_and_cast<Vnf *>(topo.getNode(i)->getModule());
            if (other->type == vnf->type && other != vnf)
                others.push_back(other);
        }
    }
    return others;
}

// d VNFs at random without replacement. With d = 0 the order of all other VNFs is random, which has no effect on the choice: SED and JIQ
// drew it in the simulations of the paper, and JSQ did not.
std::vector<Vnf *> VnfManager::drawCandidates(int d)
{
    std::vector<Vnf *> all = otherVnfs();
    const int n = all.size();
    d = d == 0 ? n : std::min(d, n);
    for (int i = 0; i < d; i++)
        std::swap(all[n - 1 - i], all[intuniform(0, n - 1 - i)]);
    return std::vector<Vnf *>(all.end() - d, all.end());
}

double VnfManager::score(Vnf *candidate) const
{
    int x = pushPeriod > 0 ? stats->pushedOccupancy(candidate->address) : candidate->occupancy();
    if (policy == "SED")
        return (x + 1) / candidate->serviceRate;
    if (policy == "JIQ")
        return x >= 1 ? 1 : 0;
    return x;
}

// Smallest score, ties broken uniformly at random.
Vnf *VnfManager::bestOf(const std::vector<Vnf *> &candidates)
{
    double best = std::numeric_limits<double>::infinity();
    std::vector<Vnf *> ties;
    for (Vnf *candidate : candidates) {
        double s = score(candidate);
        if (s < best * (1 - 1e-12)) {
            best = s;
            ties.clear();
            ties.push_back(candidate);
        } else if (s <= best * (1 + 1e-12)) {
            ties.push_back(candidate);
        }
    }
    return ties[intuniform(0, ties.size() - 1)];
}

// JIQ by the announcements: a VNF listed as idle, or any other VNF if none is listed.
Vnf *VnfManager::chooseAnnounced(SfcPacket *packet)
{
    std::vector<Vnf *> listed;
    bool anyIdle = false;
    for (Vnf *other : otherVnfs()) {
        if (stats->isListed(vnf->address, other->address))
            listed.push_back(other);
        anyIdle |= other->occupancy() == 0;
    }
    const std::vector<Vnf *> &from = listed.empty() ? others : listed;
    Vnf *chosen = from[intuniform(0, from.size() - 1)];
    if (!listed.empty())
        stats->chosenFromList(vnf->address, chosen->address);
    stats->countChoice(chosen->address, !listed.empty(), anyIdle);
    packet->setToListed(!listed.empty() && simTime().dbl() >= stats->getWarmup());
    return chosen;
}

void VnfManager::delegate(SfcPacket *packet, Vnf *destination)
{
    packet->setDstAddress(destination->address);
    packet->setToDelegate(false);
    packet->setNumDelegations(1);
    if (simTime().dbl() >= stats->getWarmup())
        delegatedOut++;
    send(packet, delegationGate.c_str(), 0);
}

void VnfManager::handleEvent(cMessage *msg)
{
    if (msg->getKind() == PUSH) {
        stats->push(vnf->address, vnf->occupancy());
        stats->countMessages(0, 0, otherVnfs().size());
        scheduleAt(simTime() + pushPeriod, msg);
        return;
    }
    Poll *poll = (Poll *) msg->getContextPointer();
    if (msg->getKind() == POLL_READ) {
        poll->chosen = bestOf(poll->candidates);
        stats->countMessages(0, poll->candidates.size(), 0);
        msg->setKind(POLL_SEND);
        scheduleAt(simTime() + pollDelay / 2, msg);
        return;
    }
    if (msg->getKind() == REGISTRY_READ) {
        poll->chosen = chooseAnnounced(poll->packet);
        msg->setKind(REGISTRY_SEND);
        scheduleAt(simTime() + stats->getAnnounceDelay() / 2, msg);
        return;
    }
    delegate(poll->packet, poll->chosen);
    delete poll;
    delete msg;
}

void VnfManager::finish()
{
    Switch::finish();
    recordScalar("freshArrivals", (double) clientPackets);
    recordScalar("delegatedIn", (double) delegatedIn);
    recordScalar("delegatedOut", (double) delegatedOut);
}
