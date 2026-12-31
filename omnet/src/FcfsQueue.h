// SPDX-License-Identifier: MIT
#pragma once
#include <omnetpp.h>
#include <queue>
#include <vector>
#include "RunningStats.h"

using namespace omnetpp;

class FcfsQueue : public cSimpleModule
{
  public:
    int address = -1;
    int occupancy() const { return (int) buffer.size() + (int) busy; }

  protected:
    void initialize() override;
    void handleMessage(cMessage *msg) override;
    void finish() override;
    virtual void served(cMessage *msg) {}                      // service completed; the message is deleted afterwards
    virtual void beforeOccupancyChange() {}
    virtual void afterOccupancyChange(bool delegatedArrival) {}
    double warmup = 0;

  private:
    // by priority (VNFMs handle packets to be delegated first), then by arrival time
    struct Later {
        bool operator()(const cMessage *a, const cMessage *b) const
        {
            if (a->getSchedulingPriority() != b->getSchedulingPriority())
                return a->getSchedulingPriority() < b->getSchedulingPriority();
            return a->getArrivalTime() > b->getArrivalTime();
        }
    };
    std::priority_queue<cMessage *, std::vector<cMessage *>, Later> buffer;
    bool busy = false;
    RunningStats delay;
    RunningInterStats interarrival;
    void startService(cMessage *msg);
};
