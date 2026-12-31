// SPDX-License-Identifier: MIT
#pragma once
#include <omnetpp.h>
#include <chrono>
#include <ctime>
#include <deque>
#include <map>
#include <string>
#include <vector>
#include "VnfTypes.h"

using namespace omnetpp;

class ChainStats : public cSimpleModule
{
  public:
    double getWarmup() const { return warmup; }
    void recordCompletion(VnfType type, double stageDelay, double chainDelay);     // chainDelay < 0: not the last stage
    void countMessages(int polls, int replies, int announcements);
    void push(int address, int occupancy) { pushed[address] = occupancy; }
    int pushedOccupancy(int address) const { auto it = pushed.find(address); return it == pushed.end() ? 0 : it->second; }
    void registerVnf(VnfType type, int address);
    void occupancyChanged(VnfType type, int address, int occupancy, bool delegatedArrival);
    double getAnnounceDelay() const { return announceDelay; }
    bool hasRegistry() const { return registry; }
    bool isListed(int owner, int address) const;       // as idle: in the registry, or in the list of the VNFM of VNF `owner`
    void chosenFromList(int owner, int address);       // marks the VNF as busy there
    void countChoice(int address, bool listed, bool anyIdle);
    void listedArrival(int address);                   // a packet sent to a VNF listed as idle, before it joins the queue

  protected:
    void initialize() override;
    void handleMessage(cMessage *msg) override;        // delivers one announcement
    void finish() override;

  private:
    struct Series {
        double sum = 0, sumSq = 0;
        long long count = 0;
        std::vector<double> batchSum;
        std::vector<long long> batchCount, hist;       // hist: underflow, the bins, overflow
    };
    struct VnfOccupancy {
        int address, x = 0;
        double last = 0, areaSAtLast = 0, areaXS = 0;
        std::vector<double> time;
        std::vector<long long> delegated;
    };
    struct StageOccupancy {
        int S = 0;
        double last = 0, areaS = 0, areaS2 = 0;
        std::map<int, int> index;
        std::vector<VnfOccupancy> vnfs;
    };
    struct Announcer {
        int stage, address, occupancy = 0, inFlight = 0;
        bool idle = true;                              // as announced last, or marked as busy by the registry
        long long version = 0;                         // number of announcements that arrived
    };
    struct AnnouncementCounts { long long changes = 0, toListed = 0, listedBusy = 0, random = 0, randomIdle = 0; };
    double announceDelay = 0;
    bool registry = true;
    std::vector<Announcer> announcers;
    std::map<int, int> announcerOf;                    // address -> index
    std::vector<std::vector<long long>> marks;         // without a registry: [owner][VNF] = version of the entry that the owner marked as busy
    std::deque<std::pair<int, bool>> inFlight;         // announcements on their way, in order, since their delay is constant
    std::vector<AnnouncementCounts> announcements;     // by stage
    long long deliveryErrors = 0;
    double warmup = 0, batchLength = 1, histLogMin = 0, histLogStep = 1;
    int numBatches = 100, histBins = 100, e2e = -1, control = -1, maxOccupancy = 2000;
    bool recordOccupancies = false;
    std::map<int, int> seriesOf;                       // VNF type -> index
    std::vector<std::string> names;                    // stage1 .. stageK, e2e, control
    std::vector<Series> series;
    std::vector<StageOccupancy> stages;
    std::map<int, int> pushed;
    long long msgProbes = 0, msgReplies = 0, msgBroadcasts = 0;
    std::clock_t cpuStart;
    std::chrono::steady_clock::time_point wallStart;

    void add(Series &s, double x);
    void record(const Series &s, const std::string &name);
    StageOccupancy *stageOf(VnfType type);
    void advance(StageOccupancy &stage, double t);
    void advance(StageOccupancy &stage, VnfOccupancy &vnf, double t);
    void announceChange(int address, int occupancy);
    void recordAnnouncements();
};
