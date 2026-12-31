// SPDX-License-Identifier: MIT
#include "ChainStats.h"
#include <cmath>

Define_Module(ChainStats);

void ChainStats::initialize()
{
    warmup = par("warmup").doubleValue();
    numBatches = par("numBatches").intValue();
    batchLength = (par("simEnd").doubleValue() - warmup) / numBatches;
    if (!(batchLength > 0))
        error("simEnd must exceed warmup, and numBatches must be positive");
    histBins = par("histBins").intValue();
    histLogMin = std::log(par("histMin").doubleValue());
    histLogStep = (std::log(par("histMax").doubleValue()) - histLogMin) / histBins;
    std::vector<std::string> types = cStringTokenizer(par("stageTypes")).asVector();
    for (size_t i = 0; i < types.size(); i++) {
        seriesOf[VNF_TYPES.at(types[i])] = i;
        names.push_back("stage" + std::to_string(i + 1));
    }
    e2e = names.size();
    names.push_back("e2e");
    control = names.size();
    names.push_back("control");
    seriesOf[VNF_TYPES.at(par("controlType").stdstringValue())] = control;
    series.resize(names.size());
    for (Series &s : series) {
        s.batchSum.assign(numBatches, 0.0);
        s.batchCount.assign(numBatches, 0);
        s.hist.assign(histBins + 2, 0);
    }
    recordOccupancies = par("recordOccupancies").boolValue();
    maxOccupancy = par("maxOccupancy").intValue();
    if (recordOccupancies) {
        stages.resize(types.size());
        for (StageOccupancy &stage : stages)
            stage.last = warmup;
    }
    announceDelay = par("announceDelay").doubleValue();
    registry = par("announceRegistry").boolValue();
    announcements.resize(types.size());
    cpuStart = std::clock();
    wallStart = std::chrono::steady_clock::now();
}

void ChainStats::recordCompletion(VnfType type, double stageDelay, double chainDelay)
{
    Enter_Method_Silent();
    int i = seriesOf.at(type);
    add(series[i], stageDelay);
    if (chainDelay >= 0 && i != control)
        add(series[e2e], chainDelay);
}

void ChainStats::add(Series &s, double x)
{
    double t = simTime().dbl();
    if (t < warmup)
        return;
    s.sum += x;
    s.sumSq += x * x;
    s.count++;
    int b = (int) ((t - warmup) / batchLength);
    if (b < numBatches) {
        s.batchSum[b] += x;
        s.batchCount[b]++;
    }
    double k = x > 0 ? (std::log(x) - histLogMin) / histLogStep : -1;
    s.hist[k < 0 ? 0 : k >= histBins ? histBins + 1 : 1 + (int) k]++;
}

void ChainStats::countMessages(int polls, int replies, int announcements)
{
    if (simTime().dbl() < warmup)
        return;
    msgProbes += polls;
    msgReplies += replies;
    msgBroadcasts += announcements;
}

// ---- occupancies: every integral is advanced with the state before a change

ChainStats::StageOccupancy *ChainStats::stageOf(VnfType type)
{
    int i = seriesOf.at(type);
    return recordOccupancies && i != control ? &stages[i] : nullptr;
}

void ChainStats::registerVnf(VnfType type, int address)
{
    if (announceDelay > 0 && seriesOf.at(type) != control) {
        announcerOf[address] = announcers.size();
        Announcer a;                                   // starts idle and is listed as idle
        a.stage = seriesOf.at(type);
        a.address = address;
        announcers.push_back(a);
    }
    StageOccupancy *stage = stageOf(type);
    if (stage == nullptr)
        return;
    VnfOccupancy vnf;
    vnf.address = address;
    vnf.last = stage->last;
    vnf.time.assign(maxOccupancy + 1, 0.0);
    vnf.delegated.assign(maxOccupancy + 1, 0);
    stage->index[address] = stage->vnfs.size();
    stage->vnfs.push_back(vnf);
}

void ChainStats::advance(StageOccupancy &stage, double t)
{
    if (t <= stage.last)
        return;
    stage.areaS += stage.S * (t - stage.last);
    stage.areaS2 += (double) stage.S * stage.S * (t - stage.last);
    stage.last = t;
}

void ChainStats::advance(StageOccupancy &stage, VnfOccupancy &vnf, double t)
{
    advance(stage, t);
    if (stage.last <= vnf.last)
        return;
    vnf.time[std::min(vnf.x, maxOccupancy)] += stage.last - vnf.last;
    vnf.areaXS += vnf.x * (stage.areaS - vnf.areaSAtLast);
    vnf.last = stage.last;
    vnf.areaSAtLast = stage.areaS;
}

void ChainStats::occupancyChanged(VnfType type, int address, int occupancy, bool delegatedArrival)
{
    if (announceDelay > 0)
        announceChange(address, occupancy);
    StageOccupancy *stage = stageOf(type);
    if (stage == nullptr)
        return;
    VnfOccupancy &vnf = stage->vnfs[stage->index.at(address)];
    double now = simTime().dbl();
    advance(*stage, vnf, std::max(now, warmup));
    if (delegatedArrival && now >= warmup)
        vnf.delegated[std::min(vnf.x, maxOccupancy)]++;
    stage->S += occupancy - vnf.x;
    vnf.x = occupancy;
}

// ---- announcements of idle VNFs

void ChainStats::announceChange(int address, int occupancy)
{
    auto it = announcerOf.find(address);
    if (it == announcerOf.end())                       // the control queue
        return;
    Announcer &a = announcers[it->second];
    bool wasIdle = a.occupancy == 0, idle = occupancy == 0;
    a.occupancy = occupancy;
    if (wasIdle == idle)
        return;
    Enter_Method_Silent();
    a.inFlight++;
    inFlight.push_back({it->second, idle});
    if (simTime().dbl() >= warmup)
        announcements[a.stage].changes++;
    scheduleAt(simTime() + announceDelay / 2, new cMessage("announcement"));
}

void ChainStats::handleMessage(cMessage *msg)
{
    delete msg;
    Announcer &a = announcers[inFlight.front().first];
    a.idle = inFlight.front().second;
    inFlight.pop_front();
    a.version++;                                       // ends the marks of the VNFMs on the entry before
    if (--a.inFlight == 0 && a.idle != (a.occupancy == 0))
        deliveryErrors++;
}

bool ChainStats::isListed(int owner, int address) const
{
    int j = announcerOf.at(address);
    if (!announcers[j].idle)
        return false;
    if (registry || marks.empty())
        return true;
    const std::vector<long long> &m = marks[announcerOf.at(owner)];
    return m.empty() || m[j] != announcers[j].version;
}

void ChainStats::chosenFromList(int owner, int address)
{
    int j = announcerOf.at(address);
    if (registry) {
        announcers[j].idle = false;
        return;
    }
    marks.resize(announcers.size());
    std::vector<long long> &m = marks[announcerOf.at(owner)];
    if (m.empty())
        m.assign(announcers.size(), -1);
    m[j] = announcers[j].version;
}

void ChainStats::countChoice(int address, bool listed, bool anyIdle)
{
    if (simTime().dbl() < warmup)
        return;
    AnnouncementCounts &c = announcements[announcers[announcerOf.at(address)].stage];
    c.toListed += listed;
    c.random += !listed;
    c.randomIdle += !listed && anyIdle;
}

void ChainStats::listedArrival(int address)
{
    const Announcer &a = announcers[announcerOf.at(address)];
    announcements[a.stage].listedBusy += a.occupancy > 0;
}

void ChainStats::recordAnnouncements()
{
    long long lost = 0, stale = 0;                     // idle but not listed, listed but busy
    for (size_t o = 0; o < (registry ? 1 : announcers.size()); o++) {
        for (size_t j = 0; j < announcers.size(); j++) {
            if (!registry && (o == j || announcers[o].stage != announcers[j].stage))
                continue;
            bool listed = isListed(announcers[o].address, announcers[j].address), idle = announcers[j].occupancy == 0;
            lost += idle && !listed;
            stale += listed && !idle;
        }
    }
    recordScalar("ann:lostAtEnd", (double) lost);
    recordScalar("ann:staleAtEnd", (double) stale);
    recordScalar("ann:inFlightAtEnd", (double) inFlight.size());
    recordScalar("ann:deliveryErrors", (double) deliveryErrors);
    for (size_t i = 0; i < announcements.size(); i++) {
        const AnnouncementCounts &c = announcements[i];
        std::string prefix = "ann." + names[i];
        recordScalar((prefix + ":changes").c_str(), (double) c.changes);
        recordScalar((prefix + ":toListed").c_str(), (double) c.toListed);
        recordScalar((prefix + ":listedBusy").c_str(), (double) c.listedBusy);
        recordScalar((prefix + ":random").c_str(), (double) c.random);
        recordScalar((prefix + ":randomIdle").c_str(), (double) c.randomIdle);
    }
}

void ChainStats::record(const Series &s, const std::string &name)
{
    recordScalar((name + ":count").c_str(), (double) s.count);
    recordScalar((name + ":mean").c_str(), s.count ? s.sum / s.count : NAN);
    recordScalar((name + ":var").c_str(), s.count > 1 ? (s.sumSq - s.sum * s.sum / s.count) / (s.count - 1) : NAN);
    for (int b = 0; b < numBatches; b++) {
        recordScalar((name + ":batchMean" + std::to_string(b)).c_str(), s.batchCount[b] ? s.batchSum[b] / s.batchCount[b] : NAN);
        recordScalar((name + ":batchCount" + std::to_string(b)).c_str(), (double) s.batchCount[b]);
    }
    for (int h = 0; h < histBins + 2; h++)
        recordScalar((name + ":hist" + std::to_string(h)).c_str(), (double) s.hist[h]);
}

void ChainStats::finish()
{
    if (announceDelay > 0)
        recordAnnouncements();
    double end = std::max(simTime().dbl(), warmup);
    for (size_t i = 0; i < stages.size(); i++) {
        StageOccupancy &stage = stages[i];
        for (VnfOccupancy &vnf : stage.vnfs)
            advance(stage, vnf, end);
        std::string prefix = "occupancy." + names[i];
        recordScalar((prefix + ":T").c_str(), end - warmup);
        recordScalar((prefix + ":areaS").c_str(), stage.areaS);
        recordScalar((prefix + ":areaS2").c_str(), stage.areaS2);
        for (VnfOccupancy &vnf : stage.vnfs) {
            std::string name = prefix + ".vnf" + std::to_string(vnf.address);
            recordScalar((name + ":areaXS").c_str(), vnf.areaXS);
            for (int x = 0; x <= maxOccupancy; x++) {
                if (vnf.time[x] > 0)
                    recordScalar((name + ":time" + std::to_string(x)).c_str(), vnf.time[x]);
                if (vnf.delegated[x] > 0)
                    recordScalar((name + ":delegated" + std::to_string(x)).c_str(), (double) vnf.delegated[x]);
            }
        }
    }
    for (size_t i = 0; i < series.size(); i++)
        record(series[i], names[i]);
    recordScalar("histLogMin", histLogMin);
    recordScalar("histLogStep", histLogStep);
    recordScalar("batchLength", batchLength);
    recordScalar("warmup", warmup);
    recordScalar("msgProbes", (double) msgProbes);
    recordScalar("msgReplies", (double) msgReplies);
    recordScalar("msgBroadcasts", (double) msgBroadcasts);
    recordScalar("eventCount", (double) getSimulation()->getEventNumber());
    recordScalar("cpuSeconds", (double) (std::clock() - cpuStart) / CLOCKS_PER_SEC);
    recordScalar("wallSeconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count());
}
