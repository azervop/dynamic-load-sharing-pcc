// SPDX-License-Identifier: MIT
#pragma once
#include "AddressManager.h"
#include "ChainStats.h"

class Vnf : public Switch
{
  public:
    VnfType type = NO_TYPE;
    double serviceRate = 1;
    int threshold = -1;                       // set by the VNFM

  protected:
    void initialize(int stage) override;
    void handleMessage(cMessage *msg) override;
    void served(cMessage *msg) override;
    void beforeOccupancyChange() override;
    void afterOccupancyChange(bool delegatedArrival) override;
    void finish() override;

  private:
    AddressManager *addresses = nullptr;
    ChainStats *stats = nullptr;
    double occupancyArea = 0, timeAboveThreshold = 0, lastChange = 0;
};
