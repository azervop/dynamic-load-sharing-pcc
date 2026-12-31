// SPDX-License-Identifier: MIT
#pragma once
#include <string>
#include <vector>
#include "FcfsQueue.h"

class Switch : public FcfsQueue
{
  public:
    int hopsTo(int dst) const { return (int) routes[dst].size(); }

  protected:
    void initialize(int stage) override;
    int numInitStages() const override { return 3; }
    void served(cMessage *msg) override;
    int portTo(int dst) const;                        // output port towards the node with address dst
    std::string routingGate;

  private:
    std::vector<int> neighbors;                       // address behind each routing port
    std::vector<std::vector<int>> routes;             // addresses from this node (included) to every node
    std::vector<std::vector<int>> shortestPaths() const;
};
