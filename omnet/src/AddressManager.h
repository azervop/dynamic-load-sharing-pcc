// SPDX-License-Identifier: MIT
#pragma once
#include <map>
#include "Switch.h"
#include "VnfTypes.h"

class AddressManager : public cSimpleModule
{
  public:
    int closestVnf(VnfType type, const Switch *from);     // fewest hops, then smallest address

  protected:
    void initialize() override;

  private:
    std::map<std::pair<int, const Switch *>, int> found;
};
