// SPDX-License-Identifier: MIT
// VNF types: one per stage of the SFC, and one for the separate M/M/1 control queue.
#pragma once
#include <map>
#include <string>

enum VnfType { NO_TYPE, IDS, FIREWALL, ROUTER, NAT, STAGE5, CONTROL };

inline const std::map<std::string, VnfType> VNF_TYPES = {
    {"IDS", IDS}, {"FIREWALL", FIREWALL}, {"ROUTER", ROUTER}, {"NAT", NAT}, {"STAGE5", STAGE5}, {"CONTROL", CONTROL}};
