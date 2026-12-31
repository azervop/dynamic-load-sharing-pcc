// SPDX-License-Identifier: MIT
package sfcpools.networks;

import sfcpools.*;

// SFCs of 3 and 5 stages. Stage s has ns VNFs, each with its VNFM; the VNFMs of a stage exchange delegated packets through delegSwitch<s>.
// Handoff between stages: "weighted" (HandoffSwitch, random with given weights) or "lone" (every VNF sends to VNFM 0 of the next stage).
// A separate M/M/1 queue (controlSource, controlManager, controlVnf) has a known mean delay and checks the run length and warm-up.

network PoolChain3
{
    parameters:
        int n1;
        int n2;
        int n3;
        string handoff1 = default("weighted");   // "weighted" (HandoffSwitch) or "lone" (every VNF to VNFM 0)
        string handoff2 = default("weighted");   // "weighted" (HandoffSwitch) or "lone" (every VNF to VNFM 0)
        bool control = default(true);
        volatile double cdelay @unit(s) = default(0.0001s);
        volatile double ivnf_cdelay @unit(s) = default(0.0001s);
        chainStats.stageTypes = default("IDS FIREWALL ROUTER");
    submodules:
        addressManager: AddressManager;
        chainStats: ChainStats;
        source[n1]: Source { }
        delegSwitch1: Switch;
        vnfManager1[n1]: VnfManager { routingGateName = "out_ports"; }
        vnf1[n1]: Vnf { vnfServiceType = "IDS"; routingGateName = "out_ports"; }
        handoffSwitch1: HandoffSwitch if handoff1 == "weighted";
        delegSwitch2: Switch;
        vnfManager2[n2]: VnfManager { routingGateName = "out_ports"; }
        vnf2[n2]: Vnf { vnfServiceType = "FIREWALL"; routingGateName = "out_ports"; }
        handoffSwitch2: HandoffSwitch if handoff2 == "weighted";
        delegSwitch3: Switch;
        vnfManager3[n3]: VnfManager { routingGateName = "out_ports"; }
        vnf3[n3]: Vnf { vnfServiceType = "ROUTER"; routingGateName = "out_ports"; }
        sink: Sink;
        controlSource: Source if control { sfcSequenceStr = "CONTROL"; }
        controlManager: VnfManager if control { routingGateName = "out_ports"; delegating = false; }
        controlVnf: Vnf if control { vnfServiceType = "CONTROL"; routingGateName = "out_ports"; }
    connections:
        for i=0..n1-1 {
            source[i].out_ports++ --> {delay=parent.cdelay;} --> vnfManager1[i].in_ports++;
        }
        for i=0..n1-1 {
            delegSwitch1.ports++ <--> {delay=parent.cdelay;} <--> vnfManager1[i].deleg_ports++;
            vnfManager1[i].out_ports++ --> {delay=parent.ivnf_cdelay;} --> vnf1[i].in_ports++;
            vnf1[i].out_ports++ --> {delay=parent.cdelay;} --> handoffSwitch1.in_ports++ if handoff1 == "weighted";
            vnf1[i].out_ports++ --> {delay=parent.cdelay;} --> vnfManager2[0].in_ports++ if handoff1 == "lone";
        }
        for j=0..n2-1 {
            handoffSwitch1.out_ports++ --> {delay=parent.cdelay;} --> vnfManager2[j].in_ports++ if handoff1 == "weighted";
        }
        for i=0..n2-1 {
            delegSwitch2.ports++ <--> {delay=parent.cdelay;} <--> vnfManager2[i].deleg_ports++;
            vnfManager2[i].out_ports++ --> {delay=parent.ivnf_cdelay;} --> vnf2[i].in_ports++;
            vnf2[i].out_ports++ --> {delay=parent.cdelay;} --> handoffSwitch2.in_ports++ if handoff2 == "weighted";
            vnf2[i].out_ports++ --> {delay=parent.cdelay;} --> vnfManager3[0].in_ports++ if handoff2 == "lone";
        }
        for j=0..n3-1 {
            handoffSwitch2.out_ports++ --> {delay=parent.cdelay;} --> vnfManager3[j].in_ports++ if handoff2 == "weighted";
        }
        for i=0..n3-1 {
            delegSwitch3.ports++ <--> {delay=parent.cdelay;} <--> vnfManager3[i].deleg_ports++;
            vnfManager3[i].out_ports++ --> {delay=parent.ivnf_cdelay;} --> vnf3[i].in_ports++;
            vnf3[i].out_ports++ --> {delay=parent.cdelay;} --> sink.in_ports++;
        }
        controlSource.out_ports++ --> {delay=parent.cdelay;} --> controlManager.in_ports++ if control;
        controlManager.out_ports++ --> {delay=parent.ivnf_cdelay;} --> controlVnf.in_ports++ if control;
        controlVnf.out_ports++ --> {delay=parent.cdelay;} --> sink.in_ports++ if control;
}

network PoolChain5
{
    parameters:
        int n1;
        int n2;
        int n3;
        int n4;
        int n5;
        string handoff1 = default("weighted");   // "weighted" (HandoffSwitch) or "lone" (every VNF to VNFM 0)
        string handoff2 = default("weighted");   // "weighted" (HandoffSwitch) or "lone" (every VNF to VNFM 0)
        string handoff3 = default("weighted");   // "weighted" (HandoffSwitch) or "lone" (every VNF to VNFM 0)
        string handoff4 = default("weighted");   // "weighted" (HandoffSwitch) or "lone" (every VNF to VNFM 0)
        bool control = default(true);
        volatile double cdelay @unit(s) = default(0.0001s);
        volatile double ivnf_cdelay @unit(s) = default(0.0001s);
        chainStats.stageTypes = default("IDS FIREWALL ROUTER NAT STAGE5");
    submodules:
        addressManager: AddressManager;
        chainStats: ChainStats;
        source[n1]: Source { }
        delegSwitch1: Switch;
        vnfManager1[n1]: VnfManager { routingGateName = "out_ports"; }
        vnf1[n1]: Vnf { vnfServiceType = "IDS"; routingGateName = "out_ports"; }
        handoffSwitch1: HandoffSwitch if handoff1 == "weighted";
        delegSwitch2: Switch;
        vnfManager2[n2]: VnfManager { routingGateName = "out_ports"; }
        vnf2[n2]: Vnf { vnfServiceType = "FIREWALL"; routingGateName = "out_ports"; }
        handoffSwitch2: HandoffSwitch if handoff2 == "weighted";
        delegSwitch3: Switch;
        vnfManager3[n3]: VnfManager { routingGateName = "out_ports"; }
        vnf3[n3]: Vnf { vnfServiceType = "ROUTER"; routingGateName = "out_ports"; }
        handoffSwitch3: HandoffSwitch if handoff3 == "weighted";
        delegSwitch4: Switch;
        vnfManager4[n4]: VnfManager { routingGateName = "out_ports"; }
        vnf4[n4]: Vnf { vnfServiceType = "NAT"; routingGateName = "out_ports"; }
        handoffSwitch4: HandoffSwitch if handoff4 == "weighted";
        delegSwitch5: Switch;
        vnfManager5[n5]: VnfManager { routingGateName = "out_ports"; }
        vnf5[n5]: Vnf { vnfServiceType = "STAGE5"; routingGateName = "out_ports"; }
        sink: Sink;
        controlSource: Source if control { sfcSequenceStr = "CONTROL"; }
        controlManager: VnfManager if control { routingGateName = "out_ports"; delegating = false; }
        controlVnf: Vnf if control { vnfServiceType = "CONTROL"; routingGateName = "out_ports"; }
    connections:
        for i=0..n1-1 {
            source[i].out_ports++ --> {delay=parent.cdelay;} --> vnfManager1[i].in_ports++;
        }
        for i=0..n1-1 {
            delegSwitch1.ports++ <--> {delay=parent.cdelay;} <--> vnfManager1[i].deleg_ports++;
            vnfManager1[i].out_ports++ --> {delay=parent.ivnf_cdelay;} --> vnf1[i].in_ports++;
            vnf1[i].out_ports++ --> {delay=parent.cdelay;} --> handoffSwitch1.in_ports++ if handoff1 == "weighted";
            vnf1[i].out_ports++ --> {delay=parent.cdelay;} --> vnfManager2[0].in_ports++ if handoff1 == "lone";
        }
        for j=0..n2-1 {
            handoffSwitch1.out_ports++ --> {delay=parent.cdelay;} --> vnfManager2[j].in_ports++ if handoff1 == "weighted";
        }
        for i=0..n2-1 {
            delegSwitch2.ports++ <--> {delay=parent.cdelay;} <--> vnfManager2[i].deleg_ports++;
            vnfManager2[i].out_ports++ --> {delay=parent.ivnf_cdelay;} --> vnf2[i].in_ports++;
            vnf2[i].out_ports++ --> {delay=parent.cdelay;} --> handoffSwitch2.in_ports++ if handoff2 == "weighted";
            vnf2[i].out_ports++ --> {delay=parent.cdelay;} --> vnfManager3[0].in_ports++ if handoff2 == "lone";
        }
        for j=0..n3-1 {
            handoffSwitch2.out_ports++ --> {delay=parent.cdelay;} --> vnfManager3[j].in_ports++ if handoff2 == "weighted";
        }
        for i=0..n3-1 {
            delegSwitch3.ports++ <--> {delay=parent.cdelay;} <--> vnfManager3[i].deleg_ports++;
            vnfManager3[i].out_ports++ --> {delay=parent.ivnf_cdelay;} --> vnf3[i].in_ports++;
            vnf3[i].out_ports++ --> {delay=parent.cdelay;} --> handoffSwitch3.in_ports++ if handoff3 == "weighted";
            vnf3[i].out_ports++ --> {delay=parent.cdelay;} --> vnfManager4[0].in_ports++ if handoff3 == "lone";
        }
        for j=0..n4-1 {
            handoffSwitch3.out_ports++ --> {delay=parent.cdelay;} --> vnfManager4[j].in_ports++ if handoff3 == "weighted";
        }
        for i=0..n4-1 {
            delegSwitch4.ports++ <--> {delay=parent.cdelay;} <--> vnfManager4[i].deleg_ports++;
            vnfManager4[i].out_ports++ --> {delay=parent.ivnf_cdelay;} --> vnf4[i].in_ports++;
            vnf4[i].out_ports++ --> {delay=parent.cdelay;} --> handoffSwitch4.in_ports++ if handoff4 == "weighted";
            vnf4[i].out_ports++ --> {delay=parent.cdelay;} --> vnfManager5[0].in_ports++ if handoff4 == "lone";
        }
        for j=0..n5-1 {
            handoffSwitch4.out_ports++ --> {delay=parent.cdelay;} --> vnfManager5[j].in_ports++ if handoff4 == "weighted";
        }
        for i=0..n5-1 {
            delegSwitch5.ports++ <--> {delay=parent.cdelay;} <--> vnfManager5[i].deleg_ports++;
            vnfManager5[i].out_ports++ --> {delay=parent.ivnf_cdelay;} --> vnf5[i].in_ports++;
            vnf5[i].out_ports++ --> {delay=parent.cdelay;} --> sink.in_ports++;
        }
        controlSource.out_ports++ --> {delay=parent.cdelay;} --> controlManager.in_ports++ if control;
        controlManager.out_ports++ --> {delay=parent.ivnf_cdelay;} --> controlVnf.in_ports++ if control;
        controlVnf.out_ports++ --> {delay=parent.cdelay;} --> sink.in_ports++ if control;
}
