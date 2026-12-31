// SPDX-License-Identifier: MIT
package sfcpools;

// Forwards packets to their destination address along shortest paths.
simple Switch extends FcfsQueue
{
    parameters:
        @class(Switch);
        string routingGateName = default("ports$o");
}
