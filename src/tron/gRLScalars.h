
#ifndef G_RL_SCALARS_H
#define G_RL_SCALARS_H

#include <array>

class gCycle;

namespace RLScalars
{
    constexpr int SCALAR_COUNT = 12;

    // Fixed-order scalar observation vector
    using ScalarVector = std::array<float, SCALAR_COUNT>;

    // Extract scalar measurements from the current game state
    ScalarVector BuildScalars(
        const gCycle& self,
        const gCycle* opponent
    );
}

#endif
