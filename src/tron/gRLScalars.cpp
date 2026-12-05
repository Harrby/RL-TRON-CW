
#include "gRLScalars.h"
#include "gCycle.h"
#include "RL_config.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace
{
    struct UnitDirection
    {
        double x;
        double y;
    };

    UnitDirection NormaliseDirection(const eCoord& direction)
    {
        const double length = std::hypot(direction.x, direction.y);

        if (!std::isfinite(length) || length <= 0.0)
        {
            throw std::invalid_argument(
                "Cycle direction must be finite and non-zero"
            );
        }

        return {
            direction.x / length,
            direction.y / length
        };
    }

    float Clamp01(double value)
    {
        return static_cast<float>(
            std::max(0.0, std::min(1.0, value))
        );
    }
}

namespace RLScalars
{
    ScalarVector BuildScalars(
        const gCycle& self,
        const gCycle* opponent
    )
    {
        ScalarVector values{};

        const auto selfPosition = self.Position();
        const auto forward = NormaliseDirection(self.Direction());

        // ----------------------------
        // Own cycle measurements
        // ----------------------------

        // 0: Normalised speed
        values[0] = static_cast<float>(
            self.Speed() / RLConfig::SCALAR_SPEED_SCALE
        );

        // 1: Rubber usage fraction
        values[1] = sg_rubberCycle > 0.0
            ? Clamp01(self.GetRubber() / sg_rubberCycle)
            : 0.0f;

        // 2-3: Own heading (sin, cos)
        values[2] = static_cast<float>(forward.y);
        values[3] = static_cast<float>(forward.x);

        // ----------------------------
        // Opponent measurements
        // ----------------------------

        if (opponent != nullptr && opponent != &self && opponent->Alive())
        {
            const auto opponentPosition = opponent->Position();
            const auto opponentForward = NormaliseDirection(opponent->Direction());

            const double dx = opponentPosition.x - selfPosition.x;

            const double dy = opponentPosition.y - selfPosition.y;

            // Position relative to our current heading.
            //
            // Positive right = opponent is to our right.
            // Positive ahead = opponent is in front.

            const double right = dx * forward.y - dy * forward.x;

            const double ahead = dx * forward.x + dy * forward.y;

            // 4-5: Normalised relative position
            values[4] = static_cast<float>(
                right / RLConfig::SCALAR_POSITION_SCALE
            );

            values[5] = static_cast<float>(
                ahead / RLConfig::SCALAR_POSITION_SCALE
            );

            // 6-7: Opponent heading relative to our heading
            // (sin, cos)
            values[6] = static_cast<float>(
                forward.x * opponentForward.y -
                forward.y * opponentForward.x
            );

            values[7] = static_cast<float>(
                forward.x * opponentForward.x +
                forward.y * opponentForward.y
            );

            // 8: Normalised opponent speed
            values[8] = static_cast<float>(
                opponent->Speed() / RLConfig::SCALAR_SPEED_SCALE
            );
        }

        // Missing opponent fields remain zero.
        return values;
    }
}
