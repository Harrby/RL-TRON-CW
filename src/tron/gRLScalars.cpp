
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

        // Own cycle measurements

        // 0: Normalised speed
        values[0] = self.Speed() / RLConfig::SCALAR_SPEED_SCALE;

        // 1-2: Turn availability
        // Positive = left, negative = right
        values[1] = self.CanMakeTurn(1) ? 1.0f : 0.0f;
        values[2] = self.CanMakeTurn(-1) ? 1.0f : 0.0f;

        // 3: Rubber usage fraction
        values[3] = sg_rubberCycle > 0.0 ? Clamp01(self.GetRubber() / sg_rubberCycle) : 0.0f;

        // 4-5: Own heading (sin, cos)
        values[4] = static_cast<float>(forward.y);
        values[5] = static_cast<float>(forward.x);

        // Opponent measurements

        if (opponent != nullptr && opponent != &self && opponent->Alive())
        {
            const auto opponentPosition = opponent->Position();

            const auto opponentForward = NormaliseDirection(opponent->Direction());

            const double dx = opponentPosition.x - selfPosition.x;

            const double dy = opponentPosition.y - selfPosition.y;

            // Relative coordinates:
            // Positive right = cycle's right
            // Positive ahead = cycle's forward

            const double right = dx * forward.y - dy * forward.x;

            const double ahead = dx * forward.x + dy * forward.y;

            // 6: Opponent alive
            values[6] = 1.0f;

            // 7-8: Normalised relative position
            values[7] = right / RLConfig::SCALAR_POSITION_SCALE;

            values[8] = ahead / RLConfig::SCALAR_POSITION_SCALE;

            // 9-10: Relative heading (sin, cos)
            // Angle = opponent heading - own heading
            values[9] = static_cast<float>(
                forward.x * opponentForward.y -
                forward.y * opponentForward.x
            );

            values[10] = static_cast<float>(
                forward.x * opponentForward.x +
                forward.y * opponentForward.y
            );

            // 11: Normalised opponent speed
            values[11] = opponent->Speed() / RLConfig::SCALAR_SPEED_SCALE;
        }

        // Missing opponent fields remain zero.
        return values;
    }
}
