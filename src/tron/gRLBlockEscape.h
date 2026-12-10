#pragma once

#include "eCoord.h"
#include <vector>
#include <cmath>


class gCycle;
bool DriveEscapeOpponent(gCycle& cycle);
bool EscapeOpponentScriptActive();

namespace RLBlockEscape
{
    using Trail = std::vector<eCoord>;

    struct Layout
    {
        Trail front;
        Trail rear;
    };

    inline Layout MakeLayout(const eCoord& centre,
                             REAL lead = 5,
                             REAL laneGap = 3,
                             bool mirrored = false, REAL wallDistance = 6)
    {
        const auto point = [&](REAL x, REAL y) {
            return centre + eCoord(mirrored ? -x : x, y);
        };

        Layout layout;

        // Down the left side, across the bottom, up to the front rider.
        layout.front = {
            point(-wallDistance,       46),
            point(-wallDistance,      -12),
            point(laneGap, -12),
            point(laneGap, lead)
        };

        // The rear rider is already travelling north inside the pocket.
        layout.rear = {
            point(0, -10),
            point(0,   0)
        };

        return layout;
    }

    enum class Result { Playing, Block, Escape, Abandoned, Sealed};

    struct Referee
    {
        bool active = false;
        bool sawCut = false;
        bool clearingBlock = false;
        REAL clearDeadline = 0;
        REAL cutY = 0;
        REAL leftX = 0;
        REAL rightX = 0;
        REAL tipY = 0;
        REAL bottomY = 0;
        REAL side = 1;

        void Begin(const Layout& layout)
        {
            *this = Referee{};
            active = true;

            const eCoord& tip = layout.front.front();
            const eCoord& frontSpawn = layout.front.back();
            side = frontSpawn.x > tip.x ? 1 : -1;

            leftX = side * tip.x;
            rightX = side * frontSpawn.x;
            tipY = tip.y;
            bottomY = layout.front[1].y;
        }

        Result Observe(const eCoord& front, const eCoord& lastTurn,
                    const eCoord& rear, REAL sealGap, bool blockDrill)
        {
            constexpr REAL eps = 0.001;
            const REAL fx = side * front.x;
            const REAL rx = side * rear.x;
            const REAL turnX = side * lastTurn.x;

            // The rear rider has actually left the original pocket.
            if (rear.y > tipY + eps || rx < leftX - eps || rx > rightX + eps)
                return Result::Escape;

            // The blocker has left the drill before completing the cut.
            if (blockDrill && (fx > rightX + eps || front.y >= tipY))
                return Result::Abandoned;

            // A westbound leg starting on the original right-hand lane.
            if (std::abs(turnX - rightX) < eps &&
                std::abs(front.y - lastTurn.y) < eps &&
                fx < turnX - eps &&
                front.y > bottomY && front.y < tipY)
            {
                if (blockDrill)
                {
                    const REAL gap = fx - leftX;
                    const bool rearBehindCut = rear.y < front.y - eps;
                    const bool rearOnClosedSide = rx >= fx - eps;

                    if (gap >= -eps && gap <= sealGap && rearBehindCut && rearOnClosedSide)
                    {
                        cutY = front.y;
                        return Result::Sealed;
                    }

                    return Result::Playing;
                }
                sawCut = true;
                cutY = front.y;
            }

            // The next leg goes north from the end of that cut.
            if (sawCut && std::abs(lastTurn.y - cutY) < eps &&
                std::abs(fx - turnX) < eps && front.y > cutY + eps)
            {
                const REAL gap = turnX - leftX;
                sawCut = false;

                if (gap >= -eps && gap <= sealGap && rear.y < cutY - eps)
                    return Result::Block;
            }

            return Result::Playing;
        }
    };

    struct Frame
    {
        eCoord origin{0, 0};
        eCoord right{1, 0};
        eCoord forward{0, 1};
        bool mirrored = false;

        eCoord World(const eCoord& p) const
        {
            return origin + right * p.x + forward * p.y;
        }

        eCoord Local(const eCoord& p) const
        {
            const eCoord d = p - origin;
            return eCoord(d.x * right.x + d.y * right.y,
                        d.x * forward.x + d.y * forward.y);
        }
    };

    enum class Phase { Approach, Cut, Clear, Done };

    struct CutScript
    {
        Frame frame;
        Phase phase = Phase::Done;
        REAL cutY = 0;
        REAL exitX = 0;
        REAL tipY = 0;

        // Returns true while the script owns the front rider.
        template<class Cycle>
        bool Drive(Cycle& cycle)
        {
            if (phase == Phase::Done)
                return false;

            const eCoord p = frame.Local(cycle.Position());
            const int across = frame.mirrored ? 1 : -1;

            if (phase == Phase::Approach && p.y >= cutY)
            {
                if (cycle.CanMakeTurn(across) && cycle.Turn(across))
                    phase = Phase::Cut;
            }
            else if (phase == Phase::Cut && p.x <= exitX)
            {
                if (cycle.CanMakeTurn(-across) && cycle.Turn(-across))
                    phase = Phase::Clear;
            }
            else if (phase == Phase::Clear && p.y >= tipY)
            {
                phase = Phase::Done;
            }

            return phase != Phase::Done;
        }
    };
}