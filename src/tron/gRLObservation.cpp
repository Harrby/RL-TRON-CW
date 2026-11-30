#include "gRLObservation.h"
#include "eWall.h"
#include "gCycle.h"
#include "gWall.h"
#include "eGrid.h"
#include "RL_config.h"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <valarray>

namespace RLObservation {

    static Point RelativeToSelf(Point worldPoint, Point selfPosition)
    {
        return Point{
            worldPoint.x - selfPosition.x,
            worldPoint.y - selfPosition.y
        };
    }

    static Point NormaliseHeading(Point heading)
    {
        const double length = std::hypot(heading.x, heading.y);

        if(!std::isfinite(length) || length <= 0.0)
        {
            throw std::invalid_argument("Heading must be finite and non-zero");
        }

        return Point{
            heading.x / length,
            heading.y / length
        };
    }

    // Convert a world point to local coordinates: x = right, y = forward.
    // forward must have length one.
    static Point WorldToLocal(Point worldPoint, Point selfPosition, Point forward)
    {
        const Point relative = RelativeToSelf(worldPoint, selfPosition);

        const double right =
            relative.x * forward.y - relative.y * forward.x;

        const double ahead =
            relative.x * forward.x + relative.y * forward.y;

        return Point{right, ahead};
    }

    // Convert local world units to continuous grid coords
    static Point LocalToGrid(Point localPoint, double cropWidth, double forwardOffset)
    {
        const double cellsPerUnit = GRID_SIZE / cropWidth;
        const double centre = GRID_SIZE / 2.0;

        return Point{
            centre + localPoint.x * cellsPerUnit,
            centre - (localPoint.y - forwardOffset) * cellsPerUnit
        };
    }

    // Checks if a line is within a cell i.e., "performs one-dimensional line clipping against an interval"
    // call twice to check each dimension
    static bool ClipAxis(double start, double delta, double minimum, double maximum, double& enter, double& exit)
    {
        // Parallel to these boundaries: either entirely inside or outside.
        if (delta == 0.0)
        {
            return start >= minimum && start <= maximum;
        }

        double first = (minimum - start) / delta;
        double last = (maximum - start) / delta;

        if (first > last)
        {
            std::swap(first, last);
        }

        enter = std::max(enter, first);
        exit = std::min(exit, last);

        return enter <= exit;
    }

    // Checks if a trail segment enters a cell (includes contact with cell edges)
    static bool SegmentTouchesCell(Point start, Point end, int row, int column)
    {
        double enter = 0.0;
        double exit = 0.0;

        return ClipAxis(start.x, end.x-start.x,column, column+1, enter, exit) 
            && ClipAxis(start.y, end.y-start.y, column, column+1, enter, exit);
    }

    // Converts engine wall into "WallSegment" format and appends into "Snapshot"
    static void AppendWholeWall(Snapshot& state, const eWall& wall, Channel channel)
    {
        const auto start = wall.EndPoint(0);
        const auto end = wall.EndPoint(1);

        state.walls.push_back(WallSegment{Point{start.x, start.y}, Point{end.x, end.y}, channel});
    }

    // Collect arena boundaries. Player trails are handled separately
    static void CollectBoundary(Snapshot& state, const eWall& wall)
    {
        const auto* boundary = dynamic_cast<const gWallRim*>(&wall);

        if(boundary != nullptr)
        {
            AppendWholeWall(state, wall, Channel::Boundary);
        }
    }

    // Identify the type of channel for a player trail
    static bool TryGetTrailChannel(const eWall& wall, const gCycle& self, Channel& channel)
    {
        const auto* trail = dynamic_cast<const gPlayerWall*>(&wall);

        if(trail==nullptr)
        {
            return false;
        }

        const gCycle* owner = trail -> Cycle();

        if(owner==nullptr)
        {
            return false;
        }

        if(owner==&self)
        {
            channel = Channel::OwnTrail;
        }
        else
        {
            // Assumes a 1v1 game
            channel = Channel::OpponentTrail;
        }

        return true;

    }

    // collect active trail sections into the snapshot
    static void CollectTrails(Snapshot& state, const eWall& wall, const gCycle& self, double time)
    {
        Channel channel;

        if(!TryGetTrailChannel(wall, self,channel))
        {
            return;
        }

        const auto* trail = dynamic_cast<const gPlayerWall*>(&wall);

        if(!trail -> IsDangerousAnywhere(time))
        {
            return;
        }

        // TODO: Extract the solid sections, preserving holes and expired portions.
    }

    // Temporary results for the synchronous, single-threaded wall query.
    static std::vector<const eWall*> nearbyWalls;

    static void RememberWall(eWall* wall)
    {
        if (wall != nullptr)
        {
            nearbyWalls.push_back(wall);
        }
    }


    // scans for nearby walls and collects their boundaries
    static void CollectNearbyBoundaries(Snapshot& state, const gCycle& self, double cropWidth, double forwardOffset)
    {
        eGrid* grid = self.Grid();

        if(grid==nullptr)
        {
            return;
        }

        const double halfWidth = cropWidth / 2.0;

        // Search from the cycle far enough to include the crop's farthest corner.
        const double radius = std::hypot(
            halfWidth,
            halfWidth + std::abs(forwardOffset)
        );

        nearbyWalls.clear();

        grid -> ProcessWallsInRange(&RememberWall, self.Position(), radius, self.CurrentFace());


        for (const eWall* wall : nearbyWalls)
        {
            CollectBoundary(state, *wall);
        }

        nearbyWalls.clear();

    }


    Snapshot ReadCycleState(const gCycle& self, const gCycle* opponent)
    {
        Snapshot state{};

        const auto position = self.Position();
        const auto heading = self.Direction();

        state.selfPosition = Point{position.x, position.y};
        state.selfHeading = Point{heading.x, heading.y};

        if (opponent != nullptr && opponent -> Alive())
        {
            const auto opponentPosition = opponent -> Position();

            state.opponentPosition = Point{
                opponentPosition.x,
                opponentPosition.y
            };
    
            state.opponentAlive = true;
        }

        CollectNearbyBoundaries(
            state,
            self,
            RLConfig::LOCAL_GRID_WIDTH,
            RLConfig::LOCAL_GRID_FORWARD_OFFSET
        );

        return state;
    }

    // Build four occupancy layers covering a square of cropWidth world units
    Grid BuildLocalGrid(const Snapshot& state, double cropWidth, double forwardOffset)
    {
        if (!std::isfinite(cropWidth) || cropWidth <= 0.0)
        {
            throw std::invalid_argument("Crop width must be finite and positive");
        }
        
        Grid grid{};

        const Point forward = NormaliseHeading(state.selfHeading);

        if (state.opponentAlive)
        {
            const Point local = WorldToLocal(state.opponentPosition, state.selfPosition, forward);
            const Point cell = LocalToGrid(local, cropWidth, forwardOffset);

            // An opponent outside the crop must not appear on its border
            if (cell.x >= 0.0 && cell.x < GRID_SIZE && cell.y >=0.0 && cell.y < GRID_SIZE)
            {
                const int column = static_cast<int>(std::floor(cell.x));
                const int row = static_cast<int>(std::floor(cell.y));
                const int channel = static_cast<int>(Channel::OpponentPosition);

                const int index = channel * GRID_SIZE * GRID_SIZE + row * GRID_SIZE + column;
                grid[index] = 1;
            }
        }

        return grid;
    }

}