#include "gRLObservation.h"
#include "eWall.h"
#include "gCycle.h"
#include "gWall.h"
#include "eGrid.h"
#include "eAdvWall.h"
#include "eRectangle.h"
#include "RL_config.h"
#include <cmath>
#include <cstdlib>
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

    // Convert world coordinates to continuous global-grid coordinates.
    // Columns increase towards +X; rows increase towards -Y.
    static Point WorldToGlobalGrid(Point worldPoint, const ArenaBounds& bounds)
    {
        const double width = bounds.maxX - bounds.minX;
        const double height = bounds.maxY - bounds.minY;

        return Point{
            (worldPoint.x - bounds.minX) / width * GLOBAL_GRID_SIZE,
            (bounds.maxY - worldPoint.y) / height * GLOBAL_GRID_SIZE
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
        double exit = 1.0;

        return ClipAxis(start.x, end.x-start.x,column, column+1, enter, exit) 
            && ClipAxis(start.y, end.y-start.y, row, row+1, enter, exit);
    }

    // Converts engine wall into "WallSegment" format and appends into "Snapshot"
    static void AppendWholeWall(Snapshot& state, const eWall& wall, Channel channel)
    {
        const auto start = wall.EndPoint(0);
        const auto end = wall.EndPoint(1);

        state.walls.push_back(WallSegment{Point{start.x, start.y}, Point{end.x, end.y}, channel});
    }

    // Append a solid subsection of a wall.
    // startFraction and endFraction are measured along this wall, from 0 to 1.
    static void AppendWallSection(Snapshot& state, const eWall& wall, double startFraction, double endFraction, Channel channel)
    {
        if (startFraction >= endFraction)
        {
            return;
        }

        const auto start = wall.EndPoint(0);
        const auto end = wall.EndPoint(1);

        const double dx = end.x - start.x;
        const double dy = end.y - start.y;

        state.walls.push_back(WallSegment{
            Point{start.x + startFraction * dx, start.y + startFraction * dy},
            Point{start.x + endFraction * dx, start.y + endFraction * dy},
            channel
        });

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

        const auto* netWall = trail -> NetWall();

        if(netWall==nullptr)
        {
            return;
        }

        const auto& coords = netWall -> Coordinates();

        // Fractions along this particular trail section
        std::vector<double> cuts{0.0, 1.0};

        for (int i = 0; i < coords.Len(); i++)
        {
            const double fraction = trail-> Alpha(coords(i).Pos);

            if (fraction > 0.0 && fraction < 1.0)
            {
                cuts.push_back(fraction);
            }
        }


        // Split at the oldest point still allowed by the trail-length limit.
        const gCycle* owner = trail->Cycle();

        if (owner != nullptr && gCycle::WallsLength() > 0)
        {
            double distanceAtTime = owner->GetDistance();

            if (owner->Alive())
            {
                const double elapsed = time - owner->LastTime();
                distanceAtTime += owner->WallEndSpeed() * elapsed;
            }

            const double oldestDistance =
                distanceAtTime - owner->ThisWallsLength();

            const double fraction = trail->Alpha(oldestDistance);

            if (fraction > 0.0 && fraction < 1.0)
            {
                cuts.push_back(fraction);
            }
        }

        // Split at the cycle's position at the requested observation time.
        if (owner != nullptr)
        {
            double newestDistance = owner->GetDistance();
            const double elapsed = time - owner->LastTime();

            if (owner->Alive() && elapsed > 0.0)
            {
                newestDistance +=  owner->Speed() * owner->GetRubberSpeedFactor() * elapsed;

            }

            const double fraction = trail->Alpha(newestDistance);

            if (fraction > 0.0 && fraction < 1.0)
            {
                cuts.push_back(fraction);
            }
        }

        // Remove duplicates and sort
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

        // Check each interval between consecutive split points.
        for (std::size_t i = 0; i+1 < cuts.size(); ++i)
        {
            const double startFraction = cuts[i];
            const double endFraction = cuts[i+1];
            const double midpointFraction = (startFraction + endFraction) / 2.0;

            if (trail->IsDangerous(midpointFraction, time))
            {
                AppendWallSection(state, wall, startFraction, endFraction, channel);
            }
        }
        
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
    static void CollectNearbyWalls(Snapshot& state, const gCycle& self, double cropWidth, double forwardOffset)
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


        const double observationTime = self.LastTime();

        for (const eWall* wall : nearbyWalls)
        {
            CollectBoundary(state, *wall);
            CollectTrails(state, *wall, self, observationTime);
        }

        nearbyWalls.clear();

    }

    // collects walls across the whole arena and puts them into snapshot
    static void CollectArenaWalls(Snapshot& state, const gCycle& self, const ArenaBounds& bounds)
    {
        eGrid* grid = self.Grid();

        if(grid == nullptr)
        {
            return;
        }

        const auto position = self.Position();

        const double ReachX = std::max(std::abs(bounds.minX - position.x), std::abs(bounds.maxX-position.x));
        const double ReachY = std::max(std::abs(bounds.minY - position.y), std::abs(bounds.maxY-position.y));

        const double radius = std::hypot(ReachX, ReachY);

        nearbyWalls.clear();

        grid -> ProcessWallsInRange(&RememberWall, position, radius, self.CurrentFace());

        const double observationTime = self.LastTime();

        for (const eWall* wall : nearbyWalls)
        {
            CollectBoundary(state, *wall);
            CollectTrails(state, *wall, self, observationTime);
        }
        nearbyWalls.clear();
    }


    static Snapshot ReadCyclePositions(const gCycle& self, const gCycle* opponent)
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
        return state;
    }

    Snapshot ReadCycleState(const gCycle &self, const gCycle *opponent)
    {
        Snapshot state = ReadCyclePositions(self, opponent);

        CollectNearbyWalls(state, self, RLConfig::LOCAL_GRID_WIDTH, RLConfig::LOCAL_GRID_FORWARD_OFFSET);

        return state;
    }

    Snapshot ReadGlobalState(const gCycle& self, const gCycle* opponent, const ArenaBounds& bounds)
    {
        Snapshot state = ReadCyclePositions(self, opponent);

        CollectArenaWalls(state, self, bounds);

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

        for (const WallSegment& wall : state.walls)
        {
            const Point localStart = WorldToLocal(wall.start, state.selfPosition, forward);
            const Point localEnd = WorldToLocal(wall.end, state.selfPosition, forward);

            const Point gridStart = LocalToGrid(localStart, cropWidth, forwardOffset);
            const Point gridEnd = LocalToGrid(localEnd, cropWidth, forwardOffset);

            const int channelIndex = static_cast<int>(wall.channel);

            for (int row =0; row<GRID_SIZE; row++)
            {
                for (int column =0; column<GRID_SIZE; column++)
                {
                    if (SegmentTouchesCell(gridStart, gridEnd, row, column))
                    {
                        const int index = channelIndex * GRID_SIZE * GRID_SIZE + row * GRID_SIZE + column;
                        grid[index] = 1;
                    }
                }
            }
        }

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

    ArenaBounds ReadArenaBounds()
    {
        const auto& rectangle = eWallRim::GetBounds();
        const auto& low = rectangle.GetLow();
        const auto& high = rectangle.GetHigh();

        return ArenaBounds{low.x, low.y, high.x, high.y};
    }

    GlobalGrid BuildGlobalGrid(const Snapshot &state, const ArenaBounds &bounds)
    {
        const double width = bounds.maxX - bounds.minX;
        const double height = bounds.maxY - bounds.minY;

        // Validate that arena bounds are fine
        if (!std::isfinite(bounds.minX) ||
        !std::isfinite(bounds.minY) ||
        !std::isfinite(bounds.maxX) ||
        !std::isfinite(bounds.maxY) ||
        !std::isfinite(width) ||
        !std::isfinite(height) ||
        width <= 0.0 ||
        height <= 0.0)
        {
            throw std::invalid_argument(
                "Arena bounds must be finite and have positive width and height"
            );
        }

        GlobalGrid grid{};

        // Fill wall, own and opponent rails 
        for(const WallSegment& wall : state.walls)
        {
            const Point start = WorldToGlobalGrid(wall.start, bounds);
            const Point end = WorldToGlobalGrid(wall.end, bounds);

            int channel;

            switch(wall.channel)
            {
                case Channel::Boundary:
                    channel = static_cast<int>(GlobalChannel::Boundary);
                    break;
                case Channel::OwnTrail:
                    channel = static_cast<int>(GlobalChannel::OwnTrail);
                    break;
                case Channel::OpponentTrail:
                    channel = static_cast<int>(GlobalChannel::OpponentTrail);
                    break;
                default:
                    continue;
            }
        

            for (int row=0; row < GLOBAL_GRID_SIZE; row++)
            {
                for(int column=0; column<GLOBAL_GRID_SIZE; column++)
                {
                    if (SegmentTouchesCell(start, end, row, column))
                    {
                        const int index = channel * GLOBAL_GRID_SIZE * GLOBAL_GRID_SIZE + row * GLOBAL_GRID_SIZE + column;
                        grid[index] = 1;
                    }
                }
            }
        }

        // Mark own and opponent position
        const auto markPosition = [&](Point position, GlobalChannel channel)
        {
            if(!std::isfinite(position.x) ||
            !std::isfinite(position.y) ||
            position.x < bounds.minX || position.x > bounds.maxX ||
            position.y < bounds.minY || position.y > bounds.maxY)
            {
                return;
            }

            const Point cell = WorldToGlobalGrid(position, bounds);

            const int column = std::max(0, std::min(GLOBAL_GRID_SIZE-1, static_cast<int>(std::floor(cell.x))));
            const int row = std::max(0, std::min(GLOBAL_GRID_SIZE-1, static_cast<int>(std::floor(cell.y))));

            const int index = static_cast<int>(channel) * GLOBAL_GRID_SIZE * GLOBAL_GRID_SIZE + row * GLOBAL_GRID_SIZE + column;

            grid[index] = 1;
        };

        markPosition(state.selfPosition, GlobalChannel::SelfPosition);

        if (state.opponentAlive)
        {
            markPosition(state.opponentPosition, GlobalChannel::OpponentPosition);
        }

        return grid;
    }

}