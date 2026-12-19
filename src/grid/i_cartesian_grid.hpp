#pragma once

#include <array>
#include <vector>

namespace kfbim {

// Minimal scalar-grid interface for field size and physical coordinates.
// Cartesian stencils use the concrete grid's structured (i,j,k) indexing.
// num_dofs() includes stored boundary values; it is not the GMRES density size.
class ICartesianGrid2D {
public:
    virtual ~ICartesianGrid2D() = default;

    virtual int                   num_dofs()          const = 0;
    virtual std::array<double, 2> coord(int idx)      const = 0;
};

class ICartesianGrid3D {
public:
    virtual ~ICartesianGrid3D() = default;

    virtual int                   num_dofs()          const = 0;
    virtual std::array<double, 3> coord(int idx)      const = 0;
};

} // namespace kfbim
