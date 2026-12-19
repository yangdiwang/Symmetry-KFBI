#pragma once

#include <Eigen/Dense>
#include "../grid/i_cartesian_grid.hpp"

namespace kfbim {

// ---------------------------------------------------------------------------
// Abstract bulk solver interfaces
//
// The grid is baked in at construction; solve() only sees rhs and solution.
// Concrete impls are tied to specific grid types:
//   LaplaceBulkSolverFFT2D/3D     — uniform CartesianGrid, constant coefficients
//   LaplaceBulkSolverMG2D/3D      — adaptive Cartesian grid, geometric multigrid
//
// grid() returns the abstract ICartesianGrid* so KFBIOperator and GridPair
// above this layer stay grid-agnostic.
// ---------------------------------------------------------------------------

class ILaplaceBulkSolver2D {
public:
    virtual ~ILaplaceBulkSolver2D() = default;

    // rhs and solution are indexed by grid().num_dofs()
    virtual void solve(const Eigen::VectorXd& rhs,
                       Eigen::VectorXd&       solution) const = 0;

    virtual const ICartesianGrid2D& grid() const = 0;
};

class ILaplaceBulkSolver3D {
public:
    virtual ~ILaplaceBulkSolver3D() = default;

    virtual void solve(const Eigen::VectorXd& rhs,
                       Eigen::VectorXd&       solution) const = 0;

    virtual const ICartesianGrid3D& grid() const = 0;
};

} // namespace kfbim
