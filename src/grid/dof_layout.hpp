#pragma once

namespace kfbim {

// Location of scalar mesh values; interface-density coordinates are separate.
enum class DofLayout2D { CellCenter, Node };
enum class DofLayout3D { CellCenter, Node };

} // namespace kfbim
