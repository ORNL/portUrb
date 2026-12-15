#pragma once

#include <concepts>
#include <cstdint>
#include <type_traits>
#include "main_header.h"

namespace core {
  template <std::integral auto NZ, std::integral auto NY, std::integral auto NX>
    requires (NZ > 0 && NY > 0 && NX > 0 && NX * NY * NZ <= 64)
  struct Bitset3D {
    size_t static constexpr SIZE = NZ * NY * NX;
    using value_type = std::conditional_t<(SIZE <= 32), std::uint32_t, std::uint64_t>;
    size_t static constexpr WORD_BITS = sizeof(value_type) * 8;
    value_type mutable data;

    KOKKOS_INLINE_FUNCTION static constexpr value_type mask_value() {
      if constexpr (SIZE == WORD_BITS) return ~value_type{0};
      else return (value_type{1} << SIZE) - 1;
    }

    KOKKOS_INLINE_FUNCTION Bitset3D() = default;
    KOKKOS_INLINE_FUNCTION explicit Bitset3D(value_type init) : data(init & mask_value()) {}

    KOKKOS_INLINE_FUNCTION bool get(std::integral auto k, std::integral auto j, std::integral auto i) const {
      if constexpr (yakl::kokkos_bounds_debug) {
        if (k < 0 || k >= NZ || j < 0 || j >= NY || i < 0 || i >= NX) Kokkos::abort("Bitset3D: Index out of bounds");
      }
      return (data >> (k * NY * NX + j * NX + i)) & value_type{1};
    }

    KOKKOS_INLINE_FUNCTION void set(std::integral auto k, std::integral auto j, std::integral auto i,
                                   bool value) const {
      if constexpr (yakl::kokkos_bounds_debug) {
        if (k < 0 || k >= NZ || j < 0 || j >= NY || i < 0 || i >= NX) Kokkos::abort("Bitset3D: Index out of bounds");
      }
      if (value) data |= value_type{1} << (k * NY * NX + j * NX + i);
      else       data &= ~(value_type{1} << (k * NY * NX + j * NX + i));
    }

    KOKKOS_INLINE_FUNCTION void reset() const { data = 0; }
    KOKKOS_INLINE_FUNCTION bool any() const { return (data & mask_value()) != 0; }
    KOKKOS_INLINE_FUNCTION bool none() const { return (data & mask_value()) == 0; }

    KOKKOS_INLINE_FUNCTION bool all() const {
      if constexpr (SIZE == WORD_BITS) return data == ~value_type{0};
      else return (data & mask_value()) == mask_value();
    }

    KOKKOS_INLINE_FUNCTION bool mixed() const { return any() && !all(); }

    KOKKOS_INLINE_FUNCTION size_t count() const {
      value_type bits = data & mask_value();
      return static_cast<size_t>(Kokkos::popcount(bits));
    }

    template <class FP = double>
    KOKKOS_INLINE_FUNCTION FP fraction() const { return static_cast<FP>(count()) / static_cast<FP>(SIZE); }

    KOKKOS_INLINE_FUNCTION bool operator==(Bitset3D const &other) const {
      return (data & mask_value()) == (other.data & mask_value());
    }
    KOKKOS_INLINE_FUNCTION bool operator!=(Bitset3D const &other) const { return !(*this == other); }

    KOKKOS_INLINE_FUNCTION void invert() const {
      if constexpr (SIZE == WORD_BITS) data = ~data;
      else data = ~data & mask_value();
    }
  };
}
