#pragma once

#include <concepts>
#include <cstdint>
#include <type_traits>
#include "main_header.h"

namespace core {

  template <std::integral auto N> struct BitSetType;
  template <std::integral auto N> requires (N==1)          struct BitSetType<N> { using type = bool;          };
  template <std::integral auto N> requires (N>1  && N<=8 ) struct BitSetType<N> { using type = std::uint8_t;  };
  template <std::integral auto N> requires (N>8  && N<=16) struct BitSetType<N> { using type = std::uint16_t; };
  template <std::integral auto N> requires (N>16 && N<=32) struct BitSetType<N> { using type = std::uint32_t; };
  template <std::integral auto N> requires (N>32 && N<=64) struct BitSetType<N> { using type = std::uint64_t; };


  // IMPORTANT: The underlying data must be set to zero initially to ensure correct behavior of the bitset.
  //            This is especially important with the Bitset3D(value_type init) constructor.
  //            When creating an Array or View using the value_type, those values must be initialized to zero.
  //            This choice was made to minimize runtime overhead bit masking operations.
  template <std::integral auto NZ, std::integral auto NY, std::integral auto NX>
    requires (NZ > 0 && NY > 0 && NX > 0 && NX * NY * NZ <= 64)
  class Bitset3D {
    public:
    size_t     static constexpr SIZE       = NZ * NY * NX;
    using                       value_type = typename BitSetType<SIZE>::type;
    size_t     static constexpr WORD_BITS  = sizeof(value_type) * 8;
    value_type static constexpr MASK       = (SIZE==WORD_BITS) ? ~value_type{0} : (value_type{1} << SIZE) - 1;
    value_type static constexpr full_val   = MASK;
    value_type static constexpr zero_val   = value_type{0};
    value_type static constexpr reset_val  = value_type{0};
    private:
    value_type mutable data;

    public:

    KOKKOS_INLINE_FUNCTION            Bitset3D (                ) : data(reset_val) {}
    KOKKOS_INLINE_FUNCTION            Bitset3D (Bitset3D const &) = default;
    KOKKOS_INLINE_FUNCTION            Bitset3D (Bitset3D &&     ) = default;
    KOKKOS_INLINE_FUNCTION Bitset3D & operator=(Bitset3D const &) = default;
    KOKKOS_INLINE_FUNCTION Bitset3D & operator=(Bitset3D &&     ) = default;
    KOKKOS_INLINE_FUNCTION            ~Bitset3D(                ) = default;
    KOKKOS_INLINE_FUNCTION explicit   Bitset3D (value_type init ) : data(init) {
      if constexpr (yakl::kokkos_debug) {
        if constexpr (SIZE < WORD_BITS) {
          if ((init & MASK) != init) Kokkos::abort("Bitset3D: Bits beyond SIZE must be zero");
        }
      }
    }

    KOKKOS_INLINE_FUNCTION value_type get() const { return data; }

    KOKKOS_INLINE_FUNCTION bool get(std::integral auto k, std::integral auto j, std::integral auto i) const {
      if constexpr (yakl::kokkos_bounds_debug) {
        if (k < 0 || k >= NZ || j < 0 || j >= NY || i < 0 || i >= NX) Kokkos::abort("Bitset3D: Index out of bounds");
      }
      if constexpr (SIZE == 1) { return data; }
      else                     { return (data >> (k * NY * NX + j * NX + i)) & value_type{1}; }
    }

    KOKKOS_INLINE_FUNCTION void set(std::integral auto k, std::integral auto j, std::integral auto i,
                                   bool value) const {
      if constexpr (yakl::kokkos_bounds_debug) {
        if (k < 0 || k >= NZ || j < 0 || j >= NY || i < 0 || i >= NX) Kokkos::abort("Bitset3D: Index out of bounds");
      }
      if constexpr (SIZE == 1) {
        data = value;
      } else {
        if (value) data |=   value_type{1} << (k * NY * NX + j * NX + i);
        else       data &= ~(value_type{1} << (k * NY * NX + j * NX + i));
      }
    }

    KOKKOS_INLINE_FUNCTION void reset() const {
      data = reset_val;
    }

    KOKKOS_INLINE_FUNCTION void set_all(bool value) const {
      if (value) data = MASK;
      else       data = reset_val;
    }

    KOKKOS_INLINE_FUNCTION bool any() const {
      if constexpr (SIZE == 1) { return data;      }
      else                     { return data != 0; }
    }

    KOKKOS_INLINE_FUNCTION bool none() const {
      if constexpr (SIZE == 1) { return !data;     }
      else                     { return data == 0; }
    }

    KOKKOS_INLINE_FUNCTION bool all() const { return data == MASK; }

    KOKKOS_INLINE_FUNCTION bool mixed() const { return any() && !all(); }

    KOKKOS_INLINE_FUNCTION size_t count() const {
      if constexpr (SIZE == 1) { return data ? 1 : 0; }
      else { return static_cast<size_t>(Kokkos::popcount(static_cast<value_type>(data))); }
    }

    template <class FP = double>
    KOKKOS_INLINE_FUNCTION FP fraction() const { return static_cast<FP>(count()) / static_cast<FP>(SIZE); }

    KOKKOS_INLINE_FUNCTION bool operator==(Bitset3D const &other) const { return data == other.data; }
    KOKKOS_INLINE_FUNCTION bool operator!=(Bitset3D const &other) const { return data != other.data; }

    KOKKOS_INLINE_FUNCTION void invert() const {
      if constexpr (SIZE == 1)         { data = !data; }
      else if constexpr (SIZE == WORD_BITS) { data = static_cast<value_type>(~data); }
      else                                  { data = static_cast<value_type>(~data & MASK); }
    }
  };
}
