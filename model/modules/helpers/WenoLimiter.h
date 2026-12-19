
#pragma once

template <class real, int ord> struct WenoLimiter;


template <class real> struct WenoLimiter<real,3> {
  static KOKKOS_INLINE_FUNCTION void value_based(SArray<real,3> const & v, real &L, real &R, bool immL, bool immR) {
    real TV0 = v(0)*v(0) - static_cast<real>(2.0000000000000000)*v(0)*v(1) + v(1)*v(1);
    real TV1 = v(1)*v(1) - static_cast<real>(2.0000000000000000)*v(1)*v(2) + v(2)*v(2);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1);
    TV0 *= r_sm;
    TV1 *= r_sm;
    if (immL) TV1 = std::max(TV0,TV1);
    if (immR) TV0 = std::max(TV0,TV1);
    TV0 *= TV0;
    TV1 *= TV1;
    // L Edge
    real w0 = static_cast<real>(0.66666666666666667)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.33333333333333333)/std::max(TV1,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1);
    w0 *= r_sm;
    w1 *= r_sm;
    real L0 = static_cast<real>(0.50000000000000000)*v(0) + static_cast<real>(0.50000000000000000)*v(1);
    real L1 = static_cast<real>(1.5000000000000000)*v(1) - static_cast<real>(0.50000000000000000)*v(2);
    L = w0*L0 + w1*L1;
    // R Edge
    w0 = static_cast<real>(0.33333333333333333)/std::max(TV0,static_cast<real>(1.e-20));
    w1 = static_cast<real>(0.66666666666666667)/std::max(TV1,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1);
    w0 *= r_sm;
    w1 *= r_sm;
    real R0 = -static_cast<real>(0.50000000000000000)*v(0) + static_cast<real>(1.5000000000000000)*v(1);
    real R1 = static_cast<real>(0.50000000000000000)*v(1) + static_cast<real>(0.50000000000000000)*v(2);
    R = w0*R0 + w1*R1;
  }
  static KOKKOS_INLINE_FUNCTION void value_based_L(SArray<real,3> const & v, real &L, bool immL, bool immR) {
    real TV0 = v(0)*v(0) - static_cast<real>(2.0000000000000000)*v(0)*v(1) + v(1)*v(1);
    real TV1 = v(1)*v(1) - static_cast<real>(2.0000000000000000)*v(1)*v(2) + v(2)*v(2);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1);
    TV0 *= r_sm;
    TV1 *= r_sm;
    if (immL) TV1 = std::max(TV0,TV1);
    if (immR) TV0 = std::max(TV0,TV1);
    TV0 *= TV0;
    TV1 *= TV1;
    // L Edge
    real w0 = static_cast<real>(0.66666666666666667)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.33333333333333333)/std::max(TV1,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1);
    w0 *= r_sm;
    w1 *= r_sm;
    real L0 = static_cast<real>(0.50000000000000000)*v(0) + static_cast<real>(0.50000000000000000)*v(1);
    real L1 = static_cast<real>(1.5000000000000000)*v(1) - static_cast<real>(0.50000000000000000)*v(2);
    L = w0*L0 + w1*L1;
  }
  static KOKKOS_INLINE_FUNCTION void value_based_R(SArray<real,3> const & v, real &R, bool immL, bool immR) {
    real TV0 = v(0)*v(0) - static_cast<real>(2.0000000000000000)*v(0)*v(1) + v(1)*v(1);
    real TV1 = v(1)*v(1) - static_cast<real>(2.0000000000000000)*v(1)*v(2) + v(2)*v(2);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1);
    TV0 *= r_sm;
    TV1 *= r_sm;
    if (immL) TV1 = std::max(TV0,TV1);
    if (immR) TV0 = std::max(TV0,TV1);
    TV0 *= TV0;
    TV1 *= TV1;
    // R Edge
    real w0 = static_cast<real>(0.33333333333333333)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.66666666666666667)/std::max(TV1,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1);
    w0 *= r_sm;
    w1 *= r_sm;
    real R0 = -static_cast<real>(0.50000000000000000)*v(0) + static_cast<real>(1.5000000000000000)*v(1);
    real R1 = static_cast<real>(0.50000000000000000)*v(1) + static_cast<real>(0.50000000000000000)*v(2);
    R = w0*R0 + w1*R1;
  }
};


template <class real> struct WenoLimiter<real,5> {
  static KOKKOS_INLINE_FUNCTION void value_based(SArray<real,5> const & v, real &L, real &R, bool immL, bool immR) {
    real TV0 = static_cast<real>(1.3333333333333333)*v(0)*v(0) - static_cast<real>(6.3333333333333333)*v(0)*v(1) + static_cast<real>(3.6666666666666667)*v(0)*v(2) + static_cast<real>(8.3333333333333333)*v(1)*v(1) - static_cast<real>(10.333333333333333)*v(1)*v(2) + static_cast<real>(3.3333333333333333)*v(2)*v(2);
    real TV1 = static_cast<real>(1.3333333333333333)*v(1)*v(1) - static_cast<real>(4.3333333333333333)*v(1)*v(2) + static_cast<real>(1.6666666666666667)*v(1)*v(3) + static_cast<real>(4.3333333333333333)*v(2)*v(2) - static_cast<real>(4.3333333333333333)*v(2)*v(3) + static_cast<real>(1.3333333333333333)*v(3)*v(3);
    real TV2 = static_cast<real>(3.3333333333333333)*v(2)*v(2) - static_cast<real>(10.333333333333333)*v(2)*v(3) + static_cast<real>(3.6666666666666667)*v(2)*v(4) + static_cast<real>(8.3333333333333333)*v(3)*v(3) - static_cast<real>(6.3333333333333333)*v(3)*v(4) + static_cast<real>(1.3333333333333333)*v(4)*v(4);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    TV2 = std::abs(TV2);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1 + TV2);
    TV0 *= r_sm;
    TV1 *= r_sm;
    TV2 *= r_sm;
    if (TV0==0) TV0 = std::min(TV1,TV2);
    if (TV2==0) TV2 = std::min(TV0,TV1);
    if (immL) TV2 = std::max(TV0,std::max(TV1,TV2));
    if (immR) TV0 = std::max(TV0,std::max(TV1,TV2));
    TV0 *= TV0;
    TV1 *= TV1;
    TV2 *= TV2;
    // L Edge
    real w0 = static_cast<real>(0.30000000000000000)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.60000000000000000)/std::max(TV1,static_cast<real>(1.e-20));
    real w2 = static_cast<real>(0.10000000000000000)/std::max(TV2,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    real L0 = -static_cast<real>(0.16666666666666667)*v(0) + static_cast<real>(0.83333333333333333)*v(1) + static_cast<real>(0.33333333333333333)*v(2);
    real L1 = static_cast<real>(0.33333333333333333)*v(1) + static_cast<real>(0.83333333333333333)*v(2) - static_cast<real>(0.16666666666666667)*v(3);
    real L2 = static_cast<real>(1.8333333333333333)*v(2) - static_cast<real>(1.1666666666666667)*v(3) + static_cast<real>(0.33333333333333333)*v(4);
    L = w0*L0 + w1*L1 + w2*L2;
    // R Edge
    w0 = static_cast<real>(0.10000000000000000)/std::max(TV0,static_cast<real>(1.e-20));
    w1 = static_cast<real>(0.60000000000000000)/std::max(TV1,static_cast<real>(1.e-20));
    w2 = static_cast<real>(0.30000000000000000)/std::max(TV2,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    real R0 = static_cast<real>(0.33333333333333333)*v(0) - static_cast<real>(1.1666666666666667)*v(1) + static_cast<real>(1.8333333333333333)*v(2);
    real R1 = -static_cast<real>(0.16666666666666667)*v(1) + static_cast<real>(0.83333333333333333)*v(2) + static_cast<real>(0.33333333333333333)*v(3);
    real R2 = static_cast<real>(0.33333333333333333)*v(2) + static_cast<real>(0.83333333333333333)*v(3) - static_cast<real>(0.16666666666666667)*v(4);
    R = w0*R0 + w1*R1 + w2*R2;
  }
  static KOKKOS_INLINE_FUNCTION void value_based_L(SArray<real,5> const & v, real &L, bool immL, bool immR) {
    real TV0 = static_cast<real>(1.3333333333333333)*v(0)*v(0) - static_cast<real>(6.3333333333333333)*v(0)*v(1) + static_cast<real>(3.6666666666666667)*v(0)*v(2) + static_cast<real>(8.3333333333333333)*v(1)*v(1) - static_cast<real>(10.333333333333333)*v(1)*v(2) + static_cast<real>(3.3333333333333333)*v(2)*v(2);
    real TV1 = static_cast<real>(1.3333333333333333)*v(1)*v(1) - static_cast<real>(4.3333333333333333)*v(1)*v(2) + static_cast<real>(1.6666666666666667)*v(1)*v(3) + static_cast<real>(4.3333333333333333)*v(2)*v(2) - static_cast<real>(4.3333333333333333)*v(2)*v(3) + static_cast<real>(1.3333333333333333)*v(3)*v(3);
    real TV2 = static_cast<real>(3.3333333333333333)*v(2)*v(2) - static_cast<real>(10.333333333333333)*v(2)*v(3) + static_cast<real>(3.6666666666666667)*v(2)*v(4) + static_cast<real>(8.3333333333333333)*v(3)*v(3) - static_cast<real>(6.3333333333333333)*v(3)*v(4) + static_cast<real>(1.3333333333333333)*v(4)*v(4);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    TV2 = std::abs(TV2);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1 + TV2);
    TV0 *= r_sm;
    TV1 *= r_sm;
    TV2 *= r_sm;
    if (TV0==0) TV0 = std::min(TV1,TV2);
    if (TV2==0) TV2 = std::min(TV0,TV1);
    if (immL) TV2 = std::max(TV0,std::max(TV1,TV2));
    if (immR) TV0 = std::max(TV0,std::max(TV1,TV2));
    TV0 *= TV0;
    TV1 *= TV1;
    TV2 *= TV2;
    // L Edge
    real w0 = static_cast<real>(0.30000000000000000)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.60000000000000000)/std::max(TV1,static_cast<real>(1.e-20));
    real w2 = static_cast<real>(0.10000000000000000)/std::max(TV2,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    real L0 = -static_cast<real>(0.16666666666666667)*v(0) + static_cast<real>(0.83333333333333333)*v(1) + static_cast<real>(0.33333333333333333)*v(2);
    real L1 = static_cast<real>(0.33333333333333333)*v(1) + static_cast<real>(0.83333333333333333)*v(2) - static_cast<real>(0.16666666666666667)*v(3);
    real L2 = static_cast<real>(1.8333333333333333)*v(2) - static_cast<real>(1.1666666666666667)*v(3) + static_cast<real>(0.33333333333333333)*v(4);
    L = w0*L0 + w1*L1 + w2*L2;
  }
  static KOKKOS_INLINE_FUNCTION void value_based_R(SArray<real,5> const & v, real &R, bool immL, bool immR) {
    real TV0 = static_cast<real>(1.3333333333333333)*v(0)*v(0) - static_cast<real>(6.3333333333333333)*v(0)*v(1) + static_cast<real>(3.6666666666666667)*v(0)*v(2) + static_cast<real>(8.3333333333333333)*v(1)*v(1) - static_cast<real>(10.333333333333333)*v(1)*v(2) + static_cast<real>(3.3333333333333333)*v(2)*v(2);
    real TV1 = static_cast<real>(1.3333333333333333)*v(1)*v(1) - static_cast<real>(4.3333333333333333)*v(1)*v(2) + static_cast<real>(1.6666666666666667)*v(1)*v(3) + static_cast<real>(4.3333333333333333)*v(2)*v(2) - static_cast<real>(4.3333333333333333)*v(2)*v(3) + static_cast<real>(1.3333333333333333)*v(3)*v(3);
    real TV2 = static_cast<real>(3.3333333333333333)*v(2)*v(2) - static_cast<real>(10.333333333333333)*v(2)*v(3) + static_cast<real>(3.6666666666666667)*v(2)*v(4) + static_cast<real>(8.3333333333333333)*v(3)*v(3) - static_cast<real>(6.3333333333333333)*v(3)*v(4) + static_cast<real>(1.3333333333333333)*v(4)*v(4);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    TV2 = std::abs(TV2);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1 + TV2);
    TV0 *= r_sm;
    TV1 *= r_sm;
    TV2 *= r_sm;
    if (TV0==0) TV0 = std::min(TV1,TV2);
    if (TV2==0) TV2 = std::min(TV0,TV1);
    if (immL) TV2 = std::max(TV0,std::max(TV1,TV2));
    if (immR) TV0 = std::max(TV0,std::max(TV1,TV2));
    TV0 *= TV0;
    TV1 *= TV1;
    TV2 *= TV2;
    // R Edge
    real w0 = static_cast<real>(0.10000000000000000)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.60000000000000000)/std::max(TV1,static_cast<real>(1.e-20));
    real w2 = static_cast<real>(0.30000000000000000)/std::max(TV2,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    real R0 = static_cast<real>(0.33333333333333333)*v(0) - static_cast<real>(1.1666666666666667)*v(1) + static_cast<real>(1.8333333333333333)*v(2);
    real R1 = -static_cast<real>(0.16666666666666667)*v(1) + static_cast<real>(0.83333333333333333)*v(2) + static_cast<real>(0.33333333333333333)*v(3);
    real R2 = static_cast<real>(0.33333333333333333)*v(2) + static_cast<real>(0.83333333333333333)*v(3) - static_cast<real>(0.16666666666666667)*v(4);
    R = w0*R0 + w1*R1 + w2*R2;
  }
};


template <class real> struct WenoLimiter<real,7> {
  static KOKKOS_INLINE_FUNCTION void value_based(SArray<real,7> const & v, real &L, real &R, bool immL, bool immR) {
    real TV0 = static_cast<real>(2.2791666666666667)*v(0)*v(0) - static_cast<real>(16.175000000000000)*v(0)*v(1) + static_cast<real>(19.341666666666667)*v(0)*v(2) - static_cast<real>(7.7250000000000000)*v(0)*v(3) + static_cast<real>(29.345833333333333)*v(1)*v(1) - static_cast<real>(71.858333333333333)*v(1)*v(2) + static_cast<real>(29.341666666666667)*v(1)*v(3) + static_cast<real>(45.845833333333333)*v(2)*v(2) - static_cast<real>(39.175000000000000)*v(2)*v(3) + static_cast<real>(8.7791666666666667)*v(3)*v(3);
    real TV1 = static_cast<real>(1.1125000000000000)*v(1)*v(1) - static_cast<real>(6.8416666666666667)*v(1)*v(2) + static_cast<real>(6.6750000000000000)*v(1)*v(3) - static_cast<real>(2.0583333333333333)*v(1)*v(4) + static_cast<real>(11.845833333333333)*v(2)*v(2) - static_cast<real>(24.858333333333333)*v(2)*v(3) + static_cast<real>(8.0083333333333333)*v(2)*v(4) + static_cast<real>(14.345833333333333)*v(3)*v(3) - static_cast<real>(10.508333333333333)*v(3)*v(4) + static_cast<real>(2.2791666666666667)*v(4)*v(4);
    real TV2 = static_cast<real>(2.2791666666666667)*v(2)*v(2) - static_cast<real>(10.508333333333333)*v(2)*v(3) + static_cast<real>(8.0083333333333333)*v(2)*v(4) - static_cast<real>(2.0583333333333333)*v(2)*v(5) + static_cast<real>(14.345833333333333)*v(3)*v(3) - static_cast<real>(24.858333333333333)*v(3)*v(4) + static_cast<real>(6.6750000000000000)*v(3)*v(5) + static_cast<real>(11.845833333333333)*v(4)*v(4) - static_cast<real>(6.8416666666666667)*v(4)*v(5) + static_cast<real>(1.1125000000000000)*v(5)*v(5);
    real TV3 = static_cast<real>(8.7791666666666667)*v(3)*v(3) - static_cast<real>(39.175000000000000)*v(3)*v(4) + static_cast<real>(29.341666666666667)*v(3)*v(5) - static_cast<real>(7.7250000000000000)*v(3)*v(6) + static_cast<real>(45.845833333333333)*v(4)*v(4) - static_cast<real>(71.858333333333333)*v(4)*v(5) + static_cast<real>(19.341666666666667)*v(4)*v(6) + static_cast<real>(29.345833333333333)*v(5)*v(5) - static_cast<real>(16.175000000000000)*v(5)*v(6) + static_cast<real>(2.2791666666666667)*v(6)*v(6);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    TV2 = std::abs(TV2);
    TV3 = std::abs(TV3);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1 + TV2 + TV3);
    TV0 *= r_sm;
    TV1 *= r_sm;
    TV2 *= r_sm;
    TV3 *= r_sm;
    if (TV0==0) TV0 = std::min(TV1,std::min(TV2,TV3));
    if (TV3==0) TV3 = std::min(TV0,std::min(TV1,TV2));
    if (immL) TV3 = std::max(TV0,std::max(TV1,std::max(TV2,TV3)));
    if (immR) TV0 = std::max(TV0,std::max(TV1,std::max(TV2,TV3)));
    TV0 *= TV0;
    TV1 *= TV1;
    TV2 *= TV2;
    TV3 *= TV3;
    // L Edge
    real w0 = static_cast<real>(0.11428571428571429)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.51428571428571429)/std::max(TV1,static_cast<real>(1.e-20));
    real w2 = static_cast<real>(0.34285714285714286)/std::max(TV2,static_cast<real>(1.e-20));
    real w3 = static_cast<real>(0.028571428571428571)/std::max(TV3,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2 + w3);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    w3 *= r_sm;
    real L0 = static_cast<real>(0.083333333333333333)*v(0) - static_cast<real>(0.41666666666666667)*v(1) + static_cast<real>(1.0833333333333333)*v(2) + static_cast<real>(0.25000000000000000)*v(3);
    real L1 = -static_cast<real>(0.083333333333333333)*v(1) + static_cast<real>(0.58333333333333333)*v(2) + static_cast<real>(0.58333333333333333)*v(3) - static_cast<real>(0.083333333333333333)*v(4);
    real L2 = static_cast<real>(0.25000000000000000)*v(2) + static_cast<real>(1.0833333333333333)*v(3) - static_cast<real>(0.41666666666666667)*v(4) + static_cast<real>(0.083333333333333333)*v(5);
    real L3 = static_cast<real>(2.0833333333333333)*v(3) - static_cast<real>(1.9166666666666667)*v(4) + static_cast<real>(1.0833333333333333)*v(5) - static_cast<real>(0.25000000000000000)*v(6);
    L = w0*L0 + w1*L1 + w2*L2 + w3*L3;
    // R Edge
    w0 = static_cast<real>(0.028571428571428571)/std::max(TV0,static_cast<real>(1.e-20));
    w1 = static_cast<real>(0.34285714285714286)/std::max(TV1,static_cast<real>(1.e-20));
    w2 = static_cast<real>(0.51428571428571429)/std::max(TV2,static_cast<real>(1.e-20));
    w3 = static_cast<real>(0.11428571428571429)/std::max(TV3,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2 + w3);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    w3 *= r_sm;
    real R0 = -static_cast<real>(0.25000000000000000)*v(0) + static_cast<real>(1.0833333333333333)*v(1) - static_cast<real>(1.9166666666666667)*v(2) + static_cast<real>(2.0833333333333333)*v(3);
    real R1 = static_cast<real>(0.083333333333333333)*v(1) - static_cast<real>(0.41666666666666667)*v(2) + static_cast<real>(1.0833333333333333)*v(3) + static_cast<real>(0.25000000000000000)*v(4);
    real R2 = -static_cast<real>(0.083333333333333333)*v(2) + static_cast<real>(0.58333333333333333)*v(3) + static_cast<real>(0.58333333333333333)*v(4) - static_cast<real>(0.083333333333333333)*v(5);
    real R3 = static_cast<real>(0.25000000000000000)*v(3) + static_cast<real>(1.0833333333333333)*v(4) - static_cast<real>(0.41666666666666667)*v(5) + static_cast<real>(0.083333333333333333)*v(6);
    R = w0*R0 + w1*R1 + w2*R2 + w3*R3;
  }
  static KOKKOS_INLINE_FUNCTION void value_based_L(SArray<real,7> const & v, real &L, bool immL, bool immR) {
    real TV0 = static_cast<real>(2.2791666666666667)*v(0)*v(0) - static_cast<real>(16.175000000000000)*v(0)*v(1) + static_cast<real>(19.341666666666667)*v(0)*v(2) - static_cast<real>(7.7250000000000000)*v(0)*v(3) + static_cast<real>(29.345833333333333)*v(1)*v(1) - static_cast<real>(71.858333333333333)*v(1)*v(2) + static_cast<real>(29.341666666666667)*v(1)*v(3) + static_cast<real>(45.845833333333333)*v(2)*v(2) - static_cast<real>(39.175000000000000)*v(2)*v(3) + static_cast<real>(8.7791666666666667)*v(3)*v(3);
    real TV1 = static_cast<real>(1.1125000000000000)*v(1)*v(1) - static_cast<real>(6.8416666666666667)*v(1)*v(2) + static_cast<real>(6.6750000000000000)*v(1)*v(3) - static_cast<real>(2.0583333333333333)*v(1)*v(4) + static_cast<real>(11.845833333333333)*v(2)*v(2) - static_cast<real>(24.858333333333333)*v(2)*v(3) + static_cast<real>(8.0083333333333333)*v(2)*v(4) + static_cast<real>(14.345833333333333)*v(3)*v(3) - static_cast<real>(10.508333333333333)*v(3)*v(4) + static_cast<real>(2.2791666666666667)*v(4)*v(4);
    real TV2 = static_cast<real>(2.2791666666666667)*v(2)*v(2) - static_cast<real>(10.508333333333333)*v(2)*v(3) + static_cast<real>(8.0083333333333333)*v(2)*v(4) - static_cast<real>(2.0583333333333333)*v(2)*v(5) + static_cast<real>(14.345833333333333)*v(3)*v(3) - static_cast<real>(24.858333333333333)*v(3)*v(4) + static_cast<real>(6.6750000000000000)*v(3)*v(5) + static_cast<real>(11.845833333333333)*v(4)*v(4) - static_cast<real>(6.8416666666666667)*v(4)*v(5) + static_cast<real>(1.1125000000000000)*v(5)*v(5);
    real TV3 = static_cast<real>(8.7791666666666667)*v(3)*v(3) - static_cast<real>(39.175000000000000)*v(3)*v(4) + static_cast<real>(29.341666666666667)*v(3)*v(5) - static_cast<real>(7.7250000000000000)*v(3)*v(6) + static_cast<real>(45.845833333333333)*v(4)*v(4) - static_cast<real>(71.858333333333333)*v(4)*v(5) + static_cast<real>(19.341666666666667)*v(4)*v(6) + static_cast<real>(29.345833333333333)*v(5)*v(5) - static_cast<real>(16.175000000000000)*v(5)*v(6) + static_cast<real>(2.2791666666666667)*v(6)*v(6);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    TV2 = std::abs(TV2);
    TV3 = std::abs(TV3);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1 + TV2 + TV3);
    TV0 *= r_sm;
    TV1 *= r_sm;
    TV2 *= r_sm;
    TV3 *= r_sm;
    if (TV0==0) TV0 = std::min(TV1,std::min(TV2,TV3));
    if (TV3==0) TV3 = std::min(TV0,std::min(TV1,TV2));
    if (immL) TV3 = std::max(TV0,std::max(TV1,std::max(TV2,TV3)));
    if (immR) TV0 = std::max(TV0,std::max(TV1,std::max(TV2,TV3)));
    TV0 *= TV0;
    TV1 *= TV1;
    TV2 *= TV2;
    TV3 *= TV3;
    // L Edge
    real w0 = static_cast<real>(0.11428571428571429)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.51428571428571429)/std::max(TV1,static_cast<real>(1.e-20));
    real w2 = static_cast<real>(0.34285714285714286)/std::max(TV2,static_cast<real>(1.e-20));
    real w3 = static_cast<real>(0.028571428571428571)/std::max(TV3,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2 + w3);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    w3 *= r_sm;
    real L0 = static_cast<real>(0.083333333333333333)*v(0) - static_cast<real>(0.41666666666666667)*v(1) + static_cast<real>(1.0833333333333333)*v(2) + static_cast<real>(0.25000000000000000)*v(3);
    real L1 = -static_cast<real>(0.083333333333333333)*v(1) + static_cast<real>(0.58333333333333333)*v(2) + static_cast<real>(0.58333333333333333)*v(3) - static_cast<real>(0.083333333333333333)*v(4);
    real L2 = static_cast<real>(0.25000000000000000)*v(2) + static_cast<real>(1.0833333333333333)*v(3) - static_cast<real>(0.41666666666666667)*v(4) + static_cast<real>(0.083333333333333333)*v(5);
    real L3 = static_cast<real>(2.0833333333333333)*v(3) - static_cast<real>(1.9166666666666667)*v(4) + static_cast<real>(1.0833333333333333)*v(5) - static_cast<real>(0.25000000000000000)*v(6);
    L = w0*L0 + w1*L1 + w2*L2 + w3*L3;
  }
  static KOKKOS_INLINE_FUNCTION void value_based_R(SArray<real,7> const & v, real &R, bool immL, bool immR) {
    real TV0 = static_cast<real>(2.2791666666666667)*v(0)*v(0) - static_cast<real>(16.175000000000000)*v(0)*v(1) + static_cast<real>(19.341666666666667)*v(0)*v(2) - static_cast<real>(7.7250000000000000)*v(0)*v(3) + static_cast<real>(29.345833333333333)*v(1)*v(1) - static_cast<real>(71.858333333333333)*v(1)*v(2) + static_cast<real>(29.341666666666667)*v(1)*v(3) + static_cast<real>(45.845833333333333)*v(2)*v(2) - static_cast<real>(39.175000000000000)*v(2)*v(3) + static_cast<real>(8.7791666666666667)*v(3)*v(3);
    real TV1 = static_cast<real>(1.1125000000000000)*v(1)*v(1) - static_cast<real>(6.8416666666666667)*v(1)*v(2) + static_cast<real>(6.6750000000000000)*v(1)*v(3) - static_cast<real>(2.0583333333333333)*v(1)*v(4) + static_cast<real>(11.845833333333333)*v(2)*v(2) - static_cast<real>(24.858333333333333)*v(2)*v(3) + static_cast<real>(8.0083333333333333)*v(2)*v(4) + static_cast<real>(14.345833333333333)*v(3)*v(3) - static_cast<real>(10.508333333333333)*v(3)*v(4) + static_cast<real>(2.2791666666666667)*v(4)*v(4);
    real TV2 = static_cast<real>(2.2791666666666667)*v(2)*v(2) - static_cast<real>(10.508333333333333)*v(2)*v(3) + static_cast<real>(8.0083333333333333)*v(2)*v(4) - static_cast<real>(2.0583333333333333)*v(2)*v(5) + static_cast<real>(14.345833333333333)*v(3)*v(3) - static_cast<real>(24.858333333333333)*v(3)*v(4) + static_cast<real>(6.6750000000000000)*v(3)*v(5) + static_cast<real>(11.845833333333333)*v(4)*v(4) - static_cast<real>(6.8416666666666667)*v(4)*v(5) + static_cast<real>(1.1125000000000000)*v(5)*v(5);
    real TV3 = static_cast<real>(8.7791666666666667)*v(3)*v(3) - static_cast<real>(39.175000000000000)*v(3)*v(4) + static_cast<real>(29.341666666666667)*v(3)*v(5) - static_cast<real>(7.7250000000000000)*v(3)*v(6) + static_cast<real>(45.845833333333333)*v(4)*v(4) - static_cast<real>(71.858333333333333)*v(4)*v(5) + static_cast<real>(19.341666666666667)*v(4)*v(6) + static_cast<real>(29.345833333333333)*v(5)*v(5) - static_cast<real>(16.175000000000000)*v(5)*v(6) + static_cast<real>(2.2791666666666667)*v(6)*v(6);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    TV2 = std::abs(TV2);
    TV3 = std::abs(TV3);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1 + TV2 + TV3);
    TV0 *= r_sm;
    TV1 *= r_sm;
    TV2 *= r_sm;
    TV3 *= r_sm;
    if (TV0==0) TV0 = std::min(TV1,std::min(TV2,TV3));
    if (TV3==0) TV3 = std::min(TV0,std::min(TV1,TV2));
    if (immL) TV3 = std::max(TV0,std::max(TV1,std::max(TV2,TV3)));
    if (immR) TV0 = std::max(TV0,std::max(TV1,std::max(TV2,TV3)));
    TV0 *= TV0;
    TV1 *= TV1;
    TV2 *= TV2;
    TV3 *= TV3;
    // R Edge
    real w0 = static_cast<real>(0.028571428571428571)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.34285714285714286)/std::max(TV1,static_cast<real>(1.e-20));
    real w2 = static_cast<real>(0.51428571428571429)/std::max(TV2,static_cast<real>(1.e-20));
    real w3 = static_cast<real>(0.11428571428571429)/std::max(TV3,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2 + w3);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    w3 *= r_sm;
    real R0 = -static_cast<real>(0.25000000000000000)*v(0) + static_cast<real>(1.0833333333333333)*v(1) - static_cast<real>(1.9166666666666667)*v(2) + static_cast<real>(2.0833333333333333)*v(3);
    real R1 = static_cast<real>(0.083333333333333333)*v(1) - static_cast<real>(0.41666666666666667)*v(2) + static_cast<real>(1.0833333333333333)*v(3) + static_cast<real>(0.25000000000000000)*v(4);
    real R2 = -static_cast<real>(0.083333333333333333)*v(2) + static_cast<real>(0.58333333333333333)*v(3) + static_cast<real>(0.58333333333333333)*v(4) - static_cast<real>(0.083333333333333333)*v(5);
    real R3 = static_cast<real>(0.25000000000000000)*v(3) + static_cast<real>(1.0833333333333333)*v(4) - static_cast<real>(0.41666666666666667)*v(5) + static_cast<real>(0.083333333333333333)*v(6);
    R = w0*R0 + w1*R1 + w2*R2 + w3*R3;
  }
};


template <class real> struct WenoLimiter<real,9> {
  static KOKKOS_INLINE_FUNCTION void value_based(SArray<real,9> const & v, real &L, real &R, bool immL, bool immR) {
    real TV0 = static_cast<real>(4.4956349206349206)*v(0)*v(0) - static_cast<real>(41.369246031746032)*v(0)*v(1) + static_cast<real>(72.393452380952381)*v(0)*v(2) - static_cast<real>(57.144246031746032)*v(0)*v(3) + static_cast<real>(17.128769841269841)*v(0)*v(4) + static_cast<real>(95.825992063492063)*v(1)*v(1) - static_cast<real>(338.17380952380952)*v(1)*v(2) + static_cast<real>(269.53531746031746)*v(1)*v(3) - static_cast<real>(81.644246031746032)*v(1)*v(4) + static_cast<real>(301.86369047619048)*v(2)*v(2) - static_cast<real>(488.50714285714286)*v(2)*v(3) + static_cast<real>(150.56011904761905)*v(2)*v(4) + static_cast<real>(202.49265873015873)*v(3)*v(3) - static_cast<real>(128.86924603174603)*v(3)*v(4) + static_cast<real>(21.412301587301587)*v(4)*v(4);
    real TV1 = static_cast<real>(1.3706349206349206)*v(1)*v(1) - static_cast<real>(12.077579365079365)*v(1)*v(2) + static_cast<real>(19.685119047619048)*v(1)*v(3) - static_cast<real>(13.935912698412698)*v(1)*v(4) + static_cast<real>(3.5871031746031746)*v(1)*v(5) + static_cast<real>(27.492658730158730)*v(2)*v(2) - static_cast<real>(92.257142857142857)*v(2)*v(3) + static_cast<real>(66.868650793650794)*v(2)*v(4) - static_cast<real>(17.519246031746032)*v(2)*v(5) + static_cast<real>(80.613690476190476)*v(3)*v(3) - static_cast<real>(121.42380952380952)*v(3)*v(4) + static_cast<real>(32.768452380952381)*v(3)*v(5) + static_cast<real>(48.159325396825397)*v(4)*v(4) - static_cast<real>(27.827579365079365)*v(4)*v(5) + static_cast<real>(4.4956349206349206)*v(5)*v(5);
    real TV2 = static_cast<real>(1.3706349206349206)*v(2)*v(2) - static_cast<real>(10.119246031746032)*v(2)*v(3) + static_cast<real>(13.476785714285714)*v(2)*v(4) - static_cast<real>(7.7275793650793651)*v(2)*v(5) + static_cast<real>(1.6287698412698413)*v(2)*v(6) + static_cast<real>(20.825992063492063)*v(3)*v(3) - static_cast<real>(59.340476190476190)*v(3)*v(4) + static_cast<real>(35.535317460317460)*v(3)*v(5) - static_cast<real>(7.7275793650793651)*v(3)*v(6) + static_cast<real>(45.863690476190476)*v(4)*v(4) - static_cast<real>(59.340476190476190)*v(4)*v(5) + static_cast<real>(13.476785714285714)*v(4)*v(6) + static_cast<real>(20.825992063492063)*v(5)*v(5) - static_cast<real>(10.119246031746032)*v(5)*v(6) + static_cast<real>(1.3706349206349206)*v(6)*v(6);
    real TV3 = static_cast<real>(4.4956349206349206)*v(3)*v(3) - static_cast<real>(27.827579365079365)*v(3)*v(4) + static_cast<real>(32.768452380952381)*v(3)*v(5) - static_cast<real>(17.519246031746032)*v(3)*v(6) + static_cast<real>(3.5871031746031746)*v(3)*v(7) + static_cast<real>(48.159325396825397)*v(4)*v(4) - static_cast<real>(121.42380952380952)*v(4)*v(5) + static_cast<real>(66.868650793650794)*v(4)*v(6) - static_cast<real>(13.935912698412698)*v(4)*v(7) + static_cast<real>(80.613690476190476)*v(5)*v(5) - static_cast<real>(92.257142857142857)*v(5)*v(6) + static_cast<real>(19.685119047619048)*v(5)*v(7) + static_cast<real>(27.492658730158730)*v(6)*v(6) - static_cast<real>(12.077579365079365)*v(6)*v(7) + static_cast<real>(1.3706349206349206)*v(7)*v(7);
    real TV4 = static_cast<real>(21.412301587301587)*v(4)*v(4) - static_cast<real>(128.86924603174603)*v(4)*v(5) + static_cast<real>(150.56011904761905)*v(4)*v(6) - static_cast<real>(81.644246031746032)*v(4)*v(7) + static_cast<real>(17.128769841269841)*v(4)*v(8) + static_cast<real>(202.49265873015873)*v(5)*v(5) - static_cast<real>(488.50714285714286)*v(5)*v(6) + static_cast<real>(269.53531746031746)*v(5)*v(7) - static_cast<real>(57.144246031746032)*v(5)*v(8) + static_cast<real>(301.86369047619048)*v(6)*v(6) - static_cast<real>(338.17380952380952)*v(6)*v(7) + static_cast<real>(72.393452380952381)*v(6)*v(8) + static_cast<real>(95.825992063492063)*v(7)*v(7) - static_cast<real>(41.369246031746032)*v(7)*v(8) + static_cast<real>(4.4956349206349206)*v(8)*v(8);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    TV2 = std::abs(TV2);
    TV3 = std::abs(TV3);
    TV4 = std::abs(TV4);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1 + TV2 + TV3 + TV4);
    TV0 *= r_sm;
    TV1 *= r_sm;
    TV2 *= r_sm;
    TV3 *= r_sm;
    TV4 *= r_sm;
    if (TV0==0) TV0 = std::min(TV1,std::min(TV2,std::min(TV3,TV4)));
    if (TV4==0) TV4 = std::min(TV0,std::min(TV1,std::min(TV2,TV3)));
    if (immL) TV4 = std::max(TV0,std::max(TV1,std::max(TV2,std::max(TV3,TV4))));
    if (immR) TV0 = std::max(TV0,std::max(TV1,std::max(TV2,std::max(TV3,TV4))));
    TV0 *= TV0;
    TV1 *= TV1;
    TV2 *= TV2;
    TV3 *= TV3;
    TV4 *= TV4;
    // L Edge
    real w0 = static_cast<real>(0.039682539682539683)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.31746031746031746)/std::max(TV1,static_cast<real>(1.e-20));
    real w2 = static_cast<real>(0.47619047619047619)/std::max(TV2,static_cast<real>(1.e-20));
    real w3 = static_cast<real>(0.15873015873015873)/std::max(TV3,static_cast<real>(1.e-20));
    real w4 = static_cast<real>(0.0079365079365079365)/std::max(TV4,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2 + w3 + w4);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    w3 *= r_sm;
    w4 *= r_sm;
    real L0 = -static_cast<real>(0.050000000000000000)*v(0) + static_cast<real>(0.28333333333333333)*v(1) - static_cast<real>(0.71666666666666667)*v(2) + static_cast<real>(1.2833333333333333)*v(3) + static_cast<real>(0.20000000000000000)*v(4);
    real L1 = static_cast<real>(0.033333333333333333)*v(1) - static_cast<real>(0.21666666666666667)*v(2) + static_cast<real>(0.78333333333333333)*v(3) + static_cast<real>(0.45000000000000000)*v(4) - static_cast<real>(0.050000000000000000)*v(5);
    real L2 = -static_cast<real>(0.050000000000000000)*v(2) + static_cast<real>(0.45000000000000000)*v(3) + static_cast<real>(0.78333333333333333)*v(4) - static_cast<real>(0.21666666666666667)*v(5) + static_cast<real>(0.033333333333333333)*v(6);
    real L3 = static_cast<real>(0.20000000000000000)*v(3) + static_cast<real>(1.2833333333333333)*v(4) - static_cast<real>(0.71666666666666667)*v(5) + static_cast<real>(0.28333333333333333)*v(6) - static_cast<real>(0.050000000000000000)*v(7);
    real L4 = static_cast<real>(2.2833333333333333)*v(4) - static_cast<real>(2.7166666666666667)*v(5) + static_cast<real>(2.2833333333333333)*v(6) - static_cast<real>(1.0500000000000000)*v(7) + static_cast<real>(0.20000000000000000)*v(8);
    L = w0*L0 + w1*L1 + w2*L2 + w3*L3 + w4*L4;
    // R Edge
    w0 = static_cast<real>(0.0079365079365079365)/std::max(TV0,static_cast<real>(1.e-20));
    w1 = static_cast<real>(0.15873015873015873)/std::max(TV1,static_cast<real>(1.e-20));
    w2 = static_cast<real>(0.47619047619047619)/std::max(TV2,static_cast<real>(1.e-20));
    w3 = static_cast<real>(0.31746031746031746)/std::max(TV3,static_cast<real>(1.e-20));
    w4 = static_cast<real>(0.039682539682539683)/std::max(TV4,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2 + w3 + w4);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    w3 *= r_sm;
    w4 *= r_sm;
    real R0 = static_cast<real>(0.20000000000000000)*v(0) - static_cast<real>(1.0500000000000000)*v(1) + static_cast<real>(2.2833333333333333)*v(2) - static_cast<real>(2.7166666666666667)*v(3) + static_cast<real>(2.2833333333333333)*v(4);
    real R1 = -static_cast<real>(0.050000000000000000)*v(1) + static_cast<real>(0.28333333333333333)*v(2) - static_cast<real>(0.71666666666666667)*v(3) + static_cast<real>(1.2833333333333333)*v(4) + static_cast<real>(0.20000000000000000)*v(5);
    real R2 = static_cast<real>(0.033333333333333333)*v(2) - static_cast<real>(0.21666666666666667)*v(3) + static_cast<real>(0.78333333333333333)*v(4) + static_cast<real>(0.45000000000000000)*v(5) - static_cast<real>(0.050000000000000000)*v(6);
    real R3 = -static_cast<real>(0.050000000000000000)*v(3) + static_cast<real>(0.45000000000000000)*v(4) + static_cast<real>(0.78333333333333333)*v(5) - static_cast<real>(0.21666666666666667)*v(6) + static_cast<real>(0.033333333333333333)*v(7);
    real R4 = static_cast<real>(0.20000000000000000)*v(4) + static_cast<real>(1.2833333333333333)*v(5) - static_cast<real>(0.71666666666666667)*v(6) + static_cast<real>(0.28333333333333333)*v(7) - static_cast<real>(0.050000000000000000)*v(8);
    R = w0*R0 + w1*R1 + w2*R2 + w3*R3 + w4*R4;
  }
  static KOKKOS_INLINE_FUNCTION void value_based_L(SArray<real,9> const & v, real &L, bool immL, bool immR) {
    real TV0 = static_cast<real>(4.4956349206349206)*v(0)*v(0) - static_cast<real>(41.369246031746032)*v(0)*v(1) + static_cast<real>(72.393452380952381)*v(0)*v(2) - static_cast<real>(57.144246031746032)*v(0)*v(3) + static_cast<real>(17.128769841269841)*v(0)*v(4) + static_cast<real>(95.825992063492063)*v(1)*v(1) - static_cast<real>(338.17380952380952)*v(1)*v(2) + static_cast<real>(269.53531746031746)*v(1)*v(3) - static_cast<real>(81.644246031746032)*v(1)*v(4) + static_cast<real>(301.86369047619048)*v(2)*v(2) - static_cast<real>(488.50714285714286)*v(2)*v(3) + static_cast<real>(150.56011904761905)*v(2)*v(4) + static_cast<real>(202.49265873015873)*v(3)*v(3) - static_cast<real>(128.86924603174603)*v(3)*v(4) + static_cast<real>(21.412301587301587)*v(4)*v(4);
    real TV1 = static_cast<real>(1.3706349206349206)*v(1)*v(1) - static_cast<real>(12.077579365079365)*v(1)*v(2) + static_cast<real>(19.685119047619048)*v(1)*v(3) - static_cast<real>(13.935912698412698)*v(1)*v(4) + static_cast<real>(3.5871031746031746)*v(1)*v(5) + static_cast<real>(27.492658730158730)*v(2)*v(2) - static_cast<real>(92.257142857142857)*v(2)*v(3) + static_cast<real>(66.868650793650794)*v(2)*v(4) - static_cast<real>(17.519246031746032)*v(2)*v(5) + static_cast<real>(80.613690476190476)*v(3)*v(3) - static_cast<real>(121.42380952380952)*v(3)*v(4) + static_cast<real>(32.768452380952381)*v(3)*v(5) + static_cast<real>(48.159325396825397)*v(4)*v(4) - static_cast<real>(27.827579365079365)*v(4)*v(5) + static_cast<real>(4.4956349206349206)*v(5)*v(5);
    real TV2 = static_cast<real>(1.3706349206349206)*v(2)*v(2) - static_cast<real>(10.119246031746032)*v(2)*v(3) + static_cast<real>(13.476785714285714)*v(2)*v(4) - static_cast<real>(7.7275793650793651)*v(2)*v(5) + static_cast<real>(1.6287698412698413)*v(2)*v(6) + static_cast<real>(20.825992063492063)*v(3)*v(3) - static_cast<real>(59.340476190476190)*v(3)*v(4) + static_cast<real>(35.535317460317460)*v(3)*v(5) - static_cast<real>(7.7275793650793651)*v(3)*v(6) + static_cast<real>(45.863690476190476)*v(4)*v(4) - static_cast<real>(59.340476190476190)*v(4)*v(5) + static_cast<real>(13.476785714285714)*v(4)*v(6) + static_cast<real>(20.825992063492063)*v(5)*v(5) - static_cast<real>(10.119246031746032)*v(5)*v(6) + static_cast<real>(1.3706349206349206)*v(6)*v(6);
    real TV3 = static_cast<real>(4.4956349206349206)*v(3)*v(3) - static_cast<real>(27.827579365079365)*v(3)*v(4) + static_cast<real>(32.768452380952381)*v(3)*v(5) - static_cast<real>(17.519246031746032)*v(3)*v(6) + static_cast<real>(3.5871031746031746)*v(3)*v(7) + static_cast<real>(48.159325396825397)*v(4)*v(4) - static_cast<real>(121.42380952380952)*v(4)*v(5) + static_cast<real>(66.868650793650794)*v(4)*v(6) - static_cast<real>(13.935912698412698)*v(4)*v(7) + static_cast<real>(80.613690476190476)*v(5)*v(5) - static_cast<real>(92.257142857142857)*v(5)*v(6) + static_cast<real>(19.685119047619048)*v(5)*v(7) + static_cast<real>(27.492658730158730)*v(6)*v(6) - static_cast<real>(12.077579365079365)*v(6)*v(7) + static_cast<real>(1.3706349206349206)*v(7)*v(7);
    real TV4 = static_cast<real>(21.412301587301587)*v(4)*v(4) - static_cast<real>(128.86924603174603)*v(4)*v(5) + static_cast<real>(150.56011904761905)*v(4)*v(6) - static_cast<real>(81.644246031746032)*v(4)*v(7) + static_cast<real>(17.128769841269841)*v(4)*v(8) + static_cast<real>(202.49265873015873)*v(5)*v(5) - static_cast<real>(488.50714285714286)*v(5)*v(6) + static_cast<real>(269.53531746031746)*v(5)*v(7) - static_cast<real>(57.144246031746032)*v(5)*v(8) + static_cast<real>(301.86369047619048)*v(6)*v(6) - static_cast<real>(338.17380952380952)*v(6)*v(7) + static_cast<real>(72.393452380952381)*v(6)*v(8) + static_cast<real>(95.825992063492063)*v(7)*v(7) - static_cast<real>(41.369246031746032)*v(7)*v(8) + static_cast<real>(4.4956349206349206)*v(8)*v(8);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    TV2 = std::abs(TV2);
    TV3 = std::abs(TV3);
    TV4 = std::abs(TV4);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1 + TV2 + TV3 + TV4);
    TV0 *= r_sm;
    TV1 *= r_sm;
    TV2 *= r_sm;
    TV3 *= r_sm;
    TV4 *= r_sm;
    if (TV0==0) TV0 = std::min(TV1,std::min(TV2,std::min(TV3,TV4)));
    if (TV4==0) TV4 = std::min(TV0,std::min(TV1,std::min(TV2,TV3)));
    if (immL) TV4 = std::max(TV0,std::max(TV1,std::max(TV2,std::max(TV3,TV4))));
    if (immR) TV0 = std::max(TV0,std::max(TV1,std::max(TV2,std::max(TV3,TV4))));
    TV0 *= TV0;
    TV1 *= TV1;
    TV2 *= TV2;
    TV3 *= TV3;
    TV4 *= TV4;
    // L Edge
    real w0 = static_cast<real>(0.039682539682539683)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.31746031746031746)/std::max(TV1,static_cast<real>(1.e-20));
    real w2 = static_cast<real>(0.47619047619047619)/std::max(TV2,static_cast<real>(1.e-20));
    real w3 = static_cast<real>(0.15873015873015873)/std::max(TV3,static_cast<real>(1.e-20));
    real w4 = static_cast<real>(0.0079365079365079365)/std::max(TV4,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2 + w3 + w4);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    w3 *= r_sm;
    w4 *= r_sm;
    real L0 = -static_cast<real>(0.050000000000000000)*v(0) + static_cast<real>(0.28333333333333333)*v(1) - static_cast<real>(0.71666666666666667)*v(2) + static_cast<real>(1.2833333333333333)*v(3) + static_cast<real>(0.20000000000000000)*v(4);
    real L1 = static_cast<real>(0.033333333333333333)*v(1) - static_cast<real>(0.21666666666666667)*v(2) + static_cast<real>(0.78333333333333333)*v(3) + static_cast<real>(0.45000000000000000)*v(4) - static_cast<real>(0.050000000000000000)*v(5);
    real L2 = -static_cast<real>(0.050000000000000000)*v(2) + static_cast<real>(0.45000000000000000)*v(3) + static_cast<real>(0.78333333333333333)*v(4) - static_cast<real>(0.21666666666666667)*v(5) + static_cast<real>(0.033333333333333333)*v(6);
    real L3 = static_cast<real>(0.20000000000000000)*v(3) + static_cast<real>(1.2833333333333333)*v(4) - static_cast<real>(0.71666666666666667)*v(5) + static_cast<real>(0.28333333333333333)*v(6) - static_cast<real>(0.050000000000000000)*v(7);
    real L4 = static_cast<real>(2.2833333333333333)*v(4) - static_cast<real>(2.7166666666666667)*v(5) + static_cast<real>(2.2833333333333333)*v(6) - static_cast<real>(1.0500000000000000)*v(7) + static_cast<real>(0.20000000000000000)*v(8);
    L = w0*L0 + w1*L1 + w2*L2 + w3*L3 + w4*L4;
  }
  static KOKKOS_INLINE_FUNCTION void value_based_R(SArray<real,9> const & v, real &R, bool immL, bool immR) {
    real TV0 = static_cast<real>(4.4956349206349206)*v(0)*v(0) - static_cast<real>(41.369246031746032)*v(0)*v(1) + static_cast<real>(72.393452380952381)*v(0)*v(2) - static_cast<real>(57.144246031746032)*v(0)*v(3) + static_cast<real>(17.128769841269841)*v(0)*v(4) + static_cast<real>(95.825992063492063)*v(1)*v(1) - static_cast<real>(338.17380952380952)*v(1)*v(2) + static_cast<real>(269.53531746031746)*v(1)*v(3) - static_cast<real>(81.644246031746032)*v(1)*v(4) + static_cast<real>(301.86369047619048)*v(2)*v(2) - static_cast<real>(488.50714285714286)*v(2)*v(3) + static_cast<real>(150.56011904761905)*v(2)*v(4) + static_cast<real>(202.49265873015873)*v(3)*v(3) - static_cast<real>(128.86924603174603)*v(3)*v(4) + static_cast<real>(21.412301587301587)*v(4)*v(4);
    real TV1 = static_cast<real>(1.3706349206349206)*v(1)*v(1) - static_cast<real>(12.077579365079365)*v(1)*v(2) + static_cast<real>(19.685119047619048)*v(1)*v(3) - static_cast<real>(13.935912698412698)*v(1)*v(4) + static_cast<real>(3.5871031746031746)*v(1)*v(5) + static_cast<real>(27.492658730158730)*v(2)*v(2) - static_cast<real>(92.257142857142857)*v(2)*v(3) + static_cast<real>(66.868650793650794)*v(2)*v(4) - static_cast<real>(17.519246031746032)*v(2)*v(5) + static_cast<real>(80.613690476190476)*v(3)*v(3) - static_cast<real>(121.42380952380952)*v(3)*v(4) + static_cast<real>(32.768452380952381)*v(3)*v(5) + static_cast<real>(48.159325396825397)*v(4)*v(4) - static_cast<real>(27.827579365079365)*v(4)*v(5) + static_cast<real>(4.4956349206349206)*v(5)*v(5);
    real TV2 = static_cast<real>(1.3706349206349206)*v(2)*v(2) - static_cast<real>(10.119246031746032)*v(2)*v(3) + static_cast<real>(13.476785714285714)*v(2)*v(4) - static_cast<real>(7.7275793650793651)*v(2)*v(5) + static_cast<real>(1.6287698412698413)*v(2)*v(6) + static_cast<real>(20.825992063492063)*v(3)*v(3) - static_cast<real>(59.340476190476190)*v(3)*v(4) + static_cast<real>(35.535317460317460)*v(3)*v(5) - static_cast<real>(7.7275793650793651)*v(3)*v(6) + static_cast<real>(45.863690476190476)*v(4)*v(4) - static_cast<real>(59.340476190476190)*v(4)*v(5) + static_cast<real>(13.476785714285714)*v(4)*v(6) + static_cast<real>(20.825992063492063)*v(5)*v(5) - static_cast<real>(10.119246031746032)*v(5)*v(6) + static_cast<real>(1.3706349206349206)*v(6)*v(6);
    real TV3 = static_cast<real>(4.4956349206349206)*v(3)*v(3) - static_cast<real>(27.827579365079365)*v(3)*v(4) + static_cast<real>(32.768452380952381)*v(3)*v(5) - static_cast<real>(17.519246031746032)*v(3)*v(6) + static_cast<real>(3.5871031746031746)*v(3)*v(7) + static_cast<real>(48.159325396825397)*v(4)*v(4) - static_cast<real>(121.42380952380952)*v(4)*v(5) + static_cast<real>(66.868650793650794)*v(4)*v(6) - static_cast<real>(13.935912698412698)*v(4)*v(7) + static_cast<real>(80.613690476190476)*v(5)*v(5) - static_cast<real>(92.257142857142857)*v(5)*v(6) + static_cast<real>(19.685119047619048)*v(5)*v(7) + static_cast<real>(27.492658730158730)*v(6)*v(6) - static_cast<real>(12.077579365079365)*v(6)*v(7) + static_cast<real>(1.3706349206349206)*v(7)*v(7);
    real TV4 = static_cast<real>(21.412301587301587)*v(4)*v(4) - static_cast<real>(128.86924603174603)*v(4)*v(5) + static_cast<real>(150.56011904761905)*v(4)*v(6) - static_cast<real>(81.644246031746032)*v(4)*v(7) + static_cast<real>(17.128769841269841)*v(4)*v(8) + static_cast<real>(202.49265873015873)*v(5)*v(5) - static_cast<real>(488.50714285714286)*v(5)*v(6) + static_cast<real>(269.53531746031746)*v(5)*v(7) - static_cast<real>(57.144246031746032)*v(5)*v(8) + static_cast<real>(301.86369047619048)*v(6)*v(6) - static_cast<real>(338.17380952380952)*v(6)*v(7) + static_cast<real>(72.393452380952381)*v(6)*v(8) + static_cast<real>(95.825992063492063)*v(7)*v(7) - static_cast<real>(41.369246031746032)*v(7)*v(8) + static_cast<real>(4.4956349206349206)*v(8)*v(8);
    TV0 = std::abs(TV0);
    TV1 = std::abs(TV1);
    TV2 = std::abs(TV2);
    TV3 = std::abs(TV3);
    TV4 = std::abs(TV4);
    real r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),TV0 + TV1 + TV2 + TV3 + TV4);
    TV0 *= r_sm;
    TV1 *= r_sm;
    TV2 *= r_sm;
    TV3 *= r_sm;
    TV4 *= r_sm;
    if (TV0==0) TV0 = std::min(TV1,std::min(TV2,std::min(TV3,TV4)));
    if (TV4==0) TV4 = std::min(TV0,std::min(TV1,std::min(TV2,TV3)));
    if (immL) TV4 = std::max(TV0,std::max(TV1,std::max(TV2,std::max(TV3,TV4))));
    if (immR) TV0 = std::max(TV0,std::max(TV1,std::max(TV2,std::max(TV3,TV4))));
    TV0 *= TV0;
    TV1 *= TV1;
    TV2 *= TV2;
    TV3 *= TV3;
    TV4 *= TV4;
    // R Edge
    real w0 = static_cast<real>(0.0079365079365079365)/std::max(TV0,static_cast<real>(1.e-20));
    real w1 = static_cast<real>(0.15873015873015873)/std::max(TV1,static_cast<real>(1.e-20));
    real w2 = static_cast<real>(0.47619047619047619)/std::max(TV2,static_cast<real>(1.e-20));
    real w3 = static_cast<real>(0.31746031746031746)/std::max(TV3,static_cast<real>(1.e-20));
    real w4 = static_cast<real>(0.039682539682539683)/std::max(TV4,static_cast<real>(1.e-20));
    r_sm = static_cast<real>(1.)/std::max(static_cast<real>(1.e-20),w0 + w1 + w2 + w3 + w4);
    w0 *= r_sm;
    w1 *= r_sm;
    w2 *= r_sm;
    w3 *= r_sm;
    w4 *= r_sm;
    real R0 = static_cast<real>(0.20000000000000000)*v(0) - static_cast<real>(1.0500000000000000)*v(1) + static_cast<real>(2.2833333333333333)*v(2) - static_cast<real>(2.7166666666666667)*v(3) + static_cast<real>(2.2833333333333333)*v(4);
    real R1 = -static_cast<real>(0.050000000000000000)*v(1) + static_cast<real>(0.28333333333333333)*v(2) - static_cast<real>(0.71666666666666667)*v(3) + static_cast<real>(1.2833333333333333)*v(4) + static_cast<real>(0.20000000000000000)*v(5);
    real R2 = static_cast<real>(0.033333333333333333)*v(2) - static_cast<real>(0.21666666666666667)*v(3) + static_cast<real>(0.78333333333333333)*v(4) + static_cast<real>(0.45000000000000000)*v(5) - static_cast<real>(0.050000000000000000)*v(6);
    real R3 = -static_cast<real>(0.050000000000000000)*v(3) + static_cast<real>(0.45000000000000000)*v(4) + static_cast<real>(0.78333333333333333)*v(5) - static_cast<real>(0.21666666666666667)*v(6) + static_cast<real>(0.033333333333333333)*v(7);
    real R4 = static_cast<real>(0.20000000000000000)*v(4) + static_cast<real>(1.2833333333333333)*v(5) - static_cast<real>(0.71666666666666667)*v(6) + static_cast<real>(0.28333333333333333)*v(7) - static_cast<real>(0.050000000000000000)*v(8);
    R = w0*R0 + w1*R1 + w2*R2 + w3*R3 + w4*R4;
  }
};
