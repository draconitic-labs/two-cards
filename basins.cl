// A driven, damped pendulum: a'' + 0.1 a' + sin a = 2.1 cos t.
// Each grid point is a starting angle and speed. After a while every start turns one way or the other for good.
#ifdef DOUBLE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real; typedef double2 real2;
#define R(x) x
#else
typedef float real; typedef float2 real2;
#define R(x) x##f
#endif
#define STEPS 200
#define TAU R(6.283185307179586476925)

#if defined(OWN) || defined(APART)
#pragma OPENCL FP_CONTRACT OFF
#endif
#ifdef OWN
// Sine from additions, multiplications and explicit fma only, all of which IEEE 754 rounds one way.
real wave(real x) {
  const real k = rint(x * R(0.31830988618379067154));
  real r = fma(k, R(-3.140625), x);
  r = fma(k, R(-9.6765358979323846264e-4), r);
  const real s = r * r;
  real p = R(-7.6471637318198164759e-13);
  p = fma(p, s, R(1.6059043836821614599e-10));
  p = fma(p, s, R(-2.5052108385441718775e-8));
  p = fma(p, s, R(2.7557319223985890653e-6));
  p = fma(p, s, R(-1.9841269841269841270e-4));
  p = fma(p, s, R(8.3333333333333333333e-3));
  p = fma(p, s, R(-1.6666666666666666667e-1));
  const real y = fma(r * s, p, r);
  return ((int)k & 1) ? -y : y;
}
#define SIN wave
#else
#define SIN sin
#endif

real push(real a, real v, real drive) { return drive - R(0.1) * v - SIN(a); }

__kernel void turn(__global real2 *state, __global int *winds, __global const real *drive, int periods) {
  const size_t i = get_global_id(0);
  real a = state[i].x, v = state[i].y;
  int n = winds[i];
  const real h = R(0.031415926535897932385), sixth = R(0.0052359877559829887308);
  for (int p = 0; p < periods; p++) {
    for (int s = 0; s < STEPS; s++) {
      const real d0 = drive[2 * s], d1 = drive[2 * s + 1], d2 = drive[2 * s + 2];
      const real k1a = v, k1v = push(a, v, d0);
      const real k2a = v + R(0.5) * h * k1v, k2v = push(a + R(0.5) * h * k1a, k2a, d1);
      const real k3a = v + R(0.5) * h * k2v, k3v = push(a + R(0.5) * h * k2a, k3a, d1);
      const real k4a = v + h * k3v, k4v = push(a + h * k3a, k4a, d2);
      a += sixth * (k1a + R(2.0) * k2a + R(2.0) * k3a + k4a);
      v += sixth * (k1v + R(2.0) * k2v + R(2.0) * k3v + k4v);
    }
    const real w = rint(a * R(0.15915494309189533577));
    a -= w * TAU;
    n += (int)w;
  }
  state[i] = (real2)(a, v);
  winds[i] = n;
}

__kernel void sines(__global const real *x, __global real *y) { const size_t i = get_global_id(0); y[i] = SIN(x[i]); }
