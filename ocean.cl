// One number for the ocean, y: the salt difference between a warm and a cold box (Cessi 1994, after Stommel 1961).
//   dy/dt = F(t) - y (1 + 6.2 (1 - y)^2)
// Low y is the strong overturning, high y the collapsed one. F is the fresh water going in. It rises, then stops
// short of the point (1.296) where the strong state disappears. On top of it comes "weather": Lorenz's three equations.
#ifdef APART
#pragma OPENCL FP_CONTRACT OFF
#endif
#define DT 0.01f
typedef float4 S;
S f(S s, float fresh) {
  const float y = s.x, a = s.y, b = s.z, c = s.w, g = 1.0f - y;
  return (S)(RATE * (fresh + AMP * a - y * (1.0f + 6.2f * g * g)), 10.0f * (b - a), a * (28.0f - c) - b, a * b - 2.6666667f * c);
}
__kernel void ocean(__global S *state, __global int *fell, __global const float *fresh, int from, int to) {
  const size_t i = get_global_id(0);
  S s = state[i]; int when = fell[i];
  for (int n = from; n < to; n++) {
    const float w = fresh[n];
    for (int k = 0; k < 100; k++) {
      const S k1 = f(s, w), k2 = f(s + 0.005f * k1, w), k3 = f(s + 0.005f * k2, w), k4 = f(s + DT * k3, w);
      s += 0.0016666667f * (k1 + 2.0f * k2 + 2.0f * k3 + k4);
    }
    if (when < 0 && s.x > 0.8f) when = n;
  }
  state[i] = s; fell[i] = when;
}
