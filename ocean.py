#!/usr/bin/env python3
"""How often does a toy Atlantic overturning collapse on one graphics card and not on the other?
usage: ocean.py MEMBERS AMPLITUDE TOP"""
import sys, time, hashlib, ctypes as C
import numpy as np
from basins import cl, ok, cards, P, U, Z
src = open(__file__.replace('.py', '.cl')).read().encode()
UNIT = 400                      # weather time units in one ocean time unit (219 years in Cessi's scaling)
LONG = 12                       # ocean time units in a run
def run(dev, opts, N, amp, top):
    e = C.c_int(); ds = (P * 1)(dev); ctx = P(cl.clCreateContext(None, 1, ds, None, None, C.byref(e))); ok(e.value, 'context')
    q = P(cl.clCreateCommandQueue(ctx, P(dev), C.c_ulong(0), C.byref(e))); s = C.c_char_p(src)
    prog = P(cl.clCreateProgramWithSource(ctx, 1, C.byref(s), None, C.byref(e)))
    ok(cl.clBuildProgram(prog, 1, ds, f'{opts} -DRATE={1 / UNIT:.9f}f -DAMP={amp:.6f}f'.encode(), None, None), 'build')
    k = P(cl.clCreateKernel(prog, b'ocean', C.byref(e))); ok(e.value, 'kernel')
    n = UNIT * LONG; fresh = np.interp(np.arange(n), [0, n / 3, n], [1.0, top, top]).astype(np.float32)
    st = np.zeros((N, 4), np.float32); st[:, 0] = 0.2; st[:, 1] = 1 + np.arange(N) * np.float32(1e-5); st[:, 2] = 1; st[:, 3] = 20; w = np.full(N, -1, np.int32)
    b = [P(cl.clCreateBuffer(ctx, C.c_ulong(1 | 32), Z(x.nbytes), x.ctypes.data_as(P), C.byref(e))) for x in (st, w, fresh)]
    for i, x in enumerate(b): ok(cl.clSetKernelArg(k, i, Z(8), C.byref(x)), 'arg')
    t = time.time(); g = (Z * 1)(N); step = 50
    for a in range(0, n, step):
        for i, v in ((3, a), (4, min(n, a + step))): v = C.c_int(v); cl.clSetKernelArg(k, i, Z(4), C.byref(v))
        ok(cl.clEnqueueNDRangeKernel(q, k, 1, None, g, None, 0, None, None), 'run'); ok(cl.clFinish(q), 'finish')
    for x, h in ((st, b[0]), (w, b[1])): ok(cl.clEnqueueReadBuffer(q, h, 1, Z(0), Z(x.nbytes), x.ctypes.data_as(P), 0, None, None), 'read')
    return st, w, time.time() - t
if __name__ == '__main__':
    N, amp, top = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); found = [c for c in cards() if 'Intel' not in c[1]][:2]
    print(f'{N} runs, weather amplitude {amp}, fresh water up to {top}')
    for label, opts in (('as written', ''), ('no merged operations', '-DAPART')):
        r = [run(d, opts, N, amp, top) for d, _, _ in found]
        for (st, w, sec), (_, card, _) in zip(r, found): print(f'  {label:22}{card[:28]:30}{sec:6.1f} s  collapsed {(w >= 0).sum()} ({100 * np.mean(w >= 0):.2f}%)  {hashlib.sha256(st.tobytes() + w.tobytes()).hexdigest()[:12]}')
        if len(r) == 2:
            a, b = r[0][1], r[1][1]; both = (a >= 0) & (b >= 0); d = np.abs(a - b)[both] / UNIT * 219
            print(f'  -> collapsed on one card only: {((a >= 0) != (b >= 0)).sum()} ({100 * np.mean((a >= 0) != (b >= 0)):.2f}%); where both did, the dates are {np.median(d) if both.any() else 0:.0f} years apart at the median\n')
