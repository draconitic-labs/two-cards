#!/usr/bin/env python3
"""Runs basins.cl on two graphics cards and compares the answers.
usage: basins.py GRID CYCLES [MAP.png]"""
import ctypes as C, math, sys, time, hashlib
import numpy as np
cl = C.CDLL('libOpenCL.so.1'); P = C.c_void_p; U = C.c_uint; Z = C.c_size_t
for f in 'clCreateContext clCreateCommandQueue clCreateProgramWithSource clCreateKernel clCreateBuffer'.split(): getattr(cl, f).restype = P
def ok(e, what):
    if e: raise SystemExit(f'{what}: OpenCL error {e}')
def info(f, h, k):
    n = Z(); f(P(h), U(k), Z(0), None, C.byref(n)); b = C.create_string_buffer(n.value); f(P(h), U(k), n, b, None); return b.value.decode()
def cards():
    n = U(); cl.clGetPlatformIDs(0, None, C.byref(n)); ps = (P * n.value)(); cl.clGetPlatformIDs(n, ps, None)
    for p in ps:
        m = U()
        if cl.clGetDeviceIDs(P(p), C.c_ulong(4), 0, None, C.byref(m)): continue
        ds = (P * m.value)(); cl.clGetDeviceIDs(P(p), C.c_ulong(4), m, ds, None)
        for d in ds: yield d, info(cl.clGetDeviceInfo, d, 0x102B), info(cl.clGetDeviceInfo, d, 0x102D)
src = open(__file__.replace('.py', '.cl')).read().encode()
def run(dev, opts, grid, periods, nudge=0):
    real = np.float64 if 'DOUBLE' in opts else np.float32
    e = C.c_int(); ds = (P * 1)(dev)
    ctx = P(cl.clCreateContext(None, 1, ds, None, None, C.byref(e))); ok(e.value, 'context')
    q = P(cl.clCreateCommandQueue(ctx, P(dev), C.c_ulong(0), C.byref(e))); ok(e.value, 'queue')
    s = C.c_char_p(src); prog = P(cl.clCreateProgramWithSource(ctx, 1, C.byref(s), None, C.byref(e))); ok(e.value, 'program')
    if cl.clBuildProgram(prog, 1, ds, opts.encode(), None, None):
        n = Z(); cl.clGetProgramBuildInfo(prog, P(dev), U(0x1183), Z(0), None, C.byref(n)); b = C.create_string_buffer(n.value)
        cl.clGetProgramBuildInfo(prog, P(dev), U(0x1183), n, b, None); raise SystemExit(b.value.decode())
    k = P(cl.clCreateKernel(prog, b'turn', C.byref(e))); ok(e.value, 'kernel')
    a = np.linspace(-math.pi, math.pi, grid, endpoint=False); v = np.linspace(-2, 4, grid, endpoint=False)
    st = np.stack(np.meshgrid(a, v), -1).reshape(-1, 2).astype(real).copy(); w = np.zeros(len(st), np.int32)
    if nudge: st[:, 0] = np.nextafter(st[:, 0], real(10))
    dr = (2.1 * np.cos(np.arange(402) * (2 * math.pi / 400))).astype(real)
    def buf(x): h = P(cl.clCreateBuffer(ctx, C.c_ulong(1 | 32), Z(x.nbytes), x.ctypes.data_as(P), C.byref(e))); ok(e.value, 'buffer'); return h
    bs, bw, bd = buf(st), buf(w), buf(dr)
    for i, b in enumerate((bs, bw, bd)): ok(cl.clSetKernelArg(k, i, Z(8), C.byref(b)), 'arg')
    chunk = 5; c = C.c_int(chunk); ok(cl.clSetKernelArg(k, 3, Z(4), C.byref(c)), 'arg')
    def read(): ok(cl.clEnqueueReadBuffer(q, bw, 1, Z(0), Z(w.nbytes), w.ctypes.data_as(P), 0, None, None), 'read'); return w.copy()
    half = None; n = (Z * 1)(len(st)); t = time.time()
    for p in range(0, periods, chunk):
        ok(cl.clEnqueueNDRangeKernel(q, k, 1, None, n, None, 0, None, None), 'run'); ok(cl.clFinish(q), 'finish')
        if p + chunk == periods // 2: half = read()
    end = read(); ok(cl.clEnqueueReadBuffer(q, bs, 1, Z(0), Z(st.nbytes), st.ctypes.data_as(P), 0, None, None), 'read')
    return st, end - half, time.time() - t
def sines(dev, x):
    e = C.c_int(); ds = (P * 1)(dev); ctx = P(cl.clCreateContext(None, 1, ds, None, None, C.byref(e))); q = P(cl.clCreateCommandQueue(ctx, P(dev), C.c_ulong(0), C.byref(e)))
    s = C.c_char_p(src); prog = P(cl.clCreateProgramWithSource(ctx, 1, C.byref(s), None, C.byref(e))); ok(cl.clBuildProgram(prog, 1, ds, b'', None, None), 'build')
    k = P(cl.clCreateKernel(prog, b'sines', C.byref(e))); y = np.zeros_like(x)
    bs = [P(cl.clCreateBuffer(ctx, C.c_ulong(1 | 32), Z(b.nbytes), b.ctypes.data_as(P), C.byref(e))) for b in (x, y)]
    for i, b in enumerate(bs): ok(cl.clSetKernelArg(k, i, Z(8), C.byref(b)), 'arg')
    ok(cl.clEnqueueNDRangeKernel(q, k, 1, None, (Z * 1)(len(x)), None, 0, None, None), 'run'); ok(cl.clEnqueueReadBuffer(q, bs[1], 1, Z(0), Z(y.nbytes), y.ctypes.data_as(P), 0, None, None), 'read')
    return y
if __name__ == '__main__':
    grid, periods = int(sys.argv[1]), int(sys.argv[2]); found = [c for c in cards() if 'Intel' not in c[1]][:2]
    if len(found) < 2: raise SystemExit(f'found {len(found)} card(s); this compares two')
    x = np.linspace(-4, 4, 1 << 20).astype(np.float32); true = np.sin(x.astype(np.float64)); ys = []
    for dev, card, ver in found:
        y = sines(dev, x); ys.append(y); print(f"sine on {card[:40]:40} worst error {np.max(np.abs(y - true) / np.spacing(np.abs(true.astype(np.float32)))):.2f} units in the last place, {ver}")
    print(f'the two sines differ for {100 * np.mean(ys[0] != ys[1]):.1f}% of 1,048,576 angles\n' if len(ys) == 2 else '')
    print(f'{grid * grid} starts, {periods} periods of the drive, 200 steps each, single precision')
    def line(label, r):
        for card, (st, turned, sec) in r: print(f'  {label:44} {card[:30]:30} {sec:6.1f} s  forward {np.mean(turned > 0):.4f}  backward {np.mean(turned < 0):.4f}  neither {np.mean(turned == 0):.4f}  {hashlib.sha256(st.tobytes()).hexdigest()[:12]}')
        (a, b) = r[0][1], r[1][1]; d = np.sign(a[1]) != np.sign(b[1])
        print(f'  -> turned the other way: {d.sum()} of {d.size} ({100 * d.mean():.2f}%)\n')
    base = {}
    for label, opts in (("as written", ''), ("no merged operations, maker's sine", '-DAPART'), ("no merged operations, sine written out", '-DOWN')):
        r = [(card, run(dev, opts, grid, periods)) for dev, card, ver in found]; line(label, r); base[opts] = r
    line('same card, start moved by one last digit', [base['-DOWN'][0], (found[0][1], run(found[0][0], '-DOWN', grid, periods, 1))])
    line('same card, single against double', [base['-DOWN'][0], (found[0][1] + ' d', run(found[0][0], '-DDOUBLE -DOWN', grid, periods))])
    if len(sys.argv) > 3:
        from PIL import Image
        a, b = (np.sign(r[1][1]).reshape(grid, grid)[::-1] for r in base['']); rgb = np.zeros((grid, grid, 3), np.uint8)
        rgb[a > 0] = (20, 58, 110); rgb[a < 0] = (226, 236, 246); rgb[a != b] = (232, 118, 28); Image.fromarray(rgb).save(sys.argv[3])
