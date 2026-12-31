# Two cards

The same pendulum simulation, run on an NVIDIA card and an AMD card, gave a different answer for one start in five. With the sine written out, both cards gave the same bits for all 1,048,576 starts.

![A square of starting angles and speeds. Smooth bands of dark and light blue are divided by speckled regions, and the speckle is full of orange points](map.png)

*Starting angle runs from left to right and starting speed from bottom to top. Dark blue starts end up turning forward for good, light blue ones backward. Orange starts turn one way on one card and the other way on the other.*

## The test

The pendulum has friction and a steady push that swings back and forth: `a'' + 0.1 a' + sin a = 2.1 cos t`. After a while every start settles into turning forward or backward. The program follows each start through 200 cycles of the push, with 200 fourth-order Runge-Kutta steps a cycle in single precision. The kernel is one OpenCL file, [`basins.cl`](basins.cl), compiled by each card's own driver.

| Compared | Starts that turned the other way |
| --- | ---: |
| The two cards, kernel as you'd normally write it | 211,818 (20.20%) |
| The two cards, with the compiler kept from merging multiplies and adds | 162,918 (15.54%) |
| The two cards, no merging and the sine written out | **0**, and the same bits |
| One card, every start moved by one last digit | 86,152 (8.22%) |
| One card, single against double precision | 225,410 (21.50%) |

The totals hide it. The NVIDIA card says 50.75% turn forward and the AMD card says 50.79%.

## Why it happens

OpenCL lets each maker write its own `sin`, as long as the error stays small. Both are good, within 1.5 units in the last place, but they differ for 15% of the angles tried. The pendulum multiplies a difference like that until it decides the outcome. The compilers may also merge a multiply and an add into one step with one rounding, or leave them apart.

`basins.cl` with `-DOWN` turns merging off and builds the sine from additions, multiplications and explicit `fma`. The standard says exactly how each of those rounds, so cards that follow it agree. On the AMD card this version was also the faster one, 1.0 s against 3.3 s.

## A second test: an ocean that can collapse

Climate researchers use a one-line model of the Atlantic's overturning current that has a strong state and a collapsed one ([Cessi 1994](https://doi.org/10.1175/1520-0485(1994)024%3C1911:ASBMOS%3E2.0.CO;2)). [`ocean.cl`](ocean.cl) raises the fresh water going into it, stops short of the point where the strong state disappears, and lets "weather" from Lorenz's three equations push it around. There's no sine here, only additions and multiplications.

| 1,048,576 runs, same starts on both cards | NVIDIA | AMD |
| --- | ---: | ---: |
| Collapsed | 373,633 (35.63%) | 373,145 (35.59%) |
| Collapsed on this card and not on the other | 240,474 | 239,986 |

So 46% of the runs changed their outcome with the card, and the odds of a collapse stayed the same. Two sets of runs with nothing in common would disagree just as often. With merging turned off, all 1,048,576 runs matched bit for bit.

In a model like this, one run that collapses tells you it can happen. When, or how likely it is, takes many runs. The weather here is much stronger and slower than the real thing, so the percentages say nothing about the Atlantic.

## What the pendulum test doesn't show

The version that agrees isn't more accurate. Its single-precision answers are still off from double precision for about a fifth of the starts, so a dot in the speckled part of a map like this means little by itself. What you gain is that somebody with another maker's card can repeat your run and compare it exactly. If their bits differ, something is wrong.

These are two small models on two cards. In 2024 [Zahid, Laguna and Le](https://arxiv.org/abs/2410.09172) ran more than 600,000 short generated programs on NVIDIA and AMD cards and found the makers' math functions among the causes of differences. John Hubbard, writing about a pendulum of this kind, warned readers of [his paper](https://pi.math.cornell.edu/~hubbard/pendulum.pdf) that "exactly which equilibrium each initial condition leads to" in his figure "might well be wrong".

## Run it

You need Python 3 with NumPy, and an OpenCL driver for each card.

```sh
python3 basins.py 1024 200          # grid size, cycles of the push
python3 basins.py 900 200 map.png   # also draws the map, with Pillow installed
python3 ocean.py 1048576 0.45 1.2   # runs, strength of the weather, how far the fresh water rises
```

They compare the first two graphics cards they find and skip Intel ones. The last row of the pendulum table needs double precision on the first card. Our full output is in [`results.txt`](results.txt), from December 31, 2026: a GeForce RTX 5060 Ti with NVIDIA's driver 620.85.02 and a Radeon (Navi 12) with Mesa 26.3.3. The code after each line there is the start of a SHA-256 hash of all the final states.

If you have two other cards, please [open an issue](https://github.com/draconitic-labs/two-cards/issues) with what you get. A pair that disagrees with merging off and the sine written out would be the interesting one.
