# Patch coupon

One cell of a 4 x 4 dual-polarised patch array for the hydrogen line
(1420.4 MHz), built on its own as a test coupon: a metal plate on a
centre post over a ground plane, fed by two screws, inside a square of
sheet-metal walls. The array's design notes (the `hline_array_revD_kicad`
project: `BOARDS.md` and `analysis/patch-antenna/`) are where the
dimensions come from and where the earlier FDTD runs quoted below are
kept.

| Part | As built | In the model |
|---|---|---|
| Ground | sky-side copper of a 130 x 130 mm board | a sheet, 130 x 130 mm |
| Plate | 84.6 mm square as first designed, 89.0 mm since the retune below; 2 mm aluminium, underside 6 mm above the ground | the same, as a closed box (`coupon`: 84.6 mm, `retuned`: 89.0 mm) |
| Post | M3 standoff at the centre, ground to plate | a tube 5 mm across |
| Feeds | M2.5 screws 16.5 mm from the centre on +x (H) and +y (V), through the board to lines on its back | tubes 2.5 mm across, ground to plate; a voltage gap round the foot of each |
| Walls | 0.5 mm brass, 25 mm high, a closed square 105.6 mm on a side; 39 feet bent outward and soldered to pads, one every 10.56 mm | sheets without thickness, standing on the ground and joined to it all the way round; on request standing clear of the ground and joined to it at the 39 feet only, or solid and up to 1 mm thick, as the example was first drawn |

Everything is a perfect conductor in free space.

## The model

**Sheets, and a junction along the foot of the walls.** The walls are
sheets and the ground runs on under them, so three surfaces meet along
the foot of a wall: the wall, the ground inside it and the ground
outside. Each of the 56 mesh edges there has three triangles and carries
two basis functions, which between them let current pass from either
ground into the wall and from one ground to the other under it
(prototype 16 of the plan). The plate is a closed box 2 mm thick, and
the post and the screws are tubes with a hole in the ground at the foot
of each. `sweep.py --check` reports what the mesh is: 7 032 unknowns,
112 of them on the junction edges, which are all along the foot of the
walls, and no free edge but the outline of the board and the tops of the
walls.

**The walls do touch the ground.** At 1500 MHz, with one volt at the H
feed and 18.4 mA through it, 38 mA reach the foot of the walls over the
ground inside them and 5 mA over the ground outside, and 41 mA go up the
walls (`sweep.py --joint 1500`; magnitudes added round the foot). At
every one of those edges the three currents add up to nothing, to
rounding.

As built the contact is not continuous: it is the 39 soldered feet,
3 mm of every 10.56 mm, and between them the wall's edge only stands on
the board. `--lift` models that: the walls stand that many millimetres
clear of the ground and a tab of sheet 3 mm long goes down to it under
each foot, 117 mm of the 422 mm in all, the only junction edges left.
The same 41 mA then go up the tabs, 26 from the ground inside and 15
from the ground outside, and the match moves by a megahertz at most
(the results below). The continuous joint is the default.

**It was first drawn without junctions,** and that model is kept as the
check on this one. glint then took only a mesh in which every edge
belongs to at most two triangles, so a wall was a solid: its two faces
rose from the two edges of a slot in the ground as wide as the wall and
met across its top (`--tw 1`, the thickness in millimetres; 8 558
unknowns, none at a junction). As the solid walls are made thinner
their answer runs into the sheets' (the results below).

**The ports** are voltage gaps round the feet of the screws
(`excitation.DeltaGap` on the ring of edges where a screw meets the edge
of its hole). The reference plane is there, not at a connector.
`--discs` keeps the ground under the post and the screws, which makes
the foot of each a junction as well; the gap can then be in the screw
just above the ground or in the ground round the foot (`--gap`).

**The solve** is dense: the body is 0.6 wavelengths across. The matrix
is the oracle's, made by the near-matrix code with one leaf box round
the whole body. With the compiled kernels a frequency takes 30 s at
7 032 unknowns on six cores, matrix and solve, and 106 s at 12 831.

## Running it

    python3 examples/patch_coupon/sweep.py --check         the mesh and its report
    python3 examples/patch_coupon/sweep.py --joint 1500    the current into the walls
    python3 examples/patch_coupon/sweep.py                 the coupon, 1410 to 1530 MHz
    python3 examples/patch_coupon/tune.py --plate 87.5 88 88.5 89 89.5 90
    python3 examples/patch_coupon/sweep.py --plate 89 --band 1370 1470 21 --power
    python3 examples/patch_coupon/plot.py examples/patch_coupon/results/coupon_coarse_plate89.npz \
        --other examples/patch_coupon/reference/openems_coupon_plate89.npz --other-name openEMS
    python3 examples/patch_coupon/sweep.py --mesh fine --band 1485 1500 2
    python3 examples/patch_coupon/sweep.py --h-foot 2 --band 1485 1500 2
    python3 examples/patch_coupon/sweep.py --lift 1 --h-foot 3 --band 1485 1500 2
    python3 examples/patch_coupon/sweep.py --lift 2 --h-foot 4 --band 1485 1500 2
    python3 examples/patch_coupon/sweep.py --tw 1 --band 1485 1500 2
    python3 examples/patch_coupon/sweep.py --discs --gap ground --band 1485 1500 2
    python3 examples/patch_coupon/sweep.py nowall --band 1500 1650 11
    python3 examples/patch_coupon/sweep.py isolated --h-plate 6 --band 1380 1660 15
    python3 examples/patch_coupon/sweep.py --plate 89 --paraview 1420.4    the currents, for ParaView

The last writes, in `results/`, a `.vtp` file with the current and the
charge of three solutions (`H` and `V`: one volt at that feed with the
other shorted at its foot; `fed`: the H feed driven from 50 ohms with
the V feed closed on 50), and a `.pvd` file that plays the third
through a cycle.

It needs the `gmsh` program, and is several times faster with the
compiled kernels (`make`). The admittance matrices of a sweep are kept
in `results/` beside the scripts, which is not part of the repository:
a sweep writes it. `reference/` holds the two openEMS runs of the
coupon that the plots are compared with, the plate of 84.6 mm and the
plate of 89.0 mm, both with the feed as a rod.

## Results (2026-12-14)

"Z" is the impedance at the H feed with the V feed shorted at its foot;
S11 and S21 are in 50 ohms. The V feed gives the same to 0.2 %, and the
admittance matrix is symmetric to 1e-5.

**The coupon,** 7 032 unknowns:

| MHz | Z (ohm) | S11 (dB) | S21, H to V (dB) |
|---|---|---|---|
| 1410 | 14.3 + 60.0j | -2.0 | -29.3 |
| 1425 | 21.2 + 65.0j | -2.6 | -31.4 |
| 1440 | 32.9 + 69.1j | -3.6 | -33.8 |
| 1455 | 51.3 + 67.3j | -5.1 | -36.4 |
| 1470 | 70.7 + 49.9j | -7.7 | -38.5 |
| 1485 | 71.8 + 20.1j | -12.4 | -38.6 |
| 1500 | 54.3 + 1.7j | -27.1 | -36.7 |
| 1515 | 36.8 - 1.7j | -16.3 | -34.3 |
| 1530 | 25.2 + 1.0j | -9.6 | -32.5 |

It is matched at 1503 MHz (a curve through these points; the same curve
gives the other figures between points). The resistance peaks near
1478 MHz; the match is above that, where the plate's capacitive side
cancels the screw's inductance. The band under -10 dB is about 1479 to
1529 MHz. At 1420.4 MHz, where the design is meant to work, it is
18.7 + 63.5j ohm and S11 is -2.4 dB (solved there).

**How far that depends on the model:**

| Change | Unknowns | At 1485 MHz (ohm) | At 1500 MHz (ohm) | Moves the match by |
|---|---|---|---|---|
| none | 7 032 | 71.8 + 20.1j | 54.3 + 1.7j | |
| finer mesh everywhere | 12 831 | 71.1 + 18.2j | 52.9 + 0.9j | 1.1 MHz down |
| finer mesh along the foot of the walls, 2 mm for 8 | 12 381 | 71.9 + 20.0j | 54.3 + 1.6j | under 0.1 MHz |
| the same, 1 mm | 18 409 | 71.9 + 20.0j | 54.3 + 1.6j | under 0.1 MHz |
| walls joined at their feet only, 1 mm clear of the ground between them | 9 427 | 71.0 + 19.1j | 53.3 + 1.5j | 0.7 MHz down |
| the same, 2 mm clear | 8 678 | 70.6 + 18.6j | 52.8 + 1.5j | 1.0 MHz down |
| solid walls 0.25 mm thick | 8 774 | 71.6 + 18.5j | 53.4 + 0.9j | 0.8 MHz down |
| solid walls 0.5 mm thick, as built | 8 669 | 71.1 + 17.3j | 52.5 + 0.4j | 1.5 MHz down |
| solid walls 1 mm thick | 8 558 | 70.2 + 15.0j | 50.8 - 0.4j | 2.8 MHz down |
| ground kept under the post and the screws, the gap in the screw | 7 107 | 73.5 + 17.1j | 54.4 - 0.2j | 0.4 MHz down |
| the same, the gap in the ground | 7 107 | 72.6 + 18.7j | 54.3 + 0.8j | 0.2 MHz down |
| no walls | 5 018 | | 63.0 + 65.5j | 42 MHz up, to 1545 MHz |

The last column is the shift in frequency that lays the coupon's curve
on the row's two points (for the two rows with the ground kept under the
screws, what the capacitance they add does to that curve). The reactance
falls by about 1.2 ohm for each MHz here, so rows an ohm or two apart
are a megahertz or two apart, which is what changing the mesh alone
does.

* **The junction does not want a fine mesh.** With the mesh along the
  foot of the walls taken from 8 mm to 2 mm and then to 1 mm, a
  two-hundredth of a wavelength with 848 of the unknowns on junction
  edges, the impedance moves by 0.15 ohm and then by 0.02.
* **Solid walls run into the sheets as they get thinner.** A straight
  line through the walls of 0.5 and 0.25 mm arrives, at no thickness, at
  72.0 + 19.7j and 54.2 + 1.3j ohm: half an ohm and a third of an ohm
  from the sheets, less than the finer mesh moves either model.
* **The thickness of the walls is worth 3 to 4 MHz for a millimetre**
  (2.8 here, 3.7 on the plate of 89 mm below), the largest entry in the
  table after the walls themselves: the inner face of a solid wall
  stands half its thickness nearer the plate.
* **Where the walls touch the ground matters little.** A wall resting on
  the board is nearer to it than 1 mm; the 1 and 2 mm are there to bound
  the effect, which is a megahertz at most. Each opening between two feet is
  7.6 mm long, a 26th of a wavelength, and closed at both ends. (With
  solid walls the same two models took 18 212 and 14 663 unknowns.)
* **How the foot of a screw is drawn changes a capacitance and nothing
  else.** With the ground kept under the screws the conductance at the
  feed is the same to 6 parts in 100 000 and the coupling between the
  feeds to 6 in 10 000; the susceptance is larger by that of 66 fF with
  the gap in the screw and of 32 fF with the gap in the ground, the same
  at both frequencies. A voltage gap of no width brings a capacitance of
  its own, which depends on the metal drawn round it; 66 fF is 1.6
  kilohms here, and 2 to 3 ohm of reactance at the feed.

## Against openEMS

The design notes tuned the plate for 1420.4 MHz with openEMS, an FDTD
solver, and at first the two solvers stood 9 % apart: the notes'
isolated sheet patch (their run `b866`: 86.6 mm sheet, feed at 17.7 mm,
no walls, 145 mm ground) matched at 1417 MHz, and the same body in
glint (`sweep.py isolated`) at 1563 MHz.

openEMS was then run again (2026-12-12, version 0.37, with the array
project's own script `patch_sim.py`; openEMS is GPL and no script of it
is kept in glint). Two things turned out to be wrong with the earlier
runs, both in how the script meshes the edges of the plate:

* The mesh lines at an edge were the wrong way round. openEMS's own
  rule for the edge of a thin metal sheet puts one line a third of a
  cell inside the metal and the next two thirds of a cell outside; the
  script put a third outside and two thirds inside, so the plate it
  simulated was larger than the one drawn.
* For a plate centred on the origin, a single element or the centre of
  an array, the lines were added to x twice and to y not at all.

And the mesh was too coarse to have settled: with nothing else changed
the match moves from 1417 to 1522 MHz when the coarsest cell goes from
6.3 to 3.9 mm.

With both corrected, and the mesh refined until it stops mattering:

**The isolated sheet patch.**

| | Coarsest cell | Largest resistance | Best match |
|---|---|---|---|
| openEMS, as in the notes | 6.3 mm | 84 ohm at 1394 MHz | -21 dB at 1417 MHz |
| openEMS, corrected | 3.9 mm | 74 ohm at 1525 MHz | -14 dB at 1554 MHz |
| | 2.6 mm | 75 ohm at 1522 MHz | -15 dB at 1552 MHz |
| | 2.0 mm | 75 ohm at 1521 MHz | -15 dB at 1551 MHz |
| glint, 5 671 unknowns | | 92 ohm at 1528 MHz | -20 dB at 1563 MHz |

**The coupon** (openEMS: one walled cell on a 130 mm ground, 2 mm
plate, walls without thickness).

| | Coarsest cell | Largest resistance | Best match | Band under -10 dB | H to V |
|---|---|---|---|---|---|
| openEMS, with the notes' mesh | 6.3 mm | 63 ohm at 1433 MHz | -13 dB at 1454 MHz | | |
| openEMS, corrected | 3.9 mm | 62 ohm at 1482 MHz | -12 dB at 1505 MHz | 1493 to 1516 | -36.5 dB |
| | 2.6 mm | 63 ohm at 1481 MHz | -12 dB at 1503 MHz | 1492 to 1515 | -36.8 dB |
| | 2.0 mm | 63 ohm at 1482 MHz | -12 dB at 1504 MHz | 1493 to 1515 | -36.8 dB |
| openEMS, corrected, the feed a 2.5 mm rod | 3.9 mm | 68 ohm at 1481 MHz | -23 dB at 1504 MHz | 1483 to 1527 | -35.8 dB |
| glint, sheets for walls, 7 032 unknowns | | 74 ohm near 1478 MHz | at 1503 MHz (-27 dB at 1500, the nearest point) | 1479 to 1529 | -36 dB |
| glint, solid walls 1 mm thick, 8 558 unknowns | | 74 ohm near 1473 MHz | -41 dB at 1500 MHz | 1475 to 1525 | -36 to -39 dB |

openEMS's feed in the other rows is a thin filament across the whole
gap, which is not what is built and matches less well. The row with the
rod, a port at its foot, is the like for like with glint's, and the
walls without thickness are like glint's sheets. At 1420.4 MHz it gives
S11 of -2.1 dB, and glint -2.4 dB.

**The run the plate was sized on.** The plate's 84.6 mm was chosen on
the centre element of a walled 3 x 3 array (the notes' run `pat_wall`;
the array that is built is 4 x 4, for which see the retune below). In
openEMS:

| | Coarsest cell | Largest resistance | Best match | At 1420.4 MHz |
|---|---|---|---|---|
| with the notes' mesh | 6.3 mm | 76 ohm at 1405 MHz | -17 dB at 1421 MHz | -16.9 dB |
| corrected | 3.9 mm | 72 ohm at 1480 MHz | -14 dB at 1500 MHz | -1.4 dB |
| corrected | 2.6 mm | 72 ohm at 1479 MHz | -14 dB at 1499 MHz | -1.4 dB |

The first row reproduces the notes' result. Corrected, the
element in the array sits where the coupon does, which also says the
walls do what they are for: a cell among its neighbours behaves as a
cell alone.

## Retuned for 1420.4 MHz (2026-12-12; with sheets for walls 2026-12-14)

The feeds stay where they are, 16.5 mm from the centre, since those are
holes in the board; only the plate changes. One solve at 1420.4 MHz for
each size (`tune.py --plate 87.5 88 88.5 89 89.5 90`), with the walls as
sheets and with the solid walls 1 mm thick (`--tw 1`) that the plate was
chosen on:

| Plate (mm) | Sheets: Z at the H feed (ohm) | S11 (dB) | S21, H to V (dB) | Solid walls: Z (ohm) | S11 (dB) | S21 (dB) |
|---|---|---|---|---|---|---|
| 87.5 | 67.1 + 50.5j | -7.6 | -39.9 | 70.9 + 44.9j | -8.3 | -40.8 |
| 88.0 | 71.5 + 32.6j | -10.2 | -40.6 | 71.9 + 25.1j | -11.5 | -41.1 |
| 88.5 | 66.1 + 14.5j | -14.7 | -39.9 | 62.5 + 8.2j | -17.5 | -40.0 |
| 89.0 | 54.1 + 3.0j | -26.2 | -39.1 | 49.0 - 0.4j | -39.0 | -38.8 |
| 89.5 | 41.3 - 1.5j | -20.3 | -37.9 | 36.4 - 2.5j | -15.9 | -37.5 |
| 90.0 | 30.8 - 1.4j | -12.5 | -36.7 | 26.8 - 1.0j | -10.4 | -36.5 |

**A plate of 89.0 mm,** 4.4 mm more than the 84.6 mm of the design, is
the array's plate since 2026-12-12 (`sweep.py retuned`). It was chosen
on the solid walls, with which it matches at the hydrogen line with the
feeds unmoved. With sheets for walls the same plate matches at
1423 MHz, 3 MHz above the line, and reflects -26 dB at the line; the
plate that would put the match on the line is then 89.2 mm (a curve
through the table). The walls as built, 0.5 mm of brass, lie between
the two models. Half a millimetre either way leaves S11 at -14.7 dB or
better in both; the match moves by about 18 MHz for each millimetre. The plate then stands 8.3 mm
from the walls where it stood 10.5.

The 89.0 mm plate over frequency (`sweep.py --plate 89 --band 1370 1470
21 --power`), and the same coupon in openEMS with the corrected mesh and
the feed as a 2.5 mm rod:

| | Best match | At 1420.4 MHz | Band under -10 dB | H to V |
|---|---|---|---|---|
| glint, sheets for walls | at 1423 MHz (-31 dB at 1425, the nearest point) | 54.1 + 3.0j ohm, -26 dB | 1403 to 1444 MHz | -39 dB |
| glint, solid walls 1 mm thick | -47 dB at 1420 MHz | 49.0 - 0.4j ohm, -39 dB | 1400 to 1440 MHz | -39 dB |
| openEMS, walls without thickness | -23 dB at 1424 MHz | 52.9 + 10.1j ohm, -20 dB | 1406 to 1443 MHz | -39 dB |

With sheets for walls, which is how openEMS has them, the two solvers
put the match 1 MHz apart: at 1423 and 1424 MHz on this plate, and at
1503 and 1504 MHz on the plate of 84.6 mm. With solid walls 1 mm thick
glint stood 4 MHz under openEMS on both plates, and most of that was
the thickness given to the walls. What is left is within what glint's
own mesh moves the answer by.

**Power.** With the H feed driven from 50 ohms and the V feed closed on
50 ohms, glint integrates the far field over the sphere: at 1425 MHz
99.9 % of the power available from the feed is radiated and at 1420 MHz
99.7 %, 87 % at 1400 and 93 % at 1440 MHz (-0.59 and -0.29 dB), and 56
and 66 % at the ends of the sweep, 1370 and 1470 MHz (-2.5 and
-1.8 dB). The model has no loss: the radiated power is 99.94 % or more
of what enters the feed at every frequency, the rest going into the
other feed, and it equals the power the ports account for to 2e-7.
`plot.py` draws S11 and this ratio in decibels against frequency, with
openEMS's curves beside them.

**The 4 x 4 array** is what is built, and glint has not been run on it.
openEMS with the corrected mesh, the 89.0 mm plate, feeds as 2.5 mm
rods, on the array's own 422.4 mm ground, one H feed driven and all the
other feeds closed on 50 ohms:

| Element driven | S11 at 1420.4 MHz | Best match | Band under -10 dB | Power into the other 31 feeds |
|---|---|---|---|---|
| inner | -33.5 dB | -37 dB at 1419 MHz | 1404 to 1435 MHz | 15.9 % |
| corner | -28.8 dB | -29 dB at 1420 MHz | 1404 to 1438 MHz | 7.0 % |
| edge, on a side that faces along the feed's axis | -32.4 dB | -49 dB at 1419 MHz | 1403 to 1436 MHz | 13.8 % |
| edge, on the other kind of side | -30.3 dB | -31 dB at 1421 MHz | 1404 to 1438 MHz | 8.2 % |

Every kind of element is matched at the hydrogen line. The strongest
coupling is to the neighbour across the feed's axis, -13 to -14 dB.
With all sixteen H feeds driven in phase the realized gain is
16.95 dBi, against 17.0 for an ideal aperture of that size, and 91.6 %
of the incident power is radiated; the reflection each feed then sees
is -14 dB at the corners, -10 to -12 dB on the edges and -9 dB at the
four inner elements, which is coupling adding up and not a matter of
tuning. (These runs have a coarser mesh round the rods, which reads
2 MHz low on the coupon.)

## What to make of it

* Two solvers that share nothing, a volume mesh stepped in time and a
  surface mesh solved at each frequency, put the coupon's match at
  1504 and 1503 MHz, its band and the isolation between its feeds in
  the same place, and the isolated patch's resonance 0.4 % apart.
* Both say the coupon as drawn works at about 1500 MHz, 80 MHz above
  the hydrogen line, where it reflects more than half the power
  (S11 of -2 to -2.5 dB at 1420.4 MHz). In openEMS the element in the
  array does the same.
* The size of the plate came from openEMS runs on a mesh that was too
  coarse, with the edge lines misplaced.
* On the model's side little moves the answer: the mesh, how the walls
  are joined to the ground and how the foot of a screw is drawn are
  each worth a megahertz or less. The thickness given to the walls is
  worth 3 to 4 MHz for a millimetre, which is what stood between the
  two solvers while glint's walls were solids.
* The walls as sheets are the smaller model, 7 032 unknowns for 8 558,
  and with the walls joined at their feet only 9 427 for 18 212.
* A network-analyser sweep of the coupon is still the last word, since
  neither model has the feed through the board.

## Not done

* The feed as built: the hole through the board, its pad and the ring
  of vias round it, the lines on the back and the connectors. They
  change the reactance seen at a connector, not where the plate
  resonates.
* The board behind the ground plane, and all loss.
* The corners of the walls. In the model the four walls are one closed
  ring; how the four strips are joined at the corners as built is not
  in the design notes read for this.
* The feed offset retuned with the plate. It was left at 16.5 mm, where
  the match is already as good as it gets.
* The plate retuned on the sheets. It is left at 89.0 mm, which the
  sheets put 3 MHz above the line and the solid walls on it.
* The array in glint. Sixteen cells at this mesh density are about
  100 000 unknowns with sheets for walls (sixteen times the coupon's
  7 032, less the walls that neighbours share), a job for the fast
  solver, which has not been tried on a structure of this kind. Where
  the walls between cells cross, four sheets meet along a line. The
  array above is openEMS's.
