# Examples

Real structures run through glint, one folder each. A folder has its own
README: what the structure is, how it is modelled, how to run it, what
came out and what was left out.

They are not gates (`validation/`) and not studies of the method
(`studies/`). They show the solver being used, and a result in one of
them is a result about that structure, as good as its model.

| Folder | Structure | What is computed |
|---|---|---|
| [patch_coupon](patch_coupon/) | a cavity-backed air patch antenna for 1420 MHz with two feeds, one cell of an array | input impedance and match at each feed, isolation between the feeds and radiated power, by the dense solver; the walls are sheets standing on the ground plane, a junction along their foot, checked against the same walls drawn as solids; checked against an FDTD solver, and the plate retuned |
