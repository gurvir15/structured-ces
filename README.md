# Completely entangled subspaces from structured matrix families

Code and data for constructing **completely entangled subspaces (CES)** from
structured matrix families and for probing the **PPT/NPT structure** of the
states they support. The work is motivated in part by M. Nawareg,
*Completely entangled subspaces from Moore-like matrices*, Phys. Scr. **98**,
095111 (2023).

A CES of a bipartite system `C^d1 ⊗ C^d2` is a subspace containing no product
vector; every state supported on it is entangled. This repository provides two
complementary ways of building maximal CES — of dimension `(d1-1)(d2-1)` — from
the same structured matrix families, together with semidefinite programs that
decide whether any **PPT** state is supported on a given subspace, and a
notebook that quantifies the entanglement of the maximally mixed state over
each subspace.

## Two constructions, four families

**Constructions**

- **Nawareg** (orthogonal-complement). Build `N = d1 + d2 - 1` product vectors
  `Ω_i = ω_i^(1) ⊗ ω_i^(2)` from an alternant family, and take the CES to be
  `span{Ω_i}^⊥`. The two tensor factors are the length-`d1` and length-`d2`
  truncations of the same node row, so unequal local dimensions are handled
  directly.
- **Johnston** (diagonal embedding). Place the columns of a generator matrix on
  the off-diagonals of a `d2 × d1` array, generalizing QETLAB's
  `EntangledSubspace` (N. Johnston). Supports an `r` parameter: every vector in
  the returned subspace then has Schmidt rank `≥ r + 1`.

**Families** (the generator matrix supplying the nodes/columns): **Vandermonde,
Moore, Cauchy, Pascal**.

Maximal CES dimensions: `(d1-1)(d2-1)`, e.g. `[3 3] → 4`, `[3 4] → 6`,
`[4 4] → 9`, `[5 5] → 16`.

## Repository contents

All files are MATLAB scripts/functions except the quantification notebook,
which is Python.

**CES generators**

- `CES_Nawareg.m` — `E = CES_Nawareg(method, [d1 d2])`. Nawareg
  orthogonal-complement CES for arbitrary (possibly unequal) local dimensions.
  Returns a `(d1·d2) × (d1-1)(d2-1)` matrix with orthonormal columns. Node
  defaults are dimension-aware (integer nodes for `dmax ≤ 3`, reproducing the
  paper's `d = 3` case; unit-circle nodes for `dmax ≥ 4` to stay
  well-conditioned), and can be overridden. A clear `PrecisionWall` error is
  raised for cases that are genuinely unresolvable in double precision (Pascal
  beyond `min(d1,d2) ≈ 4–5`).
- `EntangledSubspaceGen.m` — `E = EntangledSubspaceGen(dim, [d1 d2], 'method', …)`.
  Johnston diagonal-embedding CES bases for any of the four families, with an
  optional `r` for `r`-entangled subspaces. The returned columns are **not**
  orthonormal; QR-orthonormalize before use (the SDP driver does this).

**PPT-state-existence SDP drivers**

- `ppt_sdp_check_nawareg_dxd.m` — over the Nawareg CES bases.
- `ppt_sdp_check_johnston_dxd.m` — over the Johnston CES bases.

  Set `d1, d2` at the top. Each driver loops the four families: it generates the
  CES basis (QR-orthonormalizing it for the Johnston construction), runs the PPT
  SDP, prints per-family `t*`, `min eig(ρ^{T_B})`, and a verdict, and writes a
  CSV summary (`ppt_check_{nawareg,johnston}_{d1}x{d2}_results.csv`). A
  generation failure for any family (e.g. a float64 precision wall) is caught
  and reported as `GEN_FAILED` rather than aborting the run.

**Worked 3×4 examples** (single-file, self-contained)

- `skowronek_ppt_3x4_all.m` — Skowronek's subspace `V(z)` in `C^3 ⊗ C^4`. Runs
  the PPT SDP on `V(z)`, on `V(z)^⊥`, and on the normalized projector onto
  `V(z)`, with QETLAB `IsSeparable` cross-checks. Expected values for `z = 2`
  are embedded as comments.
- `augusiak_ppt_3x4_all.m` — the analogous checks for the Augusiak `3×4` CES `V`
  and its complement `V^⊥`, including the normalized projector onto `V^⊥`.

  Both illustrate **boundary PPT states that are nonetheless certified
  entangled** — i.e. PPT-entangled states supported on the subspace.

**Entanglement quantification**

- `Subspacequantification_revised.ipynb` — generalized concurrence and the
  geometric measure of entanglement (GME) for the maximally mixed state over
  the four constructions in the two-qutrit `[3 3]` case, for both the Johnston
  and Nawareg bases (uses `numqi`). Expected output values are included as
  comments at the end of each cell for cross-checking; because the underlying
  optimization uses random restarts, the last one or two digits may vary
  between runs while the converged minima match.

## The PPT-state SDP

For a subspace with orthonormal basis `Q`, the drivers solve

```
maximize   t
subject to A ⪰ 0,  tr(A) = 1,  (Q A Q†)^{T_B} ⪰ t · I,
```

i.e. they search over states `ρ = Q A Q†` supported on the subspace for the one
whose partial transpose has the largest minimum eigenvalue. With `tol = 1e-8`:

| `t*` | verdict | meaning |
|------|---------|---------|
| `> tol`      | PPT state exists      | a PPT state lies in the interior |
| `\|t*\| ≤ tol` | boundary PPT state    | best case is on the PPT boundary |
| `< -tol`     | no PPT state (all NPT) | every state supported on the subspace is NPT |

Values near `1e-9`–`1e-12` are solver/BLAS dependent and the last digits may
vary between runs; the verdict is decided at the tolerance above.

## Requirements

**MATLAB.** The SDPs are written with [YALMIP](https://yalmip.github.io/) using
the **MOSEK** solver, and use [QETLAB](https://qetlab.com/) for
`PartialTranspose` and `IsSeparable`. MOSEK is required to run the SDPs.

**Python.** `Subspacequantification_revised.ipynb` requires `numqi` (which
pulls in `numpy`, `torch`, and `pandas`); `cvxpy` is also imported.

## Reproducing the results

Each MATLAB driver prints to the console and writes a CSV summary; expected
values are embedded as comments in the example scripts, so a fresh run can be
checked against them directly. To sweep other local dimensions, edit `d1, d2`
at the top of a driver (e.g. `[3 3]`, `[3 4]`, `[4 4]`, `[5 5]`); Pascal is
reported as `GEN_FAILED` beyond its double-precision range.

## References

- M. Nawareg, *Completely entangled subspaces from Moore-like matrices*,
  Phys. Scr. **98**, 095111 (2023). DOI: 10.1088/1402-4896/acec15.
- K. R. Parthasarathy, *On the maximal dimension of a completely entangled
  subspace for finite level quantum systems*, Proc. Indian Acad. Sci. (Math.
  Sci.) **114**, 365 (2004).
- N. Johnston, *QETLAB: A MATLAB toolbox for quantum entanglement*,
  https://qetlab.com/.
