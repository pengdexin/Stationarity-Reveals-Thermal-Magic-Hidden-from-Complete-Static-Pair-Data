# Stationarity Reveals Thermal Magic Hidden from Complete Static Pair Data

> **Paper (PDF):** [paper.pdf — 2026-12-22 version](https://github.com/pengdexin/Stationarity-Reveals-Thermal-Magic-Hidden-from-Complete-Static-Pair-Data/releases/download/2026-12-22/paper.pdf)
>
> **Supplemental Material (PDF):** [supplement.pdf — 2026-12-22 version](https://github.com/pengdexin/Stationarity-Reveals-Thermal-Magic-Hidden-from-Complete-Static-Pair-Data/releases/download/2026-12-22/supplement.pdf)

Theory and reproducible calculations showing how equilibrium dynamics certify thermal magic that is invisible to complete static pair tomography, including common stabilizer completions, local torque identities, and exact transient bounds.

## Overview

This repository contains the reproducibility materials for the study:

> **Stationarity Reveals Thermal Magic Hidden from Complete Static Pair Data**

The manuscript PDF is available in [Releases](https://github.com/pengdexin/Stationarity-Reveals-Thermal-Magic-Hidden-from-Complete-Static-Pair-Data/releases/tag/2026-12-22), together with the [Supplemental Material](https://github.com/pengdexin/Stationarity-Reveals-Thermal-Magic-Hidden-from-Complete-Static-Pair-Data/releases/download/2026-12-22/supplement.pdf).

The work asks whether equilibrium can certify a quantum resource without assuming that the source prepares a Gibbs state. It considers thermal states of the uniform transverse-field Ising chain, where every one- and two-spin density matrix is reproduced by a single global mixture of product stabilizer states, yet the known Hamiltonian forces every such free explanation to accelerate.

The main questions are:

- Can complete static pair data, considered jointly, fail to certify magic even when a local equation of motion succeeds?
- What does stationarity fix that one- and two-spin marginals leave undetermined?
- How does the answer extend to arbitrary Ising graphs?
- What happens when neighboring spins act as conserved local fields, as in a decorated square magnet?
- How small can the resulting transient be for every free completion, and can a bulk-mean readout isolate it?

## Main results

For the uniform transverse-field Ising chain:

- On certified parameter regions in the thermodynamic limit and for sufficiently large rings, the thermal state admits a translation-invariant common product-stabilizer mixture matching every one- and two-spin marginal at all distances.
- Throughout the certified region, the local triple witness satisfies $w = \langle W_i \rangle > 0.001$, while every free completion obeys $\langle W_i \rangle \le 0$.
- At the reference point $(g, T) = (0.50, 1.68)$, $w \simeq 0.00792644$, every free completion has $\langle \ddot{X}_i \rangle > 0.1268$, and a calibrated finite-time magnetization measurement gives $\langle X_i(0.1) \rangle - \langle X_i(0) \rangle > 2.26 \times 10^{-4}$, while the equilibrium change is zero.

The mechanism is a local torque identity, valid on arbitrary Ising graphs:

$$
V_i = B_i^{2}(X_i - I) + \lambda_i B_i Z_i = N_i - \frac{\ddot{X}_i}{4},
$$

where $B_i = \sum_j J_{ij} Z_j$ and $N_i$ uses only one- and two-spin data. Stationarity fixes a three-spin correlation left undetermined by complete static pair data.

For the decorated square magnet:

- Domain walls and aligned bonds provide distinct spin environments, and a single product-stabilizer mixture reproduces every pair marginal in the window $1.90 \le T < T_m$.
- Every free completion obeys the exact minimum transient

$$
\min_{\sigma \in \mathcal{F}_2} \langle X_e(t) - X_e(0) \rangle_{\sigma} = \frac{8pd}{R^{2}} \sin^{2}(R t),
$$

with one free preparation attaining it at every time.
- A bulk-mean readout requires only two initial spatially averaged correlators and two transverse means, with minimum change $0.06911$ at $t_\pi \simeq 0.72561$ on the $4 \times 4$ vertex torus at $T = 1.90$.

## License

Released under the [MIT license](LICENSE).
