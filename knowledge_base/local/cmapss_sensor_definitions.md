# C-MAPSS FD001 sensor definitions

Compiled from Table 2 ("C-MAPSS outputs to measure system response") of Saxena, Goebel,
Simon and Eklund (2008), "Damage Propagation Modeling for Aircraft Engine Run-to-Failure
Simulation". The dataset readme lists the 26 columns as unit number, time in cycles,
three operational settings and sensor measurements; mapping sensor columns s1-s21 to the
Table 2 order is the widely used convention, and is not stated explicitly in the readme.

## Temperatures

- s1, T2: total temperature at fan inlet, degrees Rankine.
- s2, T24: total temperature at low-pressure compressor (LPC) outlet, degrees Rankine.
- s3, T30: total temperature at high-pressure compressor (HPC) outlet, degrees Rankine.
- s4, T50: total temperature at low-pressure turbine (LPT) outlet, degrees Rankine.

## Pressures

- s5, P2: pressure at fan inlet, psia.
- s6, P15: total pressure in the bypass duct, psia.
- s7, P30: total pressure at HPC outlet, psia.
- s11, Ps30: static pressure at HPC outlet, psia.
- s10, epr: engine pressure ratio (P50/P2), dimensionless.

## Shaft speeds

- s8, Nf: physical fan speed, rpm.
- s9, Nc: physical core speed, rpm.
- s13, NRf: corrected fan speed, rpm.
- s14, NRc: corrected core speed, rpm.
- s18, Nf_dmd: demanded fan speed, rpm.
- s19, PCNfR_dmd: demanded corrected fan speed, rpm.

## Flows, ratios and bleeds

- s12, phi: ratio of fuel flow to Ps30, pps/psi.
- s15, BPR: bypass ratio, dimensionless.
- s16, farB: burner fuel-air ratio, dimensionless.
- s17, htBleed: bleed enthalpy, dimensionless.
- s20, W31: high-pressure turbine (HPT) coolant bleed, lbm/s.
- s21, W32: LPT coolant bleed, lbm/s.

## Fault mode in FD001

The dataset readme states that FD001 has one operating condition (sea level) and one
fault mode, HPC degradation. The reference paper explains that HPC degradation was
simulated through HPC flow and efficiency modifiers. In the training set the fault grows
until system failure; test trajectories end some time before failure.

## Channels that are constant in FD001

In the FD001 training data, op_setting_3, s1, s5, s6, s10, s16, s18 and s19 are constant
or take at most two distinct values. The project's pipeline excludes them from modelling
because they cannot carry a degradation trend in this subset.
