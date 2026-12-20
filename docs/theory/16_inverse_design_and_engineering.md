# 16. Controlled Geometry vs Isotope Optimization & Statistical Uncertainty

## 1. Exact Volume-Conserving Spatial Isotope Control

To test whether engineered *geometry* improves coherence beyond conventional uniform isotopic dilution, Arm C introduces a locally $^{13}\text{C}$-depleted core sphere ($r < R_{\text{dep}}$, $c_{\text{core}} = 0.01\%$) compensated by an outer shell concentration $c_{\text{out}}$ chosen so the expected $^{13}\text{C}$ count inside the bath sphere equals the matched uniform control identically:

$$c_{\text{core}} R_{\text{dep}}^3 + c_{\text{out}} (R_{\text{bath}}^3 - R_{\text{dep}}^3) = c_{\text{bulk}} R_{\text{bath}}^3.$$

All arms share identical temperature ($300\text{ K}$), magnetic field ($300\text{ G} \parallel [111]$), optical contrast ($C = 0.30$), photons per readout ($n_{\text{ph}} = 0.05$), overhead ($t_{\text{oh}} = 0.30\;\mu\text{s}$), and $T_1 = 5.27\text{ ms}$.

## 2. Statistical Decision Rule

A geometry-specific advantage is claimed **only** if the spatial-depletion arm exceeds its matched uniform control by both $> 10\%$ relative gain in mean $T_{2,\text{bath}}$ **and** Welch two-sample $p < 0.05$ across independent random bath realizations.

In T-G08C (`reports/g08c_geometry_vs_isotope.json`, 6 realizations per arm), **0/3** spatial-depletion arms cleared this preregistered bar ($1.1\%$ $R_{\text{dep}}=10\text{ \AA}$: $+10.4\%$, $p=0.383$; $1.1\%$ $R_{\text{dep}}=15\text{ \AA}$: $+11.3\%$, $p=0.344$; $0.3\%$ $R_{\text{dep}}=15\text{ \AA}$: $+27.9\%$, $p=0.063$).

## 3. Global Sensitivity (Saltelli/Jansen Sobol Indices)

Decomposing variance of $T_{2,\text{total}}$ across $\log_{10} c_{^{13}\text{C}} \in [-3.3, -1.96]$, $R_{\text{dep}} \in [0, 20]\text{ \AA}$, $\log_{10}[\text{P1}] \in [-3, -0.3]$, and $T \in [100, 400]\text{ K}$ yields total-effect indices:

- $\log_{10}[\text{P1}]$: $S_T = 0.635$
- $\log_{10} c_{^{13}\text{C}}$: $S_T = 0.617$
- $T$: $S_T = 0.212$
- $R_{\text{dep}}$: $S_T = 0.003$

Thus, chemical purity ($[\text{P1}]$) and bulk isotopic enrichment ($c_{^{13}\text{C}}$) overwhelmingly dominate room-temperature coherence.
