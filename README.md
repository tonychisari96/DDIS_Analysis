<div align="center">

<img src="ePIC_logo.png" alt="ePIC Collaboration Logo" width="220"/>

# DDIS Analysis Suite

### Diffractive Deep Inelastic Scattering Framework for the ePIC Experiment at the EIC

[![ePIC Experiment](https://img.shields.io/badge/ePIC-Experiment-00529B.svg?style=flat-square)](https://epic-eic.org)
[![Electron-Ion Collider](https://img.shields.io/badge/EIC-Brookhaven%20Nat.%20Lab-orange.svg?style=flat-square)](https://www.bnl.gov/eic/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?style=flat-square&logo=c%2B%2B)](https://isocpp.org/)
[![CERN ROOT](https://img.shields.io/badge/ROOT-v6.28%2B-red.svg?style=flat-square&logo=cern)](https://root.cern/)
[![EDM4hep / EDM4eic](https://img.shields.io/badge/Data%20Model-EDM4hep%20%2F%20EDM4eic-green.svg?style=flat-square)](https://github.com/eic/edm4eic)
[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg?style=flat-square)](#7-build-and-installation-guide)

</div>

---

A high-performance, modular C++17 physics analysis framework dedicated to the study of **Diffractive Deep Inelastic Scattering (DDIS)** processes within the **ePIC** detector at the future **Electron-Ion Collider (EIC)**, Brookhaven National Laboratory (BNL).

---

## 📌 Table of Contents
- [1. Physics Overview](#1-physics-overview)
- [2. Kinematic Observables & Reconstruction Methods](#2-kinematic-observables--reconstruction-methods)
- [3. Far-Forward Instrumentation (RP & B0)](#3-far-forward-instrumentation-rp--b0)
- [4. Beam Energy Configurations & YAML Steering](#4-beam-energy-configurations--yaml-steering)
- [5. Repository Structure](#5-repository-structure)
- [6. Analysis Pipeline](#6-analysis-pipeline)
- [7. Build and Installation Guide](#7-build-and-installation-guide)
- [8. Executables Reference](#8-executables-reference)
- [9. Publication & Styling Conventions](#9-publication--styling-conventions)

---

## 1. Physics Overview

In diffractive deep inelastic electron-proton scattering (DDIS):

$$e(k) + p(P) \longrightarrow e'(k') + p'(P') + X$$

a beam electron $e$ with 4-momentum $k$ scatters off a beam proton $p$ ($P$) via the exchange of a virtual photon $\gamma^*(q)$. The interaction with the proton occurs through a net color-singlet exchange (the **Pomeron**, $\mathbb{P}$). 

As a consequence of the color-singlet exchange:
* The beam proton remains intact ($p'$), losing only a small fraction of its longitudinal momentum ($x_L \approx 1$).
* A large angular region devoid of hadronic particle production—the **Large Rapidity Gap (LRG)**—separates the intact proton from the diffractive hadronic system $X$ ($M_X$).

```
        e (k) ──────────────────────────> e' (k')
                       \        /
                  γ*(q) \      /
                         \ v  /
                         ┌────┐
                         │    │ ═══════> X (Diffractive System, Mx)
                         └────┘
                           │
                 Pomeron   │ (Color Singlet Exchange)
                           │
        p (P) ──────────────────────────> p' (P') (Intact Leading Proton)
```

### Primary Scientific Objectives
* **Differential Cross Sections**: Measure $\frac{d\sigma}{dt}$ and extract the diffractive exponential slope $b$ ($e^{-b|t|}$).
* **Diffractive Structure Functions**: Extract the 3D reduced diffractive cross section $\sigma_{r}^{D(3)}(Q^2, x_{\mathbb{P}}, \beta)$ and $F_2^{D(3)}$.
* **Detector Performance**: Benchmark resolutions, acceptances, migration matrices, and systematic uncertainties across central detectors and far-forward beamline instrumentation.

---

## 2. Kinematic Observables & Reconstruction Methods

### Kinematic Variables
| Variable | Formula | Description |
| :---: | :---: | :--- |
| **$Q^2$** | $-q^2 = -(k - k')^2$ | Virtual photon negative four-momentum squared ($\text{GeV}^2$) |
| **$y$** | $\frac{P \cdot q}{P \cdot k}$ | Inelasticity parameter of the collision ($0 < y < 1$) |
| **$x_{\text{Bj}}$** | $\frac{Q^2}{2 P \cdot q}$ | Bjorken scaling variable |
| **$W^2$** | $(P + q)^2 \approx y s - Q^2 + M_p^2$ | Center-of-mass energy squared of the $\gamma^* p$ system ($\text{GeV}^2$) |
| **$|t|$** | $|(P - P')^2|$ | Squared 4-momentum transfer at the proton vertex ($\text{GeV}^2$) |
| **$x_{\mathbb{P}}$** | $\frac{q \cdot (P - P')}{q \cdot P} \approx 1 - x_L$ | Fractional longitudinal momentum loss of the proton |
| **$x_L$** | $\frac{E_{p'}}{E_p}$ | Fractional longitudinal energy carried by the scattered proton |
| **$\beta$** | $\frac{x_{\text{Bj}}}{x_{\mathbb{P}}} = \frac{Q^2}{Q^2 + M_X^2 - t}$ | Momentum fraction of the Pomeron carried by the struck quark |
| **$M_X^2$** | $(q + P - P')^2$ | Invariant mass squared of the diffractive hadronic final state |

### Reconstruction Methods (Implemented in `include/4MethodRes.hpp`)
* **Electron Method (EM)**: Reconstructs $(Q^2, y, x)$ from scattered electron energy $E_e'$ and polar angle $\theta_e$. High precision at high $y$.
* **Double Angle (DA)**: Uses electron angle $\theta_e$ and hadronic final state angle $\gamma_h$. Minimizes sensitivity to calorimetric energy calibration scales.
* **Sigma Method ($\Sigma$)**: Incorporates $\sum (E - P_z)$ from the hadronic final state to mitigate initial-state photon radiation (ISR).
* **eSigma Method ($e\Sigma$)**: Combines EM $Q^2$ with Sigma $x$, delivering optimal resolution across the whole kinematic domain.

---

## 3. Far-Forward Instrumentation (RP & B0)

Detecting the scattered leading proton at very small polar angles ($\theta < 20\text{ mrad}$) requires specialized far-forward beamline detectors:

| Subsystem | Location along Beamline | Angular Acceptance ($\theta$) | $|t|$ Coverage ($\text{GeV}^2$) | Primary Purpose |
| :--- | :--- | :---: | :---: | :--- |
| **Roman Pots (RP)** | $z \approx 26 - 28\text{ m}$ (inside vacuum pipe) | $0.0 < \theta < 5.0\text{ mrad}$ | $0.02 < \|t\| < 0.4$ | Forward diffractive peak at low $\|t\|$ |
| **B0 Spectrometer** | $z \approx 5.5 - 6.5\text{ m}$ (inside B0 dipole) | $5.5 < \theta < 20.0\text{ mrad}$ | $0.4 < \|t\| < 1.8$ | Protons at intermediate scattering angles |

---

## 4. Beam Energy Configurations & YAML Steering

All event selections, fiducial boundaries, target luminosities, and binning grids are fully configurable via YAML steering files:

| Configuration File | Beam Energies ($e \times p$) | Center-of-Mass $\sqrt{s}$ | Active Forward Taggers | Target Luminosity |
| :--- | :---: | :---: | :---: | :---: |
| [`bin_10x100.yaml`](bin_10x100.yaml) | $10 \times 100\text{ GeV}$ | $63.25\text{ GeV}$ | Roman Pots (RP) | $1.0\text{ fb}^{-1}$ |
| [`bin_9x130.yaml`](bin_9x130.yaml) | $9 \times 130\text{ GeV}$ | $68.41\text{ GeV}$ | Roman Pots + B0 Spectrometer | $1.0\text{ fb}^{-1}$ |
| [`bin_9x275.yaml`](bin_9x275.yaml) | $9 \times 275\text{ GeV}$ | $99.50\text{ GeV}$ | Roman Pots (RP) | $2.5\text{ fb}^{-1}$ |

### Standard Selection Cuts
* **DIS Selection**: $Q^2 > 5.5\text{ GeV}^2$, $0.01 < y < 0.95$, $E_e > 0.5\text{ GeV}$, $-2.4 < \eta_e < 2.4$, $15 < \sum(E - P_z) < 22\text{ GeV}$.
* **Proton Tagging**: $0.8 < x_L < 1.0$, tagger-specific $\theta$ and $|t|$ fiducial windows.
* **Binning Schemes**: 1D arrays ($t, Q^2, x_{\mathbb{P}}, \beta, y, x_{\text{Bj}}, W^2, x_L, M_X^2, E_e$) and multi-dimensional matrices (`3D_bins`, `Q2_beta_2D_bins`, `Q2_xpom_2D_bins`, `xpom_beta_2D_bins`, `Q2_xbj_2D_bins`).

---

## 5. Repository Structure

```text
DDIS_analisys/
├── include/                          # Modular C++17 framework headers
│   ├── 4MethodRes.hpp                # 4-Method DIS kinematic resolution & DSCB fitting
│   ├── TaggedRes.hpp                 # Far-Forward RP/B0 tagging & resolution framework
│   ├── NoMethodRes.hpp               # Single observable resolution framework (Ee, Mx2)
│   ├── PlotHeader.hpp                # Official ePIC watermark, logo rendering & metadata
│   ├── InclusiveSystematics.hpp      # Systematic uncertainties handler
│   └── Skimmer.hpp                   # EDM4hep / EDM4eic data model reader
├── src/                              # Implementations of the 27 analysis programs
├── bin_10x100.yaml                   # 10x100 GeV kinematics & binning configuration
├── bin_9x130.yaml                    # 9x130 GeV kinematics & binning configuration
├── bin_9x275.yaml                    # 9x275 GeV kinematics & binning configuration
├── ePIC_logo.png                     # Official ePIC experiment logo for ROOT canvases
├── Makefile                          # Unified build system with dependency tracking
├── .gitignore                        # Git exclusion rules (bin/, build/, *.d, *.root)
└── README.md                         # Project documentation
```

---

## 6. Analysis Pipeline

The end-to-end data processing workflow from raw GEANT4 simulations to physics cross sections:

```mermaid
flowchart TD
    A["Raw ePIC Simulation Files<br/>(EDM4eic / Podio)"] -->|Skim (Skimmer.cpp)| B["skimmed_&lt;energy&gt;_DDIS.root<br/>(Event filtering: e' + p')"]
    B -->|Steering (Steering.cpp)| C["steered_&lt;energy&gt;_DDIS.root<br/>(Fiducial cuts & kinematic reconstruction)"]
    
    C --> D["Quality Control & Cutflow"]
    D --> D1["Control_plot<br/>(Reconstructed vs Truth)"]
    D --> D2["Cutflow<br/>(Sequential cut efficiencies)"]
    D --> D3["CutVal / PhaseSpace<br/>(Phase space monitoring)"]
    
    C --> E["Kinematic Resolutions (*Res)"]
    E --> E1["Q2Res, yRes, xbjRes, W2Res<br/>(DIS Methods: EM, DA, Σ, eΣ)"]
    E --> E2["tRes, xLRes, betaRes<br/>(Forward RP & B0 Taggers)"]
    E --> E3["Resolution_Cuts & MultidimentionalRes"]
    
    C --> F["Response & Unfolding"]
    F --> F1["Response / Response_Cut<br/>(2D Migration matrices)"]
    F --> F2["DensityPairs"]
    
    C --> G["Cross Section Extraction"]
    G --> G1["t_CrossSection<br/>(Differential dσ/dt & slope b)"]
    G --> G2["DiffractiveReducedCrossSection<br/>(σ_r^D(3), F2^D(3))"]
    G --> G3["InclusiveReducedCrossSection"]
```

---

## 7. Build and Installation Guide

### Prerequisites
* **C++17 Compiler**: `g++` (v9+) or `clang++` (v11+)
* **[CERN ROOT](https://root.cern/)**: v6.28+ with `MathMore` support
* **Libraries**: `yaml-cpp`, `podio`, `edm4eic`, `edm4hep` (pre-installed inside `eic-shell`)

### Compiling
All binaries and header dependency files (`.d`) are automatically placed into the isolated [`bin/`](bin/) directory:

```bash
# Build all 27 executables in parallel
make -j$(nproc)

# Build a single executable
make Steering
make Q2Res
make Skim
```

### Installation (Run directly without `./`)
Inside the containerized `eic-shell` environment, `../local/bin` is **already included in your `$PATH`**.

```bash
# Copy all compiled executables into ../local/bin/
make install
```

> [!TIP]
> After running `make install`, you can invoke any analysis executable directly from any folder by typing its name (no `./` required):
> ```bash
> Steering
> Q2Res
> Skim
> Control_plot
> ```

### Cleaning
```bash
make clean        # Removes bin/ and temporary build files
make uninstall    # Removes installed executables from ../local/bin/
make help         # Displays all available targets and options
```

---

## 8. Executables Reference

<details open>
<summary><b>Data Skimming & Event Selection</b></summary>

| Executable | Source File | Description |
| :--- | :--- | :--- |
| **`Skim`** | [`src/Skimmer.cpp`](src/Skimmer.cpp) | Reads raw EDM4eic/Podio trees, selects events containing at least one electron and proton, and writes `skimmed_*.root`. |
| **`Steering`** | [`src/Steering.cpp`](src/Steering.cpp) | Applies YAML selection cuts, evaluates full DIS and proton kinematics, and produces `steered_*.root`. |
| **`Control_plot`** | [`src/Control_plot.cpp`](src/Control_plot.cpp) | Produces data/MC validation plots comparing reconstructed variables to Truth distributions. |
| **`Cutflow`** | [`src/Cutflow.cpp`](src/Cutflow.cpp) | Evaluates cut-by-cut efficiencies and background rejection across selection stages. |
| **`CutVal`** | [`src/CutVal.cpp`](src/CutVal.cpp) | Validates kinematic distributions around selection cut boundaries. |
| **`PhaseSpace`** | [`src/PhaseSpace.cpp`](src/PhaseSpace.cpp) | Generates kinematic phase-space coverage plots before event selections. |
| **`CuttedPhaseSpace`** | [`src/CuttedPhaseSpace.cpp`](src/CuttedPhaseSpace.cpp) | Visualizes the accepted kinematic phase space after all fiducial cuts. |
| **`Distributions`** | [`src/Distributions.cpp`](src/Distributions.cpp) | Generates 1D and 2D kinematic distributions for reconstructed tracks and particles. |
| **`ScatProtPz`** | [`src/ScatProtPz.cpp`](src/ScatProtPz.cpp) | Analyzes the longitudinal momentum $P_z$ spectra of leading protons in RP and B0. |

</details>

<details open>
<summary><b>Kinematic Resolutions & Detector Performance</b></summary>

| Executable | Source File | Description |
| :--- | :--- | :--- |
| **`Q2Res`** | [`src/Q2Res.cpp`](src/Q2Res.cpp) | $Q^2$ resolution across 4 reconstruction methods with Double-Sided Crystal Ball (DSCB) fits. |
| **`yRes`** | [`src/yRes.cpp`](src/yRes.cpp) | Inelasticity $y$ resolution across DIS methods, characterizing resolution at low $y$. |
| **`xbjRes`** | [`src/xbjRes.cpp`](src/xbjRes.cpp) | Bjorken $x_{\text{Bj}}$ resolution and reconstruction bias evaluation. |
| **`W2Res`** | [`src/W2Res.cpp`](src/W2Res.cpp) | Hadronic center-of-mass energy squared $W^2$ resolution. |
| **`ElectronERes`** | [`src/ElectronERes.cpp`](src/ElectronERes.cpp) | Scattered electron energy resolution in electromagnetic calorimeters (EEMC/BECAL). |
| **`MomentumRes`** | [`src/MomentumRes.cpp`](src/MomentumRes.cpp) | Full momentum vector resolution $(p, p_T, p_z, \phi, \theta)$ for charged tracks. |
| **`tRes`** | [`src/tRes.cpp`](src/tRes.cpp) | Squared 4-momentum transfer $|t|$ resolution for Roman Pots, B0, and combined coverage. |
| **`xLRes`** | [`src/xLRes.cpp`](src/xLRes.cpp) | Resolution of the leading proton longitudinal momentum fraction $x_L = E_{p'}/E_p$. |
| **`betaRes`** | [`src/betaRes.cpp`](src/betaRes.cpp) | Diffractive $\beta$ resolution and propagation of uncertainties from $x_{\text{Bj}}$ and $x_{\mathbb{P}}$. |
| **`mX2Res`** | [`src/mx2Res.cpp`](src/mx2Res.cpp) | Resolution of diffractive hadronic mass squared $M_X^2$. |
| **`Resolution_Cuts`** | [`src/Resolution_Cuts.cpp`](src/Resolution_Cuts.cpp) | Comparative resolution analysis before and after selection cuts. |
| **`MultidimentionalRes`** | [`src/MultidimentionalRes.cpp`](src/MultidimentionalRes.cpp) | Multi-dimensional correlated resolution matrices for $(Q^2, x_{\mathbb{P}}, \beta)$. |

</details>

<details open>
<summary><b>Unfolding & Cross-Section Extraction</b></summary>

| Executable | Source File | Description |
| :--- | :--- | :--- |
| **`Response`** | [`src/Response.cpp`](src/Response.cpp) | Generates 2D migration response matrices (Reco vs Truth) for detector unfolding. |
| **`Response_Cut`** | [`src/Response_Cut.cpp`](src/Response_Cut.cpp) | Response matrices evaluated under the full set of fiducial selection cuts. |
| **`DensityPairs`** | [`src/DensityPairs.cpp`](src/DensityPairs.cpp) | Two-particle track density correlations in the diffractive final state. |
| **`t_CrossSection`** | [`src/t_CrossSection.cpp`](src/t_CrossSection.cpp) | Extracts differential cross section $\frac{d\sigma}{dt}$, fits diffractive slope $b$, and corrects for acceptance. |
| **`DiffractiveReducedCrossSection`** | [`src/DiffractiveReducedCrossSection.cpp`](src/DiffractiveReducedCrossSection.cpp) | Extracts 3D reduced cross section $\sigma_{r}^{D(3)}(Q^2, x_{\mathbb{P}}, \beta)$ and structure function $F_2^{D(3)}$. |
| **`InclusiveReducedCrossSection`** | [`src/InclusiveReducedCrossSection.cpp`](src/InclusiveReducedCrossSection.cpp) | Measures inclusive DIS reduced cross section $\sigma_{r}(Q^2, x)$ for HERA comparisons. |

</details>

---

## 9. Publication & Styling Conventions

All canvases generated by the suite incorporate official **ePIC Collaboration** presentation standards:
* **Watermark Header**: Official ePIC logo banner, center-of-mass energy $\sqrt{s}$, and simulation release tag (`include/PlotHeader.hpp`).
* **Color Palettes**: Curated high-contrast color schemes for journal publication and presentation slides.
* **LaTeX Axis Formatting**: All kinematic observables and units are typeset via standard ROOT `TLatex` syntax.
