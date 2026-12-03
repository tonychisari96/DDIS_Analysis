// ==============================================================================
// DiffractiveReducedCrossSection.cpp
//
// Calculates and plots the 3D diffractive reduced cross section x_IP * sigma_r^D(3)
// as a function of Q2, beta, and x_pom. Performs acceptance corrections using MC,
// projects cross sections in slices of Q2 and beta, draws Data / MC ratio panels,
// and extracts detector acceptances across kinematic bins.
//
// Cross-section definition (fix/fiducial-bin-volume):
//   The truth-level selection (Steering.cpp: passTruthVisible*) restricts events to
//   Q2 > Q2_min, y_min < y < y_max (and the scattered-electron E', eta window). A
//   (Q2, beta, x_pom) bin is a rectangular box, but y = Q2 / (s beta x_pom), so part of a
//   box can lie outside these cuts or beyond the kinematic limit y < 1. The event counts
//   are therefore divided by the volume of the box INSIDE the cuts (dV_fid), not by the
//   full box volume, and the kinematic factor Q^4 beta x_pom / (2 pi alpha^2 Y+) is
//   averaged event by event over the truth sample instead of being evaluated at the
//   arithmetic bin centre. The result is the average of x_pom*sigma_r over the fiducial
//   part of the bin, quoted at the centroid of that region (Q2_ref, beta_ref, xpom_ref).
//   Bins with less than `min_fid_fraction` (YAML, default 0.5) of their volume inside
//   the cuts are dropped. The proton |t| / theta and Sum(E-pz) truth cuts are not part
//   of this volume: the result is still restricted to that |t| range.
//
// Compilation:
//   g++ -Wall -Wextra src/DiffractiveReducedCrossSection.cpp -Iinclude \
//       -lyaml-cpp -o DiffractiveReducedCrossSection $(root-config --cflags --glibs)
//
// Usage:
//   ./DiffractiveReducedCrossSection <steered_file.root> <binning.yaml>
// ==============================================================================

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <yaml-cpp/yaml.h>

#include "TCanvas.h"
#include "TError.h"
#include "TFile.h"
#include "TGaxis.h"
#include "TGraphErrors.h"
#include "TH3.h"
#include "TLatex.h"
#include "TLegend.h"
#include "TPad.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TTree.h"

#include "PlotHeader.hpp"

// ------------------------------------------------------------------------------
// Helper Constants and Formatting Utilities
// ------------------------------------------------------------------------------

static constexpr float BADVAL = -999.0f;
static inline bool good(float v) { return std::isfinite(v) && v > -900.0f; }

// Counts significant decimal places in a numeric value
static int getDecimalPlaces(double val) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.6f", val);
    std::string s(buf);
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (s.empty() || s.back() == '.') return 0;
    size_t dot = s.find('.');
    return (dot == std::string::npos) ? 0 : static_cast<int>(s.length() - dot - 1);
}

// Formats a floating point number with optional fixed decimal places
static std::string formatDouble(double val, int decimals = -1) {
    char buf[64];
    if (decimals >= 0) {
        snprintf(buf, sizeof(buf), "%.*f", decimals, val);
        return std::string(buf);
    }
    snprintf(buf, sizeof(buf), "%.5g", val);
    std::string s(buf);
    if (s.find('e') != std::string::npos || s.find('E') != std::string::npos) return s;
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    return s;
}

// Formats a closed bin interval [vmin, vmax] with auto-detected or specified precision
static std::string formatBinRange(double vmin, double vmax, int fixed_decimals = -1) {
    int dec = (fixed_decimals < 0) ? std::max(getDecimalPlaces(vmin), getDecimalPlaces(vmax)) : fixed_decimals;
    return "[" + formatDouble(vmin, dec) + ", " + formatDouble(vmax, dec) + "]";
}

// Computes dynamic, aesthetically pleasing Y-axis ranges for ratio pads
static void computePadYRange(double pad_min_r, double pad_max_r, double& ymin_out, double& ymax_out, int& ndiv_out) {
    if (pad_min_r > 1e8 || pad_max_r < -1e8) {
        ymin_out = 0.5;
        ymax_out = 1.5;
        ndiv_out = 502;
        return;
    }
    static const std::vector<double> allowed_steps = {0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0};
    for (double step : allowed_steps) {
        double cur_ymin = std::floor((pad_min_r - 0.001) / step) * step;
        double cur_ymax = std::ceil((pad_max_r + 0.001) / step) * step;
        if (pad_min_r >= 0.0 && cur_ymin < 0.0) cur_ymin = 0.0;
        if (cur_ymin >= 1.0) cur_ymin = 1.0 - step;
        if (cur_ymax <= 1.0) cur_ymax = 1.0 + step;
        cur_ymin = std::round(cur_ymin * 10000.0) / 10000.0;
        cur_ymax = std::round(cur_ymax * 10000.0) / 10000.0;
        int n_intervals = static_cast<int>(std::round((cur_ymax - cur_ymin) / step));
        if (n_intervals <= 8 || step == allowed_steps.back()) {
            if (n_intervals < 2) {
                cur_ymax = cur_ymin + 2 * step;
                n_intervals = 2;
            }
            ymin_out = cur_ymin;
            ymax_out = cur_ymax;
            ndiv_out = 500 + n_intervals;
            return;
        }
    }
    ymin_out = 0.0;
    ymax_out = std::ceil(pad_max_r + 0.5);
    ndiv_out = 504;
}

// ------------------------------------------------------------------------------
// Kinematic Structures and Projection Utilities
// ------------------------------------------------------------------------------

struct VarInfo {
    std::string name;
    std::string label;
    std::string unit;
    int nbins;
    int original_priority; // Q2=3, beta=2, xpom=1
    int axis;              // 1 = X (Q2), 2 = Y (beta), 3 = Z (xpom)
    std::vector<double> edges;
};

// Projects a 3D histogram onto 1D along the designated X variable axis
static TH1D* ProjectTH3(TH3D* h3, const std::string& name, const VarInfo& varX, const VarInfo& varY, int iY, const VarInfo& /*varZ*/, int iZ) {
    int first_other1 = (varY.axis == 2) ? iY : iZ;
    int last_other1  = first_other1;
    int first_other2 = (varY.axis == 2) ? iZ : iY;
    int last_other2  = first_other2;

    TH1D* h = nullptr;
    if (varX.axis == 1)      h = h3->ProjectionX(name.c_str(), first_other1, last_other1, first_other2, last_other2);
    else if (varX.axis == 2) h = h3->ProjectionY(name.c_str(), first_other1, last_other1, first_other2, last_other2);
    else                     h = h3->ProjectionZ(name.c_str(), first_other1, last_other1, first_other2, last_other2);
    if (h) h->SetDirectory(nullptr);
    return h;
}

// Physical and conversion constants
static constexpr double ALPHA = 1.0 / 137.035999;
static constexpr double NB_TO_GEV_M2 = 2.5682e-6; // 1 nb in GeV^-2

// Container for 3D kinematic bin properties and event counts
struct Bin3D {
    int bin_id = 0;
    double Q2_min = 0.0, Q2_max = 0.0;
    double beta_min = 0.0, beta_max = 0.0;
    double xpom_min = 0.0, xpom_max = 0.0;
    int iy = -1, iz = -1;
    double nTruth = 0.0;
    double nReco_MC = 0.0;
    double nPass_MC = 0.0;
    double nSame_MC = 0.0;
    double nData = 0.0;
    double sum_y_truth = 0.0;
    double sum_y_data = 0.0;
    double corr = 0.0;
    double sig_corr = 0.0;
    double avg_y = 0.0;
    double Y_plus = 0.0;
    double factor = 0.0;
    double xpom_sigma_r = 0.0;
    double xpom_sigma_r_err = 0.0;
    double xpom_sigma_r_err_stat = 0.0;
    double xpom_sigma_r_err_syst = 0.0;
    double avg_y_MC = 0.0;
    double Y_plus_MC = 0.0;
    double factor_MC = 0.0;
    double xpom_sigma_r_MC = 0.0;
    double xpom_sigma_r_err_MC = 0.0;
    double acc = 0.0;
    double acc_err = 0.0;
    double yield = 0.0;
    double yield_err = 0.0;
    // Fiducial-volume treatment
    double sum_f_truth = 0.0;     // sum over truth events of Q^4 beta xpom / (2 pi alpha^2 Y+)
    double sum_f2_truth = 0.0;    // sum of squares, for the statistical error of the MC prediction
    double sum_Q2_truth = 0.0, sum_beta_truth = 0.0, sum_xpom_truth = 0.0;
    double dV_fid = 0.0;          // volume of the bin inside the truth-level cuts
    double fid_fraction = 0.0;    // dV_fid / full box volume
    double Q2_ref = 0.0, beta_ref = 0.0, xpom_ref = 0.0;   // centroid of the fiducial region
};

// Truth-level kinematic cuts that depend only on (Q2, beta, xpom) for a given beam setup
struct FidCuts {
    double s = 0.0, Ee = 0.0;
    double Q2_min = 0.0, y_min = 0.0, y_max = 1.0;
    double Ee_min = 0.0, etaE_min = -1e9, etaE_max = 1e9;
    double xpom_max = 1.0;
};

// True if the point lies inside the truth-level DIS selection of Steering.cpp
// (Q2, y, scattered-electron energy and pseudorapidity, x_L). Massless kinematics:
//   y = Q2 / (s beta xpom),  E' = Ee (1 - y) + Q2 / (4 Ee),  sin^2(theta_s/2) = Q2 / (4 Ee E'),
//   eta_e = ln tan(theta_s/2)  (theta_s = scattering angle w.r.t. the incoming electron).
static inline bool inTruthFiducial(double Q2, double beta, double xpom, const FidCuts& c) {
    const double y = Q2 / (c.s * beta * xpom);
    if (!(y > c.y_min && y < c.y_max && y < 1.0)) return false;
    if (!(Q2 > c.Q2_min)) return false;
    if (!(xpom < c.xpom_max)) return false;
    if (c.Ee > 0.0) {
        const double Eprime = c.Ee * (1.0 - y) + Q2 / (4.0 * c.Ee);
        if (!(Eprime > c.Ee_min)) return false;
        const double s2 = Q2 / (4.0 * c.Ee * Eprime);
        if (s2 > 0.0 && s2 < 1.0) {
            const double eta = 0.5 * std::log(s2 / (1.0 - s2));
            if (eta < c.etaE_min || eta > c.etaE_max) return false;
        }
    }
    return true;
}

struct FidVolume { double V = 0.0, fraction = 0.0, Q2 = 0.0, beta = 0.0, xpom = 0.0; };

// Volume and centroid of the part of a (Q2, beta, xpom) box that passes inTruthFiducial,
// by midpoint integration on an n^3 grid.
static FidVolume fiducialVolume(double q2lo, double q2hi, double blo, double bhi,
                                double xlo, double xhi, const FidCuts& c, int n = 64) {
    FidVolume r;
    const double dq = (q2hi - q2lo) / n, db = (bhi - blo) / n, dx = (xhi - xlo) / n;
    double sq = 0.0, sb = 0.0, sx = 0.0;
    long nin = 0;
    for (int ib = 0; ib < n; ++ib) {
        const double b = blo + (ib + 0.5) * db;
        for (int ix = 0; ix < n; ++ix) {
            const double x = xlo + (ix + 0.5) * dx;
            for (int iq = 0; iq < n; ++iq) {
                const double q = q2lo + (iq + 0.5) * dq;
                if (inTruthFiducial(q, b, x, c)) { ++nin; sq += q; sb += b; sx += x; }
            }
        }
    }
    const double Vfull = (q2hi - q2lo) * (bhi - blo) * (xhi - xlo);
    r.fraction = (double)nin / ((double)n * n * n);
    r.V = Vfull * r.fraction;
    if (nin > 0) { r.Q2 = sq / nin; r.beta = sb / nin; r.xpom = sx / nin; }
    return r;
}

// Configures global ROOT styling
static void setupStyle() {
    gStyle->SetOptStat(0);
    gStyle->SetTitleFontSize(0.055);
    gStyle->SetPadTopMargin(0.12);
    gStyle->SetPadRightMargin(0.06);
    gStyle->SetPadLeftMargin(0.16);
    gStyle->SetPadBottomMargin(0.14);
    gStyle->SetEndErrorSize(5);
    gStyle->SetErrorX(0);
    TGaxis::SetMaxDigits(3);
}

int main(int argc, char **argv) {
  std::string rootFileName = "steered_10x100_DDIS.root";
  if (argc > 1) rootFileName = argv[1];

  std::string yamlFileName = "bin_9x130.yaml";
  if (argc > 2) yamlFileName = argv[2];

  gErrorIgnoreLevel = kError;
  const std::string logoPath = "ePIC_logo.png";

  // Extract energy tag (NNxNNN) from filename
  auto extractEnergyTag = [](const std::string &path) -> std::string {
    size_t slash = path.rfind('/');
    std::string fname =
        (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t s = fname.find('_');
    size_t e = fname.rfind('_');
    if (s != std::string::npos && e != std::string::npos && s != e)
      return fname.substr(s + 1, e - s - 1);
    return "unknown";
  };
  const std::string energyTag = extractEnergyTag(rootFileName);
  const std::string outdir = energyTag + "/DiffractiveReducedCrossSection";

  setupStyle();
  gSystem->mkdir(outdir.c_str(), kTRUE);

  // --- Extract beam energies and compute s = 4 * Ee * Ep ---
  double Ee = 10.0, Ep = 100.0;
  ExtractBeamEnergiesFromFilename(rootFileName, Ee, Ep);
  const double sqrtS = ComputeSqrtS(Ee, Ep);   // 2*sqrt(Ee*Ep)
  const double s     = sqrtS * sqrtS;
  std::cout << "sqrt(s) = " << sqrtS << " GeV,  s = " << s << " GeV^2\n";

  // --- Load 3D bins (Q2 x beta x xpom) from YAML ---
  std::cout << "Loading bins from " << yamlFileName << " ...\n";
  YAML::Node root = YAML::LoadFile(yamlFileName);

  bool use_B0 = true;
  YAML::Node cNode = root["cuts"] ? root["cuts"] : root;
  if (cNode["use_B0"]) use_B0 = cNode["use_B0"].as<bool>();
  else if (cNode["enable_B0"]) use_B0 = cNode["enable_B0"].as<bool>();
  else if (cNode["disable_B0"]) use_B0 = !cNode["disable_B0"].as<bool>();
  else if (root["use_B0"]) use_B0 = root["use_B0"].as<bool>();
  else if (root["enable_B0"]) use_B0 = root["enable_B0"].as<bool>();
  else if (root["disable_B0"]) use_B0 = !root["disable_B0"].as<bool>();
  std::cout << "DiffractiveReducedCrossSection B0 tagger status: " << (use_B0 ? "ENABLED" : "DISABLED") << "\n";
  
  std::vector<double> q2_edges;
  std::vector<double> beta_edges;
  std::vector<double> xpom_edges;

  if (root["3D_bins"]) {
    std::set<double> q2_set, beta_set, xpom_set;
    for (auto b : root["3D_bins"]) {
      q2_set.insert(b["Q2_min"].as<double>());
      q2_set.insert(b["Q2_max"].as<double>());
      beta_set.insert(b["beta_min"].as<double>());
      beta_set.insert(b["beta_max"].as<double>());
      xpom_set.insert(b["xpom_min"].as<double>());
      xpom_set.insert(b["xpom_max"].as<double>());
    }
    q2_edges.assign(q2_set.begin(), q2_set.end());
    beta_edges.assign(beta_set.begin(), beta_set.end());
    xpom_edges.assign(xpom_set.begin(), xpom_set.end());
    std::cout << "Bin edges constructed dynamically from 3D_bins.\n";
  } else {
    if (!root["Q2_bins"] || !root["beta_bins"] || !root["xpom_bins"]) {
      std::cerr << "ERROR: Missing binning definitions (Q2_bins, beta_bins, xpom_bins) in "
                << yamlFileName << "\n";
      return 1;
    }
    for (auto n : root["Q2_bins"]) q2_edges.push_back(n.as<double>());
    for (auto n : root["beta_bins"]) beta_edges.push_back(n.as<double>());
    for (auto n : root["xpom_bins"]) xpom_edges.push_back(n.as<double>());
    std::cout << "Bin edges loaded from Q2_bins, beta_bins, xpom_bins.\n";
  }

  int nQ2   = (int)q2_edges.size()   - 1;
  int nBeta = (int)beta_edges.size() - 1;
  int nXpom = (int)xpom_edges.size() - 1;

  // 100 fine Q2 bins for smooth MC Truth prediction plot
  int nQ2_fine = 100;
  std::vector<double> q2_edges_fine(nQ2_fine + 1);
  double log_q2_min = std::log10(q2_edges.front());
  double log_q2_max = std::log10(q2_edges.back());
  double dlog_q2 = (log_q2_max - log_q2_min) / nQ2_fine;
  for (int i = 0; i <= nQ2_fine; ++i) {
    q2_edges_fine[i] = std::pow(10.0, log_q2_min + i * dlog_q2);
  }

  std::cout << "Grid: " << nQ2 << " Q2 bins x " << nBeta << " beta bins x " << nXpom << " xpom bins.\n";

  // Active flag grid (ix, iy, iz) -> bool
  std::vector<std::vector<std::vector<bool>>> active_3d(
      nQ2, std::vector<std::vector<bool>>(nBeta, std::vector<bool>(nXpom, false)));

  auto findBinIndex = [](const std::vector<double> &edges, double val) -> int {
    if (val < edges.front() || val >= edges.back()) return -1;
    auto it = std::upper_bound(edges.begin(), edges.end(), val);
    return (int)std::distance(edges.begin(), it) - 1;
  };

  std::vector<Bin3D> bins_3d;
  std::vector<std::vector<std::vector<int>>> slice_bin_indices(
      nXpom, std::vector<std::vector<int>>(nBeta));

  if (root["3D_bins"]) {
    for (auto b : root["3D_bins"]) {
      Bin3D bin;
      bin.bin_id = b["bin_id"].as<int>();
      bin.Q2_min = b["Q2_min"].as<double>();
      bin.Q2_max = b["Q2_max"].as<double>();
      bin.beta_min = b["beta_min"].as<double>();
      bin.beta_max = b["beta_max"].as<double>();
      bin.xpom_min = b["xpom_min"].as<double>();
      bin.xpom_max = b["xpom_max"].as<double>();

      double beta_mid = 0.5 * (bin.beta_min + bin.beta_max);
      double xpom_mid = 0.5 * (bin.xpom_min + bin.xpom_max);
      bin.iy = findBinIndex(beta_edges, beta_mid);
      bin.iz = findBinIndex(xpom_edges, xpom_mid);

      int k = (int)bins_3d.size();
      bins_3d.push_back(bin);
      if (bin.iz >= 0 && bin.iz < nXpom && bin.iy >= 0 && bin.iy < nBeta) {
        slice_bin_indices[bin.iz][bin.iy].push_back(k);
        for (int ix = 0; ix < nQ2; ++ix) {
          if (q2_edges[ix] >= bin.Q2_min - 1e-4 && q2_edges[ix + 1] <= bin.Q2_max + 1e-4) {
            active_3d[ix][bin.iy][bin.iz] = true;
          }
        }
      }
    }
    std::cout << "Loaded " << bins_3d.size() << " active 3D bins restriction from YAML.\n";
  } else {
    // Default to all bins active
    for (int ix = 0; ix < nQ2; ++ix) {
      for (int iy = 0; iy < nBeta; ++iy) {
        for (int iz = 0; iz < nXpom; ++iz) {
          active_3d[ix][iy][iz] = true;
        }
      }
    }
    std::cout << "No 3D_bins restriction in YAML. All bins are active.\n";
  }

  double sigma_total = 4.22;
  if (root["sigma_total"]) {
    sigma_total = root["sigma_total"].as<double>();
  } else if (root["sigma_tot"]) {
    sigma_total = root["sigma_tot"].as<double>();
  }
  std::cout << "Loaded sigma_total = " << sigma_total << " nb\n";

  // --- Truth-level kinematic cuts (same YAML keys as Steering.cpp) ---
  FidCuts fid;
  fid.s = s;
  fid.Ee = Ee;
  if (cNode["Q2_min"])   fid.Q2_min   = cNode["Q2_min"].as<double>();
  if (cNode["y_min"])    fid.y_min    = cNode["y_min"].as<double>();
  if (cNode["y_max"])    fid.y_max    = cNode["y_max"].as<double>();
  if (cNode["Ee_min"])   fid.Ee_min   = cNode["Ee_min"].as<double>();
  if (cNode["etaE_min"]) fid.etaE_min = cNode["etaE_min"].as<double>();
  if (cNode["etaE_max"]) fid.etaE_max = cNode["etaE_max"].as<double>();
  if (cNode["xL_min"])   fid.xpom_max = 1.0 - cNode["xL_min"].as<double>();
  double min_fid_fraction = 0.5;
  if (root["min_fid_fraction"]) min_fid_fraction = root["min_fid_fraction"].as<double>();
  else if (cNode["min_fid_fraction"]) min_fid_fraction = cNode["min_fid_fraction"].as<double>();
  std::cout << "Fiducial bin volume: Q2 > " << fid.Q2_min << ", " << fid.y_min << " < y < " << fid.y_max
            << ", E'_e > " << fid.Ee_min << ", " << fid.etaE_min << " < eta_e < " << fid.etaE_max
            << ", xpom < " << fid.xpom_max << "; bins kept if fraction >= " << min_fid_fraction << "\n";

  // Volume and centroid of each 3D bin inside the cuts
  for (auto &b : bins_3d) {
    FidVolume fv = fiducialVolume(b.Q2_min, b.Q2_max, b.beta_min, b.beta_max, b.xpom_min, b.xpom_max, fid);
    b.dV_fid = fv.V;
    b.fid_fraction = fv.fraction;
    b.Q2_ref = fv.Q2;
    b.beta_ref = fv.beta;
    b.xpom_ref = fv.xpom;
  }



  // --- Open ROOT file ---
  TFile *fIn = TFile::Open(rootFileName.c_str(), "READ");
  if (!fIn || fIn->IsZombie()) {
    std::cerr << "ERROR: cannot open " << rootFileName << "\n";
    return 1;
  }
  TTree *tr = (TTree *)fIn->Get("events");
  if (!tr) {
    tr = (TTree *)fIn->Get("Events");
  }
  if (!tr) {
    std::cerr << "ERROR: TTree 'events'/'Events' not found\n";
    fIn->Close();
    return 1;
  }
  std::cout << "Processing " << tr->GetEntries() << " entries from " << rootFileName << " ...\n";

  // --- Branch variables ---
  Float_t SumEPz_MC   = BADVAL;
  Float_t SumEPz_data = BADVAL;

  Float_t Q2_gen = BADVAL, x_gen = BADVAL, y_gen = BADVAL;
  Float_t xL_gen = BADVAL, t_gen = BADVAL;

  Float_t Q2_reco = BADVAL, xbj_reco = BADVAL, y_reco = BADVAL;
  
  Float_t xpom_RP = BADVAL, beta_RP = BADVAL;
  Float_t xpom_B0 = BADVAL, beta_B0 = BADVAL;

  Bool_t passCuts_RP = false, passCuts_B0 = false;
  Bool_t passStation1 = false, passStation2 = false;
  Bool_t passAllCuts = false;
  Bool_t passTruthVisibleTagged = false;
  Bool_t passTruthVisibleRP = false;

  tr->SetBranchStatus("*", 0);
  auto Attach = [&](const char *name, void *addr) {
    if (tr->GetBranch(name)) {
      tr->SetBranchStatus(name, 1);
      tr->SetBranchAddress(name, addr);
    } else {
      std::cerr << "WARNING: branch '" << name << "' not found in tree\n";
    }
  };

  Attach("SumEPz_MC",   &SumEPz_MC);
  Attach("SumEPz_data", &SumEPz_data);
  Attach("Q2_gen",      &Q2_gen);
  Attach("x_gen",       &x_gen);
  Attach("y_gen",       &y_gen);
  Attach("xL_gen",      &xL_gen);
  Attach("t_gen",       &t_gen);
  Attach("Q2",          &Q2_reco);
  Attach("xbj",         &xbj_reco);
  Attach("y",           &y_reco);
  Attach("xpom_RP",     &xpom_RP);
  Attach("beta_RP",     &beta_RP);
  Attach("xpom_B0",     &xpom_B0);
  Attach("beta_B0",     &beta_B0);
  Attach("passCuts_RP", &passCuts_RP);
  Attach("passCuts_B0", &passCuts_B0);
  Attach("passStation1",&passStation1);
  Attach("passStation2",&passStation2);
  Attach("passAllCuts", &passAllCuts);
  Attach("passTruthVisibleTagged", &passTruthVisibleTagged);
  Attach("passTruthVisibleRP",     &passTruthVisibleRP);

  bool hasTruthVisibleBranch = (tr->GetBranch("passTruthVisibleTagged") != nullptr);
  bool hasTruthVisibleRPBranch = (tr->GetBranch("passTruthVisibleRP") != nullptr);

  // --- Book 3D histograms ---
  auto makeH3 = [&](const char *name) -> TH3D * {
    TH3D *h = new TH3D(name, "",
                       nQ2,   q2_edges.data(),
                       nBeta, beta_edges.data(),
                       nXpom, xpom_edges.data());
    h->Sumw2();
    return h;
  };

  TH3D *h_truth       = makeH3("h_truth");
  TH3D *h_pass_MC     = makeH3("h_pass_MC");
  TH3D *h_reco_MC     = makeH3("h_reco_MC");
  TH3D *h_reco_data   = makeH3("h_reco_data");
  TH3D *h_sum_y_truth = makeH3("h_sum_y_truth");
  TH3D *h_sum_y_data  = makeH3("h_sum_y_data");

  TH3D *h_truth_fine = new TH3D("h_truth_fine", "",
                                nQ2_fine, q2_edges_fine.data(),
                                nBeta,    beta_edges.data(),
                                nXpom,    xpom_edges.data());
  h_truth_fine->Sumw2();

  TH3D *h_sum_y_truth_fine = new TH3D("h_sum_y_truth_fine", "",
                                      nQ2_fine, q2_edges_fine.data(),
                                      nBeta,    beta_edges.data(),
                                      nXpom,    xpom_edges.data());
  h_sum_y_truth_fine->Sumw2();

  // Sum of the per-event kinematic factor Q^4 beta xpom / (2 pi alpha^2 Y+) in fine Q2 bins
  TH3D *h_sum_f_truth_fine = new TH3D("h_sum_f_truth_fine", "",
                                      nQ2_fine, q2_edges_fine.data(),
                                      nBeta,    beta_edges.data(),
                                      nXpom,    xpom_edges.data());
  h_sum_f_truth_fine->Sumw2();

  // --- Event loop ---
  Long64_t nMC_total = 0, nData_total = 0;
  const Long64_t nEntries = tr->GetEntries();

  for (Long64_t i = 0; i < nEntries; ++i) {
    tr->GetEntry(i);

    const bool isMC   = (SumEPz_MC   > -900.f);
    const bool isData = (SumEPz_data > -900.f);

    if (isMC) {
      ++nMC_total;

      // MC Truth Selection
      bool isTruthVisible = false;
      if (use_B0 && hasTruthVisibleBranch) {
        isTruthVisible = passTruthVisibleTagged;
      } else if (!use_B0 && hasTruthVisibleRPBranch) {
        isTruthVisible = passTruthVisibleRP;
      } else {
        bool cutTruthDIS = good(Q2_gen) && (Q2_gen > 5.5f) && good(y_gen) &&
                           (y_gen > 0.01f && y_gen < 0.95f);
        bool cutTruthxL = good(xL_gen) && (xL_gen > 0.8f && xL_gen < 1.0f);
        isTruthVisible = cutTruthDIS && cutTruthxL;
      }

      // MC Reco Selection
      bool passReco = false;
      int k_reco = -1;
      if (passAllCuts && good(Q2_reco)) {
        const bool useRP = passCuts_RP && passStation1 && passStation2;
        float xpom_rec = useRP ? xpom_RP : (use_B0 ? xpom_B0 : BADVAL);
        float beta_rec = useRP ? beta_RP : (use_B0 ? beta_B0 : BADVAL);

        if (good(xpom_rec) && good(beta_rec)) {
          h_reco_MC->Fill(Q2_reco, beta_rec, xpom_rec);
          passReco = true;
          int iz = findBinIndex(xpom_edges, xpom_rec);
          int iy = findBinIndex(beta_edges, beta_rec);
          if (iz >= 0 && iz < nXpom && iy >= 0 && iy < nBeta) {
            for (int k : slice_bin_indices[iz][iy]) {
              const auto &b = bins_3d[k];
              if (Q2_reco >= b.Q2_min && Q2_reco < b.Q2_max) {
                bins_3d[k].nReco_MC += 1.0;
                k_reco = k;
                break;
              }
            }
          }
        }
      }

      int k_truth = -1;
      if (isTruthVisible && good(Q2_gen) && good(xL_gen) && xL_gen < 1.0f && good(x_gen) && x_gen > 0.0f) {
        float xpom_truth = 1.0f - xL_gen;
        float beta_truth = x_gen / (1.0f - xL_gen);

        h_truth->Fill(Q2_gen, beta_truth, xpom_truth);
        h_sum_y_truth->Fill(Q2_gen, beta_truth, xpom_truth, y_gen);

        h_truth_fine->Fill(Q2_gen, beta_truth, xpom_truth);
        h_sum_y_truth_fine->Fill(Q2_gen, beta_truth, xpom_truth, y_gen);

        // Per-event kinematic factor (truth kinematics)
        double f_evt = 0.0;
        if (good(y_gen) && y_gen > 0.0f && y_gen < 1.0f) {
          const double Yp_evt = 1.0 + (1.0 - (double)y_gen) * (1.0 - (double)y_gen);
          f_evt = (double)Q2_gen * (double)Q2_gen * (double)beta_truth * (double)xpom_truth /
                  (2.0 * M_PI * ALPHA * ALPHA * Yp_evt);
        }
        h_sum_f_truth_fine->Fill(Q2_gen, beta_truth, xpom_truth, f_evt);

        if (passReco) {
          h_pass_MC->Fill(Q2_gen, beta_truth, xpom_truth);
        }

        int iz = findBinIndex(xpom_edges, xpom_truth);
        int iy = findBinIndex(beta_edges, beta_truth);
        if (iz >= 0 && iz < nXpom && iy >= 0 && iy < nBeta) {
          for (int k : slice_bin_indices[iz][iy]) {
            const auto &b = bins_3d[k];
            if (Q2_gen >= b.Q2_min && Q2_gen < b.Q2_max) {
              bins_3d[k].nTruth += 1.0;
              bins_3d[k].sum_y_truth += y_gen;
              bins_3d[k].sum_f_truth += f_evt;
              bins_3d[k].sum_f2_truth += f_evt * f_evt;
              bins_3d[k].sum_Q2_truth += Q2_gen;
              bins_3d[k].sum_beta_truth += beta_truth;
              bins_3d[k].sum_xpom_truth += xpom_truth;
              if (passReco) {
                bins_3d[k].nPass_MC += 1.0;
              }
              k_truth = k;
              break;
            }
          }
        }
      }

      if (k_truth >= 0 && k_reco >= 0 && k_truth == k_reco) {
        bins_3d[k_truth].nSame_MC += 1.0;
      }

    } else if (isData) {
      ++nData_total;

      // Data Reco Selection
      if (passAllCuts && good(Q2_reco) && good(y_reco)) {
        const bool useRP = passCuts_RP && passStation1 && passStation2;
        float xpom_rec = useRP ? xpom_RP : (use_B0 ? xpom_B0 : BADVAL);
        float beta_rec = useRP ? beta_RP : (use_B0 ? beta_B0 : BADVAL);

        if (good(xpom_rec) && good(beta_rec)) {
          h_reco_data->Fill(Q2_reco, beta_rec, xpom_rec);
          h_sum_y_data->Fill(Q2_reco, beta_rec, xpom_rec, y_reco);

          int iz = findBinIndex(xpom_edges, xpom_rec);
          int iy = findBinIndex(beta_edges, beta_rec);
          if (iz >= 0 && iz < nXpom && iy >= 0 && iy < nBeta) {
            for (int k : slice_bin_indices[iz][iy]) {
              const auto &b = bins_3d[k];
              if (Q2_reco >= b.Q2_min && Q2_reco < b.Q2_max) {
                bins_3d[k].nData += 1.0;
                bins_3d[k].sum_y_data += y_reco;
                break;
              }
            }
          }
        }
      }
    }
  }

  std::cout << "MC events   : " << nMC_total   << "\n"
            << "Data events : " << nData_total  << "\n";

  double L_target = 2.5e6;   // in nb^{-1} (default 2.5 fb^-1)
  if (root["lumi"]) {
    L_target = root["lumi"].as<double>();
    if (L_target < 1e4) L_target *= 1e6; // Convert fb^-1 to nb^-1
  } else if (root["L_target"]) {
    L_target = root["L_target"].as<double>();
    if (L_target < 1e4) L_target *= 1e6; // Convert fb^-1 to nb^-1
  }
  const double L_MC   = (nMC_total   > 0) ? (double)nMC_total   / sigma_total : 1.0;
  const double L_data = (nData_total > 0) ? (double)nData_total / sigma_total : 1.0;

  std::cout << "MC   lumi: " << L_MC   << " nb^-1\n"
            << "Data lumi: " << L_data << " nb^-1\n";

  // --- Booking Output Histograms ---
  TH3D *h_sigma_Final = (TH3D *)h_reco_data->Clone("h_sigma_Final");
  h_sigma_Final->SetDirectory(nullptr);

  TH3D *h_sigma_Final_stat = (TH3D *)h_reco_data->Clone("h_sigma_Final_stat");
  h_sigma_Final_stat->SetDirectory(nullptr);

  TH3D *h_sigma_MC = (TH3D *)h_reco_data->Clone("h_sigma_MC");
  h_sigma_MC->SetDirectory(nullptr);

  TH3D *h_Acceptance = (TH3D *)h_reco_data->Clone("h_Acceptance");
  h_Acceptance->SetDirectory(nullptr);

  TH3D *h_Yield_Data = (TH3D *)h_reco_data->Clone("h_Yield_Data");
  h_Yield_Data->SetDirectory(nullptr);

  // --- MC Fine Bins 3D Histogram ---
  TH3D *h_sigma_MC_fine = new TH3D("h_sigma_MC_fine", "",
                                  nQ2_fine, q2_edges_fine.data(),
                                  nBeta,    beta_edges.data(),
                                  nXpom,    xpom_edges.data());
  h_sigma_MC_fine->SetDirectory(nullptr);
  VarInfo vQ2   = {"Q2", "Q^{2}", "[GeV^{2}]", nQ2, 3, 1, q2_edges};
  VarInfo vBeta = {"beta", "#beta", "", nBeta, 2, 2, beta_edges};
  VarInfo vXpom = {"xpom", "x_{IP}", "", nXpom, 1, 3, xpom_edges};

  const VarInfo varX = vQ2;
  const VarInfo varY = vBeta;
  const VarInfo varZ = vXpom;

  int varY_dec = 0;
  for (double e : varY.edges) {
    varY_dec = std::max(varY_dec, getDecimalPlaces(e));
  }
  int varZ_dec = 0;
  for (double e : varZ.edges) {
    varZ_dec = std::max(varZ_dec, getDecimalPlaces(e));
  }

  // Cache of fiducial volumes of the fine (Q2_fine, beta, xpom) cells: (volume, fraction)
  std::map<std::tuple<int, int, int>, std::pair<double, double>> fine_fid_cache;

  for (std::string mode : {"target", "data"}) {
    double L_proj = (mode == "target") ? L_target : L_data;
    std::string mode_outdir_q2 = outdir + "/Q2/" + mode;
    std::string mode_outdir_beta = outdir + "/beta/" + mode;
    std::string mode_outdir_ratio_q2   = outdir + "/Q2/Ratios_Q2/" + mode;
    std::string mode_outdir_ratio_beta = outdir + "/beta/Ratios_beta/" + mode;

    gSystem->mkdir(mode_outdir_q2.c_str(), kTRUE);
    gSystem->mkdir(mode_outdir_beta.c_str(), kTRUE);
    gSystem->mkdir(mode_outdir_ratio_q2.c_str(), kTRUE);
    gSystem->mkdir(mode_outdir_ratio_beta.c_str(), kTRUE);

    std::cout << "\n>>> Calculating and plotting for mode: " << mode 
              << " (L_proj = " << L_proj << " nb^-1) ...\n";

    h_sigma_Final->Reset();
    h_sigma_Final_stat->Reset();
    h_sigma_MC->Reset();
    h_Acceptance->Reset();
    h_Yield_Data->Reset();
    h_sigma_MC_fine->Reset();

    struct RenormTableEntry {
      int bin_id;
      int ix, iy, iz;
      double Q2_min, Q2_max, Q2_val;
      double beta_min, beta_max, beta_val;
      double xpom_min, xpom_max, xpom_val;
      double y_data;
      double Y_plus_data;
      double factor_data;
      double N_data;
      double N_truth;
      double N_reco_MC;
      double N_same_MC;
      double corr;
      double xpom_sigma_r_data;
      double xpom_sigma_r_err_data;
      double xpom_sigma_r_err_stat_data;
      double xpom_sigma_r_err_lumi_norm_data;
      double xpom_sigma_r_err_elec_purity_p2p_data;
      double xpom_sigma_r_err_elec_purity_norm_data;
      double xpom_sigma_r_err_bin_cent_norm_data;
      double xpom_sigma_r_err_rad_corr_p2p_data;
      double xpom_sigma_r_err_acc_p2p_data;
      double xpom_sigma_r_err_acc_norm_data;
      double xpom_sigma_r_err_low_y_p2p_data;
      double xpom_sigma_r_err_uncorr_tot_data;
      double xpom_sigma_r_err_norm_tot_data;
      double xpom_sigma_r_err_syst_tot_data;
      double y_MC;
      double Y_plus_MC;
      double factor_MC;
      double xpom_sigma_r_MC;
      double xpom_sigma_r_err_MC;
      double Q2_ref, beta_ref, xpom_ref;
      double fid_fraction, dV_fid;
      double Q2_mean_truth, beta_mean_truth, xpom_mean_truth;
    };

    std::vector<RenormTableEntry> renorm_table;

    // --- Bin-by-bin cross section calculation ---
    static int warn_count = 0;

    for (auto &b : bins_3d) {
      double dQ2    = b.Q2_max - b.Q2_min;
      double dbeta  = b.beta_max - b.beta_min;
      double dxpom  = b.xpom_max - b.xpom_min;
      // Volume of the bin inside the truth-level cuts (not the full box dQ2*dbeta*dxpom)
      (void)dQ2; (void)dbeta; (void)dxpom;
      double dV     = b.dV_fid;
      double Q2_val = 0.5 * (b.Q2_min + b.Q2_max);
      double beta_val = 0.5 * (b.beta_min + b.beta_max);
      double xpom_val = 0.5 * (b.xpom_min + b.xpom_max);

      static constexpr double MIN_STATS = 20.0;
      if (b.nData <= MIN_STATS || b.nReco_MC <= 0.0 || b.nTruth <= 0.0 ||
          dV <= 0.0 || b.fid_fraction < min_fid_fraction || b.sum_f_truth <= 0.0) {
        b.xpom_sigma_r = 0.0;
        b.xpom_sigma_r_err = 0.0;
        continue;
      }

      double corr     = b.nTruth / b.nReco_MC;
      double var_rel  = 1.0 / b.nTruth + 1.0 / b.nReco_MC - (2.0 * b.nSame_MC) / (b.nTruth * b.nReco_MC);
      double sig_corr = (var_rel > 0.0) ? corr * std::sqrt(var_rel) : 0.0;

      double avg_y = (b.nData > 0.0) ? b.sum_y_data / b.nData : 0.0;
      if (!std::isfinite(avg_y) || avg_y <= 0.0 || avg_y >= 1.0) {
        avg_y = (b.nTruth > 0.0) ? b.sum_y_truth / b.nTruth : 0.0;
      }
      if (!std::isfinite(avg_y) || avg_y <= 0.0 || avg_y >= 1.0) {
        avg_y = Q2_val / (s * beta_val * xpom_val);
      }
      if (!std::isfinite(avg_y) || avg_y <= 0.0 || avg_y >= 1.0) {
        if (warn_count < 10) {
          std::cout << "WARNING: unphysical y=" << avg_y
                    << " at (Q2=" << Q2_val << ", beta=" << beta_val << ", xpom=" << xpom_val
                    << "). Skipping bin.\n";
          ++warn_count;
        }
        b.xpom_sigma_r = 0.0;
        b.xpom_sigma_r_err = 0.0;
        continue;
      }

      // Kinematic factor averaged event by event over the truth sample of this bin
      // (replaces Q4*beta*xpom/(2 pi alpha^2 Y+) evaluated at the arithmetic bin centre).
      // The same factor is used for data and MC, as part of the MC-based correction.
      double Y_plus = 1.0 + std::pow(1.0 - avg_y, 2);   // kept for the output table only
      double factor = (b.sum_f_truth / b.nTruth) * NB_TO_GEV_M2;

      double N_proj    = b.nData * (L_proj / L_data);
      double cs        = (b.nData * corr) / (L_data * dV);
      double term_data = N_proj * corr * corr;
      double term_corr = N_proj * N_proj * sig_corr * sig_corr;
      double err_stat  = std::sqrt(term_data + term_corr) / (L_proj * dV);
      
      double err_tot    = err_stat;

      b.corr = corr;
      b.sig_corr = sig_corr;
      b.avg_y = avg_y;
      b.Y_plus = Y_plus;
      b.factor = factor;
      b.xpom_sigma_r = cs * factor;
      b.xpom_sigma_r_err = err_tot * factor;
      b.xpom_sigma_r_err_stat = err_stat * factor;
      b.xpom_sigma_r_err_syst = 0.0;

      double avg_y_MC = (b.nTruth > 0.0) ? b.sum_y_truth / b.nTruth : avg_y;
      if (!std::isfinite(avg_y_MC) || avg_y_MC <= 0.0 || avg_y_MC >= 1.0) avg_y_MC = avg_y;
      double Y_plus_MC = 1.0 + std::pow(1.0 - avg_y_MC, 2);   // kept for the output table only
      double factor_MC  = factor;
      double cs_MC      = (b.nTruth / L_MC) / dV;
      // Statistical error of the weighted sum: sqrt(sum f^2), expressed so that err_MC * factor_MC is the error
      double err_MC     = (std::sqrt(b.sum_f2_truth) / b.sum_f_truth) * cs_MC;
      b.avg_y_MC = avg_y_MC;
      b.Y_plus_MC = Y_plus_MC;
      b.factor_MC = factor_MC;
      b.xpom_sigma_r_MC = cs_MC * factor_MC;
      b.xpom_sigma_r_err_MC = err_MC * factor_MC;

      b.acc = (b.nTruth > 0.0) ? (b.nPass_MC / b.nTruth) : 0.0;
      b.acc_err = (b.nTruth > 0.0 && b.acc >= 0.0 && b.acc <= 1.0) ? std::sqrt(b.acc * (1.0 - b.acc) / b.nTruth) : 0.0;
      b.yield = N_proj / dV;
      b.yield_err = (std::sqrt(b.nData) * (L_proj / L_data)) / dV;

      if (b.iy >= 0 && b.iy < nBeta && b.iz >= 0 && b.iz < nXpom) {
        for (int ix = 0; ix < nQ2; ++ix) {
          if (q2_edges[ix] >= b.Q2_min - 1e-4 && q2_edges[ix + 1] <= b.Q2_max + 1e-4) {
            h_sigma_Final->SetBinContent(ix + 1, b.iy + 1, b.iz + 1, b.xpom_sigma_r);
            h_sigma_Final->SetBinError(ix + 1, b.iy + 1, b.iz + 1, b.xpom_sigma_r_err);
            h_sigma_Final_stat->SetBinContent(ix + 1, b.iy + 1, b.iz + 1, b.xpom_sigma_r);
            h_sigma_Final_stat->SetBinError(ix + 1, b.iy + 1, b.iz + 1, b.xpom_sigma_r_err_stat);
            h_sigma_MC->SetBinContent(ix + 1, b.iy + 1, b.iz + 1, b.xpom_sigma_r_MC);
            h_sigma_MC->SetBinError(ix + 1, b.iy + 1, b.iz + 1, b.xpom_sigma_r_err_MC);
            h_Acceptance->SetBinContent(ix + 1, b.iy + 1, b.iz + 1, b.acc);
            h_Acceptance->SetBinError(ix + 1, b.iy + 1, b.iz + 1, b.acc_err);
            h_Yield_Data->SetBinContent(ix + 1, b.iy + 1, b.iz + 1, b.yield);
            h_Yield_Data->SetBinError(ix + 1, b.iy + 1, b.iz + 1, b.yield_err);
          }
        }
      }

      RenormTableEntry rentry;
      rentry.bin_id = b.bin_id;
      rentry.ix = 0;
      rentry.iy = b.iy + 1;
      rentry.iz = b.iz + 1;
      rentry.Q2_min = b.Q2_min;
      rentry.Q2_max = b.Q2_max;
      rentry.Q2_val = Q2_val;
      rentry.beta_min = b.beta_min;
      rentry.beta_max = b.beta_max;
      rentry.beta_val = beta_val;
      rentry.xpom_min = b.xpom_min;
      rentry.xpom_max = b.xpom_max;
      rentry.xpom_val = xpom_val;
      rentry.y_data = avg_y;
      rentry.Y_plus_data = Y_plus;
      rentry.factor_data = factor;
      rentry.N_data = b.nData;
      rentry.N_truth = b.nTruth;
      rentry.N_reco_MC = b.nReco_MC;
      rentry.N_same_MC = b.nSame_MC;
      rentry.corr = corr;
      rentry.xpom_sigma_r_data = cs * factor;
      rentry.xpom_sigma_r_err_data = err_tot * factor;
      rentry.xpom_sigma_r_err_stat_data = err_stat * factor;
      rentry.xpom_sigma_r_err_lumi_norm_data = 0.0;
      rentry.xpom_sigma_r_err_elec_purity_p2p_data = 0.0;
      rentry.xpom_sigma_r_err_elec_purity_norm_data = 0.0;
      rentry.xpom_sigma_r_err_bin_cent_norm_data = 0.0;
      rentry.xpom_sigma_r_err_rad_corr_p2p_data = 0.0;
      rentry.xpom_sigma_r_err_acc_p2p_data = 0.0;
      rentry.xpom_sigma_r_err_acc_norm_data = 0.0;
      rentry.xpom_sigma_r_err_low_y_p2p_data = 0.0;
      rentry.xpom_sigma_r_err_uncorr_tot_data = 0.0;
      rentry.xpom_sigma_r_err_norm_tot_data = 0.0;
      rentry.xpom_sigma_r_err_syst_tot_data = 0.0;
      rentry.y_MC = avg_y_MC;
      rentry.Y_plus_MC = Y_plus_MC;
      rentry.factor_MC = factor_MC;
      rentry.xpom_sigma_r_MC = cs_MC * factor_MC;
      rentry.xpom_sigma_r_err_MC = err_MC * factor_MC;
      rentry.Q2_ref = b.Q2_ref;
      rentry.beta_ref = b.beta_ref;
      rentry.xpom_ref = b.xpom_ref;
      rentry.fid_fraction = b.fid_fraction;
      rentry.dV_fid = b.dV_fid;
      rentry.Q2_mean_truth = b.sum_Q2_truth / b.nTruth;
      rentry.beta_mean_truth = b.sum_beta_truth / b.nTruth;
      rentry.xpom_mean_truth = b.sum_xpom_truth / b.nTruth;
      renorm_table.push_back(rentry);
    }

  // --- Write Renormalization Factor Table (CSV only for data mode) ---
  if (mode == "data") {
    std::string table_csv_path = outdir + "/renormalization_table.csv";
    std::ofstream f_csv(table_csv_path);
    if (f_csv.is_open()) {
      f_csv << "bin_id;ix;iy;iz;Q2_min;Q2_max;Q2_center;beta_min;beta_max;beta_center;xpom_min;xpom_max;xpom_center;y_data;Y_plus_data;factor_data;N_data;N_MC_reco;N_MC_truth;N_MC_same;acc_corr;xpom_sigma_r_data;xpom_sigma_r_err_data;xpom_sigma_r_err_stat_data;xpom_sigma_r_err_lumi_norm_data;xpom_sigma_r_err_elec_purity_p2p_data;xpom_sigma_r_err_elec_purity_norm_data;xpom_sigma_r_err_bin_cent_norm_data;xpom_sigma_r_err_rad_corr_p2p_data;xpom_sigma_r_err_acc_p2p_data;xpom_sigma_r_err_acc_norm_data;xpom_sigma_r_err_low_y_p2p_data;xpom_sigma_r_err_uncorr_tot_data;xpom_sigma_r_err_norm_tot_data;xpom_sigma_r_err_syst_tot_data;y_MC;Y_plus_MC;factor_MC;xpom_sigma_r_MC;xpom_sigma_r_err_MC;Q2_ref;beta_ref;xpom_ref;fid_fraction;dV_fid;Q2_mean_truth;beta_mean_truth;xpom_mean_truth\n";
      for (const auto &re : renorm_table) {
        f_csv << re.bin_id << ";"
              << re.ix << ";" << re.iy << ";" << re.iz << ";"
              << re.Q2_min << ";" << re.Q2_max << ";" << re.Q2_val << ";"
              << re.beta_min << ";" << re.beta_max << ";" << re.beta_val << ";"
              << re.xpom_min << ";" << re.xpom_max << ";" << re.xpom_val << ";"
              << re.y_data << ";" << re.Y_plus_data << ";" << re.factor_data << ";"
              << re.N_data << ";" << re.N_reco_MC << ";" << re.N_truth << ";" << re.N_same_MC << ";"
              << re.corr << ";"
              << re.xpom_sigma_r_data << ";"
              << re.xpom_sigma_r_err_data << ";"
              << re.xpom_sigma_r_err_stat_data << ";"
              << re.xpom_sigma_r_err_lumi_norm_data << ";"
              << re.xpom_sigma_r_err_elec_purity_p2p_data << ";"
              << re.xpom_sigma_r_err_elec_purity_norm_data << ";"
              << re.xpom_sigma_r_err_bin_cent_norm_data << ";"
              << re.xpom_sigma_r_err_rad_corr_p2p_data << ";"
              << re.xpom_sigma_r_err_acc_p2p_data << ";"
              << re.xpom_sigma_r_err_acc_norm_data << ";"
              << re.xpom_sigma_r_err_low_y_p2p_data << ";"
              << re.xpom_sigma_r_err_uncorr_tot_data << ";"
              << re.xpom_sigma_r_err_norm_tot_data << ";"
              << re.xpom_sigma_r_err_syst_tot_data << ";"
              << re.y_MC << ";" << re.Y_plus_MC << ";" << re.factor_MC << ";"
              << re.xpom_sigma_r_MC << ";" << re.xpom_sigma_r_err_MC << ";"
              << re.Q2_ref << ";" << re.beta_ref << ";" << re.xpom_ref << ";"
              << re.fid_fraction << ";" << re.dV_fid << ";"
              << re.Q2_mean_truth << ";" << re.beta_mean_truth << ";" << re.xpom_mean_truth << "\n";
      }
      f_csv.close();
    }

    std::cout << ">>> Saved renormalization table (" << renorm_table.size() << " active bins) to:\n"
              << "    [CSV] " << table_csv_path << "\n";
  }

  // (h_sigma_MC_fine is booked outside the mode loop)

  for (int ix = 1; ix <= h_sigma_MC_fine->GetNbinsX(); ++ix) {
    double dQ2 = h_sigma_MC_fine->GetXaxis()->GetBinWidth(ix);
    double Q2_val = h_sigma_MC_fine->GetXaxis()->GetBinCenter(ix);
    int ix_coarse = findBinIndex(q2_edges, Q2_val);

    for (int iy = 1; iy <= h_sigma_MC_fine->GetNbinsY(); ++iy) {
      double dbeta = h_sigma_MC_fine->GetYaxis()->GetBinWidth(iy);
      double beta_val = h_sigma_MC_fine->GetYaxis()->GetBinCenter(iy);

      for (int iz = 1; iz <= h_sigma_MC_fine->GetNbinsZ(); ++iz) {
        double dxpom = h_sigma_MC_fine->GetZaxis()->GetBinWidth(iz);
        double xpom_val = h_sigma_MC_fine->GetZaxis()->GetBinCenter(iz);
        (void)dQ2; (void)dbeta; (void)dxpom;
        double dV = 0.0;   // fiducial volume of the fine cell, computed below for active cells

        if (ix_coarse < 0 || !active_3d[ix_coarse][iy - 1][iz - 1]) {
          h_sigma_MC_fine->SetBinContent(ix, iy, iz, 0.0);
          h_sigma_MC_fine->SetBinError(ix, iy, iz, 0.0);
          continue;
        }

        double nTruth = h_truth_fine->GetBinContent(ix, iy, iz);
        if (nTruth <= 0.0) {
          h_sigma_MC_fine->SetBinContent(ix, iy, iz, 0.0);
          h_sigma_MC_fine->SetBinError(ix, iy, iz, 0.0);
          continue;
        }

        // Fiducial volume of this fine cell; cells mostly outside the cuts are not drawn
        {
          auto key = std::make_tuple(ix, iy, iz);
          auto it = fine_fid_cache.find(key);
          if (it == fine_fid_cache.end()) {
            FidVolume fv = fiducialVolume(h_sigma_MC_fine->GetXaxis()->GetBinLowEdge(ix),
                                          h_sigma_MC_fine->GetXaxis()->GetBinUpEdge(ix),
                                          h_sigma_MC_fine->GetYaxis()->GetBinLowEdge(iy),
                                          h_sigma_MC_fine->GetYaxis()->GetBinUpEdge(iy),
                                          h_sigma_MC_fine->GetZaxis()->GetBinLowEdge(iz),
                                          h_sigma_MC_fine->GetZaxis()->GetBinUpEdge(iz), fid, 24);
            it = fine_fid_cache.emplace(key, std::make_pair(fv.V, fv.fraction)).first;
          }
          dV = it->second.first;
          if (dV <= 0.0 || it->second.second < min_fid_fraction) {
            h_sigma_MC_fine->SetBinContent(ix, iy, iz, 0.0);
            h_sigma_MC_fine->SetBinError(ix, iy, iz, 0.0);
            continue;
          }
        }

        double sum_y_MC = h_sum_y_truth_fine->GetBinContent(ix, iy, iz);
        double avg_y_MC = sum_y_MC / nTruth;
        if (!std::isfinite(avg_y_MC) || avg_y_MC <= 0.0 || avg_y_MC >= 1.0) {
          avg_y_MC = Q2_val / (s * beta_val * xpom_val);
        }
        if (!std::isfinite(avg_y_MC) || avg_y_MC <= 0.0 || avg_y_MC >= 1.0) {
          h_sigma_MC_fine->SetBinContent(ix, iy, iz, 0.0);
          h_sigma_MC_fine->SetBinError(ix, iy, iz, 0.0);
          continue;
        }

        // Event-averaged kinematic factor of this fine cell
        double sum_f_MC = h_sum_f_truth_fine->GetBinContent(ix, iy, iz);
        if (sum_f_MC <= 0.0) {
          h_sigma_MC_fine->SetBinContent(ix, iy, iz, 0.0);
          h_sigma_MC_fine->SetBinError(ix, iy, iz, 0.0);
          continue;
        }
        double factor_MC = (sum_f_MC / nTruth) * NB_TO_GEV_M2;

        double cs_MC = (nTruth / L_MC) / dV;
        double reduced_cs_MC = cs_MC * factor_MC;

        double rel_err_coarse = 0.05;
        double c_val = h_sigma_MC->GetBinContent(ix_coarse + 1, iy, iz);
        double c_err = h_sigma_MC->GetBinError(ix_coarse + 1, iy, iz);
        if (c_val > 0.0 && c_err > 0.0) {
          rel_err_coarse = std::max(c_err / c_val, 0.05);
        }

        double reduced_err_MC = reduced_cs_MC * rel_err_coarse;

        h_sigma_MC_fine->SetBinContent(ix, iy, iz, reduced_cs_MC);
        h_sigma_MC_fine->SetBinError(ix, iy, iz, reduced_err_MC);
      }
    }
  }


  std::cout << "Plotting strategy selected (Initial Configuration):\n"
            << "  X-axis: " << varX.name << "\n"
            << "  Curves inside plot: " << varY.name << " (precision: " << varY_dec << " decimals)\n"
            << "  Outer slices/plots: " << varZ.name << " (precision: " << varZ_dec << " decimals)\n";

  // Default plot ranges for each outer slice (iz)
  std::vector<double> ymin_plot(varZ.nbins, 1e-3);
  std::vector<double> ymax_plot(varZ.nbins, 400.0);
  std::vector<double> xmin_plot(varZ.nbins, 4);
  std::vector<double> xmax_plot(varZ.nbins, 300);
  std::vector<bool> ymin_is_set(varZ.nbins, false);
  std::vector<bool> ymax_is_set(varZ.nbins, false);
  std::vector<bool> xmin_is_set(varZ.nbins, false);
  std::vector<bool> xmax_is_set(varZ.nbins, false);

  // Label offsets: x_mult[slice_z][curve_y] and y_div[slice_z][curve_y]
  // Default values: x_multiplier = 1.15, y_divisor = 0.85
  std::vector<std::vector<double>> x_mult(varZ.nbins, std::vector<double>(varY.nbins, 1.15));
  std::vector<std::vector<double>> y_div(varZ.nbins, std::vector<double>(varY.nbins, 0.85));
  // Additive offset for power exponent i: i_offset[slice_z][curve_y]
  std::vector<std::vector<int>> i_offset(varZ.nbins, std::vector<int>(varY.nbins, 0));
  // Multiplicative custom factor for curve: curve_factor[slice_z][curve_y]
  std::vector<std::vector<double>> curve_factor(varZ.nbins, std::vector<double>(varY.nbins, 1.0));

  // Load plot ranges and label offsets dynamically from YAML if available
  if (root["plotting_parameters"] && root["plotting_parameters"][varZ.name]) {
    auto plot_node = root["plotting_parameters"][varZ.name];
    if (plot_node["slices"] && plot_node["slices"].IsSequence()) {
      for (auto slice_cfg : plot_node["slices"]) {
        int iz_idx = slice_cfg["slice_index"].as<int>();
        if (iz_idx >= 0 && iz_idx < varZ.nbins) {
          // Load ymin
          if (slice_cfg["ymin_" + mode]) {
            ymin_plot[iz_idx] = slice_cfg["ymin_" + mode].as<double>();
            ymin_is_set[iz_idx] = true;
          } else if (slice_cfg["ymin"]) {
            ymin_plot[iz_idx] = slice_cfg["ymin"].as<double>();
            ymin_is_set[iz_idx] = true;
          }

          // Load ymax
          if (slice_cfg["ymax_" + mode]) {
            ymax_plot[iz_idx] = slice_cfg["ymax_" + mode].as<double>();
            ymax_is_set[iz_idx] = true;
          } else if (slice_cfg["ymax"]) {
            ymax_plot[iz_idx] = slice_cfg["ymax"].as<double>();
            ymax_is_set[iz_idx] = true;
          }

          // Load xmin
          if (slice_cfg["xmin_" + mode]) {
            xmin_plot[iz_idx] = slice_cfg["xmin_" + mode].as<double>();
            xmin_is_set[iz_idx] = true;
          } else if (slice_cfg["xmin"]) {
            xmin_plot[iz_idx] = slice_cfg["xmin"].as<double>();
            xmin_is_set[iz_idx] = true;
          }

          // Load xmax
          if (slice_cfg["xmax_" + mode]) {
            xmax_plot[iz_idx] = slice_cfg["xmax_" + mode].as<double>();
            xmax_is_set[iz_idx] = true;
          } else if (slice_cfg["xmax"]) {
            xmax_plot[iz_idx] = slice_cfg["xmax"].as<double>();
            xmax_is_set[iz_idx] = true;
          }

          // Load slice-level i_offsets if provided as a list
          if (slice_cfg["i_offsets"] && slice_cfg["i_offsets"].IsSequence()) {
            int k = 0;
            for (auto node : slice_cfg["i_offsets"]) {
              if (k < varY.nbins) {
                int index = varY.nbins - 1 - k;
                i_offset[iz_idx][index] = node.as<int>();
              }
              ++k;
            }
          }

          if (slice_cfg["offsets"] && slice_cfg["offsets"].IsSequence()) {
            for (auto offset_cfg : slice_cfg["offsets"]) {
              int curve_idx = offset_cfg["curve_index"].as<int>();
              if (curve_idx >= 0 && curve_idx < varY.nbins) {
                int index = varY.nbins - 1 - curve_idx;
                // Load x_mult
                if (offset_cfg["x_mult_" + mode]) x_mult[iz_idx][index] = offset_cfg["x_mult_" + mode].as<double>();
                else if (offset_cfg["x_mult"]) x_mult[iz_idx][index] = offset_cfg["x_mult"].as<double>();

                // Load y_div
                if (offset_cfg["y_div_" + mode]) y_div[iz_idx][index] = offset_cfg["y_div_" + mode].as<double>();
                else if (offset_cfg["y_div"]) y_div[iz_idx][index] = offset_cfg["y_div"].as<double>();

                // Load i_offset (additive factor to exponent i)
                if (offset_cfg["i_offset_" + mode]) i_offset[iz_idx][index] = offset_cfg["i_offset_" + mode].as<int>();
                else if (offset_cfg["i_offset"]) i_offset[iz_idx][index] = offset_cfg["i_offset"].as<int>();
                else if (offset_cfg["i_shift_" + mode]) i_offset[iz_idx][index] = offset_cfg["i_shift_" + mode].as<int>();
                else if (offset_cfg["i_shift"]) i_offset[iz_idx][index] = offset_cfg["i_shift"].as<int>();
                else if (offset_cfg["i_add_" + mode]) i_offset[iz_idx][index] = offset_cfg["i_add_" + mode].as<int>();
                else if (offset_cfg["i_add"]) i_offset[iz_idx][index] = offset_cfg["i_add"].as<int>();
                else if (offset_cfg["offset_i_" + mode]) i_offset[iz_idx][index] = offset_cfg["offset_i_" + mode].as<int>();
                else if (offset_cfg["offset_i"]) i_offset[iz_idx][index] = offset_cfg["offset_i"].as<int>();
                else if (offset_cfg["scale_offset_" + mode]) i_offset[iz_idx][index] = offset_cfg["scale_offset_" + mode].as<int>();
                else if (offset_cfg["scale_offset"]) i_offset[iz_idx][index] = offset_cfg["scale_offset"].as<int>();

                // Load factor / scale_factor (multiplicative factor)
                if (offset_cfg["factor_" + mode]) curve_factor[iz_idx][index] = offset_cfg["factor_" + mode].as<double>();
                else if (offset_cfg["factor"]) curve_factor[iz_idx][index] = offset_cfg["factor"].as<double>();
                else if (offset_cfg["scale_factor_" + mode]) curve_factor[iz_idx][index] = offset_cfg["scale_factor_" + mode].as<double>();
                else if (offset_cfg["scale_factor"]) curve_factor[iz_idx][index] = offset_cfg["scale_factor"].as<double>();
                else if (offset_cfg["scale_mult_" + mode]) curve_factor[iz_idx][index] = offset_cfg["scale_mult_" + mode].as<double>();
                else if (offset_cfg["scale_mult"]) curve_factor[iz_idx][index] = offset_cfg["scale_mult"].as<double>();
              }
            }
          }
        }
      }
    }
  }

  // ==========================================================================
  // PLOTTING: Dynamic plotting based on bin counts
  // ==========================================================================
  for (int iz = 1; iz <= varZ.nbins; ++iz) {
    double zMin = varZ.edges[iz - 1];
    double zMax = varZ.edges[iz];

    // Check if this slice of varZ has any active bins with data
    bool has_data = false;
    for (int iy = 0; iy < nBeta; ++iy) {
      if (iz - 1 < (int)slice_bin_indices.size() && iy < (int)slice_bin_indices[iz - 1].size()) {
        for (int k : slice_bin_indices[iz - 1][iy]) {
          if (bins_3d[k].xpom_sigma_r > 0.0) {
            has_data = true;
            break;
          }
        }
      }
      if (has_data) break;
    }
    if (!has_data) {
      std::cout << "Skipping empty " << varZ.name << " slice: [" << zMin << ", " << zMax << "]\n";
      continue;
    }

    TCanvas *c = new TCanvas(Form("c_%s_%d", varZ.name.c_str(), iz), "", 800, 1000);
    c->SetLogy();
    if (varX.name == "Q2" || varX.name == "beta") {
      c->SetLogx();
    }
    c->SetLeftMargin(0.15); 
    c->SetBottomMargin(0.14); c->SetTopMargin(0.12);

    bool first_drawn = false;
    TGraphErrors *gr_data_stat_for_leg = nullptr;
    TGraphErrors *gr_data_tot_for_leg  = nullptr;
    TGraphErrors *gr_MC_for_leg        = nullptr;
    struct LabelInfo { double data_x, data_y; double y_min, y_max; int curve_index; };
    std::vector<LabelInfo> labels;

    // 1) First pass: determine min and max Y and X to set optimal frame bounds
    double max_y_found = 0.0;
    double min_y_found = 1e9;
    double max_x_found = 0.0;
    double min_x_found = 1e9;

    for (int iy = 1; iy <= varY.nbins; ++iy) {
      std::vector<int> active_k;
      if (iz - 1 < (int)slice_bin_indices.size() && iy - 1 < (int)slice_bin_indices[iz - 1].size()) {
        for (int k : slice_bin_indices[iz - 1][iy - 1]) {
          if (bins_3d[k].xpom_sigma_r > 0.0) {
            active_k.push_back(k);
          }
        }
      }
      if (active_k.size() <= 1) continue;

      int index = iy - 1;
      int exp_i = varY.nbins - 1 - index + i_offset[iz - 1][index];
      double factor_val = curve_factor[iz - 1][index];
      double scale = std::pow(3.0, exp_i) * factor_val;

      for (int k : active_k) {
        double val = bins_3d[k].xpom_sigma_r * scale;
        double err = bins_3d[k].xpom_sigma_r_err * scale;
        double x_c = (bins_3d[k].Q2_ref > 0.0) ? bins_3d[k].Q2_ref : 0.5 * (bins_3d[k].Q2_min + bins_3d[k].Q2_max);
        if (val + err > max_y_found) max_y_found = val + err;
        if (val - err > 0.0 && val - err < min_y_found) min_y_found = val - err;
        else if (val * 0.2 < min_y_found) min_y_found = val * 0.2;
        if (x_c > max_x_found) max_x_found = x_c;
        if (x_c < min_x_found) min_x_found = x_c;
      }

      TH1D *pMC = nullptr;
      if (varX.axis == 1) {
        pMC = ProjectTH3(h_sigma_MC_fine, Form("proj_mc_pre_%s_%d_%s_%d", varZ.name.c_str(), iz, varY.name.c_str(), iy), varX, varY, iy, varZ, iz);
      } else {
        pMC = ProjectTH3(h_sigma_MC, Form("proj_mc_pre_%s_%d_%s_%d", varZ.name.c_str(), iz, varY.name.c_str(), iy), varX, varY, iy, varZ, iz);
      }
      double max_mc = pMC->GetMaximum() * scale;
      if (max_mc > max_y_found) max_y_found = max_mc;

      delete pMC;
    }

    int z_idx = iz - 1;
    double xmin_val = xmin_plot[z_idx];
    double xmax_val = xmax_plot[z_idx];
    double ymin_val = ymin_plot[z_idx];
    double ymax_val = ymax_plot[z_idx];

    // Ensure xmax provides adequate room on the right for labels
    if (!xmax_is_set[z_idx]) {
      if (max_x_found > 0.0) {
        xmax_val = std::max(xmax_val, max_x_found * 2.5);
      }
    } else {
      if (max_x_found > 0.0 && max_x_found * 1.35 > xmax_val) {
        xmax_val = max_x_found * 1.6;
      }
    }

    if (!xmin_is_set[z_idx]) {
      if (min_x_found > 0.0 && (varX.name == "Q2" || varX.name == "beta")) {
        xmin_val = std::min(xmin_val, min_x_found * 0.85);
        if (xmin_val <= 0.0) xmin_val = 1e-4;
      }
    }

    if (!ymin_is_set[z_idx]) {
      if (min_y_found < 1e8 && min_y_found > 0.0) {
        ymin_val = std::pow(10.0, std::floor(std::log10(min_y_found * 0.3)));
      } else {
        ymin_val = 1e-3;
      }
    }

    if (!ymax_is_set[z_idx]) {
      // Dynamic y bounds when not explicitly specified in YAML
      if (max_y_found > 0.0) {
        ymax_val = std::max(ymin_val * 50.0, max_y_found * 4.5);
      } else {
        ymax_val = 10.0;
      }
    } else {
      // Respect YAML ymax but guarantee headroom so curves don't clip at top
      if (max_y_found * 1.5 > ymax_val) {
        ymax_val = max_y_found * 2.5;
      }
    }

    double log_xmin = std::log10(xmin_val);
    double log_xmax = std::log10(xmax_val);
    double log_ymin = std::log10(ymin_val);
    double log_ymax = std::log10(ymax_val);

    const double ndc_x_left   = 0.15;
    const double ndc_x_right  = 0.94;
    const double ndc_y_bottom = 0.14;
    const double ndc_y_top    = 0.88;

    auto toNDC_X = [&](double x) -> double {
      if (x <= 0.0) return ndc_x_left;
      double lx = std::log10(x);
      return ndc_x_left + (ndc_x_right - ndc_x_left) * (lx - log_xmin) / (log_xmax - log_xmin);
    };

    auto toNDC_Y = [&](double y) -> double {
      if (y <= 0.0) return ndc_y_bottom;
      double ly = std::log10(y);
      return ndc_y_bottom + (ndc_y_top - ndc_y_bottom) * (ly - log_ymin) / (log_ymax - log_ymin);
    };

    struct PointNDC {
      double x, y, err;
      double ndc_x, ndc_y, ndc_ymin, ndc_ymax;
    };

    struct CurveData {
      int curve_index; // iy - 1
      int exp_i;
      double factor;
      double y_min, y_max;
      double scale;
      TH1D *pData;
      TGraphErrors *gr_MC;
      std::vector<PointNDC> points;
      double last_x, last_y;
      double last_ndc_x, last_ndc_y;
      double peak_ndc_x, peak_ndc_y;
    };

    std::vector<CurveData> active_curves;

    for (int iy = 1; iy <= varY.nbins; ++iy) {
      double yMin = varY.edges[iy - 1];
      double yMax = varY.edges[iy];

      std::vector<int> active_k;
      if (iz - 1 < (int)slice_bin_indices.size() && iy - 1 < (int)slice_bin_indices[iz - 1].size()) {
        for (int k : slice_bin_indices[iz - 1][iy - 1]) {
          if (bins_3d[k].xpom_sigma_r > 0.0) {
            active_k.push_back(k);
          }
        }
      }
      if (active_k.size() <= 1) continue;

      std::sort(active_k.begin(), active_k.end(), [&](int a, int b) {
        return bins_3d[a].Q2_min < bins_3d[b].Q2_min;
      });

      std::vector<double> slice_q2_edges;
      slice_q2_edges.push_back(bins_3d[active_k.front()].Q2_min);
      for (int k : active_k) {
        slice_q2_edges.push_back(bins_3d[k].Q2_max);
      }

      TH1D *pData = new TH1D(Form("proj_data_%s_%d_%s_%d", varZ.name.c_str(), iz, varY.name.c_str(), iy),
                             "", (int)slice_q2_edges.size() - 1, slice_q2_edges.data());
      pData->SetDirectory(nullptr);
      for (size_t b_idx = 0; b_idx < active_k.size(); ++b_idx) {
        int k = active_k[b_idx];
        pData->SetBinContent(b_idx + 1, bins_3d[k].xpom_sigma_r);
        pData->SetBinError(b_idx + 1, bins_3d[k].xpom_sigma_r_err);
      }

      // Scale each slice to separate them visually
      int index = iy - 1;
      int exp_i = varY.nbins - 1 - index + i_offset[iz - 1][index];
      double factor_val = curve_factor[iz - 1][index];
      double scale = std::pow(3.0, exp_i) * factor_val;
      pData->Scale(scale);
      pData->GetXaxis()->SetRangeUser(xmin_val, xmax_val);

      // Project h_sigma_MC_fine or h_sigma_MC
      TH1D *pMC = nullptr;
      if (varX.axis == 1) {
        pMC = ProjectTH3(h_sigma_MC_fine, Form("proj_mc_fine_%s_%d_%s_%d", varZ.name.c_str(), iz, varY.name.c_str(), iy), varX, varY, iy, varZ, iz);
      } else {
        pMC = ProjectTH3(h_sigma_MC, Form("proj_mc_fine_%s_%d_%s_%d", varZ.name.c_str(), iz, varY.name.c_str(), iy), varX, varY, iy, varZ, iz);
      }
      pMC->SetTitle("");
      // Smooth only across the populated Q2 range: cells outside the fiducial region are
      // empty, and smoothing over them would pull the ends of the band down.
      {
        int b_first = -1, b_last = -1;
        for (int b = 1; b <= pMC->GetNbinsX(); ++b) {
          if (pMC->GetBinContent(b) > 0.0) { if (b_first < 0) b_first = b; b_last = b; }
        }
        if (b_first > 0 && b_last - b_first >= 3) {
          pMC->GetXaxis()->SetRange(b_first, b_last);
          pMC->Smooth(500, "R");
          pMC->GetXaxis()->SetRange(0, 0);
        }
      }
      pMC->Scale(scale);
      pMC->GetXaxis()->SetRangeUser(xmin_val, xmax_val);

      double x_active_min = slice_q2_edges.front();
      double x_active_max = slice_q2_edges.back();

      TGraphErrors *gr_MC = new TGraphErrors();
      int np = 0;
      double peak = pMC->GetMaximum();
      double cut_threshold = 0.03 * peak;

      for (int b = 1; b <= pMC->GetNbinsX(); ++b) {
        double x_c = pMC->GetXaxis()->GetBinCenter(b);
        if (x_c >= x_active_min - 1e-4 && x_c <= x_active_max + 1e-4) {
          double val = pMC->GetBinContent(b);
          if (val > cut_threshold) {
            double err = pMC->GetBinError(b);
            gr_MC->SetPoint(np, x_c, val);
            gr_MC->SetPointError(np, 0.0, err);
            np++;
          }
        }
      }

      gr_MC->SetFillColor(kBlue - 9);
      gr_MC->SetFillStyle(1001);
      gr_MC->SetLineColor(kBlue - 9);
      gr_MC->SetLineWidth(0);

      TGraphErrors *gr_data_tot  = new TGraphErrors();
      TGraphErrors *gr_data_stat = new TGraphErrors();
      int np_d = 0;
      for (int k : active_k) {
        if (bins_3d[k].xpom_sigma_r > 0.0) {
          double px = (bins_3d[k].Q2_ref > 0.0) ? bins_3d[k].Q2_ref : 0.5 * (bins_3d[k].Q2_min + bins_3d[k].Q2_max);
          double py = bins_3d[k].xpom_sigma_r * scale;
          double perr_tot = bins_3d[k].xpom_sigma_r_err * scale;
          double perr_stat = bins_3d[k].xpom_sigma_r_err_stat * scale;
          gr_data_tot->SetPoint(np_d, px, py);
          gr_data_tot->SetPointError(np_d, 0.0, perr_tot);
          gr_data_stat->SetPoint(np_d, px, py);
          gr_data_stat->SetPointError(np_d, 0.0, perr_stat);
          np_d++;
        }
      }

      gr_data_tot->SetLineColor(kRed + 1);
      gr_data_tot->SetLineWidth(2);

      gr_data_stat->SetMarkerStyle(20);
      gr_data_stat->SetMarkerSize(1.1);
      gr_data_stat->SetMarkerColor(kBlack);
      gr_data_stat->SetLineColor(kBlack);
      gr_data_stat->SetLineWidth(2);

      if (!gr_data_stat_for_leg) {
        gr_data_stat_for_leg = gr_data_stat;
        gr_data_tot_for_leg  = gr_data_tot;
        gr_MC_for_leg        = gr_MC;
      }

      if (!first_drawn) {
        TH1 *frame = c->DrawFrame(xmin_val, ymin_val, xmax_val, ymax_val);
        frame->GetXaxis()->SetRangeUser(xmin_val, xmax_val);
        frame->GetXaxis()->SetTitle((varX.label + " " + varX.unit).c_str());
        frame->GetYaxis()->SetTitle("3^{i} x_{IP} #sigma_{r}^{D(3)}");
        frame->GetXaxis()->SetLabelSize(0.04); frame->GetYaxis()->SetLabelSize(0.04);
        frame->GetXaxis()->SetTitleSize(0.05); frame->GetYaxis()->SetTitleSize(0.05);
        frame->GetXaxis()->SetTitleOffset(1.1); frame->GetYaxis()->SetTitleOffset(1.3);
        first_drawn = true;
      }
      gr_MC->Draw("C3 same");
      gr_data_tot->Draw("E same");
      gr_data_stat->Draw("PE same");

      CurveData cdata;
      cdata.curve_index = index;
      cdata.exp_i = exp_i;
      cdata.factor = factor_val;
      cdata.y_min = yMin;
      cdata.y_max = yMax;
      cdata.scale = scale;
      cdata.pData = pData;
      cdata.gr_MC = gr_MC;
      cdata.peak_ndc_x = 0;
      cdata.peak_ndc_y = 0;

      double max_pt_val = 0.0;
      for (int b = 1; b <= pData->GetNbinsX(); ++b) {
        if (pData->GetBinContent(b) > 0.0) {
          double px = pData->GetXaxis()->GetBinCenter(b);
          double py = pData->GetBinContent(b);
          double perr = pData->GetBinError(b);
          double nu = toNDC_X(px);
          double nv = toNDC_Y(py);
          double nv_min = toNDC_Y(std::max(py - perr, ymin_val * 1.01));
          double nv_max = toNDC_Y(py + perr);
          cdata.points.push_back({px, py, perr, nu, nv, nv_min, nv_max});
          if (py > max_pt_val) {
            max_pt_val = py;
            cdata.peak_ndc_x = nu;
            cdata.peak_ndc_y = nv_max;
          }
        }
      }
      if (!cdata.points.empty()) {
        const auto &last_pt = cdata.points.back();
        cdata.last_x = last_pt.x;
        cdata.last_y = last_pt.y;
        cdata.last_ndc_x = last_pt.ndc_x;
        cdata.last_ndc_y = last_pt.ndc_y;
        active_curves.push_back(cdata);
      }
    }

    const double label_w = 0.190;
    const double label_h = 0.036;

    struct PlacedLabel {
      double u, v;
      double y_min, y_max;
      int exp_i;
    };
    std::vector<PlacedLabel> placed_labels;

    for (const auto &crv : active_curves) {
      double u_last = crv.last_ndc_x;
      double v_last = crv.last_ndc_y;

      // Strictly to the right of the last data point
      double best_u = u_last + 0.015;
      double best_v = v_last;

      int iy_idx = crv.curve_index;
      int iz_idx = iz - 1;
      if (iz_idx >= 0 && iz_idx < (int)x_mult.size() && iy_idx >= 0 && iy_idx < (int)x_mult[iz_idx].size()) {
        double xm = x_mult[iz_idx][iy_idx];
        double yd = y_div[iz_idx][iy_idx];
        if (xm > 0.0 && std::abs(xm - 1.0) > 1e-4) {
          best_u = toNDC_X(crv.last_x * xm);
        }
        if (yd > 0.0 && std::abs(yd - 1.0) > 1e-4) {
          best_v = toNDC_Y(crv.last_y / yd);
        }
      }

      if (best_u < u_last + 0.010) {
        best_u = u_last + 0.010;
      }
      if (best_u + label_w > 0.935) {
        best_u = std::max(u_last + 0.008, 0.935 - label_w);
      }

      best_v = std::clamp(best_v, 0.16 + 0.5 * label_h, 0.88 - 0.5 * label_h);

      placed_labels.push_back({best_u, best_v, crv.y_min, crv.y_max, crv.exp_i});
    }

    // Only resolve overlaps if two labels actually overlap in 2D bounding boxes
    for (size_t i = 0; i < placed_labels.size(); ++i) {
      for (size_t j = i + 1; j < placed_labels.size(); ++j) {
        double du = std::abs(placed_labels[i].u - placed_labels[j].u);
        double dv = std::abs(placed_labels[i].v - placed_labels[j].v);
        if (du < label_w * 0.85 && dv < label_h + 0.006) {
          if (placed_labels[i].v > placed_labels[j].v) {
            placed_labels[j].v = placed_labels[i].v - (label_h + 0.006);
          } else {
            placed_labels[i].v = placed_labels[j].v - (label_h + 0.006);
          }
        }
      }
    }

    for (const auto &pl : placed_labels) {
      std::string line1 = varY.label + " #in " + formatBinRange(pl.y_min, pl.y_max, varY_dec);
      TLatex *tex1 = new TLatex();
      tex1->SetNDC(true);
      tex1->SetTextSize(0.021);
      tex1->SetTextColor(kBlack);
      tex1->SetTextFont(62);
      tex1->SetTextAlign(12); // left-aligned, vertically centered
      tex1->DrawLatex(pl.u, pl.v + 0.009, line1.c_str());

      std::string line2 = Form("(i = %d)", pl.exp_i);
      TLatex *tex2 = new TLatex();
      tex2->SetNDC(true);
      tex2->SetTextSize(0.017);
      tex2->SetTextColor(kBlack);
      tex2->SetTextFont(62);
      tex2->SetTextAlign(12); // left-aligned, vertically centered
      tex2->DrawLatex(pl.u, pl.v - 0.009, line2.c_str());
    }

    if (first_drawn && gr_data_stat_for_leg && gr_data_tot_for_leg && gr_MC_for_leg) {
      TLegend *leg = new TLegend(0.58, 0.70, 0.94, 0.88);
      leg->SetBorderSize(1); leg->SetFillStyle(1);
      leg->SetTextFont(42); leg->SetTextSize(0.020);
      leg->SetHeader(Form("#bf{%s #in %s}", varZ.label.c_str(), formatBinRange(zMin, zMax, varZ_dec).c_str()));
      leg->AddEntry(gr_data_stat_for_leg, "Data (stat. error)", "pe");
      leg->AddEntry(gr_MC_for_leg, "Rapgap 3.310", "f");
      leg->Draw();

      TLatex *tex_lumi = new TLatex(0.82, 0.65, Form("#int L dt = %.2f fb^{-1}", L_proj / 1e6));
      tex_lumi->SetNDC();
      tex_lumi->SetTextAlign(23);
      tex_lumi->SetTextFont(62);
      tex_lumi->SetTextSize(0.030);
      tex_lumi->Draw();
    }

    if (gSystem->AccessPathName(logoPath.c_str()) == 0) DrawEPICHeader(c, logoPath, rootFileName);
    c->SaveAs(Form("%s/diffractive_reduced_cross_section_%s_%d.png", mode_outdir_q2.c_str(), varZ.name.c_str(), iz));
    delete c;
  }

  // ==========================================================================
  // PLOTTING 1 RATIO (Q2 Grid): Data / MC ratio vs Q2 in pads of beta for each xpom slice
  // ==========================================================================
  for (int iz = 1; iz <= varZ.nbins; ++iz) {
    double zMin = varZ.edges[iz - 1];
    double zMax = varZ.edges[iz];

    std::vector<int> active_beta_bins;
    for (int iy = 1; iy <= nBeta; ++iy) {
      int n_pts = 0;
      if (iz - 1 < (int)slice_bin_indices.size() && iy - 1 < (int)slice_bin_indices[iz - 1].size()) {
        for (int k : slice_bin_indices[iz - 1][iy - 1]) {
          if (bins_3d[k].xpom_sigma_r > 0.0 && bins_3d[k].xpom_sigma_r_MC > 0.0) {
            n_pts++;
          }
        }
      }
      if (n_pts >= 2) {
        active_beta_bins.push_back(iy);
      }
    }

    if (active_beta_bins.empty()) continue;

    int n_panels = (int)active_beta_bins.size();
    int c_w = 1000;
    int pad_h_px = 165;
    int top_m_px = 125;
    int bot_m_px = 135;
    int c_h = top_m_px + bot_m_px + n_panels * pad_h_px;
    TCanvas *c_grid_q2_r = new TCanvas(Form("c_grid_ratio_q2_%s_%d", mode.c_str(), iz), "", c_w, c_h);
    double top_offset = (double)top_m_px / c_h;
    double bottom_offset = (double)bot_m_px / c_h;
    c_grid_q2_r->SetTopMargin(top_offset);
    c_grid_q2_r->SetLeftMargin(0.12);
    c_grid_q2_r->SetRightMargin(0.04);
    c_grid_q2_r->cd();
    double gap_y = (n_panels > 1) ? 0.010 : 0.0;
    double f_bot_extra = (n_panels > 1) ? 0.30 : 0.0;
    double total_span = 1.0 - top_offset - bottom_offset - (n_panels - 1) * gap_y;
    double h_u = total_span / (n_panels + f_bot_extra);

    TGraphErrors *gr_data_tot_first  = nullptr;
    TGraphErrors *gr_data_syst_first = nullptr;

    double q2_min_frame = std::max(4.0, q2_edges.front() * 0.85);
    double q2_max_frame = q2_edges.back() * 1.15;

    for (int p = 0; p < n_panels; ++p) {
      int iy = active_beta_bins[p];
      bool is_bottom = (p == n_panels - 1);

      // Collect points for this pad
      TGraphErrors *gr_data_tot_r  = new TGraphErrors();
      int np_d = 0;
      double pad_min_r = 1e9, pad_max_r = -1e9;
      double pad_min_core = 1e9, pad_max_core = -1e9;
      if (iz - 1 < (int)slice_bin_indices.size() && iy - 1 < (int)slice_bin_indices[iz - 1].size()) {
        for (int k : slice_bin_indices[iz - 1][iy - 1]) {
          if (bins_3d[k].xpom_sigma_r > 0.0 && bins_3d[k].xpom_sigma_r_MC > 0.0) {
            double px = (bins_3d[k].Q2_ref > 0.0) ? bins_3d[k].Q2_ref : 0.5 * (bins_3d[k].Q2_min + bins_3d[k].Q2_max);
            double r_val = bins_3d[k].xpom_sigma_r / bins_3d[k].xpom_sigma_r_MC;
            double r_tot = bins_3d[k].xpom_sigma_r_err / bins_3d[k].xpom_sigma_r_MC;
            gr_data_tot_r->SetPoint(np_d, px, r_val);
            gr_data_tot_r->SetPointError(np_d, 0.0, r_tot);
            np_d++;
            if (r_val - r_tot < pad_min_r) pad_min_r = r_val - r_tot;
            if (r_val + r_tot > pad_max_r) pad_max_r = r_val + r_tot;

            // Focus zoom range on precision points (Q2 <= 60 GeV^2)
            if (px <= 60.0) {
              double err_eff = std::min(r_tot, 0.20);
              if (r_val - err_eff < pad_min_core) pad_min_core = r_val - err_eff;
              if (r_val + err_eff > pad_max_core) pad_max_core = r_val + err_eff;
            }
          }
        }
      }

      double y_calc_min = (pad_min_core < 1e8) ? pad_min_core : pad_min_r;
      double y_calc_max = (pad_max_core > -1e8) ? pad_max_core : pad_max_r;

      // Compute pad-specific dynamic y-range
      double ymin_pad = 0.4, ymax_pad = 1.6;
      int ndiv_pad = 503;
      computePadYRange(y_calc_min, y_calc_max, ymin_pad, ymax_pad, ndiv_pad);

      double pad_h = is_bottom ? (h_u * (1.0 + f_bot_extra)) : h_u;
      double y2 = 1.0 - top_offset - p * (h_u + gap_y);
      double y1 = y2 - pad_h;

      c_grid_q2_r->cd();
      TPad *pad = new TPad(Form("pad_ratio_q2_%s_%d_%d", mode.c_str(), iz, p), "", 0.0, y1, 1.0, y2);
      pad->SetLeftMargin(0.12);
      pad->SetRightMargin(0.04);
      pad->SetTopMargin(0.035);
      pad->SetBottomMargin(is_bottom ? 0.24 : 0.035);
      pad->SetTicks(1, 1);
      pad->SetLogx(1);
      pad->SetLogy(0);
      pad->Draw();
      pad->cd();

      TH1F *frame = pad->DrawFrame(q2_min_frame, ymin_pad, q2_max_frame, ymax_pad);
      frame->GetYaxis()->SetNdivisions(ndiv_pad, kFALSE);
      frame->GetYaxis()->SetLabelSize(is_bottom ? 0.080 : 0.10);
      frame->GetYaxis()->SetLabelFont(42);
      frame->GetYaxis()->SetTickLength(0.018);
      frame->GetXaxis()->SetTickLength(0.04);
      if (is_bottom) {
        frame->GetXaxis()->SetLabelSize(0.080);
        frame->GetXaxis()->SetLabelFont(42);
        frame->GetXaxis()->SetTitleSize(0.090);
        frame->GetXaxis()->SetTitleOffset(1.05);
        frame->GetXaxis()->SetTitle("Q^{2} [GeV^{2}]");
      } else {
        frame->GetXaxis()->SetLabelSize(0.0);
      }
      frame->Draw("axis");

      // Draw reference line at 1.0
      TLine *line_one = new TLine(q2_min_frame, 1.0, q2_max_frame, 1.0);
      line_one->SetLineStyle(kDashed);
      line_one->SetLineColor(kGray + 2);
      line_one->SetLineWidth(2);
      line_one->Draw("same");

      gr_data_tot_r->SetMarkerStyle(20);
      gr_data_tot_r->SetMarkerSize(0.7);
      gr_data_tot_r->SetMarkerColor(kBlack);
      gr_data_tot_r->SetLineColor(kBlack);
      gr_data_tot_r->SetLineWidth(2);

      gr_data_tot_r->Draw("PE same");
      if (!gr_data_tot_first) {
        gr_data_tot_first = gr_data_tot_r;
      }

      // Adaptive beta label position to avoid overlapping with data points
      double q2_log_mid = std::sqrt(q2_min_frame * q2_max_frame);
      double max_frac_left = 0.0, max_frac_right = 0.0;
      int n_pts_left = 0, n_pts_right = 0;
      for (int i = 0; i < gr_data_tot_r->GetN(); ++i) {
        double px, py;
        gr_data_tot_r->GetPoint(i, px, py);
        double ey = gr_data_tot_r->GetErrorY(i);
        double y_top = py + ey;
        double frac = (y_top - ymin_pad) / (ymax_pad - ymin_pad);
        if (px < q2_log_mid) {
          n_pts_left++;
          if (frac > max_frac_left) max_frac_left = frac;
        } else {
          n_pts_right++;
          if (frac > max_frac_right) max_frac_right = frac;
        }
      }

      bool place_left = false;
      if (n_pts_right > 0 && max_frac_right > 0.60 && (n_pts_left == 0 || max_frac_left < max_frac_right)) {
        place_left = true;
      } else if (n_pts_left == 0 && n_pts_right > 0) {
        place_left = true;
      }

      double beta_min = beta_edges[iy - 1];
      double beta_max = beta_edges[iy];
      int dec_beta = std::max(getDecimalPlaces(beta_min), getDecimalPlaces(beta_max));
      std::string beta_lbl = "#beta #in " + formatBinRange(beta_min, beta_max, dec_beta);

      TLatex t_beta;
      t_beta.SetNDC(kTRUE);
      t_beta.SetTextFont(62);
      t_beta.SetTextSize(is_bottom ? 0.078 : 0.095);
      t_beta.SetTextColor(kBlack);
      if (place_left) {
        t_beta.SetTextAlign(13); // top-left aligned
        t_beta.DrawLatex(0.16, 0.88, beta_lbl.c_str());
      } else {
        t_beta.SetTextAlign(33); // top-right aligned
        t_beta.DrawLatex(0.93, 0.88, beta_lbl.c_str());
      }
    }

    c_grid_q2_r->cd();
    if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
      DrawEPICHeader(c_grid_q2_r, logoPath, rootFileName);
    }

    // Global axis titles
    TLatex t_ytitle;
    t_ytitle.SetNDC(kTRUE);
    t_ytitle.SetTextAngle(90);
    t_ytitle.SetTextAlign(22);
    t_ytitle.SetTextFont(62);
    t_ytitle.SetTextSize(0.030);
    t_ytitle.DrawLatex(0.035, 0.5 * (1.0 - top_offset + bottom_offset), "Data / MC");

    if (gr_data_tot_first) {
      TLatex *t_xpom_b = new TLatex(0.09, 0.038, Form("x_{IP} #in %s", formatBinRange(zMin, zMax, varZ_dec).c_str()));
      t_xpom_b->SetNDC(kTRUE);
      t_xpom_b->SetTextAlign(22);
      t_xpom_b->SetTextFont(62);
      t_xpom_b->SetTextSize(0.020);
      t_xpom_b->Draw();

      TLegend *leg_b = new TLegend(0.20, 0.016, 0.80, 0.060);
      leg_b->SetNColumns(2);
      leg_b->SetBorderSize(1);
      leg_b->SetFillStyle(1001);
      leg_b->SetFillColor(kWhite);
      leg_b->SetTextFont(42);
      leg_b->SetTextSize(0.013);
      leg_b->AddEntry(gr_data_tot_first, "Data / MC", "pe");
      TGraph *gr_mc_line = new TGraph();
      gr_mc_line->SetLineStyle(kDashed);
      gr_mc_line->SetLineColor(kGray + 2);
      gr_mc_line->SetLineWidth(2);
      leg_b->AddEntry(gr_mc_line, "Rapgap 3.310 (unity)", "l");
      leg_b->Draw();

      TLatex *tex_lumi_g = new TLatex(0.91, 0.038, Form("#int L dt = %.2f fb^{-1}", L_proj / 1e6));
      tex_lumi_g->SetNDC(kTRUE);
      tex_lumi_g->SetTextAlign(22);
      tex_lumi_g->SetTextFont(62);
      tex_lumi_g->SetTextSize(0.020);
      tex_lumi_g->Draw();
    }

    c_grid_q2_r->SaveAs(Form("%s/diffractive_reduced_cross_section_ratio_Q2_%s_%d.png", mode_outdir_ratio_q2.c_str(), varZ.name.c_str(), iz));
    delete c_grid_q2_r;
  }

  // ==========================================================================
  // PLOTTING 2 (Beta Grid): x_IP * sigma_r vs beta in pads of Q2 for each xpom slice
  // ==========================================================================
  for (int iz = 1; iz <= varZ.nbins; ++iz) {
    double zMin = varZ.edges[iz - 1];
    double zMax = varZ.edges[iz];

    std::vector<int> active_q2_bins;
    double slice_max_beta_val = 0.0;

    for (int ix = 1; ix <= nQ2; ++ix) {
      TH1D *pData_b = ProjectTH3(h_sigma_Final, Form("scan_d_beta_%s_%d_%d", mode.c_str(), iz, ix), vBeta, vQ2, ix, vXpom, iz);
      TH1D *pMC_b   = ProjectTH3(h_sigma_MC,    Form("scan_m_beta_%s_%d_%d", mode.c_str(), iz, ix), vBeta, vQ2, ix, vXpom, iz);
      int n_pts = 0;
      for (int b = 1; b <= pData_b->GetNbinsX(); ++b) {
        double val = pData_b->GetBinContent(b);
        double err = pData_b->GetBinError(b);
        if (val > 0.0) {
          n_pts++;
          if (val + err > slice_max_beta_val) slice_max_beta_val = val + err;
        }
      }
      for (int b = 1; b <= pMC_b->GetNbinsX(); ++b) {
        double val = pMC_b->GetBinContent(b);
        if (val > slice_max_beta_val) slice_max_beta_val = val;
      }
      delete pData_b;
      delete pMC_b;
      if (n_pts >= 2) {
        active_q2_bins.push_back(ix);
      }
    }

    if (active_q2_bins.empty()) {
      continue;
    }

    double slice_min_beta_val = 1e9;
    for (int ix : active_q2_bins) {
      TH1D *pData_b = ProjectTH3(h_sigma_Final, Form("scan_d_min_%s_%d_%d", mode.c_str(), iz, ix), vBeta, vQ2, ix, vXpom, iz);
      for (int b = 1; b <= pData_b->GetNbinsX(); ++b) {
        double val = pData_b->GetBinContent(b);
        double err = pData_b->GetBinError(b);
        if (val > 0.0) {
          if (val - err > 0.0 && val - err < slice_min_beta_val) slice_min_beta_val = val - err;
          else if (val * 0.5 < slice_min_beta_val) slice_min_beta_val = val * 0.5;
        }
      }
      delete pData_b;
    }

    double ymin_pad = 1e-3;
    if (slice_min_beta_val < 1e8 && slice_min_beta_val > 0.0) {
      ymin_pad = std::pow(10.0, std::floor(std::log10(slice_min_beta_val * 0.7)));
      if (ymin_pad < 1e-4) ymin_pad = 1e-4;
    }

    double ymax_pad = 0.1;
    if (slice_max_beta_val > 0.0) {
      ymax_pad = std::pow(10.0, std::ceil(std::log10(slice_max_beta_val * 2.0)));
      if (ymax_pad <= ymin_pad) ymax_pad = ymin_pad * 100.0;
    }

    int n_panels = (int)active_q2_bins.size();
    int n_cols = 4;
    if (n_panels <= 2) n_cols = 2;
    else if (n_panels <= 3) n_cols = 3;
    else if (n_panels <= 4) n_cols = 2;
    else if (n_panels <= 6) n_cols = 3;
    else if (n_panels <= 8) n_cols = 4;
    else if (n_panels <= 12) n_cols = 4;
    else if (n_panels <= 16) n_cols = 4;
    else n_cols = 5;

    int n_rows = (n_panels + n_cols - 1) / n_cols;

    int c_w = n_cols * 320 + 80;
    int c_h = n_rows * 260 + 260;
    TCanvas *c_grid = new TCanvas(Form("c_grid_beta_%s_%d", mode.c_str(), iz), "", c_w, c_h);

    double m_left = 0.24;
    double m_bottom = 0.22;

    double left_offset = 0.038;
    double right_offset = 0.060;
    double top_offset = 0.14;
    double bottom_offset = 0.10;
    c_grid->SetTopMargin(top_offset);
    c_grid->SetLeftMargin(left_offset + 0.04);
    c_grid->SetRightMargin(right_offset);
    c_grid->cd();
    double gap_y = (n_rows > 1) ? 0.008 : 0.0;

    double total_avail_w = 1.0 - left_offset - right_offset;
    double w_inner = total_avail_w / (1.0 / (1.0 - m_left) + (n_cols - 1));
    double pad_w_col0 = w_inner / (1.0 - m_left);
    double pad_w_other = w_inner;

    std::vector<double> col_x(n_cols + 1);
    col_x[0] = left_offset;
    col_x[1] = col_x[0] + pad_w_col0;
    for (int c = 2; c <= n_cols; ++c) {
      col_x[c] = col_x[c - 1] + pad_w_other;
    }

    double total_avail_h = 1.0 - top_offset - bottom_offset - (n_rows - 1) * gap_y;
    double h_inner = total_avail_h / (1.0 / (1.0 - m_bottom) + (n_rows - 1));
    double pad_h_row_bottom = h_inner / (1.0 - m_bottom);
    double pad_h_other = h_inner;

    std::vector<double> row_y_top(n_rows);
    std::vector<double> row_y_bottom(n_rows);

    row_y_top[0] = 1.0 - top_offset;
    row_y_bottom[0] = row_y_top[0] - (n_rows == 1 ? pad_h_row_bottom : pad_h_other);
    for (int r = 1; r < n_rows; ++r) {
      row_y_top[r] = row_y_bottom[r - 1] - gap_y;
      double rh = (r == n_rows - 1) ? pad_h_row_bottom : pad_h_other;
      row_y_bottom[r] = row_y_top[r] - rh;
    }

    TGraphErrors *gr_data_stat_first = nullptr;
    TGraphErrors *gr_data_tot_first  = nullptr;
    TGraphErrors *gr_MC_first        = nullptr;

    for (int p = 0; p < n_panels; ++p) {
      int r = p / n_cols;
      int col = p % n_cols;
      int ix = active_q2_bins[p];

      bool is_bottom = (p + n_cols >= n_panels);

      double x1 = col_x[col];
      double x2 = col_x[col + 1];
      double y2 = row_y_top[r];
      double y1 = (r == n_rows - 1) ? row_y_bottom[r] : (is_bottom ? row_y_bottom[r] - pad_h_row_bottom * m_bottom : row_y_bottom[r]);

      c_grid->cd();
      TPad *pad = new TPad(Form("pad_%s_%d_%d", mode.c_str(), iz, p), "", x1, y1, x2, y2);
      pad->SetLeftMargin(col == 0 ? m_left : 0.02);
      pad->SetRightMargin(0.02);
      pad->SetBottomMargin(is_bottom ? m_bottom : 0.04);
      pad->SetTopMargin(0.04);
      pad->SetTicks(1, 1);
      pad->SetLogx(1);
      pad->SetLogy(1);
      pad->Draw();
      pad->cd();

      double beta_min_frame = std::max(0.005, beta_edges.front() * 0.85);
      double beta_max_frame = 1.05;
      TH1F *frame = pad->DrawFrame(beta_min_frame, ymin_pad, beta_max_frame, ymax_pad);
      if (is_bottom) {
        frame->GetXaxis()->SetLabelSize(0.065);
      } else {
        frame->GetXaxis()->SetLabelSize(0.0);
      }
      if (col == 0) {
        frame->GetYaxis()->SetLabelSize(0.065);
      } else {
        frame->GetYaxis()->SetLabelSize(0.0);
      }
      frame->Draw("axis");

      // Draw MC band
      TH1D *pMC_b = ProjectTH3(h_sigma_MC, Form("proj_mc_b_%s_%d_%d", mode.c_str(), iz, ix), vBeta, vQ2, ix, vXpom, iz);
      TGraphErrors *gr_mc_pad = new TGraphErrors();
      int np_mc = 0;
      for (int b = 1; b <= pMC_b->GetNbinsX(); ++b) {
        double val = pMC_b->GetBinContent(b);
        double err = pMC_b->GetBinError(b);
        double x_c = pMC_b->GetXaxis()->GetBinCenter(b);
        if (val > 0.0) {
          gr_mc_pad->SetPoint(np_mc, x_c, val);
          gr_mc_pad->SetPointError(np_mc, 0.0, err);
          np_mc++;
        }
      }
      gr_mc_pad->SetFillColor(kBlue - 9);
      gr_mc_pad->SetLineColor(kBlue - 9);
      gr_mc_pad->SetLineWidth(0);
      gr_mc_pad->Draw("C3 same");
      if (!gr_MC_first) gr_MC_first = gr_mc_pad;

      // Draw Data points with inner stat and outer total error bars
      TH1D *pData_b = ProjectTH3(h_sigma_Final, Form("proj_data_b_%s_%d_%d", mode.c_str(), iz, ix), vBeta, vQ2, ix, vXpom, iz);
      TH1D *pData_b_stat = ProjectTH3(h_sigma_Final_stat, Form("proj_data_b_stat_%s_%d_%d", mode.c_str(), iz, ix), vBeta, vQ2, ix, vXpom, iz);
      TGraphErrors *gr_data_b_tot  = new TGraphErrors();
      TGraphErrors *gr_data_b_stat = new TGraphErrors();
      int np_d = 0;
      for (int b = 1; b <= pData_b->GetNbinsX(); ++b) {
        double val = pData_b->GetBinContent(b);
        if (val > 0.0) {
          double x_c = pData_b->GetXaxis()->GetBinCenter(b);
          double err_t = pData_b->GetBinError(b);
          double err_s = pData_b_stat->GetBinError(b);
          gr_data_b_tot->SetPoint(np_d, x_c, val);
          gr_data_b_tot->SetPointError(np_d, 0.0, err_t);
          gr_data_b_stat->SetPoint(np_d, x_c, val);
          gr_data_b_stat->SetPointError(np_d, 0.0, err_s);
          np_d++;
        }
      }
      gr_data_b_tot->SetLineColor(kRed + 1);
      gr_data_b_tot->SetLineWidth(2);
      gr_data_b_stat->SetMarkerStyle(20);
      gr_data_b_stat->SetMarkerSize(1.1);
      gr_data_b_stat->SetMarkerColor(kBlack);
      gr_data_b_stat->SetLineColor(kBlack);
      gr_data_b_stat->SetLineWidth(2);

      gr_data_b_tot->Draw("E same");
      gr_data_b_stat->Draw("PE same");
      if (!gr_data_stat_first) {
        gr_data_stat_first = gr_data_b_stat;
        gr_data_tot_first  = gr_data_b_tot;
      }

      // Q2 Label info inside pad
      double q2_min = q2_edges[ix - 1];
      double q2_max = q2_edges[ix];
      int dec_q2 = std::max(getDecimalPlaces(q2_min), getDecimalPlaces(q2_max));
      std::string q2_lbl = "Q^{2} #in " + formatBinRange(q2_min, q2_max, dec_q2) + " GeV^{2}";

      TLatex t_q2;
      t_q2.SetNDC(kTRUE);
      t_q2.SetTextFont(62);
      t_q2.SetTextSize(0.065);
      t_q2.SetTextColor(kBlack);
      t_q2.DrawLatex(col == 0 ? (m_left + 0.04) : 0.06, 0.86, q2_lbl.c_str());
    }

    c_grid->cd();
    if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
      DrawEPICHeader(c_grid, logoPath, rootFileName);
    }

    // Global axis titles
    TLatex t_ytitle;
    t_ytitle.SetNDC(kTRUE);
    t_ytitle.SetTextAngle(90);
    t_ytitle.SetTextAlign(22);
    t_ytitle.SetTextFont(62);
    t_ytitle.SetTextSize(0.030);
    t_ytitle.DrawLatex(0.018, 0.5 * (row_y_top[0] + row_y_bottom[n_rows - 1]), "x_{IP} #sigma_{r}^{D(3)}");

    int rightmost_col = 0;
    int rightmost_row = 0;
    for (int p = 0; p < n_panels; ++p) {
      int r = p / n_cols;
      int col = p % n_cols;
      if (col >= rightmost_col) {
        rightmost_col = col;
        rightmost_row = r;
      }
    }

    TLatex t_xtitle;
    t_xtitle.SetNDC(kTRUE);
    t_xtitle.SetTextAlign(32);
    t_xtitle.SetTextFont(62);
    t_xtitle.SetTextSize(0.030);
    t_xtitle.DrawLatex(col_x[rightmost_col + 1] + 0.020, row_y_bottom[rightmost_row] - 0.030, "#beta");

    if (gr_data_stat_first && gr_data_tot_first && gr_MC_first) {
      TLatex *t_xpom_b = new TLatex(0.12, 0.035, Form("x_{IP} #in %s", formatBinRange(zMin, zMax, varZ_dec).c_str()));
      t_xpom_b->SetNDC(kTRUE);
      t_xpom_b->SetTextAlign(22);
      t_xpom_b->SetTextFont(62);
      t_xpom_b->SetTextSize(0.022);
      t_xpom_b->Draw();

      TLegend *leg_b = new TLegend(0.24, 0.012, 0.78, 0.058);
      leg_b->SetNColumns(3);
      leg_b->SetBorderSize(1);
      leg_b->SetFillStyle(1);
      leg_b->SetTextFont(42);
      leg_b->SetTextSize(0.018);
      leg_b->AddEntry(gr_data_stat_first, "Data (stat. error)", "pe");
      leg_b->AddEntry(gr_MC_first, "Rapgap 3.310", "f");
      leg_b->Draw();

      TLatex *tex_lumi_g = new TLatex(0.88, 0.035, Form("#int L dt = %.2f fb^{-1}", L_proj / 1e6));
      tex_lumi_g->SetNDC(kTRUE);
      tex_lumi_g->SetTextAlign(22);
      tex_lumi_g->SetTextFont(62);
      tex_lumi_g->SetTextSize(0.022);
      tex_lumi_g->Draw();
    }

    c_grid->SaveAs(Form("%s/diffractive_reduced_cross_section_beta_%s_%d.png", mode_outdir_beta.c_str(), varZ.name.c_str(), iz));
    delete c_grid;
  }

  // ==========================================================================
  // PLOTTING 2 RATIO (Beta Grid): Data / MC ratio vs beta in pads of Q2 for each xpom slice
  // ==========================================================================
  for (int iz = 1; iz <= varZ.nbins; ++iz) {
    double zMin = varZ.edges[iz - 1];
    double zMax = varZ.edges[iz];

    std::vector<int> active_q2_bins;
    for (int ix = 1; ix <= nQ2; ++ix) {
      int n_pts = 0;
      for (int iy = 1; iy <= nBeta; ++iy) {
        double d_val = h_sigma_Final->GetBinContent(ix, iy, iz);
        double m_val = h_sigma_MC->GetBinContent(ix, iy, iz);
        if (d_val > 0.0 && m_val > 0.0) n_pts++;
      }
      if (n_pts >= 2) {
        active_q2_bins.push_back(ix);
      }
    }

    if (active_q2_bins.empty()) continue;

    int n_panels = (int)active_q2_bins.size();
    int n_cols = (n_panels <= 6) ? 1 : 2;
    int n_rows = (n_panels + n_cols - 1) / n_cols;

    int c_w = (n_cols == 1) ? 1000 : 1200;
    int pad_h_px = 150;
    int top_m_px = 125;
    int bot_m_px = 135;
    int c_h = top_m_px + bot_m_px + n_rows * pad_h_px;
    TCanvas *c_grid_r = new TCanvas(Form("c_grid_ratio_beta_%s_%d", mode.c_str(), iz), "", c_w, c_h);
    double top_offset = (double)top_m_px / c_h;
    double bottom_offset = (double)bot_m_px / c_h;
    c_grid_r->SetTopMargin(top_offset);
    c_grid_r->SetLeftMargin((n_cols == 1) ? 0.12 : 0.08);
    c_grid_r->SetRightMargin((n_cols == 1) ? 0.04 : 0.03);
    c_grid_r->cd();
    double gap_y = (n_rows > 1) ? 0.010 : 0.0;
    double f_bot_extra = (n_rows > 1) ? 0.30 : 0.0;
    double total_span = 1.0 - top_offset - bottom_offset - (n_rows - 1) * gap_y;
    double h_u = total_span / (n_rows + f_bot_extra);

    TGraphErrors *gr_data_tot_first  = nullptr;
    TGraphErrors *gr_data_syst_first = nullptr;

    double beta_min_frame = std::max(0.005, beta_edges.front() * 0.85);
    double beta_max_frame = 1.05;

    for (int p = 0; p < n_panels; ++p) {
      int col = (n_cols == 1) ? 0 : (p / n_rows);
      int r   = (n_cols == 1) ? p : (p % n_rows);
      int ix  = active_q2_bins[p];

      bool is_last_in_col = (r == n_rows - 1) || (p + 1 == n_panels);

      // Collect points for this pad
      TGraphErrors *gr_data_b_tot  = new TGraphErrors();
      int np_d = 0;
      double pad_min_r = 1e9, pad_max_r = -1e9;
      for (int iy = 1; iy <= nBeta; ++iy) {
        double val_d = h_sigma_Final->GetBinContent(ix, iy, iz);
        double err_t = h_sigma_Final->GetBinError(ix, iy, iz);
        double val_m = h_sigma_MC->GetBinContent(ix, iy, iz);
        if (val_d > 0.0 && val_m > 0.0) {
          double x_c = beta_edges[iy - 1] + 0.5 * (beta_edges[iy] - beta_edges[iy - 1]);
          double r_val = val_d / val_m;
          double r_err_t = err_t / val_m;
          gr_data_b_tot->SetPoint(np_d, x_c, r_val);
          gr_data_b_tot->SetPointError(np_d, 0.0, r_err_t);
          np_d++;
          double eff_err = std::min(r_err_t, 0.20);
          if (r_val - eff_err < pad_min_r) pad_min_r = r_val - eff_err;
          if (r_val + eff_err > pad_max_r) pad_max_r = r_val + eff_err;
        }
      }

      // Compute pad-specific dynamic y-range
      double ymin_pad = 0.4, ymax_pad = 1.6;
      int ndiv_pad = 503;
      computePadYRange(pad_min_r, pad_max_r, ymin_pad, ymax_pad, ndiv_pad);

      double x1 = (n_cols == 1) ? 0.0 : (col == 0 ? 0.0 : 0.50);
      double x2 = (n_cols == 1) ? 1.0 : (col == 0 ? 0.50 : 1.0);
      double pad_h = is_last_in_col ? (h_u * (1.0 + f_bot_extra)) : h_u;
      double y2 = 1.0 - top_offset - r * (h_u + gap_y);
      double y1 = y2 - pad_h;

      c_grid_r->cd();
      TPad *pad = new TPad(Form("pad_ratio_beta_%s_%d_%d", mode.c_str(), iz, p), "", x1, y1, x2, y2);
      double m_l = (n_cols == 1) ? 0.12 : (col == 0 ? 0.16 : 0.12);
      double m_r = (n_cols == 1) ? 0.04 : (col == 0 ? 0.03 : 0.05);
      pad->SetLeftMargin(m_l);
      pad->SetRightMargin(m_r);
      pad->SetTopMargin(0.035);
      pad->SetBottomMargin(is_last_in_col ? 0.24 : 0.035);
      pad->SetTicks(1, 1);
      pad->SetLogx(1);
      pad->SetLogy(0);
      pad->Draw();
      pad->cd();

      TH1F *frame = pad->DrawFrame(beta_min_frame, ymin_pad, beta_max_frame, ymax_pad);
      frame->GetYaxis()->SetNdivisions(ndiv_pad, kFALSE);
      frame->GetYaxis()->SetLabelSize(is_last_in_col ? 0.080 : 0.10);
      frame->GetYaxis()->SetLabelFont(42);
      frame->GetYaxis()->SetTickLength(0.018);
      frame->GetXaxis()->SetTickLength(0.04);
      if (is_last_in_col) {
        frame->GetXaxis()->SetLabelSize(0.080);
        frame->GetXaxis()->SetLabelFont(42);
        frame->GetXaxis()->SetTitleSize(0.090);
        frame->GetXaxis()->SetTitleOffset(1.05);
        frame->GetXaxis()->SetTitle("#beta");
      } else {
        frame->GetXaxis()->SetLabelSize(0.0);
      }
      frame->Draw("axis");

      // Draw dashed reference line at 1.0
      TLine *line_one = new TLine(beta_min_frame, 1.0, beta_max_frame, 1.0);
      line_one->SetLineStyle(kDashed);
      line_one->SetLineColor(kGray + 2);
      line_one->SetLineWidth(2);
      line_one->Draw("same");

      gr_data_b_tot->SetMarkerStyle(20);
      gr_data_b_tot->SetMarkerSize(0.7);
      gr_data_b_tot->SetMarkerColor(kBlack);
      gr_data_b_tot->SetLineColor(kBlack);
      gr_data_b_tot->SetLineWidth(2);

      gr_data_b_tot->Draw("PE same");
      if (!gr_data_tot_first) {
        gr_data_tot_first = gr_data_b_tot;
      }

      // Adaptive Q2 label position to avoid overlapping with data points
      double beta_log_mid = std::sqrt(beta_min_frame * beta_max_frame);
      double max_frac_left = 0.0, max_frac_right = 0.0;
      int n_pts_left = 0, n_pts_right = 0;
      for (int i = 0; i < gr_data_b_tot->GetN(); ++i) {
        double px, py;
        gr_data_b_tot->GetPoint(i, px, py);
        double ey = gr_data_b_tot->GetErrorY(i);
        double y_top = py + ey;
        double frac = (y_top - ymin_pad) / (ymax_pad - ymin_pad);
        if (px < beta_log_mid) {
          n_pts_left++;
          if (frac > max_frac_left) max_frac_left = frac;
        } else {
          n_pts_right++;
          if (frac > max_frac_right) max_frac_right = frac;
        }
      }

      bool place_left = false;
      if (n_pts_right > 0 && max_frac_right > 0.60 && (n_pts_left == 0 || max_frac_left < max_frac_right)) {
        place_left = true;
      } else if (n_pts_left == 0 && n_pts_right > 0) {
        place_left = true;
      }

      double q2_min = q2_edges[ix - 1];
      double q2_max = q2_edges[ix];
      int dec_q2 = std::max(getDecimalPlaces(q2_min), getDecimalPlaces(q2_max));
      std::string q2_lbl = "Q^{2} #in " + formatBinRange(q2_min, q2_max, dec_q2) + " GeV^{2}";

      TLatex t_q2;
      t_q2.SetNDC(kTRUE);
      t_q2.SetTextFont(62);
      t_q2.SetTextSize(is_last_in_col ? 0.078 : 0.095);
      t_q2.SetTextColor(kBlack);
      if (place_left) {
        t_q2.SetTextAlign(13); // top-left aligned
        t_q2.DrawLatex((col == 0 ? m_l + 0.03 : 0.16), 0.88, q2_lbl.c_str());
      } else {
        t_q2.SetTextAlign(33); // top-right aligned
        t_q2.DrawLatex(1.0 - m_r - 0.02, 0.88, q2_lbl.c_str());
      }
    }

    c_grid_r->cd();
    if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
      DrawEPICHeader(c_grid_r, logoPath, rootFileName);
    }

    // Global axis titles
    TLatex t_ytitle;
    t_ytitle.SetNDC(kTRUE);
    t_ytitle.SetTextAngle(90);
    t_ytitle.SetTextAlign(22);
    t_ytitle.SetTextFont(62);
    t_ytitle.SetTextSize(0.030);
    t_ytitle.DrawLatex(0.030, 0.5 * (1.0 - top_offset + bottom_offset), "Data / MC");

    if (gr_data_tot_first) {
      TLatex *t_xpom_b = new TLatex(0.09, 0.038, Form("x_{IP} #in %s", formatBinRange(zMin, zMax, varZ_dec).c_str()));
      t_xpom_b->SetNDC(kTRUE);
      t_xpom_b->SetTextAlign(22);
      t_xpom_b->SetTextFont(62);
      t_xpom_b->SetTextSize(0.020);
      t_xpom_b->Draw();

      TLegend *leg_b = new TLegend(0.20, 0.016, 0.80, 0.060);
      leg_b->SetNColumns(2);
      leg_b->SetBorderSize(1);
      leg_b->SetFillStyle(1001);
      leg_b->SetFillColor(kWhite);
      leg_b->SetTextFont(42);
      leg_b->SetTextSize(0.013);
      leg_b->AddEntry(gr_data_tot_first, "Data / MC", "pe");
      TGraph *gr_mc_line = new TGraph();
      gr_mc_line->SetLineStyle(kDashed);
      gr_mc_line->SetLineColor(kGray + 2);
      gr_mc_line->SetLineWidth(2);
      leg_b->AddEntry(gr_mc_line, "Rapgap 3.310 (unity)", "l");
      leg_b->Draw();

      TLatex *tex_lumi_g = new TLatex(0.91, 0.038, Form("#int L dt = %.2f fb^{-1}", L_proj / 1e6));
      tex_lumi_g->SetNDC(kTRUE);
      tex_lumi_g->SetTextAlign(22);
      tex_lumi_g->SetTextFont(62);
      tex_lumi_g->SetTextSize(0.020);
      tex_lumi_g->Draw();
    }

    c_grid_r->SaveAs(Form("%s/diffractive_reduced_cross_section_ratio_beta_%s_%d.png", mode_outdir_ratio_beta.c_str(), varZ.name.c_str(), iz));
    delete c_grid_r;
  }

  } // end of mode loop

  // ==========================================================================
  // ACCEPTANCE PLOTTING: Save to Q2/acceptance, beta/acceptance, and acceptance/
  // ==========================================================================
  std::string acc_outdir_q2   = outdir + "/Q2/acceptance";
  std::string acc_outdir_beta = outdir + "/beta/acceptance";

  gSystem->mkdir(acc_outdir_q2.c_str(), kTRUE);
  gSystem->mkdir(acc_outdir_beta.c_str(), kTRUE);

  std::cout << "\n>>> Generating Acceptance plots in:\n"
            << "    [Q2]   " << acc_outdir_q2 << "/\n"
            << "    [Beta] " << acc_outdir_beta << "/\n";

  // --- 1. Acceptance vs Q2 (Grid in pads of beta for each xpom slice) ---
  for (int iz = 1; iz <= varZ.nbins; ++iz) {
    double zMin = varZ.edges[iz - 1];
    double zMax = varZ.edges[iz];

    std::vector<int> active_beta_bins;
    for (int iy = 1; iy <= nBeta; ++iy) {
      TH1D *pAcc = ProjectTH3(h_Acceptance, Form("scan_acc_q2_%d_%d", iz, iy), vQ2, vBeta, iy, vXpom, iz);
      int n_pts = 0;
      for (int b = 1; b <= pAcc->GetNbinsX(); ++b) {
        if (pAcc->GetBinContent(b) > 0.0) n_pts++;
      }
      delete pAcc;
      if (n_pts >= 1) {
        active_beta_bins.push_back(iy);
      }
    }

    if (active_beta_bins.empty()) continue;

    int n_panels = (int)active_beta_bins.size();
    int n_cols = 4;
    if (n_panels <= 2) n_cols = 2;
    else if (n_panels <= 3) n_cols = 3;
    else if (n_panels <= 4) n_cols = 2;
    else if (n_panels <= 6) n_cols = 3;
    else if (n_panels <= 8) n_cols = 4;
    else n_cols = 4;

    int n_rows = (n_panels + n_cols - 1) / n_cols;

    int c_w = n_cols * 320 + 80;
    int c_h = n_rows * 260 + 260;
    TCanvas *c_grid_q2 = new TCanvas(Form("c_grid_acc_q2_%d", iz), "", c_w, c_h);

    double m_left = 0.24;
    double m_bottom = 0.22;

    double left_offset = 0.038;
    double right_offset = 0.060;
    double top_offset = 0.14;
    double bottom_offset = 0.10;
    c_grid_q2->SetTopMargin(top_offset);
    c_grid_q2->SetLeftMargin(left_offset + 0.04);
    c_grid_q2->SetRightMargin(right_offset);
    c_grid_q2->cd();
    double gap_y = (n_rows > 1) ? 0.008 : 0.0;

    double total_avail_w = 1.0 - left_offset - right_offset;
    double w_inner = total_avail_w / (1.0 / (1.0 - m_left) + (n_cols - 1));
    double pad_w_col0 = w_inner / (1.0 - m_left);
    double pad_w_other = w_inner;

    std::vector<double> col_x(n_cols + 1);
    col_x[0] = left_offset;
    col_x[1] = col_x[0] + pad_w_col0;
    for (int c = 2; c <= n_cols; ++c) {
      col_x[c] = col_x[c - 1] + pad_w_other;
    }

    double total_avail_h = 1.0 - top_offset - bottom_offset - (n_rows - 1) * gap_y;
    double h_inner = total_avail_h / (1.0 / (1.0 - m_bottom) + (n_rows - 1));
    double pad_h_row_bottom = h_inner / (1.0 - m_bottom);
    double pad_h_other = h_inner;

    std::vector<double> row_y_top(n_rows);
    std::vector<double> row_y_bottom(n_rows);

    row_y_top[0] = 1.0 - top_offset;
    row_y_bottom[0] = row_y_top[0] - (n_rows == 1 ? pad_h_row_bottom : pad_h_other);
    for (int r = 1; r < n_rows; ++r) {
      row_y_top[r] = row_y_bottom[r - 1] - gap_y;
      double rh = (r == n_rows - 1) ? pad_h_row_bottom : pad_h_other;
      row_y_bottom[r] = row_y_top[r] - rh;
    }

    double q2_min_frame = std::max(4.0, q2_edges.front() * 0.85);
    double q2_max_frame = q2_edges.back() * 1.15;

    for (int p = 0; p < n_panels; ++p) {
      int r = p / n_cols;
      int col = p % n_cols;
      int iy = active_beta_bins[p];

      bool is_bottom = (p + n_cols >= n_panels);

      double x1 = col_x[col];
      double x2 = col_x[col + 1];
      double y2 = row_y_top[r];
      double y1 = (r == n_rows - 1) ? row_y_bottom[r] : (is_bottom ? row_y_bottom[r] - pad_h_row_bottom * m_bottom : row_y_bottom[r]);

      c_grid_q2->cd();
      TPad *pad = new TPad(Form("pad_acc_q2_%d_%d", iz, p), "", x1, y1, x2, y2);
      pad->SetLeftMargin(col == 0 ? m_left : 0.02);
      pad->SetRightMargin(0.02);
      pad->SetBottomMargin(is_bottom ? m_bottom : 0.04);
      pad->SetTopMargin(0.04);
      pad->SetTicks(1, 1);
      pad->SetLogx(1);
      pad->SetLogy(0);
      pad->Draw();
      pad->cd();

      TH1F *frame = pad->DrawFrame(q2_min_frame, 0.0, q2_max_frame, 1.0);
      frame->GetYaxis()->SetNdivisions(505);
      if (is_bottom) {
        frame->GetXaxis()->SetLabelSize(0.065);
      } else {
        frame->GetXaxis()->SetLabelSize(0.0);
      }
      if (col == 0) {
        frame->GetYaxis()->SetLabelSize(0.065);
      } else {
        frame->GetYaxis()->SetLabelSize(0.0);
      }
      frame->Draw("axis");

      TH1D *pAcc = ProjectTH3(h_Acceptance, Form("proj_acc_q2_pad_%d_%d", iz, iy), vQ2, vBeta, iy, vXpom, iz);
      pAcc->SetMarkerStyle(20);
      pAcc->SetMarkerSize(1.1);
      pAcc->SetMarkerColor(kRed + 1);
      pAcc->SetLineColor(kRed + 1);
      pAcc->SetLineWidth(2);
      pAcc->Draw("pe same");

      double beta_min = beta_edges[iy - 1];
      double beta_max = beta_edges[iy];
      int dec_beta = std::max(getDecimalPlaces(beta_min), getDecimalPlaces(beta_max));
      std::string beta_lbl = "#beta #in " + formatBinRange(beta_min, beta_max, dec_beta);

      TLatex t_beta;
      t_beta.SetNDC(kTRUE);
      t_beta.SetTextFont(62);
      t_beta.SetTextSize(0.065);
      t_beta.SetTextColor(kBlack);
      t_beta.DrawLatex(col == 0 ? (m_left + 0.04) : 0.06, 0.86, beta_lbl.c_str());
    }

    c_grid_q2->cd();
    if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
      DrawEPICHeader(c_grid_q2, logoPath, rootFileName);
    }

    TLatex t_ytitle;
    t_ytitle.SetNDC(kTRUE);
    t_ytitle.SetTextAngle(90);
    t_ytitle.SetTextAlign(22);
    t_ytitle.SetTextFont(62);
    t_ytitle.SetTextSize(0.030);
    t_ytitle.DrawLatex(0.018, 0.5 * (row_y_top[0] + row_y_bottom[n_rows - 1]), "Acceptance");

    int rightmost_col = 0;
    int rightmost_row = 0;
    for (int p = 0; p < n_panels; ++p) {
      int r = p / n_cols;
      int col = p % n_cols;
      if (col >= rightmost_col) {
        rightmost_col = col;
        rightmost_row = r;
      }
    }

    TLatex t_xtitle;
    t_xtitle.SetNDC(kTRUE);
    t_xtitle.SetTextAlign(32);
    t_xtitle.SetTextFont(62);
    t_xtitle.SetTextSize(0.030);
    t_xtitle.DrawLatex(col_x[rightmost_col + 1] + 0.020, row_y_bottom[rightmost_row] - 0.030, "Q^{2} [GeV^{2}]");

    TLatex *t_xpom_b = new TLatex(0.50, 0.035, Form("x_{IP} #in %s", formatBinRange(zMin, zMax, varZ_dec).c_str()));
    t_xpom_b->SetNDC(kTRUE);
    t_xpom_b->SetTextAlign(22);
    t_xpom_b->SetTextFont(62);
    t_xpom_b->SetTextSize(0.024);
    t_xpom_b->Draw();

    c_grid_q2->SaveAs(Form("%s/diffractive_acceptance_xpom_%d.png", acc_outdir_q2.c_str(), iz));
    delete c_grid_q2;
  }

  // --- 2. Acceptance vs Q2 (Overlay curves on single canvas for each xpom slice) ---
  const std::vector<Color_t> colors_acc = {kBlack, kBlue + 1, kRed + 1, kGreen + 2, kMagenta + 1, kOrange + 7, kCyan + 2, kViolet - 1};
  const std::vector<int> markers_acc = {20, 21, 22, 23, 33, 34, 47, 29};

  for (int iz = 1; iz <= varZ.nbins; ++iz) {
    double zMin = varZ.edges[iz - 1];
    double zMax = varZ.edges[iz];

    bool has_data = false;
    for (int ix = 1; ix <= varX.nbins; ++ix) {
      for (int iy = 1; iy <= varY.nbins; ++iy) {
        if (h_Acceptance->GetBinContent(ix, iy, iz) > 0.0) {
          has_data = true;
          break;
        }
      }
      if (has_data) break;
    }
    if (!has_data) continue;

    TCanvas *c_acc_ov = new TCanvas(Form("c_acc_ov_%d", iz), "", 900, 900);
    c_acc_ov->SetLogx(1);
    c_acc_ov->SetLeftMargin(0.15);
    c_acc_ov->SetBottomMargin(0.14);
    c_acc_ov->SetTopMargin(0.12);
    c_acc_ov->SetRightMargin(0.06);

    double q2_min_frame = std::max(4.0, q2_edges.front() * 0.85);
    double q2_max_frame = q2_edges.back() * 1.15;
    TH1F *frame_ov = c_acc_ov->DrawFrame(q2_min_frame, 0.0, q2_max_frame, 1.0);
    frame_ov->GetXaxis()->SetTitle("Q^{2} [GeV^{2}]");
    frame_ov->GetYaxis()->SetTitle("Acceptance");
    frame_ov->GetXaxis()->SetLabelSize(0.04);
    frame_ov->GetYaxis()->SetLabelSize(0.04);
    frame_ov->GetXaxis()->SetTitleSize(0.05);
    frame_ov->GetYaxis()->SetTitleSize(0.05);
    frame_ov->GetXaxis()->SetTitleOffset(1.1);
    frame_ov->GetYaxis()->SetTitleOffset(1.3);

    TLegend *leg_ov = new TLegend(0.64, 0.58, 0.93, 0.87);
    leg_ov->SetBorderSize(1);
    leg_ov->SetFillStyle(1001);
    leg_ov->SetFillColor(kWhite);
    leg_ov->SetTextFont(42);
    leg_ov->SetTextSize(0.020);
    leg_ov->SetHeader(Form("#bf{x_{IP} #in %s}", formatBinRange(zMin, zMax, varZ_dec).c_str()));

    int color_idx = 0;
    std::vector<TH1D*> hists_to_del;
    for (int iy = 1; iy <= varY.nbins; ++iy) {
      TH1D *pAcc = ProjectTH3(h_Acceptance, Form("proj_acc_ov_%d_%d", iz, iy), vQ2, vBeta, iy, vXpom, iz);
      int n_pts = 0;
      for (int b = 1; b <= pAcc->GetNbinsX(); ++b) {
        if (pAcc->GetBinContent(b) > 0.0) n_pts++;
      }
      if (n_pts == 0) { delete pAcc; continue; }

      Color_t col = colors_acc[color_idx % colors_acc.size()];
      int mkr = markers_acc[color_idx % markers_acc.size()];
      color_idx++;

      pAcc->SetMarkerStyle(mkr);
      pAcc->SetMarkerSize(1.1);
      pAcc->SetMarkerColor(col);
      pAcc->SetLineColor(col);
      pAcc->SetLineWidth(2);
      pAcc->Draw("pe same");

      double yMin = varY.edges[iy - 1];
      double yMax = varY.edges[iy];
      int dec_beta = std::max(getDecimalPlaces(yMin), getDecimalPlaces(yMax));
      std::string beta_lbl = "#beta #in " + formatBinRange(yMin, yMax, dec_beta);
      leg_ov->AddEntry(pAcc, beta_lbl.c_str(), "pe");
      hists_to_del.push_back(pAcc);
    }
    leg_ov->Draw();

    if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
      DrawEPICHeader(c_acc_ov, logoPath, rootFileName);
    }

    c_acc_ov->SaveAs(Form("%s/diffractive_acceptance_overlay_xpom_%d.png", acc_outdir_q2.c_str(), iz));

    for (auto h : hists_to_del) delete h;
    delete leg_ov;
    delete c_acc_ov;
  }

  // --- 3. Acceptance vs beta (Grid in pads of Q2 for each xpom slice) ---
  for (int iz = 1; iz <= varZ.nbins; ++iz) {
    double zMin = varZ.edges[iz - 1];
    double zMax = varZ.edges[iz];

    std::vector<int> active_q2_bins;
    for (int ix = 1; ix <= nQ2; ++ix) {
      TH1D *pAcc_b = ProjectTH3(h_Acceptance, Form("scan_acc_beta_%d_%d", iz, ix), vBeta, vQ2, ix, vXpom, iz);
      int n_pts = 0;
      for (int b = 1; b <= pAcc_b->GetNbinsX(); ++b) {
        if (pAcc_b->GetBinContent(b) > 0.0) n_pts++;
      }
      delete pAcc_b;
      if (n_pts >= 1) {
        active_q2_bins.push_back(ix);
      }
    }

    if (active_q2_bins.empty()) continue;

    int n_panels = (int)active_q2_bins.size();
    int n_cols = 4;
    if (n_panels <= 2) n_cols = 2;
    else if (n_panels <= 3) n_cols = 3;
    else if (n_panels <= 4) n_cols = 2;
    else if (n_panels <= 6) n_cols = 3;
    else if (n_panels <= 8) n_cols = 4;
    else if (n_panels <= 12) n_cols = 4;
    else if (n_panels <= 16) n_cols = 4;
    else n_cols = 5;

    int n_rows = (n_panels + n_cols - 1) / n_cols;

    int c_w = n_cols * 320 + 80;
    int c_h = n_rows * 260 + 260;
    TCanvas *c_grid_beta = new TCanvas(Form("c_grid_acc_beta_%d", iz), "", c_w, c_h);

    double m_left = 0.24;
    double m_bottom = 0.22;

    double left_offset = 0.038;
    double right_offset = 0.060;
    double top_offset = 0.14;
    double bottom_offset = 0.10;
    c_grid_beta->SetTopMargin(top_offset);
    c_grid_beta->SetLeftMargin(left_offset + 0.04);
    c_grid_beta->SetRightMargin(right_offset);
    c_grid_beta->cd();
    double gap_y = (n_rows > 1) ? 0.008 : 0.0;

    double total_avail_w = 1.0 - left_offset - right_offset;
    double w_inner = total_avail_w / (1.0 / (1.0 - m_left) + (n_cols - 1));
    double pad_w_col0 = w_inner / (1.0 - m_left);
    double pad_w_other = w_inner;

    std::vector<double> col_x(n_cols + 1);
    col_x[0] = left_offset;
    col_x[1] = col_x[0] + pad_w_col0;
    for (int c = 2; c <= n_cols; ++c) {
      col_x[c] = col_x[c - 1] + pad_w_other;
    }

    double total_avail_h = 1.0 - top_offset - bottom_offset - (n_rows - 1) * gap_y;
    double h_inner = total_avail_h / (1.0 / (1.0 - m_bottom) + (n_rows - 1));
    double pad_h_row_bottom = h_inner / (1.0 - m_bottom);
    double pad_h_other = h_inner;

    std::vector<double> row_y_top(n_rows);
    std::vector<double> row_y_bottom(n_rows);

    row_y_top[0] = 1.0 - top_offset;
    row_y_bottom[0] = row_y_top[0] - (n_rows == 1 ? pad_h_row_bottom : pad_h_other);
    for (int r = 1; r < n_rows; ++r) {
      row_y_top[r] = row_y_bottom[r - 1] - gap_y;
      double rh = (r == n_rows - 1) ? pad_h_row_bottom : pad_h_other;
      row_y_bottom[r] = row_y_top[r] - rh;
    }

    double beta_min_frame = std::max(0.005, beta_edges.front() * 0.85);
    double beta_max_frame = 1.05;

    for (int p = 0; p < n_panels; ++p) {
      int r = p / n_cols;
      int col = p % n_cols;
      int ix = active_q2_bins[p];

      bool is_bottom = (p + n_cols >= n_panels);

      double x1 = col_x[col];
      double x2 = col_x[col + 1];
      double y2 = row_y_top[r];
      double y1 = (r == n_rows - 1) ? row_y_bottom[r] : (is_bottom ? row_y_bottom[r] - pad_h_row_bottom * m_bottom : row_y_bottom[r]);

      c_grid_beta->cd();
      TPad *pad = new TPad(Form("pad_acc_beta_%d_%d", iz, p), "", x1, y1, x2, y2);
      pad->SetLeftMargin(col == 0 ? m_left : 0.02);
      pad->SetRightMargin(0.02);
      pad->SetBottomMargin(is_bottom ? m_bottom : 0.04);
      pad->SetTopMargin(0.04);
      pad->SetTicks(1, 1);
      pad->SetLogx(1);
      pad->SetLogy(0);
      pad->Draw();
      pad->cd();

      TH1F *frame = pad->DrawFrame(beta_min_frame, 0.0, beta_max_frame, 1.0);
      frame->GetYaxis()->SetNdivisions(505);
      if (is_bottom) {
        frame->GetXaxis()->SetLabelSize(0.065);
      } else {
        frame->GetXaxis()->SetLabelSize(0.0);
      }
      if (col == 0) {
        frame->GetYaxis()->SetLabelSize(0.065);
      } else {
        frame->GetYaxis()->SetLabelSize(0.0);
      }
      frame->Draw("axis");

      TH1D *pAcc_b = ProjectTH3(h_Acceptance, Form("proj_acc_b_pad_%d_%d", iz, ix), vBeta, vQ2, ix, vXpom, iz);
      pAcc_b->SetMarkerStyle(20);
      pAcc_b->SetMarkerSize(1.1);
      pAcc_b->SetMarkerColor(kRed + 1);
      pAcc_b->SetLineColor(kRed + 1);
      pAcc_b->SetLineWidth(2);
      pAcc_b->Draw("pe same");

      double q2_min = q2_edges[ix - 1];
      double q2_max = q2_edges[ix];
      int dec_q2 = std::max(getDecimalPlaces(q2_min), getDecimalPlaces(q2_max));
      std::string q2_lbl = "Q^{2} #in " + formatBinRange(q2_min, q2_max, dec_q2) + " GeV^{2}";

      TLatex t_q2;
      t_q2.SetNDC(kTRUE);
      t_q2.SetTextFont(62);
      t_q2.SetTextSize(0.065);
      t_q2.SetTextColor(kBlack);
      t_q2.DrawLatex(col == 0 ? (m_left + 0.04) : 0.06, 0.86, q2_lbl.c_str());
    }

    c_grid_beta->cd();
    if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
      DrawEPICHeader(c_grid_beta, logoPath, rootFileName);
    }

    TLatex t_ytitle;
    t_ytitle.SetNDC(kTRUE);
    t_ytitle.SetTextAngle(90);
    t_ytitle.SetTextAlign(22);
    t_ytitle.SetTextFont(62);
    t_ytitle.SetTextSize(0.030);
    t_ytitle.DrawLatex(0.018, 0.5 * (row_y_top[0] + row_y_bottom[n_rows - 1]), "Acceptance");

    int rightmost_col = 0;
    int rightmost_row = 0;
    for (int p = 0; p < n_panels; ++p) {
      int r = p / n_cols;
      int col = p % n_cols;
      if (col >= rightmost_col) {
        rightmost_col = col;
        rightmost_row = r;
      }
    }

    TLatex t_xtitle;
    t_xtitle.SetNDC(kTRUE);
    t_xtitle.SetTextAlign(32);
    t_xtitle.SetTextFont(62);
    t_xtitle.SetTextSize(0.030);
    t_xtitle.DrawLatex(col_x[rightmost_col + 1] + 0.020, row_y_bottom[rightmost_row] - 0.030, "#beta");

    TLatex *t_xpom_b = new TLatex(0.50, 0.035, Form("x_{IP} #in %s", formatBinRange(zMin, zMax, varZ_dec).c_str()));
    t_xpom_b->SetNDC(kTRUE);
    t_xpom_b->SetTextAlign(22);
    t_xpom_b->SetTextFont(62);
    t_xpom_b->SetTextSize(0.024);
    t_xpom_b->Draw();

    c_grid_beta->SaveAs(Form("%s/diffractive_acceptance_beta_xpom_%d.png", acc_outdir_beta.c_str(), iz));
    delete c_grid_beta;
  }

  // --- Cleanup ---
  delete h_truth; delete h_pass_MC; delete h_reco_MC; delete h_reco_data;
  delete h_sum_y_truth; delete h_sum_y_data;
  delete h_sigma_Final; delete h_sigma_Final_stat; delete h_sigma_MC;
  delete h_Acceptance; delete h_Yield_Data;
  delete h_truth_fine; delete h_sum_y_truth_fine; delete h_sum_f_truth_fine; delete h_sigma_MC_fine;
  fIn->Close();

  std::cout << "DiffractiveReducedCrossSection analysis complete. Plots saved in: " << outdir << "/\n";
  return 0;
}
