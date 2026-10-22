// ==============================================================================
// Far-Forward Proton Tagging Resolution and Performance Framework
//
// Description:
//   This header provides data structures, fitting algorithms (Double-Sided
//   Crystal Ball), histogram management, and publication-quality ROOT plotting
//   routines for evaluating the performance and resolution of far-forward
//   diffractive proton tagging detectors at the Electron-Ion Collider (EIC).
//
// Forward Detectors (Taggers) Supported:
//   1. Roman Pots (RP): far-forward movable silicon detectors located inside
//      the beam vacuum pipe for detecting protons at very small scattering angles
//      (theta < 5 mrad).
//   2. B0 Spectrometer (B0): forward silicon tracking detector located inside
//      the B0 dipole magnet for detecting protons with intermediate scattering
//      angles (5.5 < theta < 20 mrad).
//
// Key Capabilities:
//   - Relative resolution computation for proton observables (t, x_L, x_pom, beta).
//   - Sliced resolution analysis across kinematic bins defined per tagger.
//   - Double-Sided Crystal Ball (DSCB) fitting for core resolution and beam tails.
//   - Comparison of individual taggers (RP, B0) and combined acceptance (RP + B0).
//   - Summary graphs of bias (mean / mu) and resolution (RMS / sigma) vs truth.
//   - Bin width vs resolution checks to evaluate bin migration and purity.
// ==============================================================================

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "TAxis.h"
#include "TBox.h"
#include "TCanvas.h"
#include "TF1.h"
#include "TGraphErrors.h"
#include "TH1.h"
#include "TLatex.h"
#include "TLegend.h"
#include "TLine.h"
#include "TMath.h"
#include "TPaveText.h"
#include "TStyle.h"
#include "TSystem.h"

#include "PlotHeader.hpp"
#include "TTree.h"
#include <yaml-cpp/yaml.h>

namespace Tagged {

// ------------------------------------------------------------------------------
// Global Constants and Tagger System Definitions
// ------------------------------------------------------------------------------
static constexpr float BADVAL   = -999.f; // Sentinel for invalid or missing data
static constexpr int   NTAGGERS = 2;      // Number of forward tagging detectors

// Indices for the two forward proton detectors
enum Tagger { RP = 0, B0 = 1 };

static const std::array<std::string, NTAGGERS> TNAME  = {"RP", "B0"};
static const std::array<int, NTAGGERS>         TCOLOR = {kBlue + 1, kRed + 1};

// ------------------------------------------------------------------------------
// Basic Math, Validation, and Tree Helper Functions
// ------------------------------------------------------------------------------

// Check if a float value is valid and not equal to the sentinel BADVAL
static bool good(float x) { return std::isfinite(x) && x != BADVAL; }

// Check if a TTree branch exists and contains at least 100 valid events (> -900)
inline bool is_branch_empty(TTree* tr, const std::string& branch_name) {
  if (!tr) return true;
  if (!tr->GetBranch(branch_name.c_str())) return true;
  std::string selection = branch_name + " > -900";
  return tr->GetEntries(selection.c_str()) < 100;
}

// Compute relative resolution: (reco - truth) / truth
static float relres(float reco, float truth) {
  if (!good(reco) || !good(truth) || std::abs(truth) < 1e-12f) return BADVAL;
  return (reco - truth) / truth;
}

// Format a double value into a string with 4 digits of precision
static std::string fmt(double x) {
  std::ostringstream ss;
  ss << std::setprecision(4) << x;
  return ss.str();
}

// Locate which bin interval [edges[i], edges[i+1]) contains the value x.
// Returns -1 if x is out of bounds or invalid.
static int FindEdgeBin(const std::vector<double> &edges, float x) {
  if (!good(x) || edges.size() < 2) return -1;
  if (x < edges.front() || x >= edges.back()) return -1;
  for (int i = 0; i < (int)edges.size() - 1; ++i) if (x >= edges[i] && x < edges[i + 1]) return i;
  return -1;
}

// Compute sorted union of two sets of bin edges without duplicates
static std::vector<double> sorted_unique(const std::vector<double> &a, const std::vector<double> &b) {
  std::set<double> s(a.begin(), a.end());
  s.insert(b.begin(), b.end());
  return std::vector<double>(s.begin(), s.end());
}

// ------------------------------------------------------------------------------
// Double-Sided Crystal Ball (DSCB) Function
// ------------------------------------------------------------------------------
// The Double-Sided Crystal Ball distribution models a core Gaussian resolution
// peak smoothly connected to power-law tails on both sides to account for
// beam angular spread, energy loss, and spectrometer resolution effects:
//   - Core (|t| <= alpha): Gaussian exp(-0.5 * t^2) where t = (x - mu) / sigma
//   - Left tail (t < -alphaL): power-law parameterized by alphaL and nL
//   - Right tail (t > alphaR): power-law parameterized by alphaR and nR
// Parameters:
//   p[0]: N (normalization)
//   p[1]: mu (peak position / mean)
//   p[2]: sigma (core resolution width)
//   p[3]: alphaL (left tail transition point in units of sigma)
//   p[4]: nL (left power-law exponent)
//   p[5]: alphaR (right tail transition point in units of sigma)
//   p[6]: nR (right power-law exponent)

static double dscb(double *x, double *p) {
  const double N      = p[0];
  const double mu     = p[1];
  const double sigma  = p[2];
  const double alphaL = std::abs(p[3]);
  const double nL     = std::abs(p[4]);
  const double alphaR = std::abs(p[5]);
  const double nR     = std::abs(p[6]);
  const double t      = (x[0] - mu) / sigma;

  double val = 0.0;
  if (t < -alphaL) {
    const double AL = std::pow(nL / alphaL, nL) * std::exp(-0.5 * alphaL * alphaL);
    const double BL = nL / alphaL - alphaL;
    val = AL * std::pow(BL - t, -nL);
  } else if (t <= alphaR) {
    val = std::exp(-0.5 * t * t);
  } else {
    const double AR = std::pow(nR / alphaR, nR) * std::exp(-0.5 * alphaR * alphaR);
    const double BR = nR / alphaR - alphaR;
    val = AR * std::pow(BR + t, -nR);
  }
  return N * val;
}

// Factory function to instantiate a ROOT TF1 DSCB object initialized with starting
// parameters and reasonable bounds derived from the input histogram
static TF1 *makeDSCB(const std::string &name, TH1D *h, double xlo, double xhi) {
  TF1 *f = new TF1(name.c_str(), dscb, xlo, xhi, 7);
  f->SetParNames("N", "#mu", "#sigma", "#alpha_{L}", "n_{L}", "#alpha_{R}", "n_{R}");
  f->SetParameters(h->GetMaximum(), h->GetMean(), h->GetRMS(), 1.0, 5.0, 1.0, 5.0);
  f->SetParLimits(0, 0, 1e9);
  f->SetParLimits(2, 1e-6, 10.0);
  f->SetParLimits(3, 0.1, 10.0);
  f->SetParLimits(4, 1.01, 100.0);
  f->SetParLimits(5, 0.1, 10.0);
  f->SetParLimits(6, 1.01, 100.0);
  f->SetLineColor(kBlack);
  f->SetLineWidth(2);
  f->SetNpx(5000);
  return f;
}

// ------------------------------------------------------------------------------
// Custom Histogram Class with Event Value Buffering
// ------------------------------------------------------------------------------
// MySliceHist buffers each raw filled value in a std::vector to allow adaptive
// zooming and dynamic rebinning around the resolution peak without information loss.

class MySliceHist : public TH1D {
public:
  std::vector<double> event_values;

  MySliceHist(const char *name, const char *title, Int_t nbinsx, Double_t xlow, Double_t xup) : TH1D(name, title, nbinsx, xlow, xup) {}

  virtual Int_t Fill(Double_t x) override {
    event_values.push_back(x);
    return TH1D::Fill(x);
  }

  virtual Int_t Fill(Double_t x, Double_t w) override {
    event_values.push_back(x);
    return TH1D::Fill(x, w);
  }
};

// ------------------------------------------------------------------------------
// YAML Configuration Structures
// ------------------------------------------------------------------------------
// Relative resolution histogram limits and number of bins
struct TagResRange {
  double min   = -1.0;
  double max   =  1.0;
  int    nbins =  100;
};

// Binning configuration: per-tagger truth bin edges and relative resolution ranges
struct TagBinningConfig {
  std::array<std::vector<double>, NTAGGERS> edges; // Per-tagger bin edges (RP, B0)
  TagResRange                               res;   // Relative resolution range
};

// ------------------------------------------------------------------------------
// ROOT Plotting and Canvas Styling Functions
// ------------------------------------------------------------------------------

// Configure global ROOT style parameters for clean, publication-ready plots
static void setupStyle() {
  gStyle->SetOptStat(0);
  gStyle->SetTitleFontSize(0.045);
  gStyle->SetPadTopMargin(0.12);
  gStyle->SetPadRightMargin(0.06);
  gStyle->SetPadLeftMargin(0.14);
  gStyle->SetPadBottomMargin(0.13);
  gStyle->SetEndErrorSize(0);
}

// Apply uniform canvas margins
static void applyPadMargins(TCanvas &c) {
  c.SetTopMargin(0.12);
  c.SetRightMargin(0.06);
  c.SetLeftMargin(0.14);
  c.SetBottomMargin(0.13);
}

// Style Truth distributions (solid thick black line)
static void styleTruth(TH1D *h) {
  h->SetLineColor(kBlack);
  h->SetLineWidth(3);
}

// Style Reconstructed distributions using tagger-specific colors (RP = blue, B0 = red)
static void styleReco(TH1D *h, int it) {
  h->SetLineColor(TCOLOR[it]);
  h->SetLineWidth(2);
}

// Style TGraphErrors markers and lines according to tagger
static void styleGraph(TGraphErrors *g, int it) {
  g->SetLineColor(TCOLOR[it]);
  g->SetMarkerColor(TCOLOR[it]);
  g->SetMarkerStyle(20 + it);
  g->SetMarkerSize(1.2);
  g->SetLineWidth(2);
}

// Adjust Y-axis maximum with headroom margin to prevent overlaps with legends/headers:
//   margin = 10.0 -> ymax = 10 * peak (standard default for forward tagger plots)
static void fixYmax(TCanvas &c, const std::vector<TH1D *> &hists, double margin = 10.0) {
  double maxval = 0.0;
  for (TH1D *h : hists) {
    if (!h) continue;
    double hmax = h->GetBinContent(h->GetMaximumBin());
    if (hmax > maxval) maxval = hmax;
  }
  if (maxval <= 0.0) maxval = 1.0;

  double ymax = maxval * margin;
  bool first = true;
  for (TH1D *h : hists) {
    if (!h) continue;
    h->SetMaximum(ymax);
    if (first) {
      h->Draw("hist");
      first = false;
    } else {
      h->Draw("hist same");
    }
  }
  c.Update();
}

// Zero out underflow and overflow bins so they do not produce graphical spikes
// at the edges of the plot range
static void clearOverflowBins(const std::vector<TH1D *> &hists) {
  for (TH1D *h : hists) {
    if (!h) continue;
    h->SetBinContent(0, 0);                  // Underflow
    h->SetBinContent(h->GetNbinsX() + 1, 0); // Overflow
  }
}

// Draw the standard EPIC / simulation header watermark on the canvas
static void DrawHeader(TCanvas *c, const std::string &logo, const std::string &rootFile, const std::string &label) {
  if (!logo.empty())
    DrawEPICHeader(c, logo, rootFile, label);
}

// ------------------------------------------------------------------------------
// Container Structure for All Histograms and Summary Graphs
// ------------------------------------------------------------------------------
struct TagPlots {
  int N_FINE = 200; // Number of bins for fine 1D distributions

  TH1D *hTruth_fine = nullptr;
  std::array<TH1D *, NTAGGERS> hReco_fine{};
  TH1D *hReco_fine_comb = nullptr; // Combined RP + B0 reconstruction

  TH1D *hTruth_yaml = nullptr;
  std::array<TH1D *, NTAGGERS> hReco_yaml{};
  TH1D *hReco_yaml_comb = nullptr; // Combined RP + B0 on union binning

  // Inclusive (global) relative resolution distributions
  std::array<TH1D *, NTAGGERS> hRelDist{};

  // Slices of relative resolution per truth bin
  std::array<std::vector<TH1D *>, NTAGGERS> hSlices{};

  // Summary graphs: empirical mean +/- RMS vs truth variable
  std::array<TGraphErrors *, NTAGGERS> gRelVsTruth{};

  // Summary graphs: DSCB mu +/- sigma vs truth variable
  std::array<TGraphErrors *, NTAGGERS> gRelVsTruth_fit{};

  std::vector<double> edges_fine;
  std::array<std::vector<double>, NTAGGERS> edges_yaml{};
  std::vector<double> edges_union;
  std::vector<double> reledges;
};

// Check if a tagger has enough entries (>= 100) to be actively plotted
inline bool is_tagger_active(const TagPlots &p, int it) {
  if (it < 0 || it >= NTAGGERS) return false;
  if (!p.hReco_fine[it]) return false;
  return p.hReco_fine[it]->GetEntries() >= 100;
}

// Initialize all histograms and graphs for a given observable across taggers
static TagPlots MakeTagPlots(const TagBinningConfig &cfg, const std::string &varName, const std::string &axisLabel, double plotMin, double plotMax, bool logScale, int relresFineBins, bool makeCombined, int nFine = 200) {
  TagPlots p;
  p.N_FINE = nFine;

  for (int it = 0; it < NTAGGERS; ++it) p.edges_yaml[it] = cfg.edges[it];
  p.edges_union = sorted_unique(cfg.edges[RP], cfg.edges[B0]);

  // Fine binning edges (linear or logarithmic)
  p.edges_fine.resize(nFine + 1);
  if (logScale) {
    const double xmin = std::max(plotMin, 1e-6);
    const double r = TMath::Power(plotMax / xmin, 1.0 / nFine);
    for (int i = 0; i <= nFine; ++i) p.edges_fine[i] = xmin * TMath::Power(r, i);
  } else {
    const double dq = (plotMax - plotMin) / nFine;
    for (int i = 0; i <= nFine; ++i) p.edges_fine[i] = plotMin + i * dq;
  }

  // Relative resolution bin edges
  const int nr = cfg.res.nbins;
  p.reledges.resize(nr + 1);
  const double dr = (cfg.res.max - cfg.res.min) / nr;
  for (int i = 0; i <= nr; ++i) p.reledges[i] = cfg.res.min + i * dr;

  // 1D Fine-binned Truth distribution
  p.hTruth_fine = new TH1D((varName + "_truth_fine").c_str(), (";" + axisLabel + "_{truth};Number of events").c_str(), nFine, p.edges_fine.data());
  p.hTruth_fine->Sumw2(false);

  // 1D YAML-binned Truth distribution (using union of RP and B0 edges)
  const int nu = (int)p.edges_union.size() - 1;
  p.hTruth_yaml = new TH1D((varName + "_truth_yaml").c_str(), (";" + axisLabel + "_{truth};Number of events").c_str(), nu, p.edges_union.data());
  p.hTruth_yaml->Sumw2(false);

  // Allocate per-tagger reconstructed and resolution histograms
  for (int it = 0; it < NTAGGERS; ++it) {
    const int ny = (int)p.edges_yaml[it].size() - 1;

    // Fine-binned reco distribution
    p.hReco_fine[it] = new TH1D((varName + "_" + TNAME[it] + "_fine").c_str(), (";" + axisLabel + "_{" + TNAME[it] + "};Number of events").c_str(), nFine, p.edges_fine.data());
    p.hReco_fine[it]->Sumw2(false);

    // YAML-binned reco distribution
    p.hReco_yaml[it] = new TH1D((varName + "_" + TNAME[it] + "_yaml").c_str(), (";" + axisLabel + "_{" + TNAME[it] + "};Number of events").c_str(), ny, p.edges_yaml[it].data());
    p.hReco_yaml[it]->Sumw2(false);

    const std::string tLbl   = axisLabel + "_{truth}";
    const std::string rLbl   = axisLabel + "_{" + TNAME[it] + "}";
    const std::string relLbl = "(" + rLbl + " - " + tLbl + ")/" + tLbl;

    // Global inclusive relative resolution histogram
    p.hRelDist[it] = new MySliceHist((varName + "_relres_" + TNAME[it]).c_str(), (";" + relLbl + ";Number of events").c_str(), relresFineBins, cfg.res.min, cfg.res.max);
    p.hRelDist[it]->Sumw2(false);

    // Slices of relative resolution per truth bin
    p.hSlices[it].reserve(ny);
    for (int ib = 0; ib < ny; ++ib) {
      TH1D *hs = new MySliceHist((varName + "_Slice_" + TNAME[it] + "_bin" + std::to_string(ib)).c_str(), (";" + relLbl + ";Number of events").c_str(), relresFineBins, cfg.res.min, cfg.res.max);
      hs->Sumw2(false);
      p.hSlices[it].push_back(hs);
    }

    // Graph: empirical Mean +/- RMS
    p.gRelVsTruth[it] = new TGraphErrors();
    p.gRelVsTruth[it]->SetName((varName + "_Graph_" + TNAME[it]).c_str());
    p.gRelVsTruth[it]->SetTitle((";" + axisLabel + "_{truth};" + relLbl).c_str());

    // Graph: DSCB fitted mu +/- sigma
    p.gRelVsTruth_fit[it] = new TGraphErrors();
    p.gRelVsTruth_fit[it]->SetName((varName + "_Graph_fit_" + TNAME[it]).c_str());
    p.gRelVsTruth_fit[it]->SetTitle((";" + axisLabel + "_{truth};" + relLbl).c_str());
  }

  // Combined RP + B0 reconstructed histograms
  if (makeCombined) {
    p.hReco_fine_comb = new TH1D((varName + "_rp_b0_fine").c_str(), (";" + axisLabel + "_{Reco};Number of events").c_str(), nFine, p.edges_fine.data());
    p.hReco_fine_comb->Sumw2(false);

    p.hReco_yaml_comb = new TH1D((varName + "_rp_b0_yaml").c_str(), (";" + axisLabel + "_{Reco};Number of events").c_str(), nu, p.edges_union.data());
    p.hReco_yaml_comb->Sumw2(false);
  }

  return p;
}

// ------------------------------------------------------------------------------
// Adaptive Slice Zooming for Fit Window Optimization
// ------------------------------------------------------------------------------
// Dynamically creates a zoomed histogram around the peak of a relative resolution slice.
// Identifies the peak bin, determines lower and upper thresholds (thresholdFrac * maxVal),
// and refills a new histogram hz with sliceNBins centered on the core.
static TH1D *makeZoomedSlice(TH1D *h, int /*it*/, int /*ib*/, double thresholdFrac, int sliceNBins) {
  if (!h || h->GetEntries() <= 0) return nullptr;

  const int nb = h->GetNbinsX();
  int b0 = h->GetMaximumBin();
  if (b0 < 1 || h->GetBinContent(b0) <= 0) {
    b0 = h->GetXaxis()->FindBin(0.0);
  }
  if (b0 < 1)  b0 = 1;
  if (b0 > nb) b0 = nb;

  const double maxVal = h->GetBinContent(b0);
  if (maxVal <= 0) return nullptr;

  const double threshold = thresholdFrac * maxVal;

  int blo = b0, bhi = b0;
  for (int b = b0; b >= 1; --b) {
    if (h->GetBinContent(b) >= threshold) blo = b;
    else break;
  }
  for (int b = b0; b <= nb; ++b) {
    if (h->GetBinContent(b) >= threshold) bhi = b;
    else break;
  }

  const double xlo_edge = h->GetXaxis()->GetBinLowEdge(blo);
  const double xhi_edge = h->GetXaxis()->GetBinUpEdge(bhi);
  const double halfR    = std::max({std::abs(xlo_edge), std::abs(xhi_edge), 0.05});

  double xlo_new = std::max(-halfR, h->GetXaxis()->GetBinLowEdge(1));
  double xhi_new = std::min(+halfR, h->GetXaxis()->GetBinUpEdge(nb));

  std::string newname = std::string(h->GetName()) + "_zoom";
  TH1D *hz = new TH1D(newname.c_str(), h->GetTitle(), sliceNBins, xlo_new, xhi_new);
  hz->SetDirectory(nullptr);

  // If raw event values are recorded, refill hz from original values; otherwise resample bins
  MySliceHist *myh = dynamic_cast<MySliceHist *>(h);
  if (myh) {
    for (double val : myh->event_values) {
      hz->Fill(val);
    }
  } else {
    for (int bnew = 1; bnew <= sliceNBins; ++bnew) {
      double xcen = hz->GetXaxis()->GetBinCenter(bnew);
      int bold = h->GetXaxis()->FindBin(xcen);
      if (bold >= 1 && bold <= nb) hz->SetBinContent(bnew, h->GetBinContent(bold));
    }
  }
  return hz;
}

// ------------------------------------------------------------------------------
// Graph Generation: Empirical (Mean / RMS) and DSCB Fit (mu / sigma)
// ------------------------------------------------------------------------------

// Populate summary graphs with empirical Mean and RMS for each truth bin per tagger
static void BuildGraphs(TagPlots &p) {
  for (int it = 0; it < NTAGGERS; ++it) {
    const int ny = (int)p.edges_yaml[it].size() - 1;
    TGraphErrors *g = p.gRelVsTruth[it];
    g->Set(0);
    int ip = 0;
    for (int ib = 0; ib < ny; ++ib) {
      TH1D *hs = p.hSlices[it][ib];
      if (!hs || hs->GetEntries() <= 0) continue;
      double xcen = 0.5 * (p.edges_yaml[it][ib] + p.edges_yaml[it][ib + 1]);
      double ex   = 0.5 * (p.edges_yaml[it][ib + 1] - p.edges_yaml[it][ib]);
      g->SetPoint(ip, xcen, hs->GetMean());
      g->SetPointError(ip, ex, hs->GetRMS());
      ++ip;
    }
    styleGraph(g, it);
  }
}

// Fit each slice histogram with the DSCB function and build graphs of mu +/- sigma vs truth
static void BuildGraphsFit(TagPlots &p, double thresholdFrac, int sliceNBins, const std::array<double, NTAGGERS> &fitLo, const std::array<double, NTAGGERS> &fitHi) {
  for (int it = 0; it < NTAGGERS; ++it) {
    const int ny = (int)p.edges_yaml[it].size() - 1;
    TGraphErrors *g = p.gRelVsTruth_fit[it];
    g->Set(0);
    int ip = 0;
    for (int ib = 0; ib < ny; ++ib) {
      TH1D *hs = p.hSlices[it][ib];
      if (!hs || hs->GetEntries() <= 0) continue;

      TH1D *hz = makeZoomedSlice(hs, it, ib, thresholdFrac, sliceNBins);
      if (!hz) continue;

      double xlo = std::max(hz->GetXaxis()->GetBinLowEdge(1), fitLo[it]);
      double xhi = std::min(hz->GetXaxis()->GetBinUpEdge(hz->GetNbinsX()), fitHi[it]);
      TF1 *f = makeDSCB("dscb_bgfit_" + TNAME[it] + "_" + std::to_string(ib), hz, xlo, xhi);
      hz->Fit(f, "RQ0"); // Quiet fit within [xlo, xhi]

      double mu    = f->GetParameter(1);
      double sigma = std::abs(f->GetParameter(2));
      double xcen  = 0.5 * (p.edges_yaml[it][ib] + p.edges_yaml[it][ib + 1]);
      double ex    = 0.5 * (p.edges_yaml[it][ib + 1] - p.edges_yaml[it][ib]);
      g->SetPoint(ip, xcen, mu);
      g->SetPointError(ip, ex, sigma);
      ++ip;
      delete f;
      delete hz;
    }
    styleGraph(g, it);
  }
}

// ------------------------------------------------------------------------------
// Plotting Functions: 1D Fine-Binned Distributions
// ------------------------------------------------------------------------------

// Draw 1D Truth distribution on fine binning
static void drawTruth(const TagPlots &p, const std::string &varName, double plotMin, double plotMax, bool logScaleX, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_truth").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();
  styleTruth(p.hTruth_fine);
  p.hTruth_fine->GetXaxis()->SetRangeUser(plotMin, plotMax);
  p.hTruth_fine->GetXaxis()->SetTitleOffset(1.4);
  clearOverflowBins({p.hTruth_fine});
  fixYmax(c, {p.hTruth_fine});

  TLegend leg(0.70, 0.80, 0.93, 0.88);
  leg.SetTextSize(0.025);
  leg.AddEntry(p.hTruth_fine, "Truth", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_truth.png").c_str());
}

// Draw 1D Reconstructed distributions for active taggers (and optional combined RP + B0)
static void drawReco(const TagPlots &p, const std::string &varName, const std::string &axisLabel, double plotMin, double plotMax, bool logScaleX, bool showCombined, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_reco2").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();
  bool both_active = is_tagger_active(p, RP) && is_tagger_active(p, B0);
  for (int it = 0; it < NTAGGERS; ++it) {
    styleReco(p.hReco_fine[it], it);
    p.hReco_fine[it]->GetXaxis()->SetTitle((axisLabel + "_{Reco}").c_str());
    p.hReco_fine[it]->GetYaxis()->SetTitle("Number of events");
    p.hReco_fine[it]->GetXaxis()->SetRangeUser(plotMin, plotMax);
    p.hReco_fine[it]->GetXaxis()->SetTitleOffset(1.4);
  }
  std::vector<TH1D *> hlist;
  for (int it = 0; it < NTAGGERS; ++it) {
    if (is_tagger_active(p, it)) {
      hlist.push_back(p.hReco_fine[it]);
    }
  }
  if (showCombined && both_active && p.hReco_fine_comb) {
    p.hReco_fine_comb->SetLineColor(kGreen + 2);
    p.hReco_fine_comb->SetLineWidth(2);
    p.hReco_fine_comb->GetXaxis()->SetTitle((axisLabel + "_{Reco}").c_str());
    p.hReco_fine_comb->GetYaxis()->SetTitle("Number of events");
    p.hReco_fine_comb->GetXaxis()->SetRangeUser(plotMin, plotMax);
    p.hReco_fine_comb->GetXaxis()->SetTitleOffset(1.4);
    hlist.push_back(p.hReco_fine_comb);
  }
  clearOverflowBins(hlist);
  fixYmax(c, hlist);

  TLegend leg(0.60, 0.78, 0.93, 0.88);
  leg.SetTextSize(0.025);
  for (int it = 0; it < NTAGGERS; ++it) {
    if (is_tagger_active(p, it)) {
      leg.AddEntry(p.hReco_fine[it], ("Reconstructed (" + TNAME[it] + ")").c_str(), "l");
    }
  }
  if (showCombined && both_active && p.hReco_fine_comb) leg.AddEntry(p.hReco_fine_comb, "RP + B0", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_reco.png").c_str());
}

// Draw comparison overlay of Truth and all active tagger reconstructions
static void drawTruthAndReco(const TagPlots &p, const std::string &varName, const std::string &axisLabel, double plotMin, double plotMax, bool logScaleX, bool showCombined, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_all").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();
  styleTruth(p.hTruth_fine);
  p.hTruth_fine->GetXaxis()->SetRangeUser(plotMin, plotMax);
  p.hTruth_fine->GetXaxis()->SetTitle(axisLabel.c_str());
  p.hTruth_fine->GetXaxis()->SetTitleOffset(1.4);
  bool both_active = is_tagger_active(p, RP) && is_tagger_active(p, B0);
  for (int it = 0; it < NTAGGERS; ++it) {
    styleReco(p.hReco_fine[it], it);
    p.hReco_fine[it]->GetXaxis()->SetRangeUser(plotMin, plotMax);
  }
  std::vector<TH1D *> hlist = {p.hTruth_fine};
  for (int it = 0; it < NTAGGERS; ++it) {
    if (is_tagger_active(p, it)) {
      hlist.push_back(p.hReco_fine[it]);
    }
  }
  if (showCombined && both_active && p.hReco_fine_comb) {
    p.hReco_fine_comb->SetLineColor(kGreen + 2);
    p.hReco_fine_comb->SetLineWidth(2);
    p.hReco_fine_comb->GetXaxis()->SetRangeUser(plotMin, plotMax);
    hlist.push_back(p.hReco_fine_comb);
  }
  clearOverflowBins(hlist);
  fixYmax(c, hlist);

  TLegend leg(0.60, 0.78, 0.93, 0.88);
  leg.SetTextSize(0.025);
  leg.AddEntry(p.hTruth_fine, "Truth", "l");
  for (int it = 0; it < NTAGGERS; ++it) {
    if (is_tagger_active(p, it)) {
      leg.AddEntry(p.hReco_fine[it], ("Reconstructed (" + TNAME[it] + ")").c_str(), "l");
    }
  }
  if (showCombined && both_active && p.hReco_fine_comb) leg.AddEntry(p.hReco_fine_comb, "RP + B0", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_truth_and_reco.png").c_str());
}

// ------------------------------------------------------------------------------
// Plotting Functions: Sliced Relative Resolution and DSCB Fits
// ------------------------------------------------------------------------------

// Draw individual relative resolution slice histograms for each truth bin per tagger,
// perform DSCB fits, display shaded fit regions, and print statistical summary boxes
static void drawRelResSlices(const TagPlots &p, const std::string &varName, const std::string &axisLabel, double thresholdFrac, int sliceNBins, const std::array<double, NTAGGERS> &fitLo, const std::array<double, NTAGGERS> &fitHi, const std::string &units, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel) {
  for (int it = 0; it < NTAGGERS; ++it) {
    if (!is_tagger_active(p, it)) continue;
    gSystem->mkdir((outdir + "/Res_Bins_" + TNAME[it]).c_str(), kTRUE);
    const int ny = (int)p.edges_yaml[it].size() - 1;
    for (int ib = 0; ib < ny; ++ib) {
      TH1D *h = p.hSlices[it][ib];
      if (!h || h->GetEntries() <= 0) continue;

      TH1D *hz = makeZoomedSlice(h, it, ib, thresholdFrac, sliceNBins);
      if (!hz) continue;

      double xlo = std::max(hz->GetXaxis()->GetBinLowEdge(1), fitLo[it]);
      double xhi = std::min(hz->GetXaxis()->GetBinUpEdge(hz->GetNbinsX()), fitHi[it]);
      TF1 *f = makeDSCB("dscb_slice_" + TNAME[it] + "_" + std::to_string(ib), hz, xlo, xhi);
      hz->Fit(f, "RQ");
      f->SetRange(hz->GetXaxis()->GetXmin(), hz->GetXaxis()->GetXmax());

      // Extract fit parameters and goodness-of-fit metrics
      double mu      = f->GetParameter(1);
      double sigma   = std::abs(f->GetParameter(2));
      double chi2    = f->GetChisquare();
      int    ndf     = f->GetNDF();
      double chi2ndf = (ndf > 0) ? chi2 / ndf : -1.0;

      std::string cname = "cSlice_" + varName + "_" + TNAME[it] + "_bin" + std::to_string(ib);
      TCanvas c(cname.c_str(), "", 1100, 1000);
      applyPadMargins(c);
      styleReco(hz, it);
      double ymax = hz->GetMaximum();
      if (ymax <= 0) ymax = 1.0;
      hz->SetMaximum(ymax * 1.5);
      hz->SetMinimum(0);
      hz->GetXaxis()->SetTitle(("(" + axisLabel + "_{" + TNAME[it] + "} - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}").c_str());
      hz->GetYaxis()->SetTitle("Number of events");
      hz->GetXaxis()->SetTitleOffset(1.4);

      hz->Draw("axis");

      // Fit range box (yellow semi-transparent)
      TBox *fitBox = new TBox(xlo, 0.0, xhi, ymax * 1.5);
      fitBox->SetFillColorAlpha(kYellow, 0.15);
      fitBox->SetFillStyle(1001);
      fitBox->SetLineWidth(0);
      fitBox->Draw("same");

      // Orange dashed vertical lines at fit range limits
      TLine *lineLo = new TLine(xlo, 0.0, xlo, ymax * 1.5);
      lineLo->SetLineColor(kOrange - 2);
      lineLo->SetLineStyle(2);
      lineLo->SetLineWidth(2);
      lineLo->Draw();

      TLine *lineHi = new TLine(xhi, 0.0, xhi, ymax * 1.5);
      lineHi->SetLineColor(kOrange - 2);
      lineHi->SetLineStyle(2);
      lineHi->SetLineWidth(2);
      lineHi->Draw();

      hz->Draw("hist same");
      f->Draw("same");

      // Compute RMS restricted to the fit window
      h->GetXaxis()->SetRangeUser(xlo, xhi);
      double rmsFit = h->GetRMS();
      h->GetXaxis()->SetRange();

      // Summary statistics box
      TPaveText *pt = new TPaveText(0.18, 0.65, 0.48, 0.88, "NDC");
      pt->SetFillColor(kWhite);
      pt->SetFillStyle(1001);
      pt->SetBorderSize(1);
      pt->SetTextAlign(12);
      pt->SetTextSize(0.022);
      pt->AddText(Form("Mean = %.5f", h->GetMean()));
      pt->AddText(Form("RMS = %.5f", h->GetRMS()));
      pt->AddText(Form("RMS_{fit range} = %.5f", rmsFit));
      pt->AddText(Form("#mu_{fit} = %.5f", mu));
      pt->AddText(Form("#sigma_{fit} = %.5f", sigma));
      if (ndf > 0)
        pt->AddText(Form("#chi^{2}/ndf = %.2f / %d = %.2f", chi2, ndf, chi2ndf));
      else
        pt->AddText("#chi^{2}/ndf = n/a");
      pt->Draw();

      // Legend showing bin definition and fit components
      TLegend leg(0.50, 0.74, 0.94, 0.88);
      leg.SetTextSize(0.026);
      std::string lab = TNAME[it] + ": " + axisLabel + "_{truth} #in [" + fmt(p.edges_yaml[it][ib]) + ", " + fmt(p.edges_yaml[it][ib + 1]) + "] " + units;
      leg.AddEntry(hz, lab.c_str(), "l");
      leg.AddEntry(f, "DSCB fit", "l");
      leg.AddEntry(fitBox, "Fit range", "f");
      leg.Draw();

      std::string fname = outdir + "/Res_Bins_" + TNAME[it] + "/relres_" + TNAME[it] + "_bin" + std::to_string(ib) + ".png";
      DrawHeader(&c, logo, infile, hdrLabel);
      c.SaveAs(fname.c_str());
      delete f;
      delete hz;
    }
  }
}

// ------------------------------------------------------------------------------
// Plotting Functions: Global Relative Resolution
// ------------------------------------------------------------------------------

// Draw inclusive relative resolution integrated over the full range for each tagger with DSCB fit
static void drawGlobalRelRes(const TagPlots &p, const std::string &varName, const std::string &axisLabel, double thresholdFrac, const std::array<int, NTAGGERS> &globalNBins, const std::array<double, NTAGGERS> &fitLo, const std::array<double, NTAGGERS> &fitHi, const std::string &units, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel, const std::array<double, NTAGGERS> &globalFitLo, const std::array<double, NTAGGERS> &globalFitHi) {
  for (int it = 0; it < NTAGGERS; ++it) {
    if (!is_tagger_active(p, it)) continue;
    TH1D *h = p.hRelDist[it];
    if (!h || h->GetEntries() <= 0) continue;

    TH1D *hz = makeZoomedSlice(h, it, 0, thresholdFrac, globalNBins[it]);
    if (!hz) continue;

    double xlo = std::max(hz->GetXaxis()->GetBinLowEdge(1), globalFitLo[it]);
    double xhi = std::min(hz->GetXaxis()->GetBinUpEdge(hz->GetNbinsX()), globalFitHi[it]);
    TF1 *f = makeDSCB("dscb_global_" + TNAME[it], hz, xlo, xhi);
    hz->Fit(f, "RQ");
    f->SetRange(hz->GetXaxis()->GetXmin(), hz->GetXaxis()->GetXmax());

    double mu      = f->GetParameter(1);
    double sigma   = std::abs(f->GetParameter(2));
    double chi2    = f->GetChisquare();
    int    ndf     = f->GetNDF();
    double chi2ndf = (ndf > 0) ? chi2 / ndf : -1.0;

    std::string cname = "cGlobal_" + varName + "_" + TNAME[it];
    TCanvas c(cname.c_str(), "", 1100, 1000);
    applyPadMargins(c);
    styleReco(hz, it);
    double ymax = hz->GetMaximum();
    if (ymax <= 0) ymax = 1.0;
    hz->SetMaximum(ymax * 1.5);
    hz->SetMinimum(0);
    hz->GetXaxis()->SetTitle(("(" + axisLabel + "_{" + TNAME[it] + "} - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}").c_str());
    hz->GetYaxis()->SetTitle("Number of events");
    hz->GetXaxis()->SetTitleOffset(1.4);

    hz->Draw("axis");

    TBox *fitBox = new TBox(xlo, 0.0, xhi, ymax * 1.5);
    fitBox->SetFillColorAlpha(kYellow, 0.15);
    fitBox->SetFillStyle(1001);
    fitBox->SetLineWidth(0);
    fitBox->Draw("same");

    TLine *lineLo = new TLine(xlo, 0.0, xlo, ymax * 1.5);
    lineLo->SetLineColor(kOrange - 2);
    lineLo->SetLineStyle(2);
    lineLo->SetLineWidth(2);
    lineLo->Draw();

    TLine *lineHi = new TLine(xhi, 0.0, xhi, ymax * 1.5);
    lineHi->SetLineColor(kOrange - 2);
    lineHi->SetLineStyle(2);
    lineHi->SetLineWidth(2);
    lineHi->Draw();

    hz->Draw("hist same");
    f->Draw("same");

    h->GetXaxis()->SetRangeUser(xlo, xhi);
    double rmsFit = h->GetRMS();
    h->GetXaxis()->SetRange();

    TPaveText *pt = new TPaveText(0.18, 0.65, 0.48, 0.88, "NDC");
    pt->SetFillColor(kWhite);
    pt->SetFillStyle(1001);
    pt->SetBorderSize(1);
    pt->SetTextAlign(12);
    pt->SetTextSize(0.022);
    pt->AddText(Form("Mean = %.5f", h->GetMean()));
    pt->AddText(Form("RMS = %.5f", h->GetRMS()));
    pt->AddText(Form("RMS_{fit range} = %.5f", rmsFit));
    pt->AddText(Form("#mu_{fit} = %.5f", mu));
    pt->AddText(Form("#sigma_{fit} = %.5f", sigma));
    if (ndf > 0)
      pt->AddText(Form("#chi^{2}/ndf = %.2f / %d = %.2f", chi2, ndf, chi2ndf));
    else
      pt->AddText("#chi^{2}/ndf = n/a");
    pt->Draw();

    TLegend leg(0.50, 0.74, 0.94, 0.88);
    leg.SetTextSize(0.026);
    std::string lab = TNAME[it] + ": Global " + axisLabel + "_{truth} " + units;
    leg.AddEntry(hz, lab.c_str(), "l");
    leg.AddEntry(f, "DSCB fit", "l");
    leg.AddEntry(fitBox, "Fit range", "f");
    leg.Draw();

    std::string fname = outdir + "/relres_global_" + TNAME[it] + ".png";
    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs(fname.c_str());
    delete f;
    delete hz;
  }
}

// Overload of drawGlobalRelRes specifying custom global fit ranges
static void drawGlobalRelRes(const TagPlots &p, const std::string &varName, const std::string &axisLabel, double thresholdFrac, int sliceNBins, const std::array<double, NTAGGERS> &fitLo, const std::array<double, NTAGGERS> &fitHi, const std::string &units, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel, const std::array<double, NTAGGERS> &globalFitLo, const std::array<double, NTAGGERS> &globalFitHi) {
  std::array<int, NTAGGERS> globalNBins = {sliceNBins, sliceNBins};
  drawGlobalRelRes(p, varName, axisLabel, thresholdFrac, globalNBins, fitLo, fitHi, units, outdir, logo, infile, hdrLabel, globalFitLo, globalFitHi);
}

// Overload of drawGlobalRelRes using default fit ranges
static void drawGlobalRelRes(const TagPlots &p, const std::string &varName, const std::string &axisLabel, double thresholdFrac, int sliceNBins, const std::array<double, NTAGGERS> &fitLo, const std::array<double, NTAGGERS> &fitHi, const std::string &units, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel) {
  std::array<int, NTAGGERS> globalNBins = {sliceNBins, sliceNBins};
  drawGlobalRelRes(p, varName, axisLabel, thresholdFrac, globalNBins, fitLo, fitHi, units, outdir, logo, infile, hdrLabel, fitLo, fitHi);
}

// ------------------------------------------------------------------------------
// Summary Graphs: Resolution and Bias vs Truth Observable (Per-Tagger)
// ------------------------------------------------------------------------------

// Draw summary graphs of Mean +/- RMS vs Truth variable for each individual tagger
static void drawMeanRmsVsTruth(const TagPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, double graphXmin, double graphXmax, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel, const std::string &units = "") {
  gSystem->mkdir((outdir + "/RMS_MEAN").c_str(), kTRUE);
  double yMax = 0;
  for (int it = 0; it < NTAGGERS; ++it) {
    TGraphErrors *g = p.gRelVsTruth[it];
    if (!g || g->GetN() <= 0) continue;
    for (int ip = 0; ip < g->GetN(); ++ip) {
      double x, y;
      g->GetPoint(ip, x, y);
      yMax = std::max(yMax, std::abs(y) + g->GetErrorY(ip));
    }
  }
  if (yMax <= 0) yMax = 1.0;
  yMax *= 1.5;

  for (int it = 0; it < NTAGGERS; ++it) {
    TGraphErrors *g = p.gRelVsTruth[it];
    if (!g || g->GetN() <= 0) continue;

    TCanvas c(("cRelVsTruth_" + varName + "_" + TNAME[it]).c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();

    const std::string tLbl   = axisLabel + "_{truth} " + units;
    const std::string relLbl = "(" + axisLabel + "_{" + TNAME[it] + "} - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}";

    TH1D frame(("frame_" + varName + "_" + TNAME[it]).c_str(), (";" + tLbl + ";" + relLbl).c_str(), p.N_FINE, p.edges_fine.data());
    frame.SetMinimum(-yMax);
    frame.SetMaximum(+yMax);
    frame.GetXaxis()->SetRangeUser(graphXmin, graphXmax);
    frame.GetXaxis()->SetTitleOffset(1.4);
    frame.Draw("axis");

    TLine line(graphXmin, 0.0, graphXmax, 0.0);
    line.SetLineStyle(2);
    line.SetLineColor(kBlack);
    line.SetLineWidth(2);
    line.Draw();

    g->Draw("P same");

    TLegend leg(0.40, 0.79, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(g, ("Reconstructed (" + TNAME[it] + ")  mean, err = RMS").c_str(), "pl");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/RMS_MEAN/relres_meanRMS_" + TNAME[it] + ".png").c_str());
  }
}

// Draw summary graphs of DSCB mu +/- sigma vs Truth variable for each individual tagger
static void drawFitVsTruth(const TagPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, double graphXmin, double graphXmax, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel, const std::string &units = "") {
  gSystem->mkdir((outdir + "/Sigma_mu_DSCB").c_str(), kTRUE);
  for (int it = 0; it < NTAGGERS; ++it) {
    TGraphErrors *g = p.gRelVsTruth_fit[it];
    if (!g || g->GetN() <= 0) continue;

    double yMax = 0;
    for (int ip = 0; ip < g->GetN(); ++ip) {
      double x, y;
      g->GetPoint(ip, x, y);
      yMax = std::max(yMax, std::abs(y) + g->GetErrorY(ip));
    }
    if (yMax <= 0) yMax = 1.0;
    yMax *= 1.2;

    TCanvas c(("cFitVsTruth_" + varName + "_" + TNAME[it]).c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();

    const std::string tLbl   = axisLabel + "_{truth} " + units;
    const std::string relLbl = "(" + axisLabel + "_{" + TNAME[it] + "} - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}";

    TH1D frame(("frameFit_" + varName + "_" + TNAME[it]).c_str(), (";" + tLbl + ";" + relLbl).c_str(), p.N_FINE, p.edges_fine.data());
    frame.SetMinimum(-yMax);
    frame.SetMaximum(+yMax);
    frame.GetXaxis()->SetRangeUser(graphXmin, graphXmax);
    frame.GetXaxis()->SetTitleOffset(1.4);
    frame.Draw("axis");

    TLine line(graphXmin, 0.0, graphXmax, 0.0);
    line.SetLineStyle(2);
    line.SetLineColor(kBlack);
    line.SetLineWidth(2);
    line.Draw();

    g->Draw("P same");

    TLegend leg(0.50, 0.79, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(g, ("Reconstructed (" + TNAME[it] + ")  #mu_{DSCB}, err = #sigma_{DSCB}").c_str(), "pl");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/Sigma_mu_DSCB/relres_fitDSCB_" + TNAME[it] + ".png").c_str());
  }
}

// ------------------------------------------------------------------------------
// Plotting Functions: 1D YAML-Binned Distributions
// ------------------------------------------------------------------------------

// Draw 1D Truth distribution on the user-defined YAML union binning
static void drawTruthBinned(const TagPlots &p, const std::string &varName, double rangeMin, double rangeMax, bool logScaleX, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_truth_yaml").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();

  TH1D frame(("frame_" + varName + "_truth_binned").c_str(), p.hTruth_yaml->GetTitle(), p.N_FINE, p.edges_fine.data());
  frame.GetXaxis()->SetRangeUser(rangeMin, rangeMax);
  frame.GetXaxis()->SetTitleOffset(1.4);

  styleTruth(p.hTruth_yaml);
  double ymax = p.hTruth_yaml->GetMaximum();
  frame.SetMaximum(ymax * 10.0);
  frame.SetMinimum(1.0);
  frame.Draw("axis");

  // Vertical line at the rightmost bin boundary
  int nb = p.hTruth_yaml->GetNbinsX();
  TLine lastBinLine;
  double content = p.hTruth_yaml->GetBinContent(nb);
  if (content > 1.0) {
    double edge = p.hTruth_yaml->GetXaxis()->GetBinUpEdge(nb);
    lastBinLine = TLine(edge, 1.0, edge, content);
    lastBinLine.SetLineColor(kBlack);
    lastBinLine.SetLineWidth(3);
    lastBinLine.Draw();
  }
  p.hTruth_yaml->Draw("hist same");

  TLegend leg(0.70, 0.80, 0.93, 0.88);
  leg.SetTextSize(0.025);
  leg.AddEntry(p.hTruth_yaml, "Truth", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_truth_binned.png").c_str());
}

// Draw 1D Reconstructed distributions for each tagger on the YAML binning
static void drawRecoBinned(const TagPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, bool showCombined, double rangeMin, double rangeMax, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_reco2_yaml").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();

  TH1D frame(("frame_" + varName + "_reco_binned").c_str(), (";" + axisLabel + "_{Reco};Number of events").c_str(), p.N_FINE, p.edges_fine.data());
  frame.GetXaxis()->SetRangeUser(rangeMin, rangeMax);
  frame.GetXaxis()->SetTitleOffset(1.4);

  bool both_active = is_tagger_active(p, RP) && is_tagger_active(p, B0);
  double ymax = 0;
  for (int it = 0; it < NTAGGERS; ++it) {
    styleReco(p.hReco_yaml[it], it);
    if (is_tagger_active(p, it) && p.hReco_yaml[it]->GetMaximum() > ymax) ymax = p.hReco_yaml[it]->GetMaximum();
  }
  if (showCombined && both_active && p.hReco_yaml_comb) {
    p.hReco_yaml_comb->SetLineColor(kGreen + 2);
    p.hReco_yaml_comb->SetLineWidth(2);
    if (p.hReco_yaml_comb->GetMaximum() > ymax) ymax = p.hReco_yaml_comb->GetMaximum();
  }

  frame.SetMaximum(ymax * 10);
  frame.SetMinimum(1.0);
  frame.Draw("axis");

  // Vertical boundary lines at the last bin
  std::array<TLine, NTAGGERS> lastBinLine;
  for (int it = 0; it < NTAGGERS; ++it) {
    if (!is_tagger_active(p, it)) continue;
    int nb = p.hReco_yaml[it]->GetNbinsX();
    double content = p.hReco_yaml[it]->GetBinContent(nb);
    if (content > 1.0) {
      double edge = p.hReco_yaml[it]->GetXaxis()->GetBinUpEdge(nb);
      lastBinLine[it] = TLine(edge, 1.0, edge, content);
      lastBinLine[it].SetLineColor(TCOLOR[it]);
      lastBinLine[it].SetLineWidth(2);
      lastBinLine[it].Draw();
    }
    p.hReco_yaml[it]->Draw("hist same");
  }

  TLine lastBinLine_comb;
  if (showCombined && both_active && p.hReco_yaml_comb) {
    int nb = p.hReco_yaml_comb->GetNbinsX();
    double content = p.hReco_yaml_comb->GetBinContent(nb);
    if (content > 1.0) {
      double edge = p.hReco_yaml_comb->GetXaxis()->GetBinUpEdge(nb);
      lastBinLine_comb = TLine(edge, 1.0, edge, content);
      lastBinLine_comb.SetLineColor(kGreen + 2);
      lastBinLine_comb.SetLineWidth(2);
      lastBinLine_comb.Draw();
    }
    p.hReco_yaml_comb->Draw("hist same");
  }

  TLegend leg(0.60, 0.78, 0.93, 0.88);
  leg.SetTextSize(0.025);
  for (int it = 0; it < NTAGGERS; ++it) {
    if (is_tagger_active(p, it)) {
      leg.AddEntry(p.hReco_yaml[it], ("Reconstructed (" + TNAME[it] + ")").c_str(), "l");
    }
  }
  if (showCombined && both_active && p.hReco_yaml_comb)
    leg.AddEntry(p.hReco_yaml_comb, "RP + B0", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_reco_binned.png").c_str());
}

// Draw comparison overlay of Truth and all Reconstructed taggers on the YAML binning
static void drawTruthAndRecoBinned( const TagPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, bool showCombined, double rangeMin, double rangeMax, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_all_yaml").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();

  TH1D frame(("frame_" + varName + "_all_binned").c_str(), (";" + axisLabel + ";Number of events").c_str(), p.N_FINE, p.edges_fine.data());
  frame.GetXaxis()->SetRangeUser(rangeMin, rangeMax);
  frame.GetXaxis()->SetTitleOffset(1.4);

  styleTruth(p.hTruth_yaml);
  double ymax = p.hTruth_yaml->GetMaximum();
  bool both_active = is_tagger_active(p, RP) && is_tagger_active(p, B0);
  for (int it = 0; it < NTAGGERS; ++it) {
    styleReco(p.hReco_yaml[it], it);
    if (is_tagger_active(p, it) && p.hReco_yaml[it]->GetMaximum() > ymax) ymax = p.hReco_yaml[it]->GetMaximum();
  }
  if (showCombined && both_active && p.hReco_yaml_comb) {
    p.hReco_yaml_comb->SetLineColor(kGreen + 2);
    p.hReco_yaml_comb->SetLineWidth(2);
    if (p.hReco_yaml_comb->GetMaximum() > ymax) ymax = p.hReco_yaml_comb->GetMaximum();
  }

  frame.SetMaximum(ymax * 15.0);
  frame.SetMinimum(1.0);
  frame.Draw("axis");

  // Vertical boundary line for truth
  TLine lastBinLine_truth;
  int nb_truth = p.hTruth_yaml->GetNbinsX();
  double content_truth = p.hTruth_yaml->GetBinContent(nb_truth);
  if (content_truth > 1.0) {
    double edge = p.hTruth_yaml->GetXaxis()->GetBinUpEdge(nb_truth);
    lastBinLine_truth = TLine(edge, 1.0, edge, content_truth);
    lastBinLine_truth.SetLineColor(kBlack);
    lastBinLine_truth.SetLineWidth(3);
    lastBinLine_truth.Draw();
  }
  p.hTruth_yaml->Draw("hist same");

  // Vertical boundary lines for reco taggers
  std::array<TLine, NTAGGERS> lastBinLine_reco;
  for (int it = 0; it < NTAGGERS; ++it) {
    if (!is_tagger_active(p, it)) continue;
    int nb = p.hReco_yaml[it]->GetNbinsX();
    double content = p.hReco_yaml[it]->GetBinContent(nb);
    if (content > 1.0) {
      double edge = p.hReco_yaml[it]->GetXaxis()->GetBinUpEdge(nb);
      lastBinLine_reco[it] = TLine(edge, 1.0, edge, content);
      lastBinLine_reco[it].SetLineColor(TCOLOR[it]);
      lastBinLine_reco[it].SetLineWidth(2);
      lastBinLine_reco[it].Draw();
    }
    p.hReco_yaml[it]->Draw("hist same");
  }

  TLine lastBinLine_comb;
  if (showCombined && both_active && p.hReco_yaml_comb) {
    int nb = p.hReco_yaml_comb->GetNbinsX();
    double content = p.hReco_yaml_comb->GetBinContent(nb);
    if (content > 1.0) {
      double edge = p.hReco_yaml_comb->GetXaxis()->GetBinUpEdge(nb);
      lastBinLine_comb = TLine(edge, 1.0, edge, content);
      lastBinLine_comb.SetLineColor(kGreen + 2);
      lastBinLine_comb.SetLineWidth(2);
      lastBinLine_comb.Draw();
    }
    p.hReco_yaml_comb->Draw("hist same");
  }

  TLegend leg(0.60, 0.78, 0.93, 0.88);
  leg.SetTextSize(0.023);
  leg.AddEntry(p.hTruth_yaml, "Truth", "l");
  for (int it = 0; it < NTAGGERS; ++it) {
    if (is_tagger_active(p, it)) {
      leg.AddEntry(p.hReco_yaml[it], ("Reconstructed (" + TNAME[it] + ")").c_str(), "l");
    }
  }
  if (showCombined && both_active && p.hReco_yaml_comb) leg.AddEntry(p.hReco_yaml_comb, "RP + B0", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_truth_and_reco_binned.png").c_str());
}

// ------------------------------------------------------------------------------
// Summary Comparison Graphs: Overlaying Both Taggers (RP and B0)
// ------------------------------------------------------------------------------

// Draw summary graphs overlaying Mean +/- RMS vs Truth for both Roman Pots and B0
static void drawMeanRmsBoth(const TagPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, double graphXmin, double graphXmax, double b0Shift, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel, const std::string &units = "") {
  int active_count = 0;
  for (int it = 0; it < NTAGGERS; ++it) {
    if (is_tagger_active(p, it)) active_count++;
  }
  if (active_count < 2) return;

  gSystem->mkdir((outdir + "/RMS_MEAN").c_str(), kTRUE);
  double yMax = 0;
  for (int it = 0; it < NTAGGERS; ++it) {
    TGraphErrors *g = p.gRelVsTruth[it];
    if (!g) continue;
    for (int ip = 0; ip < g->GetN(); ++ip) {
      double x, y;
      g->GetPoint(ip, x, y);
      yMax = std::max(yMax, std::abs(y) + g->GetErrorY(ip));
    }
  }
  if (yMax <= 0) yMax = 1.0;
  yMax *= 1.5;

  TCanvas c(("cRelVsTruth_" + varName + "_both").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();

  const std::string relLbl = "(" + axisLabel + "_{reco} - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}";

  TH1D frame(("frame_" + varName + "_both").c_str(), (";" + axisLabel + "_{truth} " + units + ";" + relLbl).c_str(), p.N_FINE, p.edges_fine.data());
  frame.SetMinimum(-yMax);
  frame.SetMaximum(+yMax);
  frame.GetXaxis()->SetRangeUser(graphXmin, graphXmax);
  frame.GetXaxis()->SetTitleOffset(1.4);
  frame.Draw("axis");

  TLine line(graphXmin, 0.0, graphXmax, 0.0);
  line.SetLineStyle(2);
  line.SetLineColor(kBlack);
  line.SetLineWidth(2);
  line.Draw();

  TLegend leg(0.40, 0.79, 0.93, 0.88);
  leg.SetTextSize(0.025);
  std::vector<TGraphErrors *> graphs_to_delete;
  for (int it = 0; it < NTAGGERS; ++it) {
    TGraphErrors *g = p.gRelVsTruth[it];
    if (!g || g->GetN() <= 0) continue;
    TGraphErrors *gDraw = (TGraphErrors *)g->Clone();
    // Apply slight horizontal multiplier to B0 points to avoid marker overlap
    if (it == B0) {
      for (int ip = 0; ip < gDraw->GetN(); ++ip) {
        double x, y;
        gDraw->GetPoint(ip, x, y);
        gDraw->SetPoint(ip, x * b0Shift, y);
      }
    }
    gDraw->Draw("P same");
    leg.AddEntry(gDraw, ("Reconstructed (" + TNAME[it] + ")  mean, err = RMS").c_str(), "pl");
    graphs_to_delete.push_back(gDraw);
  }
  leg.Draw();

  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/RMS_MEAN/relres_meanRMS_both.png").c_str());

  for (auto gDraw : graphs_to_delete)
    delete gDraw;
}

// Draw summary graphs overlaying DSCB fitted mu +/- sigma vs Truth for both Roman Pots and B0
static void drawFitBoth(const TagPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, double graphXmin, double graphXmax, double b0Shift, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel, const std::string &units = "") {
  int active_count = 0;
  for (int it = 0; it < NTAGGERS; ++it) {
    if (is_tagger_active(p, it)) active_count++;
  }
  if (active_count < 2) return;

  gSystem->mkdir((outdir + "/Sigma_mu_DSCB").c_str(), kTRUE);
  double yMax = 0;
  for (int it = 0; it < NTAGGERS; ++it) {
    TGraphErrors *g = p.gRelVsTruth_fit[it];
    if (!g) continue;
    for (int ip = 0; ip < g->GetN(); ++ip) {
      double x, y;
      g->GetPoint(ip, x, y);
      yMax = std::max(yMax, std::abs(y) + g->GetErrorY(ip));
    }
  }
  if (yMax <= 0) yMax = 1.0;
  yMax *= 1.2;

  TCanvas c(("cFitVsTruth_" + varName + "_both").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();

  const std::string relLbl = "(" + axisLabel + "_{reco} - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}";

  TH1D frame(("frameFit_" + varName + "_both").c_str(), (";" + axisLabel + "_{truth} " + units + ";" + relLbl).c_str(), p.N_FINE, p.edges_fine.data());
  frame.SetMinimum(-yMax);
  frame.SetMaximum(+yMax);
  frame.GetXaxis()->SetRangeUser(graphXmin, graphXmax);
  frame.GetXaxis()->SetTitleOffset(1.4);
  frame.Draw("axis");

  TLine line(graphXmin, 0.0, graphXmax, 0.0);
  line.SetLineStyle(2);
  line.SetLineColor(kBlack);
  line.SetLineWidth(2);
  line.Draw();

  TLegend leg(0.50, 0.79, 0.93, 0.88);
  leg.SetTextSize(0.025);
  std::vector<TGraphErrors *> graphs_to_delete;
  for (int it = 0; it < NTAGGERS; ++it) {
    TGraphErrors *g = p.gRelVsTruth_fit[it];
    if (!g || g->GetN() <= 0) continue;
    TGraphErrors *gDraw = (TGraphErrors *)g->Clone();
    // Apply slight horizontal multiplier to B0 points to avoid marker overlap
    if (it == B0) {
      for (int ip = 0; ip < gDraw->GetN(); ++ip) {
        double x, y;
        gDraw->GetPoint(ip, x, y);
        gDraw->SetPoint(ip, x * b0Shift, y);
      }
    }
    gDraw->Draw("P same");
    leg.AddEntry(gDraw, ("Reconstructed (" + TNAME[it] + ")  #mu_{DSCB}, err = #sigma_{DSCB}").c_str(), "pl");
    graphs_to_delete.push_back(gDraw);
  }
  leg.Draw();

  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/Sigma_mu_DSCB/relres_fitDSCB_both.png").c_str());

  for (auto gDraw : graphs_to_delete)
    delete gDraw;
}

// ------------------------------------------------------------------------------
// Detector Resolution vs Bin Width Criteria (Divide(2,1) or Unified Canvas)
// ------------------------------------------------------------------------------

// Draw categorical chart displaying bin index on the horizontal axis and comparing
// bin width with resolution RMS for both taggers, with event yields (N_events) per bin.
// Supports either a 2-panel divided canvas (divideCanvas = true) or a unified wide canvas.
static void drawBinWidthVsResolutionBins( const TagPlots &p, const std::string &varName, const std::string &axisLabel, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel, bool divideCanvas = true) {
  const int ny = (int)p.edges_union.size() - 1;

  // Compute RMS-based data per tagger using union bins
  std::array<std::vector<double>, NTAGGERS> rms_abs;
  std::array<std::vector<double>, NTAGGERS> rms_rel;
  std::array<std::vector<double>, NTAGGERS> ratios;
  for (int it = 0; it < NTAGGERS; ++it) {
    rms_abs[it].assign(ny, -1.0);
    rms_rel[it].assign(ny, -1.0);
    ratios[it].assign(ny, -1.0);
  }

  for (int it = 0; it < NTAGGERS; ++it) {
    TGraphErrors *g = p.gRelVsTruth[it]; // Empirical mean/RMS graph
    if (!g) continue;

    for (int ib = 0; ib < ny; ++ib) {
      double xcen      = 0.5 * (p.edges_union[ib] + p.edges_union[ib + 1]);
      double width     = p.edges_union[ib + 1] - p.edges_union[ib];
      double rms       = -1.0;
      double best_dist = 1e30;
      int    best_ip   = -1;
      for (int ip = 0; ip < g->GetN(); ++ip) {
        double gx = 0, gy = 0;
        g->GetPoint(ip, gx, gy);
        double dist = std::abs(gx - xcen);
        if (dist < best_dist) {
          best_dist = dist;
          best_ip   = ip;
        }
      }
      if (best_ip >= 0) {
        double gx = 0, gy = 0;
        g->GetPoint(best_ip, gx, gy);
        double ex = g->GetErrorX(best_ip);
        if (xcen >= gx - ex - 1e-9 && xcen <= gx + ex + 1e-9) {
          rms = g->GetErrorY(best_ip);
        }
      }
      if (rms > 0) {
        rms_abs[it][ib] = rms * xcen;
        rms_rel[it][ib] = rms;
        ratios[it][ib]  = width / rms_abs[it][ib]; // Bin width in units of resolution RMS
      }
    }
  }

  // Count active taggers
  std::vector<int> active_taggers;
  for (int it = 0; it < NTAGGERS; ++it) {
    if (is_tagger_active(p, it)) {
      active_taggers.push_back(it);
    }
  }
  if (active_taggers.empty()) return;

  if (divideCanvas) {
    // Divided canvas layout: one sub-pad per active tagger (RP on left, B0 on right)
    bool do_divide = (active_taggers.size() == 2);
    int width_canvas = do_divide ? 2400 : 1200;
    TCanvas c(("cBinResBins_" + varName + "_both").c_str(), "", width_canvas, 600);
    if (do_divide) {
      c.Divide(2, 1);
    }

    for (size_t idx = 0; idx < active_taggers.size(); ++idx) {
      int it = active_taggers[idx];
      const std::string tagger_name = TNAME[it];

      if (do_divide) {
        c.cd(idx + 1);
      } else {
        c.cd();
      }
      gPad->SetBottomMargin(0.22);
      gPad->SetLeftMargin(0.06);
      gPad->SetRightMargin(0.08);
      gPad->SetTopMargin(0.14);

      double ymax = 3.0;

      TH1D *frame = new TH1D(
          Form("frameBinResBins_%s_%s", varName.c_str(), tagger_name.c_str()),
          ";;", ny, 0.0, (double)ny);
      frame->SetMinimum(0.0);
      frame->SetMaximum(ymax);

      // Label each categorical bin with its numeric interval [x_lo, x_hi]
      for (int ib = 0; ib < ny; ++ib) {
        frame->GetXaxis()->SetBinLabel(ib + 1, Form("[%g, %g]", p.edges_union[ib], p.edges_union[ib + 1]));
      }
      frame->GetXaxis()->SetTitleOffset(1.4);
      frame->GetXaxis()->SetTitleSize(0.055);
      frame->GetXaxis()->SetLabelSize(0.052);
      frame->GetYaxis()->SetLabelSize(0);
      frame->GetYaxis()->SetTickLength(0);
      frame->Draw("axis");

      // Grid line separators
      for (int ib = 0; ib <= ny; ++ib) {
        TLine *l = new TLine((double)ib, 0.0, (double)ib, ymax);
        l->SetLineStyle(3);
        l->SetLineColor(kGray + 1);
        l->Draw();
      }

      for (int ib = 0; ib < ny; ++ib) {
        double xcen = (double)ib + 0.5;

        double r_abs = rms_abs[it][ib];
        if (r_abs <= 0.0) continue;

        // Layout constants for RMS band
        double yrms_cen = 1.0;
        double yrms_lo  = 0.85;
        double yrms_hi  = 1.15;

        // Draw shaded box with width proportional to (r_abs / bin_width)
        double bin_width_phys = p.edges_union[ib + 1] - p.edges_union[ib];
        double rms_plot_width = r_abs / bin_width_phys;
        double xlo_rms = xcen - 0.5 * rms_plot_width;
        double xhi_rms = xcen + 0.5 * rms_plot_width;

        TBox *box_rms = new TBox(xlo_rms, yrms_lo, xhi_rms, yrms_hi);
        box_rms->SetFillColor(TCOLOR[it]);
        box_rms->SetFillStyle(it == RP ? 3004 : 3005);
        box_rms->SetLineColor(TCOLOR[it]);
        box_rms->SetLineWidth(1);
        box_rms->Draw();

        // Horizontal line along the center of the RMS band
        TLine *l_rms = new TLine(xlo_rms, yrms_cen, xhi_rms, yrms_cen);
        l_rms->SetLineColor(TCOLOR[it]);
        l_rms->SetLineWidth(2);
        l_rms->Draw();

        // End-cap tick marks
        TLine *l_rms_tick1 = new TLine(xlo_rms, yrms_lo, xlo_rms, yrms_hi);
        l_rms_tick1->SetLineColor(TCOLOR[it]);
        l_rms_tick1->SetLineWidth(2);
        l_rms_tick1->Draw();

        TLine *l_rms_tick2 = new TLine(xhi_rms, yrms_lo, xhi_rms, yrms_hi);
        l_rms_tick2->SetLineColor(TCOLOR[it]);
        l_rms_tick2->SetLineWidth(2);
        l_rms_tick2->Draw();

        // RMS label and numeric value
        TLatex *tRmsLbl = new TLatex(xcen, 0.52, "RMS =");
        tRmsLbl->SetTextSize(0.032);
        tRmsLbl->SetTextAlign(22);
        tRmsLbl->Draw();

        TLatex *tRmsVal = new TLatex(xcen, 0.38, Form("%.4f", rms_rel[it][ib]));
        tRmsVal->SetTextSize(0.032);
        tRmsVal->SetTextAlign(22);
        tRmsVal->Draw();

        // Number of events in this bin
        double nEvents = 0.0;
        const int ny_tag = (int)p.edges_yaml[it].size() - 1;
        for (int jb = 0; jb < ny_tag; ++jb) {
          double t_lo = p.edges_yaml[it][jb];
          double t_hi = p.edges_yaml[it][jb + 1];
          double xcen_phys = 0.5 * (p.edges_union[ib] + p.edges_union[ib + 1]);
          if (xcen_phys >= t_lo - 1e-9 && xcen_phys <= t_hi + 1e-9) {
            if (p.hSlices[it][jb])
              nEvents = p.hSlices[it][jb]->GetEntries();
            break;
          }
        }
        TLatex *NEventsLbl = new TLatex(xcen, 2.1, Form("N_{Events} ="));
        NEventsLbl->SetTextSize(0.032);
        NEventsLbl->SetTextAlign(22);
        NEventsLbl->SetTextColor(kBlack);
        NEventsLbl->Draw();

        TLatex *tEvt = new TLatex(xcen, 1.95, Form("%.0f", nEvents));
        tEvt->SetTextSize(0.032);
        tEvt->SetTextAlign(22);
        tEvt->Draw();

        // Bin width / RMS ratio label
        TLatex *tRatio = new TLatex(xcen, 2.45, Form("%.0f RMS", ratios[it][ib]));
        tRatio->SetTextSize(0.032);
        tRatio->SetTextAlign(22);
        tRatio->Draw();
      }

      TLegend *leg = new TLegend(0.35, 0.78, 0.65, 0.88);
      leg->SetTextSize(0.045);
      leg->AddEntry(p.gRelVsTruth_fit[it], Form("%s (%s)", tagger_name == "RP" ? "Roman Pots (RP)" : "B0 Tracker", axisLabel.c_str()), "p");
      leg->Draw();
    }

    if (do_divide) {
      c.SetLeftMargin(0.06);
      c.SetRightMargin(0.08);
      DrawHeader(&c, logo, infile, hdrLabel);
    } else {
      applyPadMargins(c);
      c.SetBottomMargin(0.22);
      c.SetLeftMargin(0.06);
      c.SetRightMargin(0.08);
      c.SetTopMargin(0.14);
      DrawHeader(&c, logo, infile, hdrLabel);
    }
    c.SaveAs((outdir + "/bin_width_vs_res_bins.png").c_str());
  } else {
    // Single wide canvas layout (both taggers overlaid in each bin column)
    int width_canvas = std::max(2400, ny * 400);
    TCanvas c(("cBinResBins_" + varName).c_str(), "", width_canvas, 1300);
    applyPadMargins(c);
    c.SetBottomMargin(0.22);
    c.SetLeftMargin(0.06);
    c.SetRightMargin(0.08);
    c.SetTopMargin(0.14);

    double ymax = 3.0;

    TH1D *frame = new TH1D(Form("frameBinResBins_%s", varName.c_str()), ";;", ny, 0.0, (double)ny);
    frame->SetMinimum(0.0);
    frame->SetMaximum(ymax);

    for (int ib = 0; ib < ny; ++ib) {
      frame->GetXaxis()->SetBinLabel( ib + 1, Form("[%g, %g]", p.edges_union[ib], p.edges_union[ib + 1]));
    }
    frame->GetXaxis()->SetTitleOffset(1.4);
    frame->GetXaxis()->SetTitleSize(0.055);
    frame->GetXaxis()->SetLabelSize(0.052);
    frame->GetYaxis()->SetLabelSize(0);
    frame->GetYaxis()->SetTickLength(0);
    frame->Draw("axis");

    for (int ib = 0; ib <= ny; ++ib) {
      TLine *l = new TLine((double)ib, 0.0, (double)ib, ymax);
      l->SetLineStyle(3);
      l->SetLineColor(kGray + 1);
      l->Draw();
    }

    for (int ib = 0; ib < ny; ++ib) {
      double xcen = (double)ib + 0.5;

      for (int it = 0; it < NTAGGERS; ++it) {
        double r_abs = rms_abs[it][ib];
        if (r_abs <= 0.0) continue;

        // Layout constants for RMS band
        double yrms_cen = 1.0;
        double yrms_lo  = 0.85;
        double yrms_hi  = 1.15;

        double bin_width_phys = p.edges_union[ib + 1] - p.edges_union[ib];
        double rms_plot_width = r_abs / bin_width_phys;
        double xlo_rms = xcen - 0.5 * rms_plot_width;
        double xhi_rms = xcen + 0.5 * rms_plot_width;

        TBox *box_rms = new TBox(xlo_rms, yrms_lo, xhi_rms, yrms_hi);
        box_rms->SetFillColor(TCOLOR[it]);
        box_rms->SetFillStyle(it == RP ? 3004 : 3005);
        box_rms->SetLineColor(TCOLOR[it]);
        box_rms->SetLineWidth(1);
        box_rms->Draw();

        TLine *l_rms = new TLine(xlo_rms, yrms_cen, xhi_rms, yrms_cen);
        l_rms->SetLineColor(TCOLOR[it]);
        l_rms->SetLineWidth(2);
        l_rms->Draw();

        TLine *l_rms_tick1 = new TLine(xlo_rms, yrms_lo, xlo_rms, yrms_hi);
        l_rms_tick1->SetLineColor(TCOLOR[it]);
        l_rms_tick1->SetLineWidth(2);
        l_rms_tick1->Draw();

        TLine *l_rms_tick2 = new TLine(xhi_rms, yrms_lo, xhi_rms, yrms_hi);
        l_rms_tick2->SetLineColor(TCOLOR[it]);
        l_rms_tick2->SetLineWidth(2);
        l_rms_tick2->Draw();

        // RMS label and numeric value
        TLatex *tRmsLbl = new TLatex(xcen, 0.52, "RMS =");
        tRmsLbl->SetTextSize(0.032);
        tRmsLbl->SetTextAlign(22);
        tRmsLbl->Draw();

        TLatex *tRmsVal = new TLatex(xcen, 0.38, Form("%.4f", rms_rel[it][ib]));
        tRmsVal->SetTextSize(0.032);
        tRmsVal->SetTextAlign(22);
        tRmsVal->Draw();

        // Event yield per bin
        double nEvents = 0.0;
        const int ny_tag = (int)p.edges_yaml[it].size() - 1;
        for (int jb = 0; jb < ny_tag; ++jb) {
          double t_lo = p.edges_yaml[it][jb];
          double t_hi = p.edges_yaml[it][jb + 1];
          double xcen_phys = 0.5 * (p.edges_union[ib] + p.edges_union[ib + 1]);
          if (xcen_phys >= t_lo - 1e-9 && xcen_phys <= t_hi + 1e-9) {
            if (p.hSlices[it][jb])
              nEvents = p.hSlices[it][jb]->GetEntries();
            break;
          }
        }

        TLatex *NEventsLbl = new TLatex(xcen, 2.0, Form("N_{Events} ="));
        NEventsLbl->SetTextSize(0.032);
        NEventsLbl->SetTextAlign(22);
        NEventsLbl->SetTextColor(kBlack);
        NEventsLbl->Draw();

        TLatex *tEvt = new TLatex(xcen, 1.8, Form("%.0f", nEvents));
        tEvt->SetTextSize(0.032);
        tEvt->SetTextAlign(22);
        tEvt->Draw();

        // Ratio label
        TLatex *tRatio = new TLatex(xcen, 2.45, Form("%.0f RMS", ratios[it][ib]));
        tRatio->SetTextSize(0.032);
        tRatio->SetTextAlign(22);
        tRatio->Draw();
      }
    }

    TLegend *leg = new TLegend(0.35, 0.78, 0.65, 0.88);
    leg->SetTextSize(0.045);
    if (is_tagger_active(p, RP) && p.gRelVsTruth_fit[RP]) leg->AddEntry(p.gRelVsTruth_fit[RP], Form("Roman Pots (RP) (%s)", axisLabel.c_str()), "p");
    if (is_tagger_active(p, B0) && p.gRelVsTruth_fit[B0]) leg->AddEntry(p.gRelVsTruth_fit[B0], Form("B0 Tracker (%s)", axisLabel.c_str()), "p");
    leg->Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/bin_width_vs_res_bins.png").c_str());
  }
}

} // namespace Tagged
