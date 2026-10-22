// ==============================================================================
// 4-Method DIS Kinematic Resolution and Performance Framework
//
// Description:
//   This header provides data structures, fitting algorithms (Double-Sided
//   Crystal Ball), histogram management, and publication-quality ROOT plotting
//   routines for evaluating the performance and resolution of DIS kinematic
//   reconstruction methods at the Electron-Ion Collider (EIC).
//
// Reconstruction Methods Supported:
//   1. Electron Method (EM): uses scattered electron energy and angle.
//   2. Double Angle (DA): uses electron and hadronic system polar angles.
//   3. Sigma Method: uses hadronic final state sum(E - pz) and electron angles.
//   4. eSigma Method: combines electron method Q^2 with Sigma method x.
//   (Also configurable via NMETHODS_CUSTOM for single-method or custom workflows).
//
// Key Capabilities:
//   - YAML-driven binning and resolution range configuration.
//   - Relative resolution computation: (reco - truth) / truth.
//   - Sliced resolution analysis across kinematic bins.
//   - Double-Sided Crystal Ball (DSCB) fitting for asymmetric core + power-law tails.
//   - Summary graphs of bias (mean / mu) and resolution (RMS / sigma) vs truth.
//   - Bin width vs resolution checks (evaluating migration & bin-purity criteria).
// ==============================================================================

#pragma once

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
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
#include "TMarker.h"
#include "TPaveText.h"
#include "TStyle.h"
#include "TSystem.h"

#include "PlotHeader.hpp"
#include <yaml-cpp/yaml.h>

// ------------------------------------------------------------------------------
// Global Constants and Reconstruction Method Definitions
// ------------------------------------------------------------------------------
static constexpr float BADVAL = -999.f; // Sentinel for invalid or missing data

#ifdef NMETHODS_CUSTOM
static constexpr int NMETHODS = NMETHODS_CUSTOM;
#else
static constexpr int NMETHODS = 4;
#endif

// Indices for the 4 standard DIS reconstruction methods
enum Method { EM = 0, DA = 1, Sigma = 2, ESigma = 3 };

#if defined(NMETHODS_CUSTOM) && NMETHODS_CUSTOM == 1
static const std::array<std::string, NMETHODS> MNAME  = {"EM"};
static const std::array<int, NMETHODS>         MCOLOR = {kRed + 1};
#else
static const std::array<std::string, NMETHODS> MNAME  = {"EM", "DA", "Sigma", "ESigma"};
static const std::array<int, NMETHODS>         MCOLOR = {kRed + 1, kBlue + 1, kGreen + 2, kOrange + 7};
#endif

// ------------------------------------------------------------------------------
// Basic Math and Validation Helpers
// ------------------------------------------------------------------------------

// Check if a float value is valid and not equal to the sentinel BADVAL
static bool good(float x) { return std::isfinite(x) && x != BADVAL; }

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
  for (int i = 0; i < (int)edges.size() - 1; ++i)
    if (x >= edges[i] && x < edges[i + 1]) return i;
  return -1;
}

// ------------------------------------------------------------------------------
// Double-Sided Crystal Ball (DSCB) Function
// ------------------------------------------------------------------------------
// The Double-Sided Crystal Ball distribution models an asymmetric core resolution
// peak (Gaussian) smoothly joined with power-law tails on both sides:
//   - Core (|t| <= alpha): Gaussian exp(-0.5 * t^2) where t = (x - mu) / sigma
//   - Left tail (t < -alphaL): power-law tail parameterized by alphaL and nL
//   - Right tail (t > alphaR): power-law tail parameterized by alphaR and nR
// Parameters:
//   p[0]: N (normalization)
//   p[1]: mu (peak position / mean)
//   p[2]: sigma (Gaussian core width / resolution)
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

// Factory function to instantiate a ROOT TF1 DSCB object initialized with sensible
// starting parameters and parameter bounds derived from the input histogram.
static TF1 *makeDSCB(const std::string &name, TH1D *h, double xlo, double xhi) {
  TF1 *f = new TF1(name.c_str(), dscb, xlo, xhi, 7);
  f->SetParNames("N", "#mu", "#sigma", "#alpha_{L}", "n_{L}", "#alpha_{R}", "n_{R}");
  const double mean0 = h->GetMean();
  const double rms0  = h->GetRMS();
  f->SetParameters(h->GetMaximum(), mean0, rms0, 1.0, 5.0, 1.0, 5.0);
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
// MySliceHist inherits from TH1D and stores each filled value in a std::vector.
// This allows dynamic re-binning and adaptive zooming into the peak region without
// losing raw unbinned resolution data.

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
// YAML Configuration Structures and Loader
// ------------------------------------------------------------------------------
// Range and number of bins for the relative resolution histograms

struct ResRange {
  double min   = -1.0;
  double max   =  1.0;
  int    nbins =  100;
};

// Complete binning configuration for an observable:
// truth bin edges and relative resolution ranges

struct BinningConfig {
  std::vector<double> edges;
  ResRange            res;
};

// Load binning edges and resolution plot settings from a YAML configuration file

static BinningConfig LoadConfig(const std::string &yamlFile, const std::string &varKey) {
  BinningConfig cfg;
  YAML::Node root = YAML::LoadFile(yamlFile);
  std::string binsKey = varKey + "_bins";
  if (!root[binsKey] || !root[binsKey].IsSequence()) {
    throw std::runtime_error("Missing " + binsKey + " in YAML");
  }

  for (auto n : root[binsKey]) {
    cfg.edges.push_back(n.as<double>());
  }

  if (cfg.edges.size() < 2) {
    throw std::runtime_error(binsKey + " must have at least 2 entries");
  }

  if (root["resolution_ranges"] && root["resolution_ranges"][varKey]) {
    auto rr = root["resolution_ranges"][varKey];
    if (rr["min"]) cfg.res.min = rr["min"].as<double>();
    if (rr["max"]) cfg.res.max = rr["max"].as<double>();
    if (rr["nbins"]) cfg.res.nbins = rr["nbins"].as<int>();
  }
  return cfg;
}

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

// Style Reconstructed distributions using predefined method colors

static void styleReco(TH1D *h, int i) {
  h->SetLineColor(MCOLOR[i]);
  h->SetLineWidth(2);
}

// Style TGraphErrors markers and lines according to reconstruction method

static void styleGraph(TGraphErrors *g, int i) {
  g->SetLineColor(MCOLOR[i]);
  g->SetMarkerColor(MCOLOR[i]);
  g->SetMarkerStyle(20 + i);
  g->SetMarkerSize(1.2);
  g->SetLineWidth(2);
}

// Adjust Y-axis maximum with headroom margin to prevent overlaps with legends/headers:
//   margin = 2.0  -> ymax = 2 * peak (comfortable headroom)
//   margin = 1.2  -> ymax = 1.2 * peak (tight fit)
// Also handles log-scale Y-axis limits automatically.

static void fixYmax(TCanvas &c, const std::vector<TH1D *> &hists, double margin = 2.0, double ymin_override = -1.0) {
  double maxval = 0.0;
  double minval = 1e9;
  for (TH1D *h : hists) {
    if (!h) continue;
    double hmax = h->GetBinContent(h->GetMaximumBin());
    if (hmax > maxval)
      maxval = hmax;
    for (int b = 1; b <= h->GetNbinsX(); ++b) {
      double val = h->GetBinContent(b);
      if (val > 0.0 && val < minval)
        minval = val;
    }
  }
  if (maxval <= 0.0)
    maxval = 1.0;
  if (minval >= maxval)
    minval = 10.0;

  double ymax = maxval * margin;
  double ymin;
  if (ymin_override > 0.0) {
    ymin = ymin_override;
  } else if (c.GetLogy()) {
    ymin = std::max(10.0, minval * 0.5);
  } else {
    ymin = 0.0;
  }

  bool first = true;
  for (TH1D *h : hists) {
    if (!h)
      continue;
    h->SetMaximum(ymax);
    if (c.GetLogy() || ymin_override > 0.0)
      h->SetMinimum(ymin);
    if (first) {
      h->Draw("hist");
      first = false;
    } else {
      h->Draw("hist same");
    }
  }
  c.Update();
}

// Draw the standard EPIC / simulation header watermark on the canvas

static void DrawHeader(TCanvas *c, const std::string &logo, const std::string &rootFile, const std::string &label) {
  if (!logo.empty())
    DrawEPICHeader(c, logo, rootFile, label);
}

// ------------------------------------------------------------------------------
// Adaptive Slice Zooming for Fit Window Optimization
// ------------------------------------------------------------------------------
// Dynamically creates a zoomed histogram around the peak of a relative resolution slice.
// Identifies the peak bin, determines lower and upper thresholds (rebin_threshold_frac * maxVal),
// and refills a new histogram hz with relres_slice_nbins bins centered on the core.

static TH1D *makeZoomedSlice(TH1D *h, int im, int ib, double rebin_threshold_frac, int relres_slice_nbins) {
  if (!h || h->GetEntries() <= 0)
    return nullptr;

  const int nb = h->GetNbinsX();
  int b0 = h->GetMaximumBin();
  if (b0 < 1 || h->GetBinContent(b0) <= 0) {
    b0 = h->GetXaxis()->FindBin(0.0);
  }
  if (b0 < 1)  b0 = 1;
  if (b0 > nb) b0 = nb;

  const double maxVal = h->GetBinContent(b0);
  if (maxVal <= 0) return nullptr;

  const double threshold = rebin_threshold_frac * maxVal;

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
  TH1D *hz = new TH1D(newname.c_str(), h->GetTitle(), relres_slice_nbins, xlo_new, xhi_new);
  hz->SetDirectory(nullptr);

  // If raw event values are recorded, refill hz from original values; otherwise resample bins
  MySliceHist *myh = dynamic_cast<MySliceHist *>(h);
  if (myh) {
    for (double val : myh->event_values) {
      hz->Fill(val);
    }
  } else {
    for (int bnew = 1; bnew <= relres_slice_nbins; ++bnew) {
      double xcen = hz->GetXaxis()->GetBinCenter(bnew);
      int bold = h->GetXaxis()->FindBin(xcen);
      if (bold >= 1 && bold <= nb) hz->SetBinContent(bnew, h->GetBinContent(bold));
    }
  }
  return hz;
}

// ------------------------------------------------------------------------------
// Container Structure for All Histograms and Summary Graphs
// ------------------------------------------------------------------------------

struct ResPlots {
  static constexpr int N_FINE = 200; // Number of bins for fine 1D distributions

  TH1D *hTruth_fine = nullptr;
  std::array<TH1D *, NMETHODS> hReco_fine{};

  TH1D *hTruth_yaml = nullptr;
  std::array<TH1D *, NMETHODS> hReco_yaml{};

  // Inclusive (global) relative resolution distributions
  std::array<TH1D *, NMETHODS> hRelDist{};

  // Slices of relative resolution per truth bin
  std::array<std::vector<TH1D *>, NMETHODS> hSlices{};

  // Summary graphs: mean +/- RMS vs truth variable
  std::array<TGraphErrors *, NMETHODS> gRelVsTruth{};

  // Summary graphs: DSCB mu +/- sigma vs truth variable
  std::array<TGraphErrors *, NMETHODS> gRelVsTruth_fit{};

  std::vector<double> edges_fine;
  std::vector<double> edges_yaml;
  std::vector<double> reledges;
};

// Initialize all histograms and graphs for a given kinematic observable
static ResPlots MakeResPlots(const BinningConfig &cfg, const std::string &varName, double plotMin, double plotMax, bool logScaleVar, int relresFineBins) {
  ResPlots p;

  // Build fine-binned axis edges (linear or logarithmic)
  p.edges_fine.resize(ResPlots::N_FINE + 1);
  if (logScaleVar) {
    const double r = TMath::Power(plotMax / plotMin, 1.0 / ResPlots::N_FINE);
    for (int i = 0; i <= ResPlots::N_FINE; ++i)
      p.edges_fine[i] = plotMin * TMath::Power(r, i);
  } else {
    const double dq = (plotMax - plotMin) / ResPlots::N_FINE;
    for (int i = 0; i <= ResPlots::N_FINE; ++i)
      p.edges_fine[i] = plotMin + i * dq;
  }
  p.edges_yaml = cfg.edges;

  // Build relative resolution bin edges
  const int nr = cfg.res.nbins;
  p.reledges.resize(nr + 1);
  const double dr = (cfg.res.max - cfg.res.min) / nr;
  for (int i = 0; i <= nr; ++i)
    p.reledges[i] = cfg.res.min + i * dr;

  const int ny = (int)p.edges_yaml.size() - 1;

  // 1D Fine-binned Truth distribution
  p.hTruth_fine = new TH1D((varName + "_truth_fine").c_str(), (";" + varName + "_{truth} ;Number of events").c_str(), ResPlots::N_FINE, p.edges_fine.data());
  p.hTruth_fine->Sumw2(false);

  // 1D Fine-binned Reconstructed distributions
  for (int i = 0; i < NMETHODS; ++i) {
    std::string nm = varName + "_" + MNAME[i] + "_fine";
    p.hReco_fine[i] = new TH1D(nm.c_str(), (";" + varName + "_{" + MNAME[i] + "} ;Number of events").c_str(), ResPlots::N_FINE, p.edges_fine.data());
    p.hReco_fine[i]->Sumw2(false);
  }

  // 1D YAML-binned Truth distribution
  p.hTruth_yaml = new TH1D((varName + "_truth_yaml").c_str(), (";" + varName + "_{truth} ;Number of events").c_str(), ny, p.edges_yaml.data());
  p.hTruth_yaml->Sumw2(false);

  // 1D YAML-binned Reconstructed distributions
  for (int i = 0; i < NMETHODS; ++i) {
    std::string nm = varName + "_" + MNAME[i] + "_yaml";
    p.hReco_yaml[i] = new TH1D(nm.c_str(), (";" + varName + "_{" + MNAME[i] + "} ;Number of events").c_str(), ny, p.edges_yaml.data());
    p.hReco_yaml[i]->Sumw2(false);
  }

  // Relative resolution global and slice histograms
  for (int i = 0; i < NMETHODS; ++i) {
    std::string tLbl   = varName + "_{truth}";
    std::string rLbl   = varName + "_{" + MNAME[i] + "}";
    std::string relLbl = "(" + rLbl + " - " + tLbl + ")/" + tLbl;

    p.hRelDist[i] = new MySliceHist((varName + "_relres_" + MNAME[i]).c_str(), (";" + relLbl + ";Number of events").c_str(), relresFineBins, cfg.res.min, cfg.res.max);
    p.hRelDist[i]->Sumw2(false);

    p.hSlices[i].reserve(ny);
    for (int ib = 0; ib < ny; ++ib) {
      std::string hname = varName + "_Slice_" + MNAME[i] + "_bin" + std::to_string(ib);
      TH1D *hs = new MySliceHist(hname.c_str(), (";" + relLbl + ";Number of events").c_str(), relresFineBins, cfg.res.min, cfg.res.max);
      hs->Sumw2(false);
      p.hSlices[i].push_back(hs);
    }

    // Graph: Mean +/- RMS
    p.gRelVsTruth[i] = new TGraphErrors();
    p.gRelVsTruth[i]->SetName((varName + "_Graph_" + MNAME[i]).c_str());
    p.gRelVsTruth[i]->SetTitle((";" + varName + "_{truth} ;" + relLbl).c_str());

    // Graph: DSCB mu +/- sigma
    p.gRelVsTruth_fit[i] = new TGraphErrors();
    p.gRelVsTruth_fit[i]->SetName((varName + "_Graph_fit_" + MNAME[i]).c_str());
    p.gRelVsTruth_fit[i]->SetTitle((";" + varName + "_{truth} ;" + relLbl).c_str());
  }
  return p;
}

// ------------------------------------------------------------------------------
// Graph Generation: Statistical (Mean / RMS) and DSCB Fit (mu / sigma)
// ------------------------------------------------------------------------------

// Populate summary graphs with empirical Mean and RMS for each truth bin
static void BuildGraphs(ResPlots &p) {
  const int ny = (int)p.edges_yaml.size() - 1;
  for (int i = 0; i < NMETHODS; ++i) {
    TGraphErrors *g = p.gRelVsTruth[i];
    g->Set(0);
    int ip = 0;
    for (int ib = 0; ib < ny; ++ib) {
      TH1D *hs = p.hSlices[i][ib];
      if (!hs || hs->GetEntries() <= 0)
        continue;
      double xcen = 0.5 * (p.edges_yaml[ib] + p.edges_yaml[ib + 1]);
      double ex   = 0.5 * (p.edges_yaml[ib + 1] - p.edges_yaml[ib]);
      g->SetPoint(ip, xcen, hs->GetMean());
      g->SetPointError(ip, ex, hs->GetRMS());
      ++ip;
    }
    styleGraph(g, i);
  }
}

// Fit each slice histogram with the DSCB function and build graphs of mu +/- sigma vs truth
static void BuildGraphsFit(ResPlots &p, double thresholdFrac, int minBins, const std::array<double, NMETHODS> &fitRangeLo, const std::array<double, NMETHODS> &fitRangeHi) {
  const int ny = (int)p.edges_yaml.size() - 1;
  for (int i = 0; i < NMETHODS; ++i) {
    TGraphErrors *g = p.gRelVsTruth_fit[i];
    g->Set(0);
    int ip = 0;
    for (int ib = 0; ib < ny; ++ib) {
      TH1D *hs = p.hSlices[i][ib];
      if (!hs || hs->GetEntries() <= 0) continue;

      TH1D *hz = makeZoomedSlice(hs, i, ib, thresholdFrac, minBins);
      if (!hz) continue;

      double xlo = std::max(hz->GetXaxis()->GetBinLowEdge(1), fitRangeLo[i]);
      double xhi = std::min(hz->GetXaxis()->GetBinUpEdge(hz->GetNbinsX()), fitRangeHi[i]);
      TF1 *f = makeDSCB("dscb_bgfit_" + MNAME[i] + "_" + std::to_string(ib), hz, xlo, xhi);
      hz->Fit(f, "RQ0"); // Quiet fit within [xlo, xhi]

      double mu    = f->GetParameter(1);
      double sigma = std::abs(f->GetParameter(2));
      double xcen  = 0.5 * (p.edges_yaml[ib] + p.edges_yaml[ib + 1]);
      double ex    = 0.5 * (p.edges_yaml[ib + 1] - p.edges_yaml[ib]);

      g->SetPoint(ip, xcen, mu);
      g->SetPointError(ip, ex, sigma);
      ++ip;
      delete f;
      delete hz;
    }
    styleGraph(g, i);
  }
}

// ------------------------------------------------------------------------------
// Plotting Functions: 1D Fine-Binned Distributions
// ------------------------------------------------------------------------------

// Draw 1D Truth distribution on fine binning
static void drawTruth(const ResPlots &p, const std::string &varName, const std::string &axisLabel, double plotMin, double plotMax, bool logScaleX, bool legendOnRight, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_truth").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX)
    c.SetLogx();
  c.SetLogy();
  styleTruth(p.hTruth_fine);
  p.hTruth_fine->GetXaxis()->SetTitle(axisLabel.c_str());
  p.hTruth_fine->GetXaxis()->SetRangeUser(plotMin, plotMax);
  p.hTruth_fine->GetXaxis()->SetTitleOffset(1.4);
  p.hTruth_fine->GetYaxis()->SetTitle("Number of events");
  fixYmax(c, {p.hTruth_fine}, 2.0);

  double lx1 = legendOnRight ? 0.70 : 0.17;
  double lx2 = legendOnRight ? 0.93 : 0.53;
  TLegend leg(lx1, 0.80, lx2, 0.88);
  leg.SetTextSize(0.025);
  leg.AddEntry(p.hTruth_fine, "Truth", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_truth.png").c_str());
}

// Draw 1D Reconstructed distributions for all methods on fine binning
static void drawReco(const ResPlots &p, const std::string &varName, const std::string &axisLabel, double plotMin, double plotMax, bool logScaleX, bool legendOnRight, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_reco4").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX)
    c.SetLogx();
  c.SetLogy();
  for (int i = 0; i < NMETHODS; ++i) {
    styleReco(p.hReco_fine[i], i);
    p.hReco_fine[i]->GetXaxis()->SetTitle((axisLabel + "_{Reco} ").c_str());
    p.hReco_fine[i]->GetYaxis()->SetTitle("Number of events");
    p.hReco_fine[i]->GetXaxis()->SetRangeUser(plotMin, plotMax);
    p.hReco_fine[i]->GetXaxis()->SetTitleOffset(1.4);
  }
  std::vector<TH1D *> hlist;
  for (int i = 0; i < NMETHODS; ++i)
    hlist.push_back(p.hReco_fine[i]);
  fixYmax(c, hlist, 2.0);

  double lx1 = legendOnRight ? 0.70 : 0.17;
  double lx2 = legendOnRight ? 0.93 : 0.53;
  double ly1 = 0.88 - NMETHODS * 0.04;
  TLegend leg(lx1, ly1, lx2, 0.88);
  leg.SetTextSize(0.025);
  for (int i = 0; i < NMETHODS; ++i) leg.AddEntry(p.hReco_fine[i], MNAME[i].c_str(), "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_reco4methods.png").c_str());
}

// Draw comparison overlay of Truth and all Reconstructed methods on fine binning
static void drawTruthAndReco(const ResPlots &p, const std::string &varName, const std::string &axisLabel, double plotMin, double plotMax, bool logScaleX, bool legendOnRight, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_all5").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();
  styleTruth(p.hTruth_fine);
  p.hTruth_fine->GetXaxis()->SetRangeUser(plotMin, plotMax);
  p.hTruth_fine->GetXaxis()->SetTitle(axisLabel.c_str());
  p.hTruth_fine->GetXaxis()->SetTitleOffset(1.4);
  for (int i = 0; i < NMETHODS; ++i) {
    styleReco(p.hReco_fine[i], i);
    p.hReco_fine[i]->GetXaxis()->SetRangeUser(plotMin, plotMax);
  }
  std::vector<TH1D *> hlist = {p.hTruth_fine};
  for (int i = 0; i < NMETHODS; ++i) hlist.push_back(p.hReco_fine[i]);
  fixYmax(c, hlist, 2.0);

  double lx1 = legendOnRight ? 0.70 : 0.17;
  double lx2 = legendOnRight ? 0.93 : 0.53;
  double ly1 = 0.88 - (1 + NMETHODS) * 0.04;
  TLegend leg(lx1, ly1, lx2, 0.88);
  leg.SetTextSize(0.025);
  leg.AddEntry(p.hTruth_fine, "Truth", "l");
  for (int i = 0; i < NMETHODS; ++i) leg.AddEntry(p.hReco_fine[i], MNAME[i].c_str(), "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_truth_and_reco.png").c_str());
}

// ------------------------------------------------------------------------------
// Plotting Functions: Sliced Relative Resolution and DSCB Fits
// ------------------------------------------------------------------------------

// Draw individual relative resolution slice histograms for each truth bin and method,
// perform DSCB fits, display shaded fit regions, and print statistical summary boxes
static void drawRelResSlices(const ResPlots &p, const std::string &varName, const std::string &axisLabel, double thresholdFrac, int minBins, const std::array<double, NMETHODS> &fitRangeLo, const std::array<double, NMETHODS> &fitRangeHi, const std::string &outdir, const std::string &logo, const std::string &infile,
                             const std::string &hdrLabel) {
  const int ny = (int)p.edges_yaml.size() - 1;

  for (int i = 0; i < NMETHODS; ++i) {
    gSystem->mkdir((outdir + "/Res_Bins_" + MNAME[i]).c_str(), kTRUE);
    for (int ib = 0; ib < ny; ++ib) {
      TH1D *h = p.hSlices[i][ib];
      if (!h || h->GetEntries() <= 0) continue;

      TH1D *hz = makeZoomedSlice(h, i, ib, thresholdFrac, minBins);
      if (!hz) continue;

      double xlo = std::max(hz->GetXaxis()->GetBinLowEdge(1), fitRangeLo[i]);
      double xhi = std::min(hz->GetXaxis()->GetBinUpEdge(hz->GetNbinsX()), fitRangeHi[i]);
      TF1 *f = makeDSCB("dscb_slice_" + MNAME[i] + "_" + std::to_string(ib), hz, xlo, xhi);
      hz->Fit(f, "RQ");
      f->SetRange(hz->GetXaxis()->GetXmin(), hz->GetXaxis()->GetXmax());

      // Extract fit parameters and goodness-of-fit metrics
      double mu      = f->GetParameter(1);
      double sigma   = std::abs(f->GetParameter(2));
      double alphaL  = f->GetParameter(3);
      double nL      = f->GetParameter(4);
      double alphaR  = f->GetParameter(5);
      double nR      = f->GetParameter(6);
      double chi2    = f->GetChisquare();
      int    ndf     = f->GetNDF();
      double chi2ndf = (ndf > 0) ? chi2 / ndf : -1.0;

      std::string cname = "cSlice_" + varName + "_" + MNAME[i] + "_bin" + std::to_string(ib);
      TCanvas c(cname.c_str(), "", 1100, 1000);
      applyPadMargins(c);
      styleReco(hz, i);
      double ymax = hz->GetMaximum();
      if (ymax <= 0) ymax = 1.0;
      hz->SetMaximum(ymax * 1.5);
      hz->SetMinimum(0);
      hz->GetXaxis()->SetTitle(("(" + axisLabel + "_{" + MNAME[i] + "} - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}").c_str());
      hz->GetYaxis()->SetTitle("Number of events");
      hz->GetXaxis()->SetTitleOffset(1.4);

      hz->Draw("axis");

      // Draw highlighted fit window band and boundary lines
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

      // Calculate RMS restricted to the fit window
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
      pt->AddText(Form("#sigma_{fit}= %.5f", sigma));
      if (ndf > 0)
        pt->AddText(Form("#chi^{2}/ndf = %.2f / %d = %.2f", chi2, ndf, chi2ndf));
      else
        pt->AddText("#chi^{2}/ndf = n/a");
      pt->Draw();

      // Legend showing bin definition and fit components
      TLegend leg(0.50, 0.74, 0.94, 0.88);
      leg.SetTextSize(0.026);
      std::string lab = MNAME[i] + ": " + axisLabel + "_{truth} #in [" + fmt(p.edges_yaml[ib]) + ", " + fmt(p.edges_yaml[ib + 1]) + "] ";
      if (varName == "Q2" || varName == "W2") lab += "GeV^{2}";
      leg.AddEntry(hz, lab.c_str(), "l");
      leg.AddEntry(f, "DSCB fit", "l");
      leg.AddEntry(fitBox, "Fit range", "f");
      leg.Draw();

      std::string fname = outdir + "/Res_Bins_" + MNAME[i] + "/relres_" + MNAME[i] + "_bin" + std::to_string(ib) + ".png";
      DrawHeader(&c, logo, infile, hdrLabel);
      c.SaveAs(fname.c_str());
      delete f;
      delete hz;
    }
  }
}

// ------------------------------------------------------------------------------
// Plotting Functions: Global (Inclusive) Relative Resolution
// ------------------------------------------------------------------------------

// Draw inclusive relative resolution integrated over the entire kinematic range with DSCB fit
static void drawGlobalRelRes(const ResPlots &p, const std::string &varName, const std::string &axisLabel, double thresholdFrac, int minBins, const std::array<double, NMETHODS> &fitRangeLo, const std::array<double, NMETHODS> &fitRangeHi, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel, const std::array<double, NMETHODS> &globalFitRangeLo, const std::array<double, NMETHODS> &globalFitRangeHi) {
  for (int i = 0; i < NMETHODS; ++i) {
    TH1D *h = p.hRelDist[i];
    if (!h || h->GetEntries() <= 0) continue;

    TH1D *hz = makeZoomedSlice(h, i, 0, thresholdFrac, minBins);
    if (!hz) continue;

    double xlo = std::max(hz->GetXaxis()->GetBinLowEdge(1), globalFitRangeLo[i]);
    double xhi = std::min(hz->GetXaxis()->GetBinUpEdge(hz->GetNbinsX()), globalFitRangeHi[i]);
    TF1 *f = makeDSCB("dscb_global_" + MNAME[i], hz, xlo, xhi);
    hz->Fit(f, "RQ");
    f->SetRange(hz->GetXaxis()->GetXmin(), hz->GetXaxis()->GetXmax());

    double mu      = f->GetParameter(1);
    double sigma   = std::abs(f->GetParameter(2));
    double alphaL  = f->GetParameter(3);
    double nL      = f->GetParameter(4);
    double alphaR  = f->GetParameter(5);
    double nR      = f->GetParameter(6);
    double chi2    = f->GetChisquare();
    int    ndf     = f->GetNDF();
    double chi2ndf = (ndf > 0) ? chi2 / ndf : -1.0;

    std::string cname = "cGlobal_" + varName + "_" + MNAME[i];
    TCanvas c(cname.c_str(), "", 1100, 1000);
    applyPadMargins(c);
    styleReco(hz, i);
    double ymax = hz->GetMaximum();
    if (ymax <= 0) ymax = 1.0;
    hz->SetMaximum(ymax * 1.5);
    hz->SetMinimum(0);
    hz->GetXaxis()->SetTitle(("(" + axisLabel + "_{" + MNAME[i] + "} - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}").c_str());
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
    pt->AddText(Form("#sigma_{fit}= %.5f", sigma));
    if (ndf > 0)
      pt->AddText(Form("#chi^{2}/ndf = %.2f / %d = %.2f", chi2, ndf, chi2ndf));
    else
      pt->AddText("#chi^{2}/ndf = n/a");
    pt->Draw();

    TLegend leg(0.50, 0.74, 0.94, 0.88);
    leg.SetTextSize(0.026);
    std::string lab = MNAME[i] + ": Global " + axisLabel + "_{truth} ";
    leg.AddEntry(hz, lab.c_str(), "l");
    leg.AddEntry(f, "DSCB fit", "l");
    leg.AddEntry(fitBox, "Fit range", "f");
    leg.Draw();

    std::string fname = outdir + "/relres_global_" + MNAME[i] + ".png";
    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs(fname.c_str());
    delete f;
    delete hz;
  }
}

// Overload of drawGlobalRelRes using default fit ranges
static void drawGlobalRelRes(const ResPlots &p, const std::string &varName, const std::string &axisLabel, double thresholdFrac, int minBins, const std::array<double, NMETHODS> &fitRangeLo, const std::array<double, NMETHODS> &fitRangeHi, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel) {
  drawGlobalRelRes(p, varName, axisLabel, thresholdFrac, minBins, fitRangeLo, fitRangeHi, outdir, logo, infile, hdrLabel, fitRangeLo, fitRangeHi);
}

// ------------------------------------------------------------------------------
// Y-Axis Limit Determination for Summary Graphs
// ------------------------------------------------------------------------------

// Compute optimal Y-axis upper limit for Mean +/- RMS summary graphs
static double GetMaxYMeanRms(const ResPlots &p) {
  double yMax = 0;
  for (int i = 0; i < NMETHODS; ++i) {
    TGraphErrors *g = p.gRelVsTruth[i];
    if (!g || g->GetN() <= 0)
      continue;
    for (int ip = 0; ip < g->GetN(); ++ip) {
      double x, y;
      g->GetPoint(ip, x, y);
      yMax = std::max(yMax, std::abs(y) + g->GetErrorY(ip));
    }
  }
  return yMax;
}

// Compute optimal Y-axis upper limit for DSCB fit (mu +/- sigma) summary graphs
static double GetMaxYFit(const ResPlots &p) {
  double yMax = 0;
  for (int i = 0; i < NMETHODS; ++i) {
    TGraphErrors *g = p.gRelVsTruth_fit[i];
    if (!g || g->GetN() <= 0)
      continue;
    for (int ip = 0; ip < g->GetN(); ++ip) {
      double x, y;
      g->GetPoint(ip, x, y);
      yMax = std::max(yMax, std::abs(y) + g->GetErrorY(ip));
    }
  }
  return yMax;
}

// ------------------------------------------------------------------------------
// Summary Graphs: Resolution and Bias vs Truth Observable
// ------------------------------------------------------------------------------

// Draw summary graphs of Mean +/- RMS vs Truth variable for each reconstruction method
static void drawMeanRmsVsTruth(const ResPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel, double yMaxOverride = -1.0) {
  gSystem->mkdir((outdir + "/RMS_MEAN").c_str(), kTRUE);
  const double xmin = p.edges_yaml.front();
  const double xmax = p.edges_yaml.back();

  double yMax = 0;
  if (yMaxOverride > 0.0) {
    yMax = yMaxOverride;
  } else {
    yMax = GetMaxYMeanRms(p);
    if (yMax <= 0)
      yMax = 1.0;
    yMax *= 1.5;
  }

  for (int i = 0; i < NMETHODS; ++i) {
    TGraphErrors *g = p.gRelVsTruth[i];
    if (!g || g->GetN() <= 0)
      continue;

    double current_yMax = yMax;
    if (MNAME[i] == "EM") {
      current_yMax = (yMaxOverride > 0.0) ? yMaxOverride : 0.5;
    }

    TCanvas c(("cRelVsTruth_" + varName + "_" + MNAME[i]).c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX)
      c.SetLogx();

    std::string tLbl = axisLabel + "_{truth} ";
    if (varName == "Q2" || varName == "W2")
      tLbl += "[GeV^{2}]";
    std::string rLbl = axisLabel + "_{" + MNAME[i] + "}";
    std::string relLbl = "(" + rLbl + " - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}";

    TH1D frame(("frame_" + varName + "_" + MNAME[i]).c_str(), (";" + tLbl + ";" + relLbl).c_str(), (int)p.edges_yaml.size() - 1, p.edges_yaml.data());
    frame.SetMinimum(-current_yMax);
    frame.SetMaximum(+current_yMax);
    frame.GetXaxis()->SetTitleOffset(1.4);
    frame.Draw("axis");

    TLine line(xmin, 0.0, xmax, 0.0);
    line.SetLineStyle(2);
    line.SetLineColor(kBlack);
    line.SetLineWidth(2);
    line.Draw();

    g->Draw("P same");

    TLegend leg(0.55, 0.79, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(g, (MNAME[i] + "  mean, err = RMS").c_str(), "pl");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/RMS_MEAN" + "/relres_meanRMS_" + MNAME[i] + ".png").c_str());
  }
}

// Draw summary graphs of DSCB mu +/- sigma vs Truth variable for each reconstruction method
static void drawFitVsTruth(const ResPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel, double yMaxOverride = -1.0) {
  gSystem->mkdir((outdir + "/Sigma_mu_DSCB").c_str(), kTRUE);
  const double xmin = p.edges_yaml.front();
  const double xmax = p.edges_yaml.back();

  double yMax = 0;
  if (yMaxOverride > 0.0) {
    yMax = yMaxOverride;
  } else {
    yMax = GetMaxYFit(p);
    if (yMax <= 0) yMax = 1.0;
    yMax *= 1.5;
  }

  for (int i = 0; i < NMETHODS; ++i) {
    TGraphErrors *g = p.gRelVsTruth_fit[i];
    if (!g || g->GetN() <= 0) continue;

    double current_yMax = yMax;
    if (MNAME[i] == "EM") {
      current_yMax = (yMaxOverride > 0.0) ? yMaxOverride : 0.5;
    }

    TCanvas c(("cFitVsTruth_" + varName + "_" + MNAME[i]).c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();

    std::string tLbl = axisLabel + "_{truth} ";
    if (varName == "Q2" || varName == "W2") tLbl += "[GeV^{2}]";
    std::string rLbl = axisLabel + "_{" + MNAME[i] + "}";
    std::string relLbl = "(" + rLbl + " - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}";

    TH1D frame(("frameFit_" + varName + "_" + MNAME[i]).c_str(), (";" + tLbl + ";" + relLbl).c_str(), (int)p.edges_yaml.size() - 1, p.edges_yaml.data());
    frame.SetMinimum(-current_yMax);
    frame.SetMaximum(+current_yMax);
    frame.GetXaxis()->SetTitleOffset(1.4);
    frame.Draw("axis");

    TLine line(xmin, 0.0, xmax, 0.0);
    line.SetLineStyle(2);
    line.SetLineColor(kBlack);
    line.SetLineWidth(2);
    line.Draw();

    g->Draw("P same");

    TLegend leg(0.55, 0.79, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(g, (MNAME[i] + "  #mu_{DSCB}, err = #sigma_{DSCB}").c_str(), "pl");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/Sigma_mu_DSCB" + "/relres_fitDSCB_" + MNAME[i] + ".png").c_str());
  }
}

// ------------------------------------------------------------------------------
// Plotting Functions: 1D YAML-Binned Distributions
// ------------------------------------------------------------------------------

// Draw 1D Truth distribution on the user-defined YAML binning
static void drawTruthBinned(const ResPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, bool legendOnRight, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_truth_yaml").c_str(), "", 1100, 1000);
  const double xmin = p.edges_yaml.front();
  const double xmax = p.edges_yaml.back();
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();
  styleTruth(p.hTruth_yaml);
  p.hTruth_yaml->GetXaxis()->SetTitle(axisLabel.c_str());
  p.hTruth_yaml->GetXaxis()->SetRangeUser(xmin, xmax);
  p.hTruth_yaml->GetXaxis()->SetTitleOffset(1.4);
  p.hTruth_yaml->GetYaxis()->SetTitle("Number of events");
  p.hTruth_yaml->SetMinimum(1.0);
  double margin = (varName == "xbj") ? 250.0 : (c.GetLogy() ? 10.0 : 2.0);
  fixYmax(c, {p.hTruth_yaml}, margin, 1.0);

  double lx1 = legendOnRight ? 0.70 : 0.17;
  double lx2 = legendOnRight ? 0.93 : 0.53;
  TLegend leg(lx1, 0.80, lx2, 0.88);
  leg.SetTextSize(0.025);
  leg.AddEntry(p.hTruth_yaml, "Truth", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_truth_binned.png").c_str());
}

// Draw 1D Reconstructed distributions for all methods on the user-defined YAML binning
static void drawRecoBinned(const ResPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, bool legendOnRight, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_reco4_yaml").c_str(), "", 1100, 1000);
  const double xmin = p.edges_yaml.front();
  const double xmax = p.edges_yaml.back();
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();
  for (int i = 0; i < NMETHODS; ++i) {
    styleReco(p.hReco_yaml[i], i);
    p.hReco_yaml[i]->GetXaxis()->SetTitle((axisLabel + "_{Reco} ").c_str());
    p.hReco_yaml[i]->GetYaxis()->SetTitle("Number of events");
    p.hReco_yaml[i]->GetXaxis()->SetRangeUser(xmin, xmax);
    p.hReco_yaml[i]->GetXaxis()->SetTitleOffset(1.4);
    p.hReco_yaml[i]->SetMinimum(1.0);
  }
  std::vector<TH1D *> hlist;
  for (int i = 0; i < NMETHODS; ++i) hlist.push_back(p.hReco_yaml[i]);
  double margin = (varName == "xbj") ? 250.0 : (c.GetLogy() ? 10.0 : 2.0);
  fixYmax(c, hlist, margin, 1.0);

  double lx1 = legendOnRight ? 0.70 : 0.17;
  double lx2 = legendOnRight ? 0.93 : 0.53;
  double ly1 = 0.88 - NMETHODS * 0.04;
  TLegend leg(lx1, ly1, lx2, 0.88);
  leg.SetTextSize(0.025);
  for (int i = 0; i < NMETHODS; ++i) leg.AddEntry(p.hReco_yaml[i], MNAME[i].c_str(), "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_reco4methods_binned.png").c_str());
}

// Draw comparison overlay of Truth and all Reconstructed methods on the YAML binning
static void drawTruthAndRecoBinned(const ResPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, bool legendOnRight, const std::string &outdir, const std::string &logo = "", const std::string &infile = "", const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_all5_yaml").c_str(), "", 1100, 1000);
  const double xmin = p.edges_yaml.front();
  const double xmax = p.edges_yaml.back();
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();
  styleTruth(p.hTruth_yaml);
  p.hTruth_yaml->GetXaxis()->SetRangeUser(xmin, xmax);
  p.hTruth_yaml->GetXaxis()->SetTitle(axisLabel.c_str());
  p.hTruth_yaml->GetXaxis()->SetTitleOffset(1.4);
  p.hTruth_yaml->SetMinimum(1.0);
  for (int i = 0; i < NMETHODS; ++i) {
    styleReco(p.hReco_yaml[i], i);
    p.hReco_yaml[i]->GetXaxis()->SetRangeUser(xmin, xmax);
    p.hReco_yaml[i]->SetMinimum(1.0);
  }
  std::vector<TH1D *> hlist = {p.hTruth_yaml};
  for (int i = 0; i < NMETHODS; ++i) hlist.push_back(p.hReco_yaml[i]);
  double margin = (varName == "xbj") ? 250.0 : (c.GetLogy() ? 10.0 : 2.0);
  fixYmax(c, hlist, margin, 1.0);

  double lx1 = legendOnRight ? 0.70 : 0.17;
  double lx2 = legendOnRight ? 0.93 : 0.53;
  double ly1 = 0.88 - (1 + NMETHODS) * 0.04;
  TLegend leg(lx1, ly1, lx2, 0.88);
  leg.SetTextSize(0.025);
  leg.AddEntry(p.hTruth_yaml, "Truth", "l");
  for (int i = 0; i < NMETHODS; ++i) leg.AddEntry(p.hReco_yaml[i], MNAME[i].c_str(), "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_truth_and_reco_binned.png").c_str());
}

// ------------------------------------------------------------------------------
// Detector Resolution vs Bin Width Criteria (Migration and Purity Analysis)
// ------------------------------------------------------------------------------

// Plot absolute resolution sigma_abs = sigma_fit * xcen alongside bin widths to verify
// that bins are wide enough compared to detector resolution (typically width >= 2 * sigma).
static void drawBinWidthVsResolution( const ResPlots &p, const std::string &varName, const std::string &axisLabel, bool logScaleX, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel) {
  const int ny = (int)p.edges_yaml.size() - 1;
  const double xmin = p.edges_yaml.front();
  const double xmax = p.edges_yaml.back();

  for (int i = 0; i < NMETHODS; ++i) {
    TGraphErrors *g = p.gRelVsTruth_fit[i];
    if (!g) continue;

    TCanvas c(Form("cBinRes_%s_%s", varName.c_str(), MNAME[i].c_str()), "", 1200, 900);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();

    // Determine maximum sigma_abs across all bins for proper Y-axis scaling
    double max_sigma_abs = 0.0;
    std::vector<double> sigmas_abs(ny, -1.0);
    std::vector<double> ratios(ny, -1.0);

    for (int ib = 0; ib < ny; ++ib) {
      double xcen  = 0.5 * (p.edges_yaml[ib] + p.edges_yaml[ib + 1]);
      double width = p.edges_yaml[ib + 1] - p.edges_yaml[ib];
      double sigma = -1.0;
      for (int ip = 0; ip < g->GetN(); ++ip) {
        double gx = 0, gy = 0;
        g->GetPoint(ip, gx, gy);
        if (std::abs(gx - xcen) < 1e-3) {
          sigma = g->GetErrorY(ip);
          break;
        }
      }
      if (sigma > 0) {
        sigmas_abs[ib] = sigma * xcen;
        ratios[ib]     = width / sigmas_abs[ib]; // Bin width in units of resolution sigma
        if (sigmas_abs[ib] > max_sigma_abs) {
          max_sigma_abs = sigmas_abs[ib];
        }
      }
    }

    if (max_sigma_abs <= 0.0) max_sigma_abs = 1.0;
    double ymax = max_sigma_abs * 1.6;

    std::string yTitle = "Resolution #sigma_{abs} and Bin Width";
    if (varName == "Q2" || varName == "W2") yTitle += " [GeV^{2}]";

    std::string tLbl = axisLabel + "_{truth}";
    if (varName == "Q2" || varName == "W2") tLbl += " [GeV^{2}]";

    TH1D frame(Form("frameBinRes_%s_%s", varName.c_str(), MNAME[i].c_str()),(";" + tLbl + ";" + yTitle).c_str(),(int)p.edges_yaml.size() - 1, p.edges_yaml.data());
    frame.SetMinimum(0.0);
    frame.SetMaximum(ymax);
    frame.GetXaxis()->SetRangeUser(xmin, xmax);
    frame.GetXaxis()->SetTitleOffset(1.4);
    frame.Draw("axis");

    // Draw vertical dotted lines at bin boundaries
    for (int ib = 0; ib <= ny; ++ib) {
      TLine *l = new TLine(p.edges_yaml[ib], 0.0, p.edges_yaml[ib], ymax * 0.9);
      l->SetLineStyle(3);
      l->SetLineColor(kGray + 1);
      l->Draw();
    }

    // Draw resolution markers, sigma labels, and bin width indicator boxes
    for (int ib = 0; ib < ny; ++ib) {
      double s_abs = sigmas_abs[ib];
      if (s_abs <= 0.0) continue;

      double xlo  = p.edges_yaml[ib];
      double xhi  = p.edges_yaml[ib + 1];
      double xcen = 0.5 * (xlo + xhi);
      TMarker *m  = new TMarker(xcen, s_abs, 20);
      m->SetMarkerColor(MCOLOR[i]);
      m->SetMarkerSize(1.5);
      m->Draw();

      TLatex *tSigma = new TLatex(xcen, s_abs - ymax * 0.05, Form("#sigma = %.2f", s_abs));
      tSigma->SetTextSize(0.022);
      tSigma->SetTextAlign(23);
      tSigma->SetTextColor(MCOLOR[i]);
      tSigma->Draw();

      double ybox_lo = s_abs + ymax * 0.04;
      double ybox_hi = s_abs + ymax * 0.14;
      TBox *box      = new TBox(xlo, ybox_lo, xhi, ybox_hi);
      box->SetFillColor(MCOLOR[i]);
      box->SetFillStyle(3002);
      box->SetLineColor(MCOLOR[i]);
      box->SetLineWidth(1);
      box->Draw();

      double ybox_cen = 0.5 * (ybox_lo + ybox_hi);
      TLine *l_box = new TLine(xlo, ybox_cen, xhi, ybox_cen);
      l_box->SetLineColor(MCOLOR[i]);
      l_box->SetLineWidth(2);
      l_box->Draw();

      TLine *l_tick1 = new TLine(xlo, ybox_lo, xlo, ybox_hi);
      l_tick1->SetLineColor(MCOLOR[i]);
      l_tick1->SetLineWidth(2);
      l_tick1->Draw();

      TLine *l_tick2 = new TLine(xhi, ybox_lo, xhi, ybox_hi);
      l_tick2->SetLineColor(MCOLOR[i]);
      l_tick2->SetLineWidth(2);
      l_tick2->Draw();

      TLatex *tRatio = new TLatex(xcen, ybox_hi + ymax * 0.02, Form("%.1f #sigma", ratios[ib]));
      tRatio->SetTextSize(0.022);
      tRatio->SetTextAlign(21);
      tRatio->SetTextColor(kBlack);
      tRatio->Draw();
    }

    TLegend leg(0.35, 0.78, 0.65, 0.88);
    leg.SetTextSize(0.032);
    leg.AddEntry(g, Form("Method: %s (Bin Width vs Resolution)", MNAME[i].c_str()), "p");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + Form("/bin_width_vs_res_%s.png", MNAME[i].c_str())).c_str());
  }
}

// Draw categorical chart displaying bin index on the horizontal axis and comparing
// bin width with resolution RMS, along with event yields (N_events) per bin
static void drawBinWidthVsResolutionBins(const ResPlots &p, const std::string &varName, const std::string &axisLabel, const std::string &outdir, const std::string &logo, const std::string &infile, const std::string &hdrLabel) {
  const int ny = (int)p.edges_yaml.size() - 1;

  for (int i = 0; i < NMETHODS; ++i) {
    TGraphErrors *g = p.gRelVsTruth[i];
    if (!g) continue;

    TCanvas c(Form("cBinResBins_%s_%s", varName.c_str(), MNAME[i].c_str()), "", 2400, 600);
    applyPadMargins(c);
    c.SetBottomMargin(0.15);
    c.SetLeftMargin(0.06);

    double max_rms_abs = 0.0;
    std::vector<double> rms_abs(ny, -1.0);
    std::vector<double> rms_rel(ny, -1.0);
    std::vector<double> ratios(ny, -1.0);

    for (int ib = 0; ib < ny; ++ib) {
      double xcen  = 0.5 * (p.edges_yaml[ib] + p.edges_yaml[ib + 1]);
      double width = p.edges_yaml[ib + 1] - p.edges_yaml[ib];
      double rms   = -1.0;
      int best_ip  = -1;
      double best_dist = 1e30;
      for (int ip = 0; ip < g->GetN(); ++ip) {
        double gx = 0, gy = 0;
        g->GetPoint(ip, gx, gy);
        double dist = std::abs(gx - xcen);
        if (dist < best_dist) {
          best_dist = dist;
          best_ip   = ip;
        }
      }
      if (best_ip >= 0 && best_dist < 0.5 * width) {
        rms = g->GetErrorY(best_ip);
      }
      if (rms > 0) {
        rms_abs[ib] = rms * xcen;
        rms_rel[ib] = rms;
        ratios[ib]  = width / rms_abs[ib];
        if (rms_abs[ib] > max_rms_abs) {
          max_rms_abs = rms_abs[ib];
        }
      }
    }

    if (max_rms_abs <= 0.0) max_rms_abs = 1.0;
    double ymax = 3.0;

    TH1D frame(Form("frameBinResBins_%s_%s", varName.c_str(), MNAME[i].c_str()), ";;", ny, 0.0, (double)ny);
    frame.SetMinimum(0.0);
    frame.SetMaximum(ymax);

    // Label each categorical bin with its numeric interval [x_lo, x_hi]
    for (int ib = 0; ib < ny; ++ib) {
      frame.GetXaxis()->SetBinLabel(ib + 1, Form("[%g, %g]", p.edges_yaml[ib], p.edges_yaml[ib + 1]));
    }
    frame.GetXaxis()->SetTitleOffset(1.4);
    frame.GetXaxis()->SetTitleSize(0.055);
    frame.GetXaxis()->SetLabelSize(0.052);
    frame.GetYaxis()->SetLabelSize(0);
    frame.GetYaxis()->SetTickLength(0);
    frame.Draw("axis");

    // Grid separators between categorical bins
    for (int ib = 0; ib <= ny; ++ib) {
      TLine *l = new TLine((double)ib, 0.0, (double)ib, ymax);
      l->SetLineStyle(3);
      l->SetLineColor(kGray + 1);
      l->Draw();
    }

    for (int ib = 0; ib < ny; ++ib) {
      double r_abs = rms_abs[ib];
      if (r_abs <= 0.0) continue;

      double xcen        = (double)ib + 0.5;
      double rms_rel_val = rms_rel[ib];

      // Vertical layout constants for RMS band
      double yrms_cen = 1.0;
      double yrms_lo  = 0.85;
      double yrms_hi  = 1.15;

      // Draw a box centered at xcen with width proportional to (r_abs / bin_width)
      double bin_width_phys = p.edges_yaml[ib + 1] - p.edges_yaml[ib];
      double rms_plot_width = r_abs / bin_width_phys;
      double xlo_rms = xcen - 0.5 * rms_plot_width;
      double xhi_rms = xcen + 0.5 * rms_plot_width;

      TBox *box_rms = new TBox(xlo_rms, yrms_lo, xhi_rms, yrms_hi);
      box_rms->SetFillColor(MCOLOR[i]);
      box_rms->SetFillStyle(3003); // light cross-hatch fill
      box_rms->SetLineColor(MCOLOR[i]);
      box_rms->SetLineWidth(1);
      box_rms->Draw();

      // Horizontal line inside the box to show RMS level
      TLine *l_rms = new TLine(xlo_rms, yrms_cen, xhi_rms, yrms_cen);
      l_rms->SetLineColor(MCOLOR[i]);
      l_rms->SetLineWidth(2);
      l_rms->Draw();

      // End-cap tick marks
      TLine *l_rms_tick1 = new TLine(xlo_rms, yrms_lo, xlo_rms, yrms_hi);
      l_rms_tick1->SetLineColor(MCOLOR[i]);
      l_rms_tick1->SetLineWidth(2);
      l_rms_tick1->Draw();

      TLine *l_rms_tick2 = new TLine(xhi_rms, yrms_lo, xhi_rms, yrms_hi);
      l_rms_tick2->SetLineColor(MCOLOR[i]);
      l_rms_tick2->SetLineWidth(2);
      l_rms_tick2->Draw();

      // Print numeric RMS value
      TLatex *tRmsLbl = new TLatex(xcen, 0.52, "RMS =");
      tRmsLbl->SetTextSize(0.032);
      tRmsLbl->SetTextAlign(22);
      tRmsLbl->SetTextColor(kBlack);
      tRmsLbl->Draw();

      TLatex *tRmsVal = new TLatex(xcen, 0.38, Form("%.4f", rms_rel_val));
      tRmsVal->SetTextSize(0.032);
      tRmsVal->SetTextAlign(22);
      tRmsVal->SetTextColor(kBlack);
      tRmsVal->Draw();

      // Print number of events in this bin
      TLatex *NEventsLbl = new TLatex(xcen, 2.0, Form("N_{Events} ="));
      NEventsLbl->SetTextSize(0.032);
      NEventsLbl->SetTextAlign(22);
      NEventsLbl->SetTextColor(kBlack);
      NEventsLbl->Draw();

      double nEvents = 0.0;
      if (p.hTruth_yaml) nEvents = p.hTruth_yaml->GetBinContent(ib + 1);
      TLatex *tEvt = new TLatex(xcen, 1.8, Form("%.0f", nEvents));
      tEvt->SetTextSize(0.032);
      tEvt->SetTextAlign(22);
      tEvt->SetTextColor(kBlack);
      tEvt->Draw();

      // Print bin width in units of RMS
      TLatex *tRatio = new TLatex(xcen, 2.45, Form("%.0f RMS", ratios[ib]));
      tRatio->SetTextSize(0.032);
      tRatio->SetTextAlign(22);
      tRatio->SetTextColor(kBlack);
      tRatio->Draw();
    }

    TLegend leg(0.35, 0.78, 0.65, 0.88);
    leg.SetTextSize(0.045);
    leg.AddEntry(g, Form("Method: %s (%s) (Bin Width vs RMS)", MNAME[i].c_str(), axisLabel.c_str()), "p");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + Form("/bin_width_vs_res_bins_%s.png", MNAME[i].c_str())).c_str());
  }
}
