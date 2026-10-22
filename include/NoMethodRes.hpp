// ==============================================================================
// Single-Method / Direct Observable Kinematic Resolution Framework
//
// Description:
//   This header provides data structures, fitting algorithms (Double-Sided
//   Crystal Ball), event buffering, histogram management, and ROOT canvas
//   generation routines for evaluating the resolution and reconstruction bias
//   of single kinematic observables (e.g. scattered electron energy, missing
//   mass squared M_X^2) at the Electron-Ion Collider (EIC).
//
// Key Capabilities:
//   - YAML-driven binning and resolution range configuration.
//   - Relative resolution computation: (reco - truth) / truth.
//   - Sliced resolution analysis across kinematic truth bins.
//   - Double-Sided Crystal Ball (DSCB) fitting for asymmetric core + power-law tails.
//   - Summary graphs of bias (mean / mu) and resolution (RMS / sigma) vs truth.
//   - Full fine & binned distribution plots for Truth and Reco.
//   - Bin width vs resolution checks (evaluating migration & bin-purity criteria).
// ==============================================================================

#pragma once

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
#include "TPaveText.h"
#include "TStyle.h"
#include "TSystem.h"

#include "PlotHeader.hpp"
#include <yaml-cpp/yaml.h>

// ------------------------------------------------------------------------------
// Mathematical & Kinematic Helper Functions
// ------------------------------------------------------------------------------

// Sentinel value used to represent missing, unmeasured, or invalid quantities
static constexpr float BADVAL = -999.f;

// Default color palette for single-observable plotting
static const int HIST_COLOR  = kViolet + 1; // Reco histogram & markers
static const int TRUTH_COLOR = kBlack;      // Truth histogram & reference line

// Check whether a kinematic floating-point value is valid and finite
static bool good(float x) { return std::isfinite(x) && x != BADVAL; }

// Compute relative resolution: (reco - truth) / truth
static float relres(float reco, float truth) {
    if (!good(reco) || !good(truth) || std::abs(truth) < 1e-12f) return BADVAL;
    return (reco - truth) / truth;
}

// Format double values with fixed precision (up to 4 significant digits) for axis/legend labels
static std::string fmt(double x) {
    std::ostringstream ss;
    ss << std::setprecision(4) << x;
    return ss.str();
}

// Locate bin index in a monotonically increasing edge list: returns i such that edges[i] <= x < edges[i+1]
static int FindEdgeBin(const std::vector<double>& edges, float x) {
    if (!good(x) || edges.size() < 2 || x < edges.front() || x >= edges.back()) return -1;
    for (int i = 0; i < (int)edges.size() - 1; ++i) {
        if (x >= edges[i] && x < edges[i + 1]) return i;
    }
    return -1;
}

// ------------------------------------------------------------------------------
// Double-Sided Crystal Ball (DSCB) Fitting Model
// ------------------------------------------------------------------------------

// Double-Sided Crystal Ball function: Gaussian core with independent left and right power-law tails
// Parameters:
//   p[0]: Normalization constant N
//   p[1]: Core Gaussian mean mu
//   p[2]: Core Gaussian standard deviation sigma
//   p[3]: Left transition cutoff parameter alphaL (in units of sigma)
//   p[4]: Left power-law tail exponent nL
//   p[5]: Right transition cutoff parameter alphaR (in units of sigma)
//   p[6]: Right power-law tail exponent nR
static double dscb(double* x, double* p) {
    const double N = p[0], mu = p[1], sigma = p[2];
    const double alphaL = std::abs(p[3]), nL = std::abs(p[4]);
    const double alphaR = std::abs(p[5]), nR = std::abs(p[6]);
    const double t = (x[0] - mu) / sigma;

    if (t < -alphaL) {
        const double AL = std::pow(nL / alphaL, nL) * std::exp(-0.5 * alphaL * alphaL);
        const double BL = nL / alphaL - alphaL;
        return N * AL * std::pow(BL - t, -nL);
    } else if (t <= alphaR) {
        return N * std::exp(-0.5 * t * t);
    } else {
        const double AR = std::pow(nR / alphaR, nR) * std::exp(-0.5 * alphaR * alphaR);
        const double BR = nR / alphaR - alphaR;
        return N * AR * std::pow(BR + t, -nR);
    }
}

// Initialize and construct a TF1 DSCB fitting function with default parameter bounds from a histogram
static TF1* makeDSCB(const std::string& name, TH1D* h, double xlo, double xhi) {
    TF1* f = new TF1(name.c_str(), dscb, xlo, xhi, 7);
    f->SetParNames("N", "#mu", "#sigma", "#alpha_{L}", "n_{L}", "#alpha_{R}", "n_{R}");
    const double mean0 = h->GetMean(), rms0 = h->GetRMS();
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
// Histogram Management & Event Buffering Classes
// ------------------------------------------------------------------------------

// Specialized 1D histogram that records unbinned values in an internal vector for dynamic rebinning/zooming
class MySliceHist : public TH1D {
public:
    std::vector<double> event_values;

    MySliceHist(const char* name, const char* title, Int_t nbinsx, Double_t xlow, Double_t xup) : TH1D(name, title, nbinsx, xlow, xup) {}

    virtual Int_t Fill(Double_t x) override { event_values.push_back(x); return TH1D::Fill(x); }
    virtual Int_t Fill(Double_t x, Double_t w) override { event_values.push_back(x); return TH1D::Fill(x, w); }
};

// ------------------------------------------------------------------------------
// Configuration & Binning Data Structures
// ------------------------------------------------------------------------------

// Resolution range and binning container for relative resolution plots
struct ResRange {
    double min = -1.0;
    double max = 1.0;
    int nbins = 100;
};

// Container grouping kinematic truth bin edges and relative resolution ranges
struct BinningConfig {
    std::vector<double> edges;
    ResRange res;
};

// Parse YAML configuration file to retrieve bin edges (<var>_bins) and resolution ranges
static BinningConfig LoadConfig(const std::string& yamlFile, const std::string& varKey) {
    BinningConfig cfg;
    YAML::Node root = YAML::LoadFile(yamlFile);
    std::string binsKey = varKey + "_bins";
    if (!root[binsKey] || !root[binsKey].IsSequence()) throw std::runtime_error("Missing " + binsKey + " in YAML");
    for (auto n : root[binsKey]) cfg.edges.push_back(n.as<double>());
    if (cfg.edges.size() < 2) throw std::runtime_error(binsKey + " must have at least 2 entries");

    if (root["resolution_ranges"] && root["resolution_ranges"][varKey]) {
        auto rr = root["resolution_ranges"][varKey];
        if (rr["min"]) cfg.res.min = rr["min"].as<double>();
        if (rr["max"]) cfg.res.max = rr["max"].as<double>();
        if (rr["nbins"]) cfg.res.nbins = rr["nbins"].as<int>();
    }
    return cfg;
}

// ------------------------------------------------------------------------------
// ROOT Canvas & Plot Style Utilities
// ------------------------------------------------------------------------------

// Set global ROOT style parameters for publication plots
static void setupStyle() {
    gStyle->SetOptStat(0);
    gStyle->SetTitleFontSize(0.045);
    gStyle->SetPadTopMargin(0.12); gStyle->SetPadRightMargin(0.06);
    gStyle->SetPadLeftMargin(0.14); gStyle->SetPadBottomMargin(0.13);
    gStyle->SetEndErrorSize(0);
}

// Apply standard pad margins to a TCanvas
static void applyPadMargins(TCanvas& c) {
    c.SetTopMargin(0.12); c.SetRightMargin(0.06);
    c.SetLeftMargin(0.14); c.SetBottomMargin(0.13);
}

// Style Truth reference distributions (thick black line)
static void styleTruth(TH1D* h) { h->SetLineColor(TRUTH_COLOR); h->SetLineWidth(3); }

// Style Reconstructed distributions (violet line)
static void styleReco(TH1D* h) { h->SetLineColor(HIST_COLOR); h->SetLineWidth(2); }

// Style summary TGraphErrors (markers with error bars)
static void styleGraph(TGraphErrors* g) {
    g->SetLineColor(HIST_COLOR);
    g->SetMarkerColor(HIST_COLOR);
    g->SetMarkerStyle(20);
    g->SetMarkerSize(1.2);
    g->SetLineWidth(2);
}

// Dynamically scale canvas vertical range to fit all histograms with headroom for legends
static void fixYmax(TCanvas& c, const std::vector<TH1D*>& hists, double margin = 10.0, double ymin_override = -1.0) {
    double maxval = 0.0;
    for (TH1D* h : hists) {
        if (!h) continue;
        double hmax = h->GetBinContent(h->GetMaximumBin());
        if (hmax > maxval) maxval = hmax;
    }
    if (maxval <= 0.0) maxval = 1.0;

    double ymax = maxval * margin;
    bool first = true;
    for (TH1D* h : hists) {
        if (!h) continue;
        h->SetMaximum(ymax);
        if (ymin_override > 0.0) h->SetMinimum(ymin_override);
        else if (c.GetLogy()) h->SetMinimum(1.0);
        h->Draw(first ? "hist" : "hist same");
        first = false;
    }
    c.Update();
}

// Draw EPIC publication header/logo on canvas if a logo path is provided
static void DrawHeader(TCanvas* c, const std::string& logo, const std::string& rootFile, const std::string& label) {
    if (!logo.empty()) DrawEPICHeader(c, logo, rootFile, label);
}

// ------------------------------------------------------------------------------
// Adaptive Slice Zooming & Fit Range Optimization
// ------------------------------------------------------------------------------

// Zoom in around the distribution peak based on a fractional height threshold and refill from buffer
static TH1D* makeZoomedSlice(TH1D* h, double rebin_threshold_frac, int relres_slice_nbins) {
    if (!h || h->GetEntries() <= 0) return nullptr;

    const int nb = h->GetNbinsX();
    int b0 = h->GetMaximumBin();
    if (b0 < 1 || h->GetBinContent(b0) <= 0) b0 = h->GetXaxis()->FindBin(0.0);
    if (b0 < 1) b0 = 1;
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
    const double halfR = std::max({std::abs(xlo_edge), std::abs(xhi_edge), 0.05});

    double xlo_new = std::max(-halfR, h->GetXaxis()->GetBinLowEdge(1));
    double xhi_new = std::min(+halfR, h->GetXaxis()->GetBinUpEdge(nb));

    std::string newname = std::string(h->GetName()) + "_zoom";
    TH1D* hz = new TH1D(newname.c_str(), h->GetTitle(), relres_slice_nbins, xlo_new, xhi_new);
    hz->SetDirectory(nullptr);
    MySliceHist* myh = dynamic_cast<MySliceHist*>(h);
    if (myh) {
        for (double val : myh->event_values) hz->Fill(val);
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
// Resolution Plot Container & Graph Extraction
// ------------------------------------------------------------------------------

// Container holding all histograms, slice distributions, and summary graphs for a single observable
struct ResPlots {
    static constexpr int N_FINE = 200;
    TH1D* hTruth_fine = nullptr;
    TH1D* hReco_fine = nullptr;
    TH1D* hTruth_yaml = nullptr;
    TH1D* hReco_yaml = nullptr;
    TH1D* hRelDist = nullptr;
    std::vector<TH1D*> hSlices;
    TGraphErrors* gRelVsTruth = nullptr;
    TGraphErrors* gRelVsTruth_fit = nullptr;
    std::vector<double> edges_fine;
    std::vector<double> edges_yaml;
    std::vector<double> reledges;
};

// Initialize and allocate all histograms and graph objects for an observable
static ResPlots MakeResPlots(const BinningConfig& cfg, const std::string& varName, double plotMin, double plotMax, bool logScaleVar, int relresFineBins) {
    ResPlots p;
    p.edges_fine.resize(ResPlots::N_FINE + 1);
    if (logScaleVar) {
        const double r = TMath::Power(plotMax / plotMin, 1.0 / ResPlots::N_FINE);
        for (int i = 0; i <= ResPlots::N_FINE; ++i) p.edges_fine[i] = plotMin * TMath::Power(r, i);
    } else {
        const double dq = (plotMax - plotMin) / ResPlots::N_FINE;
        for (int i = 0; i <= ResPlots::N_FINE; ++i) p.edges_fine[i] = plotMin + i * dq;
    }
    p.edges_yaml = cfg.edges;

    const int nr = cfg.res.nbins;
    p.reledges.resize(nr + 1);
    const double dr = (cfg.res.max - cfg.res.min) / nr;
    for (int i = 0; i <= nr; ++i) p.reledges[i] = cfg.res.min + i * dr;

    const int ny = (int)p.edges_yaml.size() - 1;

    p.hTruth_fine = new TH1D((varName + "_truth_fine").c_str(), (";" + varName + "_{truth} ;Number of events").c_str(), ResPlots::N_FINE, p.edges_fine.data());
    p.hTruth_fine->Sumw2(false);

    p.hReco_fine = new TH1D((varName + "_reco_fine").c_str(), (";" + varName + "_{reco} ;Number of events").c_str(), ResPlots::N_FINE, p.edges_fine.data());
    p.hReco_fine->Sumw2(false);

    p.hTruth_yaml = new TH1D((varName + "_truth_yaml").c_str(), (";" + varName + "_{truth} ;Number of events").c_str(), ny, p.edges_yaml.data());
    p.hTruth_yaml->Sumw2(false);

    p.hReco_yaml = new TH1D((varName + "_reco_yaml").c_str(), (";" + varName + "_{reco} ;Number of events").c_str(), ny, p.edges_yaml.data());
    p.hReco_yaml->Sumw2(false);

    std::string tLbl = varName + "_{truth}", rLbl = varName + "_{reco}";
    std::string relLbl = "(" + rLbl + " - " + tLbl + ")/" + tLbl;

    p.hRelDist = new MySliceHist((varName + "_relres").c_str(), (";" + relLbl + ";Number of events").c_str(), relresFineBins, cfg.res.min, cfg.res.max);
    p.hRelDist->Sumw2(false);

    p.hSlices.reserve(ny);
    for (int ib = 0; ib < ny; ++ib) {
        std::string hname = varName + "_Slice_bin" + std::to_string(ib);
        TH1D* hs = new MySliceHist(hname.c_str(), (";" + relLbl + ";Number of events").c_str(), relresFineBins, cfg.res.min, cfg.res.max);
        hs->Sumw2(false);
        p.hSlices.push_back(hs);
    }

    p.gRelVsTruth = new TGraphErrors();
    p.gRelVsTruth->SetName((varName + "_Graph").c_str());
    p.gRelVsTruth->SetTitle((";" + varName + "_{truth} ;" + relLbl).c_str());

    p.gRelVsTruth_fit = new TGraphErrors();
    p.gRelVsTruth_fit->SetName((varName + "_Graph_fit").c_str());
    p.gRelVsTruth_fit->SetTitle((";" + varName + "_{truth} ;" + relLbl).c_str());

    return p;
}

// Build standard summary graph using sample Mean (bias) and sample RMS (resolution) per slice
static void BuildGraphs(ResPlots& p) {
    const int ny = (int)p.edges_yaml.size() - 1;
    TGraphErrors* g = p.gRelVsTruth;
    g->Set(0);
    int ip = 0;
    for (int ib = 0; ib < ny; ++ib) {
        TH1D* hs = p.hSlices[ib];
        if (!hs || hs->GetEntries() <= 0) continue;
        double xcen = 0.5 * (p.edges_yaml[ib] + p.edges_yaml[ib + 1]);
        double ex = 0.5 * (p.edges_yaml[ib + 1] - p.edges_yaml[ib]);
        g->SetPoint(ip, xcen, hs->GetMean());
        g->SetPointError(ip, ex, hs->GetRMS());
        ++ip;
    }
    styleGraph(g);
}

// Build fitted summary graph using DSCB core mu (bias) and core sigma (resolution) per slice
static void BuildGraphsFit(ResPlots& p, double thresholdFrac, int minBins, double fitRangeLo, double fitRangeHi) {
    const int ny = (int)p.edges_yaml.size() - 1;
    TGraphErrors* g = p.gRelVsTruth_fit;
    g->Set(0);
    int ip = 0;
    for (int ib = 0; ib < ny; ++ib) {
        TH1D* hs = p.hSlices[ib];
        if (!hs || hs->GetEntries() <= 0) continue;

        TH1D* hz = makeZoomedSlice(hs, thresholdFrac, minBins);
        if (!hz) continue;

        double xlo = std::max(hz->GetXaxis()->GetBinLowEdge(1), fitRangeLo);
        double xhi = std::min(hz->GetXaxis()->GetBinUpEdge(hz->GetNbinsX()), fitRangeHi);
        TF1* f = makeDSCB("dscb_bgfit_" + std::to_string(ib), hz, xlo, xhi);
        hz->Fit(f, "RQ0");

        double mu = f->GetParameter(1), sigma = std::abs(f->GetParameter(2));
        double xcen = 0.5 * (p.edges_yaml[ib] + p.edges_yaml[ib + 1]);
        double ex = 0.5 * (p.edges_yaml[ib + 1] - p.edges_yaml[ib]);

        g->SetPoint(ip, xcen, mu);
        g->SetPointError(ip, ex, sigma);
        ++ip;
        delete f; delete hz;
    }
    styleGraph(g);
}

// ------------------------------------------------------------------------------
// Canvas Plotting & Figure Generation Routines
// ------------------------------------------------------------------------------

// Draw and save fine Truth 1D distribution
static void drawTruth(const ResPlots& p, const std::string& varName, const std::string& axisLabel, double plotMin, double plotMax, bool logScaleX, bool legendOnRight, const std::string& outdir, const std::string& logo = "", const std::string& infile = "", const std::string& hdrLabel = "") {
    TCanvas c(("c" + varName + "_truth").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();
    c.SetLogy();
    styleTruth(p.hTruth_fine);
    p.hTruth_fine->GetXaxis()->SetTitle(axisLabel.c_str());
    p.hTruth_fine->GetXaxis()->SetRangeUser(plotMin, plotMax);
    p.hTruth_fine->GetXaxis()->SetTitleOffset(1.4);
    p.hTruth_fine->GetYaxis()->SetTitle("Number of events");
    fixYmax(c, {p.hTruth_fine}, 10);

    double lx1 = legendOnRight ? 0.70 : 0.17, lx2 = legendOnRight ? 0.93 : 0.53;
    TLegend leg(lx1, 0.80, lx2, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(p.hTruth_fine, "Truth", "l");
    leg.Draw();
    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/" + varName + "_truth.png").c_str());
}

// Draw and save fine Reconstructed 1D distribution
static void drawReco(const ResPlots& p, const std::string& varName, const std::string& axisLabel, double plotMin, double plotMax, bool logScaleX, bool legendOnRight, const std::string& outdir, const std::string& logo = "", const std::string& infile = "", const std::string& hdrLabel = "") {
    TCanvas c(("c" + varName + "_reco").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();
    c.SetLogy();
    styleReco(p.hReco_fine);
    p.hReco_fine->GetXaxis()->SetTitle((axisLabel + "_{Reco} ").c_str());
    p.hReco_fine->GetYaxis()->SetTitle("Number of events");
    p.hReco_fine->GetXaxis()->SetRangeUser(plotMin, plotMax);
    p.hReco_fine->GetXaxis()->SetTitleOffset(1.4);
    fixYmax(c, {p.hReco_fine}, 10);

    double lx1 = legendOnRight ? 0.70 : 0.17, lx2 = legendOnRight ? 0.93 : 0.53;
    TLegend leg(lx1, 0.80, lx2, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(p.hReco_fine, "Reco", "l");
    leg.Draw();
    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/" + varName + "_reco.png").c_str());
}

// Draw and save overlay comparison between Truth and Reco distributions
static void drawTruthAndReco(const ResPlots& p, const std::string& varName, const std::string& axisLabel, double plotMin, double plotMax, bool logScaleX, bool legendOnRight, const std::string& outdir, const std::string& logo = "", const std::string& infile = "", const std::string& hdrLabel = "") {
    TCanvas c(("c" + varName + "_both").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();
    c.SetLogy();
    styleTruth(p.hTruth_fine);
    p.hTruth_fine->GetXaxis()->SetRangeUser(plotMin, plotMax);
    p.hTruth_fine->GetXaxis()->SetTitle(axisLabel.c_str());
    p.hTruth_fine->GetXaxis()->SetTitleOffset(1.4);
    styleReco(p.hReco_fine);
    p.hReco_fine->GetXaxis()->SetRangeUser(plotMin, plotMax);
    fixYmax(c, {p.hTruth_fine, p.hReco_fine}, 10);

    double lx1 = legendOnRight ? 0.70 : 0.17, lx2 = legendOnRight ? 0.93 : 0.53;
    TLegend leg(lx1, 0.78, lx2, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(p.hTruth_fine, "Truth", "l");
    leg.AddEntry(p.hReco_fine, "Reco", "l");
    leg.Draw();
    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/" + varName + "_truth_and_reco.png").c_str());
}

// Fit DSCB to each kinematic slice distribution and generate individual resolution canvas figures
static void drawRelResSlices(const ResPlots& p, const std::string& varName, const std::string& axisLabel, double thresholdFrac, int minBins, double fitRangeLo, double fitRangeHi, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    const int ny = (int)p.edges_yaml.size() - 1;
    gSystem->mkdir((outdir + "/Res_Bins").c_str(), kTRUE);

    for (int ib = 0; ib < ny; ++ib) {
        TH1D* h = p.hSlices[ib];
        if (!h || h->GetEntries() <= 0) continue;

        TH1D* hz = makeZoomedSlice(h, thresholdFrac, minBins);
        if (!hz) continue;

        double xlo = std::max(hz->GetXaxis()->GetBinLowEdge(1), fitRangeLo);
        double xhi = std::min(hz->GetXaxis()->GetBinUpEdge(hz->GetNbinsX()), fitRangeHi);
        TF1* f = makeDSCB("dscb_slice_" + std::to_string(ib), hz, xlo, xhi);
        hz->Fit(f, "RQ");
        f->SetRange(hz->GetXaxis()->GetXmin(), hz->GetXaxis()->GetXmax());

        double mu = f->GetParameter(1), sigma = std::abs(f->GetParameter(2));
        double chi2 = f->GetChisquare();
        int ndf = f->GetNDF();
        double chi2ndf = (ndf > 0) ? chi2 / ndf : -1.0;

        std::string cname = "cSlice_" + varName + "_bin" + std::to_string(ib);
        TCanvas c(cname.c_str(), "", 1100, 1000);
        applyPadMargins(c);
        styleReco(hz);

        double ymax = hz->GetMaximum() > 0 ? hz->GetMaximum() : 1.0;
        hz->SetMaximum(ymax * 1.5);
        hz->SetMinimum(0);
        hz->GetXaxis()->SetTitle(("(" + axisLabel + "_{Reco} - " + axisLabel + "_{Truth})/" + axisLabel + "_{Truth}").c_str());
        hz->GetYaxis()->SetTitle("Number of events");
        hz->GetXaxis()->SetTitleOffset(1.4);
        hz->Draw("axis");

        TBox* fitBox = new TBox(xlo, 0.0, xhi, ymax * 1.5);
        fitBox->SetFillColorAlpha(kYellow, 0.15); fitBox->SetFillStyle(1001); fitBox->SetLineWidth(0);
        fitBox->Draw("same");

        TLine* lineLo = new TLine(xlo, 0.0, xlo, ymax * 1.5);
        lineLo->SetLineColor(kOrange - 2); lineLo->SetLineStyle(2); lineLo->SetLineWidth(2);
        lineLo->Draw();

        TLine* lineHi = new TLine(xhi, 0.0, xhi, ymax * 1.5);
        lineHi->SetLineColor(kOrange - 2); lineHi->SetLineStyle(2); lineHi->SetLineWidth(2);
        lineHi->Draw();

        hz->Draw("hist same");
        f->Draw("same");

        h->GetXaxis()->SetRangeUser(xlo, xhi);
        double rmsFit = h->GetRMS();
        h->GetXaxis()->SetRange();

        TPaveText* pt = new TPaveText(0.18, 0.65, 0.48, 0.88, "NDC");
        pt->SetFillColor(kWhite); pt->SetFillStyle(1001); pt->SetBorderSize(1);
        pt->SetTextAlign(12); pt->SetTextSize(0.022);
        pt->AddText(Form("Mean = %.5f", h->GetMean()));
        pt->AddText(Form("RMS = %.5f", h->GetRMS()));
        pt->AddText(Form("RMS_{fit range} = %.5f", rmsFit));
        pt->AddText(Form("#mu_{fit} = %.5f", mu));
        pt->AddText(Form("#sigma_{fit}= %.5f", sigma));
        pt->AddText(ndf > 0 ? Form("#chi^{2}/ndf = %.2f / %d = %.2f", chi2, ndf, chi2ndf) : "#chi^{2}/ndf = n/a");
        pt->Draw();

        TLegend leg(0.50, 0.74, 0.94, 0.88);
        leg.SetTextSize(0.026);
        std::string lab = axisLabel + "_{truth} #in [" + fmt(p.edges_yaml[ib]) + ", " + fmt(p.edges_yaml[ib + 1]) + "] ";
        if (varName == "Q2" || varName == "W2" || varName == "mx2" || varName == "MX2") lab += "GeV^{2}";
        leg.AddEntry(hz, lab.c_str(), "l");
        leg.AddEntry(f, "DSCB fit", "l");
        leg.AddEntry(fitBox, "Fit range", "f");
        leg.Draw();

        DrawHeader(&c, logo, infile, hdrLabel);
        c.SaveAs((outdir + "/Res_Bins/relres_bin" + std::to_string(ib) + ".png").c_str());
        delete f; delete hz;
    }
}

// Fit DSCB to global relative resolution distribution across the entire acceptance
static void drawGlobalRelRes(const ResPlots& p, const std::string& varName, const std::string& axisLabel, double thresholdFrac, int minBins, double fitRangeLo, double fitRangeHi, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel, double globalFitRangeLo, double globalFitRangeHi) {
    TH1D* h = p.hRelDist;
    if (!h || h->GetEntries() <= 0) return;

    TH1D* hz = makeZoomedSlice(h, thresholdFrac, minBins);
    if (!hz) return;

    double xlo = std::max(hz->GetXaxis()->GetBinLowEdge(1), globalFitRangeLo);
    double xhi = std::min(hz->GetXaxis()->GetBinUpEdge(hz->GetNbinsX()), globalFitRangeHi);
    TF1* f = makeDSCB("dscb_global", hz, xlo, xhi);
    hz->Fit(f, "RQ");
    f->SetRange(hz->GetXaxis()->GetXmin(), hz->GetXaxis()->GetXmax());

    double mu = f->GetParameter(1), sigma = std::abs(f->GetParameter(2));
    double chi2 = f->GetChisquare();
    int ndf = f->GetNDF();
    double chi2ndf = (ndf > 0) ? chi2 / ndf : -1.0;

    std::string cname = "cGlobal_" + varName;
    TCanvas c(cname.c_str(), "", 1100, 1000);
    applyPadMargins(c);
    styleReco(hz);

    double ymax = hz->GetMaximum() > 0 ? hz->GetMaximum() : 1.0;
    hz->SetMaximum(ymax * 1.5);
    hz->SetMinimum(0);
    hz->GetXaxis()->SetTitle(("(" + axisLabel + "_{Reco} - " + axisLabel + "_{Truth})/" + axisLabel + "_{Truth}").c_str());
    hz->GetYaxis()->SetTitle("Number of events");
    hz->GetXaxis()->SetTitleOffset(1.4);
    hz->Draw("axis");

    TBox* fitBox = new TBox(xlo, 0.0, xhi, ymax * 1.5);
    fitBox->SetFillColorAlpha(kYellow, 0.15); fitBox->SetFillStyle(1001); fitBox->SetLineWidth(0);
    fitBox->Draw("same");

    TLine* lineLo = new TLine(xlo, 0.0, xlo, ymax * 1.5);
    lineLo->SetLineColor(kOrange - 2); lineLo->SetLineStyle(2); lineLo->SetLineWidth(2);
    lineLo->Draw();

    TLine* lineHi = new TLine(xhi, 0.0, xhi, ymax * 1.5);
    lineHi->SetLineColor(kOrange - 2); lineHi->SetLineStyle(2); lineHi->SetLineWidth(2);
    lineHi->Draw();

    hz->Draw("hist same");
    f->Draw("same");

    h->GetXaxis()->SetRangeUser(xlo, xhi);
    double rmsFit = h->GetRMS();
    h->GetXaxis()->SetRange();

    TPaveText* pt = new TPaveText(0.18, 0.65, 0.48, 0.88, "NDC");
    pt->SetFillColor(kWhite); pt->SetFillStyle(1001); pt->SetBorderSize(1);
    pt->SetTextAlign(12); pt->SetTextSize(0.022);
    pt->AddText(Form("Mean = %.5f", h->GetMean()));
    pt->AddText(Form("RMS = %.5f", h->GetRMS()));
    pt->AddText(Form("RMS_{fit range} = %.5f", rmsFit));
    pt->AddText(Form("#mu_{fit} = %.5f", mu));
    pt->AddText(Form("#sigma_{fit}= %.5f", sigma));
    pt->AddText(ndf > 0 ? Form("#chi^{2}/ndf = %.2f / %d = %.2f", chi2, ndf, chi2ndf) : "#chi^{2}/ndf = n/a");
    pt->Draw();

    TLegend leg(0.50, 0.74, 0.94, 0.88);
    leg.SetTextSize(0.026);
    std::string lab = "Global " + axisLabel;
    leg.AddEntry(hz, lab.c_str(), "l");
    leg.AddEntry(f, "DSCB fit", "l");
    leg.AddEntry(fitBox, "Fit range", "f");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/relres_global.png").c_str());
    delete f; delete hz;
}

// Global relative resolution drawing overload with default matching fit range bounds
static void drawGlobalRelRes(const ResPlots& p, const std::string& varName, const std::string& axisLabel, double thresholdFrac, int minBins, double fitRangeLo, double fitRangeHi, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    drawGlobalRelRes(p, varName, axisLabel, thresholdFrac, minBins, fitRangeLo, fitRangeHi, outdir, logo, infile, hdrLabel, fitRangeLo, fitRangeHi);
}

// Draw summary graph showing slice Mean (bias) with RMS error bars vs truth observable
static void drawMeanRmsVsTruth(const ResPlots& p, const std::string& varName, const std::string& axisLabel, bool logScaleX, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel, double yMaxOverride = -1.0) {
    TGraphErrors* g = p.gRelVsTruth;
    if (!g || g->GetN() <= 0) return;

    gSystem->mkdir((outdir + "/RMS_MEAN").c_str(), kTRUE);
    double yMax = (yMaxOverride > 0.0) ? yMaxOverride : 0.5;

    TCanvas c(("cRelVsTruth_" + varName).c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();

    TH1D frame(("frame_" + varName + "_meanrms").c_str(), (";" + axisLabel + "_{truth} ;(" + axisLabel + "_{Reco} - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}").c_str(), ResPlots::N_FINE, p.edges_fine.data());
    frame.SetMinimum(-yMax);
    frame.SetMaximum(+yMax);
    frame.GetXaxis()->SetRangeUser(p.edges_yaml.front(), p.edges_yaml.back());
    frame.GetXaxis()->SetTitleOffset(1.4);
    frame.Draw("axis");

    TLine line(p.edges_yaml.front(), 0.0, p.edges_yaml.back(), 0.0);
    line.SetLineStyle(2); line.SetLineColor(kBlack); line.SetLineWidth(2);
    line.Draw();

    g->Draw("P same");

    TLegend leg(0.55, 0.79, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(g, "mean, err = RMS", "pl");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/RMS_MEAN/relres_meanRMS.png").c_str());
}

// Draw summary graph showing DSCB core mu (bias) with core sigma error bars vs truth observable
static void drawFitVsTruth(const ResPlots& p, const std::string& varName, const std::string& axisLabel, bool logScaleX, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel, double yMaxOverride = -1.0) {
    TGraphErrors* g = p.gRelVsTruth_fit;
    if (!g || g->GetN() <= 0) return;

    gSystem->mkdir((outdir + "/Sigma_mu_DSCB").c_str(), kTRUE);
    double yMax = (yMaxOverride > 0.0) ? yMaxOverride : 0.5;

    TCanvas c(("cFitVsTruth_" + varName).c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();

    TH1D frame(("frame_" + varName + "_fit").c_str(), (";" + axisLabel + "_{truth} ;(" + axisLabel + "_{Reco} - " + axisLabel + "_{truth})/" + axisLabel + "_{truth}").c_str(), ResPlots::N_FINE, p.edges_fine.data());
    frame.SetMinimum(-yMax);
    frame.SetMaximum(+yMax);
    frame.GetXaxis()->SetRangeUser(p.edges_yaml.front(), p.edges_yaml.back());
    frame.GetXaxis()->SetTitleOffset(1.4);
    frame.Draw("axis");

    TLine line(p.edges_yaml.front(), 0.0, p.edges_yaml.back(), 0.0);
    line.SetLineStyle(2); line.SetLineColor(kBlack); line.SetLineWidth(2);
    line.Draw();

    g->Draw("P same");

    TLegend leg(0.55, 0.79, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(g, "#mu_{DSCB}, err = #sigma_{DSCB}", "pl");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/Sigma_mu_DSCB/relres_fitDSCB.png").c_str());
}

// Draw and save YAML-binned Truth 1D distribution
static void drawTruthBinned(const ResPlots& p, const std::string& varName, const std::string& axisLabel, bool logScaleX, bool legendOnRight, const std::string& outdir, const std::string& logo = "", const std::string& infile = "", const std::string& hdrLabel = "") {
    TCanvas c(("c" + varName + "_truth_yaml").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();
    c.SetLogy();
    styleTruth(p.hTruth_yaml);
    p.hTruth_yaml->GetXaxis()->SetTitle(axisLabel.c_str());
    p.hTruth_yaml->GetXaxis()->SetRangeUser(p.edges_yaml.front(), p.edges_yaml.back());
    p.hTruth_yaml->GetXaxis()->SetTitleOffset(1.4);
    p.hTruth_yaml->GetYaxis()->SetTitle("Number of events");
    p.hTruth_yaml->SetMinimum(1.0);
    fixYmax(c, {p.hTruth_yaml}, 10, 1.0);

    double lx1 = legendOnRight ? 0.70 : 0.17, lx2 = legendOnRight ? 0.93 : 0.53;
    TLegend leg(lx1, 0.80, lx2, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(p.hTruth_yaml, "Truth", "l");
    leg.Draw();
    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/" + varName + "_truth_binned.png").c_str());
}

// Draw and save YAML-binned Reconstructed 1D distribution
static void drawRecoBinned(const ResPlots& p, const std::string& varName, const std::string& axisLabel, bool logScaleX, bool legendOnRight, const std::string& outdir, const std::string& logo = "", const std::string& infile = "", const std::string& hdrLabel = "") {
    TCanvas c(("c" + varName + "_reco_yaml").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();
    c.SetLogy();
    styleReco(p.hReco_yaml);
    p.hReco_yaml->GetXaxis()->SetTitle((axisLabel + "_{Reco} ").c_str());
    p.hReco_yaml->GetYaxis()->SetTitle("Number of events");
    p.hReco_yaml->GetXaxis()->SetRangeUser(p.edges_yaml.front(), p.edges_yaml.back());
    p.hReco_yaml->GetXaxis()->SetTitleOffset(1.4);
    p.hReco_yaml->SetMinimum(1.0);
    fixYmax(c, {p.hReco_yaml}, 10, 1.0);

    double lx1 = legendOnRight ? 0.70 : 0.17, lx2 = legendOnRight ? 0.93 : 0.53;
    TLegend leg(lx1, 0.80, lx2, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(p.hReco_yaml, "Reco", "l");
    leg.Draw();
    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/" + varName + "_reco_binned.png").c_str());
}

// Draw and save overlay comparison between YAML-binned Truth and Reco distributions
static void drawTruthAndRecoBinned(const ResPlots& p, const std::string& varName, const std::string& axisLabel, bool logScaleX, bool legendOnRight, const std::string& outdir, const std::string& logo = "", const std::string& infile = "", const std::string& hdrLabel = "") {
    TCanvas c(("c" + varName + "_both_yaml").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logScaleX) c.SetLogx();
    c.SetLogy();
    styleTruth(p.hTruth_yaml);
    p.hTruth_yaml->GetXaxis()->SetRangeUser(p.edges_yaml.front(), p.edges_yaml.back());
    p.hTruth_yaml->GetXaxis()->SetTitle(axisLabel.c_str());
    p.hTruth_yaml->GetXaxis()->SetTitleOffset(1.4);
    p.hTruth_yaml->SetMinimum(1.0);

    styleReco(p.hReco_yaml);
    p.hReco_yaml->GetXaxis()->SetRangeUser(p.edges_yaml.front(), p.edges_yaml.back());
    p.hReco_yaml->SetMinimum(1.0);

    fixYmax(c, {p.hTruth_yaml, p.hReco_yaml}, 10, 1.0);

    double lx1 = legendOnRight ? 0.70 : 0.17, lx2 = legendOnRight ? 0.93 : 0.53;
    TLegend leg(lx1, 0.78, lx2, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(p.hTruth_yaml, "Truth", "l");
    leg.AddEntry(p.hReco_yaml, "Reco", "l");
    leg.Draw();
    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/" + varName + "_truth_and_reco_binned.png").c_str());
}

// ------------------------------------------------------------------------------
// Bin Width vs Resolution Performance Validation
// ------------------------------------------------------------------------------

// Draw diagnostic banner validating bin width against physical resolution (RMS) across discrete bins:
//   - Verifies whether bin width Delta is sufficiently large relative to resolution (Delta >= 1-2 * RMS).
//   - Displays shaded resolution bands (TBox), RMS values, event counts, and width/RMS ratios per bin.
static void drawBinWidthVsResolutionBins(const ResPlots& p, const std::string& varName, const std::string& axisLabel, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    const int ny = (int)p.edges_yaml.size() - 1;
    TGraphErrors* g = p.gRelVsTruth;
    if (!g) return;

    TCanvas c(Form("cBinResBins_%s", varName.c_str()), "", 2400, 600);
    applyPadMargins(c);
    c.SetBottomMargin(0.15);
    c.SetLeftMargin(0.06);

    double max_rms_abs = 0.0;
    std::vector<double> rms_abs(ny, -1.0), rms_rel(ny, -1.0), ratios(ny, -1.0);

    for (int ib = 0; ib < ny; ++ib) {
        double xcen = 0.5 * (p.edges_yaml[ib] + p.edges_yaml[ib + 1]);
        double width = p.edges_yaml[ib + 1] - p.edges_yaml[ib];
        double rms = -1.0;
        int best_ip = -1;
        double best_dist = 1e30;
        for (int ip = 0; ip < g->GetN(); ++ip) {
            double gx = 0, gy = 0;
            g->GetPoint(ip, gx, gy);
            double dist = std::abs(gx - xcen);
            if (dist < best_dist) { best_dist = dist; best_ip = ip; }
        }
        if (best_ip >= 0 && best_dist < 0.5 * width) rms = g->GetErrorY(best_ip);
        if (rms > 0) {
            rms_abs[ib] = rms * xcen;
            rms_rel[ib] = rms;
            ratios[ib] = width / rms_abs[ib];
            if (rms_abs[ib] > max_rms_abs) max_rms_abs = rms_abs[ib];
        }
    }

    if (max_rms_abs <= 0.0) max_rms_abs = 1.0;
    double ymax = 3.0;

    TH1D frame(Form("frameBinResBins_%s", varName.c_str()), ";;", ny, 0.0, (double)ny);
    frame.SetMinimum(0.0);
    frame.SetMaximum(ymax);

    for (int ib = 0; ib < ny; ++ib) {
        frame.GetXaxis()->SetBinLabel(ib + 1, Form("[%g, %g]", p.edges_yaml[ib], p.edges_yaml[ib + 1]));
    }
    frame.GetXaxis()->SetTitleOffset(1.4);
    frame.GetXaxis()->SetTitleSize(0.055);
    frame.GetXaxis()->SetLabelSize(0.052);
    frame.GetYaxis()->SetLabelSize(0);
    frame.GetYaxis()->SetTickLength(0);
    frame.Draw("axis");

    for (int ib = 0; ib <= ny; ++ib) {
        TLine* l = new TLine((double)ib, 0.0, (double)ib, ymax);
        l->SetLineStyle(3); l->SetLineColor(kGray + 1); l->Draw();
    }

    for (int ib = 0; ib < ny; ++ib) {
        double r_abs = rms_abs[ib];
        if (r_abs <= 0.0) continue;

        double xcen = (double)ib + 0.5, rms_rel_val = rms_rel[ib];
        double yrms_cen = 1.0, yrms_lo = 0.85, yrms_hi = 1.15;

        double bin_width_phys = p.edges_yaml[ib + 1] - p.edges_yaml[ib];
        double rms_plot_width = r_abs / bin_width_phys;
        double xlo_rms = xcen - 0.5 * rms_plot_width, xhi_rms = xcen + 0.5 * rms_plot_width;

        TBox* box_rms = new TBox(xlo_rms, yrms_lo, xhi_rms, yrms_hi);
        box_rms->SetFillColor(HIST_COLOR); box_rms->SetFillStyle(3003); box_rms->SetLineColor(HIST_COLOR); box_rms->SetLineWidth(1);
        box_rms->Draw();

        TLine* l_rms = new TLine(xlo_rms, yrms_cen, xhi_rms, yrms_cen);
        l_rms->SetLineColor(HIST_COLOR); l_rms->SetLineWidth(2); l_rms->Draw();

        TLine* l_rms_tick1 = new TLine(xlo_rms, yrms_lo, xlo_rms, yrms_hi);
        l_rms_tick1->SetLineColor(HIST_COLOR); l_rms_tick1->SetLineWidth(2); l_rms_tick1->Draw();

        TLine* l_rms_tick2 = new TLine(xhi_rms, yrms_lo, xhi_rms, yrms_hi);
        l_rms_tick2->SetLineColor(HIST_COLOR); l_rms_tick2->SetLineWidth(2); l_rms_tick2->Draw();

        TLatex* tRmsLbl = new TLatex(xcen, 0.52, "RMS =");
        tRmsLbl->SetTextSize(0.032); tRmsLbl->SetTextAlign(22); tRmsLbl->SetTextColor(kBlack); tRmsLbl->Draw();

        TLatex* tRmsVal = new TLatex(xcen, 0.38, Form("%.4f", rms_rel_val));
        tRmsVal->SetTextSize(0.032); tRmsVal->SetTextAlign(22); tRmsVal->SetTextColor(kBlack); tRmsVal->Draw();

        TLatex* NEventsLbl = new TLatex(xcen, 2.0, "N_{Events} =");
        NEventsLbl->SetTextSize(0.032); NEventsLbl->SetTextAlign(22); NEventsLbl->SetTextColor(kBlack); NEventsLbl->Draw();

        double nEvents = (p.hTruth_yaml) ? p.hTruth_yaml->GetBinContent(ib + 1) : 0.0;
        TLatex* tEvt = new TLatex(xcen, 1.8, Form("%.0f", nEvents));
        tEvt->SetTextSize(0.032); tEvt->SetTextAlign(22); tEvt->SetTextColor(kBlack); tEvt->Draw();

        TLatex* tRatio = new TLatex(xcen, 2.45, Form("%.0f RMS", ratios[ib]));
        tRatio->SetTextSize(0.032); tRatio->SetTextAlign(22); tRatio->SetTextColor(kBlack); tRatio->Draw();
    }

    TLegend leg(0.35, 0.78, 0.65, 0.88);
    leg.SetTextSize(0.045);
    leg.AddEntry(g, Form("(%s) (Bin Width vs RMS)", axisLabel.c_str()), "p");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + Form("/bin_width_vs_res_bins_%s.png", varName.c_str())).c_str());
}
