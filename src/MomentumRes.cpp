// ==============================================================================
// MomentumRes.cpp
//
// Computes and visualizes reconstructed momentum and energy resolutions for
// scattered forward protons in diffractive DIS events, comparing Roman Pots (RP)
// and B0 spectrometer measurements against Monte Carlo generator truth.
// Slices resolutions across Q^2 bins and performs Double-Sided Crystal Ball
// (DSCB) parametric fits to extract peak resolution (sigma) and core bias (mu).
//
// Compilation:
//   g++ src/MomentumRes.cpp -Iinclude -lyaml-cpp -o MomentumRes $(root-config --cflags --glibs)
//
// Usage:
//   ./MomentumRes <skimmed_file.root> <config.yaml>
// ==============================================================================

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "TCanvas.h"
#include "TError.h"
#include "TF1.h"
#include "TFile.h"
#include "TGraphErrors.h"
#include "TH1.h"
#include "TLegend.h"
#include "TLine.h"
#include "TPaveText.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TTree.h"

#include "PlotHeader.hpp"

// ------------------------------------------------------------------------------
// Analysis Constants & Utility Helpers
// ------------------------------------------------------------------------------

static constexpr float  BADVAL                 = -999.0f;
static constexpr int    RELRES_FINEBINS        = 2000;
static constexpr int    RELRES_SLICE_NBINS     = 30;
static constexpr double REBIN_THRESHOLD_FRAC   = 0.01;

static inline bool good(float x) { return std::isfinite(x) && x != BADVAL; }

// Calculates relative resolution (reco - truth) / truth
static inline float relres(float reco, float truth) {
    if (!good(reco) || !good(truth) || std::abs(truth) < 1e-12f) return BADVAL;
    return (reco - truth) / truth;
}

// Formats floating point values for legend strings
static inline std::string fmt(double x) {
    std::ostringstream ss;
    ss << std::setprecision(4) << x;
    return ss.str();
}

// Locates the bin index for a given value inside an ordered edge vector
static int FindEdgeBin(const std::vector<double>& edges, float x) {
    if (!good(x) || edges.size() < 2 || x < edges.front() || x >= edges.back()) return -1;
    for (size_t i = 0; i < edges.size() - 1; ++i) {
        if (x >= edges[i] && x < edges[i + 1]) return static_cast<int>(i);
    }
    return -1;
}

// ------------------------------------------------------------------------------
// Double-Sided Crystal Ball (DSCB) Parametric Fit Function
// ------------------------------------------------------------------------------

// Evaluates a Double-Sided Crystal Ball function with independent left and right power-law tails
static double dscb(double* x, double* p) {
    const double N      = p[0];
    const double mu     = p[1];
    const double sigma  = p[2];
    const double alphaL = std::abs(p[3]);
    const double nL     = std::abs(p[4]);
    const double alphaR = std::abs(p[5]);
    const double nR     = std::abs(p[6]);

    const double t = (x[0] - mu) / sigma;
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

// Creates and initializes a ROOT TF1 object implementing the DSCB function
static TF1* makeDSCB(const std::string& name, TH1D* h, double xlo, double xhi) {
    TF1* f = new TF1(name.c_str(), dscb, xlo, xhi, 7);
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
    return f;
}

// Loads Q2 binning edges from YAML configuration
static std::vector<double> LoadConfig(const std::string& yamlFile) {
    YAML::Node root = YAML::LoadFile(yamlFile);
    if (!root["Q2_bins"] || !root["Q2_bins"].IsSequence()) {
        throw std::runtime_error("Missing 'Q2_bins' sequence in YAML file: " + yamlFile);
    }
    std::vector<double> edges;
    for (auto n : root["Q2_bins"]) edges.push_back(n.as<double>());
    if (edges.size() < 2) {
        throw std::runtime_error("'Q2_bins' must contain at least 2 entries");
    }
    return edges;
}

// ------------------------------------------------------------------------------
// Styling and Canvas Formatting Helpers
// ------------------------------------------------------------------------------

static void setupStyle() {
    gStyle->SetOptStat(0);
    gStyle->SetTitleFontSize(0.045);
    gStyle->SetPadTopMargin(0.12);
    gStyle->SetPadRightMargin(0.06);
    gStyle->SetPadLeftMargin(0.14);
    gStyle->SetPadBottomMargin(0.13);
    gStyle->SetEndErrorSize(0);
}

static inline void applyPadMargins(TCanvas& c) {
    c.SetTopMargin(0.12);
    c.SetRightMargin(0.06);
    c.SetLeftMargin(0.14);
    c.SetBottomMargin(0.13);
}

static inline void styleTruth(TH1D* h) {
    if (!h) return;
    h->SetLineColor(kBlack);
    h->SetLineWidth(3);
}

static inline void styleReco(TH1D* h, int color) {
    if (!h) return;
    h->SetLineColor(color);
    h->SetLineWidth(2);
}

static inline void styleGraph(TGraphErrors* g, int color, int markerStyle) {
    if (!g) return;
    g->SetLineColor(color);
    g->SetMarkerColor(color);
    g->SetMarkerStyle(markerStyle);
    g->SetMarkerSize(1.2);
    g->SetLineWidth(2);
}

// Automatically adjusts canvas Y-axis upper limit with safety factor
static void fixYmax(TCanvas& c, const std::vector<TH1D*>& hists, double margin = 5.0) {
    bool first = true;
    for (TH1D* h : hists) {
        if (!h) continue;
        if (first) { h->Draw("hist"); first = false; }
        else { h->Draw("hist same"); }
    }
    c.Update();
    double ymax = gPad->GetUymax();
    if (c.GetLogy()) ymax = std::pow(10.0, ymax);
    first = true;
    for (TH1D* h : hists) {
        if (!h) continue;
        h->SetMaximum(ymax * margin);
        if (first) { h->Draw("hist"); first = false; }
        else { h->Draw("hist same"); }
    }
    c.Update();
}

static inline void DrawHeader(TCanvas* c, const std::string& logo, const std::string& rootFile, const std::string& label) {
    if (!logo.empty()) DrawEPICHeader(c, logo, rootFile, label);
}

// ------------------------------------------------------------------------------
// Momentum Observable Container Structure
// ------------------------------------------------------------------------------

struct MomentumPlots {
    std::string varName;
    std::string varTitle;
    std::string varUnit;
    double plotMin = 0.0;
    double plotMax = 1.0;
    bool logScale  = false;

    TH1D* hTruth_fine = nullptr;
    std::vector<TH1D*> hReco_fine;

    TH1D* hTruth_yaml = nullptr;
    std::vector<TH1D*> hReco_yaml;

    std::vector<TH1D*> hRelDist;
    std::vector<std::vector<TH1D*>> hSlices;

    std::vector<TGraphErrors*> gRelVsTruth;
    std::vector<TGraphErrors*> gRelVsTruth_fit;

    std::vector<double> fitRangeLo;
    std::vector<double> fitRangeHi;

    std::vector<double> edges_fine;
    std::vector<double> q2edges;

    std::vector<std::string> taggerNames;
    std::vector<int> taggerColors;

    // Releases all dynamically booked histogram and graph resources
    void clear() {
        delete hTruth_fine;
        hTruth_fine = nullptr;
        delete hTruth_yaml;
        hTruth_yaml = nullptr;
        for (auto* h : hReco_fine) delete h;
        hReco_fine.clear();
        for (auto* h : hReco_yaml) delete h;
        hReco_yaml.clear();
        for (auto* h : hRelDist) delete h;
        hRelDist.clear();
        for (auto& row : hSlices) {
            for (auto* h : row) delete h;
        }
        hSlices.clear();
        for (auto* g : gRelVsTruth) delete g;
        gRelVsTruth.clear();
        for (auto* g : gRelVsTruth_fit) delete g;
        gRelVsTruth_fit.clear();
    }
};

// Initializes container histograms and graphs for momentum observable resolutions
static MomentumPlots MakemPlots(
    const std::string& varName, const std::string& varTitle,
    const std::string& varUnit, double plotMin, double plotMax, bool logScale,
    double resMin, double resMax, const std::vector<double>& fLo,
    const std::vector<double>& fHi, const std::vector<std::string>& tNames,
    const std::vector<int>& tColors, const std::vector<double>& q2edges) {

    MomentumPlots p;
    p.varName      = varName;
    p.varTitle     = varTitle;
    p.varUnit      = varUnit;
    p.plotMin      = plotMin;
    p.plotMax      = plotMax;
    p.logScale     = logScale;
    p.fitRangeLo   = fLo;
    p.fitRangeHi   = fHi;
    p.taggerNames  = tNames;
    p.taggerColors = tColors;
    p.q2edges      = q2edges;

    const int nFine = 200;
    p.edges_fine.resize(nFine + 1);
    if (logScale) {
        const double pmin = (plotMin > 0.0) ? plotMin : 1e-4;
        const double r    = std::pow(plotMax / pmin, 1.0 / nFine);
        for (int i = 0; i <= nFine; ++i) p.edges_fine[i] = pmin * std::pow(r, i);
    } else {
        const double dp = (plotMax - plotMin) / nFine;
        for (int i = 0; i <= nFine; ++i) p.edges_fine[i] = plotMin + i * dp;
    }

    p.hTruth_fine = new TH1D((varName + "_truth_fine").c_str(),
                             Form(";%s_{truth} %s;Number of events", varTitle.c_str(), varUnit.c_str()),
                             nFine, p.edges_fine.data());
    p.hTruth_fine->Sumw2(false);

    const int nq = static_cast<int>(q2edges.size()) - 1;
    p.hTruth_yaml = new TH1D((varName + "_truth_q2bins").c_str(),
                             ";Q^{2}_{truth} [GeV^{2}];Number of events", nq, q2edges.data());
    p.hTruth_yaml->Sumw2(false);

    const int nTaggers = static_cast<int>(tNames.size());
    p.hReco_fine.resize(nTaggers);
    p.hReco_yaml.resize(nTaggers);
    p.hRelDist.resize(nTaggers);
    p.hSlices.resize(nTaggers);
    p.gRelVsTruth.resize(nTaggers);
    p.gRelVsTruth_fit.resize(nTaggers);

    for (int it = 0; it < nTaggers; ++it) {
        p.hReco_fine[it] = new TH1D((varName + "_" + tNames[it] + "_fine").c_str(),
                                    Form(";%s_{%s} %s;Number of events", varTitle.c_str(), tNames[it].c_str(), varUnit.c_str()),
                                    nFine, p.edges_fine.data());
        p.hReco_fine[it]->Sumw2(false);

        p.hReco_yaml[it] = new TH1D((varName + "_" + tNames[it] + "_q2bins").c_str(),
                                    ";Q^{2}_{Reco} [GeV^{2}];Number of events", nq, q2edges.data());
        p.hReco_yaml[it]->Sumw2(false);

        const std::string tLbl   = varTitle + "_{truth}";
        const std::string rLbl   = varTitle + "_{" + tNames[it] + "}";
        const std::string relLbl = "(" + rLbl + " - " + tLbl + ")/" + tLbl;

        p.hRelDist[it] = new TH1D((varName + "_relres_" + tNames[it]).c_str(),
                                  (";" + relLbl + ";Number of events").c_str(),
                                  RELRES_FINEBINS, resMin, resMax);
        p.hRelDist[it]->Sumw2(false);

        p.hSlices[it].reserve(nq);
        for (int ib = 0; ib < nq; ++ib) {
            TH1D* hs = new TH1D((varName + "_Slice_" + tNames[it] + "_bin" + std::to_string(ib)).c_str(),
                                (";" + relLbl + ";Number of events").c_str(),
                                RELRES_FINEBINS, resMin, resMax);
            hs->Sumw2(false);
            p.hSlices[it].push_back(hs);
        }

        p.gRelVsTruth[it] = new TGraphErrors();
        p.gRelVsTruth[it]->SetName((varName + "_Graph_" + tNames[it]).c_str());
        p.gRelVsTruth[it]->SetTitle((";Q^{2}_{truth} [GeV^{2}];" + relLbl).c_str());

        p.gRelVsTruth_fit[it] = new TGraphErrors();
        p.gRelVsTruth_fit[it]->SetName((varName + "_Graph_fit_" + tNames[it]).c_str());
        p.gRelVsTruth_fit[it]->SetTitle((";Q^{2}_{truth} [GeV^{2}];" + relLbl).c_str());
    }

    return p;
}

// Produces a dynamically zoomed-in slice histogram centered on the peak core
static TH1D* makeZoomedSlice(TH1D* h) {
    if (!h || h->GetEntries() <= 0) return nullptr;

    const int nb = h->GetNbinsX();
    const double threshold = REBIN_THRESHOLD_FRAC * h->GetMaximum();

    int b0 = h->GetMaximumBin();
    if (b0 < 1) b0 = 1;
    if (b0 > nb) b0 = nb;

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
    const double halfR    = std::max(std::abs(xlo_edge), std::abs(xhi_edge));

    const double xlo_new = std::max(-halfR, h->GetXaxis()->GetBinLowEdge(1));
    const double xhi_new = std::min(+halfR, h->GetXaxis()->GetBinUpEdge(nb));

    std::string newname = std::string(h->GetName()) + "_zoom";
    TH1D* hz = new TH1D(newname.c_str(), h->GetTitle(), RELRES_SLICE_NBINS, xlo_new, xhi_new);
    hz->SetDirectory(nullptr);

    for (int bnew = 1; bnew <= RELRES_SLICE_NBINS; ++bnew) {
        double xcen = hz->GetXaxis()->GetBinCenter(bnew);
        int bold = h->GetXaxis()->FindBin(xcen);
        if (bold >= 1 && bold <= nb) hz->SetBinContent(bnew, h->GetBinContent(bold));
    }
    return hz;
}

// ------------------------------------------------------------------------------
// Resolution Graph Extraction (RMS and DSCB Fit)
// ------------------------------------------------------------------------------

static void BuildGraphs(MomentumPlots& p) {
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        const int nq = static_cast<int>(p.q2edges.size()) - 1;
        TGraphErrors* g = p.gRelVsTruth[it];
        g->Set(0);
        int ip = 0;
        for (int ib = 0; ib < nq; ++ib) {
            TH1D* hs = p.hSlices[it][ib];
            if (!hs || hs->GetEntries() <= 0) continue;
            const double xcen = 0.5 * (p.q2edges[ib] + p.q2edges[ib + 1]);
            const double ex   = 0.5 * (p.q2edges[ib + 1] - p.q2edges[ib]);
            g->SetPoint(ip, xcen, hs->GetMean());
            g->SetPointError(ip, ex, hs->GetRMS());
            ++ip;
        }
        styleGraph(g, p.taggerColors[it], 20 + static_cast<int>(it));
    }
}

static void BuildGraphsFit(MomentumPlots& p) {
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        const int nq = static_cast<int>(p.q2edges.size()) - 1;
        TGraphErrors* g = p.gRelVsTruth_fit[it];
        g->Set(0);
        int ip = 0;
        for (int ib = 0; ib < nq; ++ib) {
            TH1D* hs = p.hSlices[it][ib];
            if (!hs || hs->GetEntries() <= 0) continue;

            TH1D* hz = makeZoomedSlice(hs);
            if (!hz) continue;

            const double xlo = std::max(hz->GetXaxis()->GetBinLowEdge(1), p.fitRangeLo[it]);
            const double xhi = std::min(hz->GetXaxis()->GetBinUpEdge(hz->GetNbinsX()), p.fitRangeHi[it]);
            TF1* f = makeDSCB("dscb_bgfit_" + p.varName + "_" + p.taggerNames[it] + "_" + std::to_string(ib), hz, xlo, xhi);
            hz->Fit(f, "RQ0");

            const double mu    = f->GetParameter(1);
            const double sigma = std::abs(f->GetParameter(2));
            const double xcen  = 0.5 * (p.q2edges[ib] + p.q2edges[ib + 1]);
            const double ex    = 0.5 * (p.q2edges[ib + 1] - p.q2edges[ib]);
            g->SetPoint(ip, xcen, mu);
            g->SetPointError(ip, ex, sigma);
            ++ip;

            delete f;
            delete hz;
        }
        styleGraph(g, p.taggerColors[it], 20 + static_cast<int>(it));
    }
}

// ------------------------------------------------------------------------------
// Visualization Functions
// ------------------------------------------------------------------------------

static void drawPlot1(const MomentumPlots& p, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    TCanvas c(("c_" + p.varName + "_truth").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (p.logScale) c.SetLogx();
    c.SetLogy();

    styleTruth(p.hTruth_fine);
    p.hTruth_fine->GetXaxis()->SetRangeUser(p.edges_fine[0], p.plotMax);
    p.hTruth_fine->GetXaxis()->SetTitle(Form("%s %s", p.varTitle.c_str(), p.varUnit.c_str()));
    p.hTruth_fine->GetXaxis()->SetTitleOffset(1.4);
    fixYmax(c, {p.hTruth_fine});

    TLegend leg(0.70, 0.80, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(p.hTruth_fine, "Truth", "l");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/plot01_" + p.varName + "_truth.png").c_str());
}

static void drawPlot2(const MomentumPlots& p, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    TCanvas c(("c_" + p.varName + "_reco2").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (p.logScale) c.SetLogx();
    c.SetLogy();

    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        styleReco(p.hReco_fine[it], p.taggerColors[it]);
        p.hReco_fine[it]->GetXaxis()->SetRangeUser(p.edges_fine[0], p.plotMax);
        p.hReco_fine[it]->GetXaxis()->SetTitle(Form("%s %s", p.varTitle.c_str(), p.varUnit.c_str()));
        p.hReco_fine[it]->GetXaxis()->SetTitleOffset(1.4);
    }

    std::vector<TH1D*> hlist;
    for (size_t it = 0; it < p.taggerNames.size(); ++it) hlist.push_back(p.hReco_fine[it]);
    fixYmax(c, hlist);

    TLegend leg(0.70, 0.78, 0.93, 0.88);
    leg.SetTextSize(0.025);
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        leg.AddEntry(p.hReco_fine[it], p.taggerNames[it].c_str(), "l");
    }
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/plot02_" + p.varName + "_reco2taggers.png").c_str());
}

static void drawPlot3(const MomentumPlots& p, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    TCanvas c(("c_" + p.varName + "_all3").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (p.logScale) c.SetLogx();
    c.SetLogy();

    styleTruth(p.hTruth_fine);
    p.hTruth_fine->GetXaxis()->SetRangeUser(p.edges_fine[0], p.plotMax);
    p.hTruth_fine->GetXaxis()->SetTitle(Form("%s %s", p.varTitle.c_str(), p.varUnit.c_str()));
    p.hTruth_fine->GetXaxis()->SetTitleOffset(1.4);

    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        styleReco(p.hReco_fine[it], p.taggerColors[it]);
        p.hReco_fine[it]->GetXaxis()->SetRangeUser(p.edges_fine[0], p.plotMax);
        p.hReco_fine[it]->GetXaxis()->SetTitle(Form("%s %s", p.varTitle.c_str(), p.varUnit.c_str()));
    }

    std::vector<TH1D*> hlist = {p.hTruth_fine};
    for (size_t it = 0; it < p.taggerNames.size(); ++it) hlist.push_back(p.hReco_fine[it]);
    fixYmax(c, hlist);

    TLegend leg(0.70, 0.78, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(p.hTruth_fine, "Truth", "l");
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        leg.AddEntry(p.hReco_fine[it], p.taggerNames[it].c_str(), "l");
    }
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/plot03_" + p.varName + "_truth_and_reco.png").c_str());
}

static void drawRelResSlices(const MomentumPlots& p, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        const int nq = static_cast<int>(p.q2edges.size()) - 1;
        for (int ib = 0; ib < nq; ++ib) {
            TH1D* h = p.hSlices[it][ib];
            if (!h || h->GetEntries() <= 0) continue;

            TH1D* hz = makeZoomedSlice(h);
            if (!hz) continue;

            const double xlo = std::max(hz->GetXaxis()->GetBinLowEdge(1), p.fitRangeLo[it]);
            const double xhi = std::min(hz->GetXaxis()->GetBinUpEdge(hz->GetNbinsX()), p.fitRangeHi[it]);
            TF1* f = makeDSCB("dscb_slice_" + p.varName + "_" + p.taggerNames[it] + "_" + std::to_string(ib), hz, xlo, xhi);
            hz->Fit(f, "RQ");

            const double mu      = f->GetParameter(1);
            const double sigma   = std::abs(f->GetParameter(2));
            const double chi2    = f->GetChisquare();
            const int    ndf     = f->GetNDF();
            const double chi2ndf = (ndf > 0) ? chi2 / ndf : -1.0;

            TCanvas c(("cSlice_" + p.varName + "_" + p.taggerNames[it] + "_bin" + std::to_string(ib)).c_str(), "", 1100, 1000);
            applyPadMargins(c);
            styleReco(hz, p.taggerColors[it]);

            double ymax = hz->GetMaximum();
            if (ymax <= 0.0) ymax = 1.0;
            hz->SetMaximum(ymax * 1.5);
            hz->SetMinimum(0.0);
            hz->GetXaxis()->SetTitle(Form("(%s_{%s} - %s_{truth})/%s_{truth}",
                                          p.varTitle.c_str(), p.taggerNames[it].c_str(), p.varTitle.c_str(), p.varTitle.c_str()));
            hz->GetYaxis()->SetTitle("Number of events");
            hz->GetXaxis()->SetTitleOffset(1.4);
            hz->Draw("hist");
            f->Draw("same");

            TPaveText pt(0.67, 0.60, 0.94, 0.78, "NDC");
            pt.SetFillColor(0);
            pt.SetBorderSize(0);
            pt.SetTextAlign(22);
            pt.SetTextSize(0.025);
            pt.AddText(Form("Mean = %.5f", h->GetMean()));
            pt.AddText(Form("RMS = %.5f", h->GetRMS()));
            pt.AddText(Form("#mu_{fit} = %.5f", mu));
            pt.AddText(Form("#sigma_{fit} = %.5f", sigma));
            if (ndf > 0) pt.AddText(Form("#chi^{2}/ndf = %.2f / %d = %.2f", chi2, ndf, chi2ndf));
            else         pt.AddText("#chi^{2}/ndf = n/a");
            pt.Draw();

            TLegend leg(0.50, 0.79, 0.94, 0.88);
            leg.SetTextSize(0.026);
            std::string lab = p.taggerNames[it] + ": Q^{2}_{truth} #in [" + fmt(p.q2edges[ib]) + ", " + fmt(p.q2edges[ib + 1]) + "] GeV^{2}";
            leg.AddEntry(hz, lab.c_str(), "l");
            leg.AddEntry(f, "DSCB fit", "l");
            leg.Draw();

            const int plotIdx = 4 + static_cast<int>(it);
            const std::string fname = outdir + "/plot0" + std::to_string(plotIdx) + "_relres_" + p.varName + "_" + p.taggerNames[it] + "_bin" + std::to_string(ib) + ".png";
            DrawHeader(&c, logo, infile, hdrLabel);
            c.SaveAs(fname.c_str());

            delete f;
            delete hz;
        }
    }
}

static void drawMeanRmsVsTruth(const MomentumPlots& p, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    double yMax = 0.0;
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        TGraphErrors* g = p.gRelVsTruth[it];
        if (!g || g->GetN() <= 0) continue;
        for (int ip = 0; ip < g->GetN(); ++ip) {
            double x, y;
            g->GetPoint(ip, x, y);
            yMax = std::max(yMax, std::abs(y) + g->GetErrorY(ip));
        }
    }
    if (yMax <= 0.0) yMax = 1.0;
    yMax *= 1.2;

    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        TGraphErrors* g = p.gRelVsTruth[it];
        if (!g || g->GetN() <= 0) continue;

        TCanvas c(("cRelVsTruth_" + p.varName + "_" + p.taggerNames[it]).c_str(), "", 1100, 1000);
        applyPadMargins(c);
        c.SetLogx();

        const std::string relLbl = Form("(%s_{%s} - %s_{truth})/%s_{truth}",
                                        p.varTitle.c_str(), p.taggerNames[it].c_str(), p.varTitle.c_str(), p.varTitle.c_str());

        TH1D frame(("frame_" + p.varName + "_" + p.taggerNames[it]).c_str(),
                   (";Q^{2}_{truth} [GeV^{2}];" + relLbl).c_str(),
                   static_cast<int>(p.q2edges.size()) - 1, p.q2edges.data());
        frame.SetMinimum(-yMax);
        frame.SetMaximum(+yMax);
        frame.GetXaxis()->SetRangeUser(p.q2edges.front(), p.q2edges.back());
        frame.GetXaxis()->SetTitleOffset(1.4);
        frame.Draw("axis");

        TLine line(p.q2edges.front(), 0.0, p.q2edges.back(), 0.0);
        line.SetLineStyle(2);
        line.SetLineColor(kBlack);
        line.SetLineWidth(2);
        line.Draw();

        g->Draw("P same");

        TLegend leg(0.55, 0.79, 0.93, 0.88);
        leg.SetTextSize(0.025);
        leg.AddEntry(g, (p.taggerNames[it] + "  mean, err = RMS").c_str(), "pl");
        leg.Draw();

        const int plotIdx = 6 + static_cast<int>(it);
        DrawHeader(&c, logo, infile, hdrLabel);
        c.SaveAs((outdir + "/plot0" + std::to_string(plotIdx) + "_relres_meanRMS_" + p.varName + "_" + p.taggerNames[it] + ".png").c_str());
    }
}

static void drawFitVsTruth(const MomentumPlots& p, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        TGraphErrors* g = p.gRelVsTruth_fit[it];
        if (!g || g->GetN() <= 0) continue;

        double yMax = 0.0;
        for (int ip = 0; ip < g->GetN(); ++ip) {
            double x, y;
            g->GetPoint(ip, x, y);
            yMax = std::max(yMax, std::abs(y) + g->GetErrorY(ip));
        }
        if (yMax <= 0.0) yMax = 1.0;
        yMax *= 1.2;

        TCanvas c(("cFitVsTruth_" + p.varName + "_" + p.taggerNames[it]).c_str(), "", 1100, 1000);
        applyPadMargins(c);
        c.SetLogx();

        const std::string relLbl = Form("(%s_{%s} - %s_{truth})/%s_{truth}",
                                        p.varTitle.c_str(), p.taggerNames[it].c_str(), p.varTitle.c_str(), p.varTitle.c_str());

        TH1D frame(("frameFit_" + p.varName + "_" + p.taggerNames[it]).c_str(),
                   (";Q^{2}_{truth} [GeV^{2}];" + relLbl).c_str(),
                   static_cast<int>(p.q2edges.size()) - 1, p.q2edges.data());
        frame.SetMinimum(-yMax);
        frame.SetMaximum(+yMax);
        frame.GetXaxis()->SetRangeUser(p.q2edges.front(), p.q2edges.back());
        frame.GetXaxis()->SetTitleOffset(1.4);
        frame.Draw("axis");

        TLine line(p.q2edges.front(), 0.0, p.q2edges.back(), 0.0);
        line.SetLineStyle(2);
        line.SetLineColor(kBlack);
        line.SetLineWidth(2);
        line.Draw();

        g->Draw("P same");

        TLegend leg(0.55, 0.79, 0.93, 0.88);
        leg.SetTextSize(0.025);
        leg.AddEntry(g, (p.taggerNames[it] + "  #mu_{DSCB}, err = #sigma_{DSCB}").c_str(), "pl");
        leg.Draw();

        const int plotIdx = 8 + static_cast<int>(it);
        DrawHeader(&c, logo, infile, hdrLabel);
        c.SaveAs((outdir + "/plot0" + std::to_string(plotIdx) + "_relres_fitDSCB_" + p.varName + "_" + p.taggerNames[it] + ".png").c_str());
    }
}

static void drawPlot10(const MomentumPlots& p, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    TCanvas c(("c_" + p.varName + "_truth_yaml").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    c.SetLogx();
    c.SetLogy();

    TH1D frame("frame_plot10", ";Q^{2}_{truth} [GeV^{2}];Number of events",
               static_cast<int>(p.q2edges.size()) - 1, p.q2edges.data());
    frame.GetXaxis()->SetRangeUser(p.q2edges.front(), p.q2edges.back());
    frame.GetXaxis()->SetTitleOffset(1.4);

    styleTruth(p.hTruth_yaml);
    const double ymax = p.hTruth_yaml->GetMaximum();
    frame.SetMaximum(ymax * 10.0);
    frame.SetMinimum(0.5);
    frame.Draw("axis");

    p.hTruth_yaml->Draw("hist same");

    TLegend leg(0.70, 0.80, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(p.hTruth_yaml, "Truth", "l");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/plot10_" + p.varName + "_truth_q2bins.png").c_str());
}

static void drawPlot11(const MomentumPlots& p, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    TCanvas c(("c_" + p.varName + "_reco2_yaml").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    c.SetLogx();
    c.SetLogy();

    TH1D frame("frame_plot11", ";Q^{2}_{Reco} [GeV^{2}];Number of events",
               static_cast<int>(p.q2edges.size()) - 1, p.q2edges.data());
    frame.GetXaxis()->SetRangeUser(p.q2edges.front(), p.q2edges.back());
    frame.GetXaxis()->SetTitleOffset(1.4);

    double ymax = 0.0;
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        styleReco(p.hReco_yaml[it], p.taggerColors[it]);
        if (p.hReco_yaml[it]->GetMaximum() > ymax) ymax = p.hReco_yaml[it]->GetMaximum();
    }

    frame.SetMaximum(ymax * 10.0);
    frame.SetMinimum(0.5);
    frame.Draw("axis");

    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        p.hReco_yaml[it]->Draw("hist same");
    }

    TLegend leg(0.70, 0.78, 0.93, 0.88);
    leg.SetTextSize(0.025);
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        leg.AddEntry(p.hReco_yaml[it], p.taggerNames[it].c_str(), "l");
    }
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/plot11_" + p.varName + "_reco2taggers_q2bins.png").c_str());
}

static void drawPlot12(const MomentumPlots& p, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    TCanvas c(("c_" + p.varName + "_all3_yaml").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    c.SetLogx();
    c.SetLogy();

    TH1D frame("frame_plot12", ";Q^{2} [GeV^{2}];Number of events",
               static_cast<int>(p.q2edges.size()) - 1, p.q2edges.data());
    frame.GetXaxis()->SetRangeUser(p.q2edges.front(), p.q2edges.back());
    frame.GetXaxis()->SetTitleOffset(1.4);

    styleTruth(p.hTruth_yaml);
    double ymax = p.hTruth_yaml->GetMaximum();
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        styleReco(p.hReco_yaml[it], p.taggerColors[it]);
        if (p.hReco_yaml[it]->GetMaximum() > ymax) ymax = p.hReco_yaml[it]->GetMaximum();
    }

    frame.SetMaximum(ymax * 10.0);
    frame.SetMinimum(0.5);
    frame.Draw("axis");

    p.hTruth_yaml->Draw("hist same");
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        p.hReco_yaml[it]->Draw("hist same");
    }

    TLegend leg(0.70, 0.78, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(p.hTruth_yaml, "Truth", "l");
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        leg.AddEntry(p.hReco_yaml[it], p.taggerNames[it].c_str(), "l");
    }
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/plot12_" + p.varName + "_truth_and_reco_q2bins.png").c_str());
}

static void drawMeanRmsBoth(const MomentumPlots& p, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    double yMax = 0.0;
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        TGraphErrors* g = p.gRelVsTruth[it];
        if (!g) continue;
        for (int ip = 0; ip < g->GetN(); ++ip) {
            double x, y;
            g->GetPoint(ip, x, y);
            yMax = std::max(yMax, std::abs(y) + g->GetErrorY(ip));
        }
    }
    if (yMax <= 0.0) yMax = 1.0;
    yMax *= 1.2;

    TCanvas c(("cRelVsTruth_" + p.varName + "_both").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    c.SetLogx();

    const std::string relLbl = Form("(%s_{reco} - %s_{truth})/%s_{truth}",
                                    p.varTitle.c_str(), p.varTitle.c_str(), p.varTitle.c_str());

    TH1D frame("frame_both", (";Q^{2}_{truth} [GeV^{2}];" + relLbl).c_str(),
               static_cast<int>(p.q2edges.size()) - 1, p.q2edges.data());
    frame.SetMinimum(-yMax);
    frame.SetMaximum(+yMax);
    frame.GetXaxis()->SetRangeUser(p.q2edges.front(), p.q2edges.back());
    frame.GetXaxis()->SetTitleOffset(1.4);
    frame.Draw("axis");

    TLine line(p.q2edges.front(), 0.0, p.q2edges.back(), 0.0);
    line.SetLineStyle(2);
    line.SetLineColor(kBlack);
    line.SetLineWidth(2);
    line.Draw();

    TLegend leg(0.55, 0.79, 0.93, 0.88);
    leg.SetTextSize(0.025);
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        TGraphErrors* g = p.gRelVsTruth[it];
        if (!g || g->GetN() <= 0) continue;
        g->Draw("P same");
        leg.AddEntry(g, (p.taggerNames[it] + "  mean, err = RMS").c_str(), "pl");
    }
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/plot13_relres_meanRMS_" + p.varName + "_both.png").c_str());
}

static void drawFitBoth(const MomentumPlots& p, const std::string& outdir, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    double yMax = 0.0;
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        TGraphErrors* g = p.gRelVsTruth_fit[it];
        if (!g) continue;
        for (int ip = 0; ip < g->GetN(); ++ip) {
            double x, y;
            g->GetPoint(ip, x, y);
            yMax = std::max(yMax, std::abs(y) + g->GetErrorY(ip));
        }
    }
    if (yMax <= 0.0) yMax = 1.0;
    yMax *= 1.2;

    TCanvas c(("cFitVsTruth_" + p.varName + "_both").c_str(), "", 1100, 1000);
    applyPadMargins(c);
    c.SetLogx();

    const std::string relLbl = Form("(%s_{reco} - %s_{truth})/%s_{truth}",
                                    p.varTitle.c_str(), p.varTitle.c_str(), p.varTitle.c_str());

    TH1D frame("frameFit_both", (";Q^{2}_{truth} [GeV^{2}];" + relLbl).c_str(),
               static_cast<int>(p.q2edges.size()) - 1, p.q2edges.data());
    frame.SetMinimum(-yMax);
    frame.SetMaximum(+yMax);
    frame.GetXaxis()->SetRangeUser(p.q2edges.front(), p.q2edges.back());
    frame.GetXaxis()->SetTitleOffset(1.4);
    frame.Draw("axis");

    TLine line(p.q2edges.front(), 0.0, p.q2edges.back(), 0.0);
    line.SetLineStyle(2);
    line.SetLineColor(kBlack);
    line.SetLineWidth(2);
    line.Draw();

    TLegend leg(0.55, 0.79, 0.93, 0.88);
    leg.SetTextSize(0.025);
    for (size_t it = 0; it < p.taggerNames.size(); ++it) {
        TGraphErrors* g = p.gRelVsTruth_fit[it];
        if (!g || g->GetN() <= 0) continue;
        g->Draw("P same");
        leg.AddEntry(g, (p.taggerNames[it] + "  #mu_{DSCB}, err = #sigma_{DSCB}").c_str(), "pl");
    }
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/plot14_relres_fitDSCB_" + p.varName + "_both.png").c_str());
}

static void drawPzEp(TH1D* hPz, TH1D* hEp, const std::string& outdir, const std::string& name, const std::string& label, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    if (!hPz || !hEp) return;
    TCanvas c(("c_" + name).c_str(), "", 1100, 1000);
    applyPadMargins(c);
    c.SetLogy();

    styleReco(hPz, kBlue + 1);
    styleReco(hEp, kRed + 1);

    hPz->GetXaxis()->SetTitle("Pz, E [GeV]");
    hPz->GetXaxis()->SetTitleOffset(1.4);

    fixYmax(c, {hPz, hEp});

    TLegend leg(0.65, 0.78, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(hPz, ("p_{z," + label + "}").c_str(), "l");
    leg.AddEntry(hEp, ("E_{" + label + "}").c_str(), "l");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/" + name + ".png").c_str());
}

static void draw1DVar(TH1D* hTruth, TH1D* hReco, const std::string& outdir, const std::string& name, const std::string& titleX, const std::string& logo, const std::string& infile, const std::string& hdrLabel, bool logX = false) {
    if (!hTruth || !hReco) return;
    TCanvas c(("c_" + name).c_str(), "", 1100, 1000);
    applyPadMargins(c);
    if (logX) c.SetLogx();

    styleTruth(hTruth);
    styleReco(hReco, kBlue + 1);

    hTruth->GetXaxis()->SetTitle(titleX.c_str());
    hTruth->GetXaxis()->SetTitleOffset(1.4);

    fixYmax(c, {hTruth, hReco});

    TLegend leg(0.70, 0.78, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(hTruth, "Truth", "l");
    leg.AddEntry(hReco, "Reco", "l");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/" + name + ".png").c_str());
}

static void draw1DVarThree(TH1D* hTruth, TH1D* hRP, TH1D* hB0, const std::string& outdir, const std::string& name, const std::string& titleX, const std::string& logo, const std::string& infile, const std::string& hdrLabel) {
    if (!hTruth || !hRP || !hB0) return;
    TCanvas c(("c_" + name).c_str(), "", 1100, 1000);
    applyPadMargins(c);
    c.SetLogy();

    styleTruth(hTruth);
    styleReco(hRP, kBlue + 1);
    styleReco(hB0, kRed + 1);

    hTruth->GetXaxis()->SetTitle(titleX.c_str());
    hTruth->GetXaxis()->SetTitleOffset(1.4);

    fixYmax(c, {hTruth, hRP, hB0});

    TLegend leg(0.70, 0.78, 0.93, 0.88);
    leg.SetTextSize(0.025);
    leg.AddEntry(hTruth, "Truth", "l");
    leg.AddEntry(hRP, "RP", "l");
    leg.AddEntry(hB0, "B0", "l");
    leg.Draw();

    DrawHeader(&c, logo, infile, hdrLabel);
    c.SaveAs((outdir + "/" + name + ".png").c_str());
}

static void RunAnalysis(MomentumPlots& p, const std::string& outdir, const std::string& logoPath, const std::string& infile, const std::string& hdrLabel) {
    std::cout << "\n==================================================\n"
              << "Running Analysis for: " << p.varName << "\n"
              << "==================================================\n";
    BuildGraphs(p);
    BuildGraphsFit(p);

    const std::string varOutdir = outdir + "/" + p.varName;
    gSystem->mkdir(varOutdir.c_str(), kTRUE);

    drawPlot1(p, varOutdir, logoPath, infile, hdrLabel);
    drawPlot2(p, varOutdir, logoPath, infile, hdrLabel);
    drawPlot3(p, varOutdir, logoPath, infile, hdrLabel);
    drawRelResSlices(p, varOutdir, logoPath, infile, hdrLabel);
    drawMeanRmsVsTruth(p, varOutdir, logoPath, infile, hdrLabel);
    drawFitVsTruth(p, varOutdir, logoPath, infile, hdrLabel);
    drawPlot10(p, varOutdir, logoPath, infile, hdrLabel);
    drawPlot11(p, varOutdir, logoPath, infile, hdrLabel);
    drawPlot12(p, varOutdir, logoPath, infile, hdrLabel);
    drawMeanRmsBoth(p, varOutdir, logoPath, infile, hdrLabel);
    drawFitBoth(p, varOutdir, logoPath, infile, hdrLabel);

    std::cout << "Ratio: bin_width(Q2) / (sigma_fit * Q2_center) for " << p.varName << "\n"
              << "==================================================\n";
    for (size_t i = 0; i < p.taggerNames.size(); ++i) {
        std::cout << "Tagger Method: " << p.taggerNames[i] << "\n";
        TGraphErrors* g = p.gRelVsTruth_fit[i];
        if (!g) continue;
        const int nq = static_cast<int>(p.q2edges.size()) - 1;
        for (int ib = 0; ib < nq; ++ib) {
            const double xcen  = 0.5 * (p.q2edges[ib] + p.q2edges[ib + 1]);
            const double width = p.q2edges[ib + 1] - p.q2edges[ib];
            bool found = false;
            double sigma = -1.0;
            for (int ip = 0; ip < g->GetN(); ++ip) {
                double gx = 0, gy = 0;
                g->GetPoint(ip, gx, gy);
                if (std::abs(gx - xcen) < 1e-3) {
                    sigma = g->GetErrorY(ip);
                    found = true;
                    break;
                }
            }
            if (found && sigma > 0.0) {
                const double sigma_abs = sigma * xcen;
                std::cout << "  Bin " << ib << " [" << p.q2edges[ib] << ", " << p.q2edges[ib + 1] << "]: "
                          << "width/sigma_abs = " << (width / sigma_abs) << "\n";
            }
        }
    }
    std::cout << "==================================================\n\n";
}

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./MomentumRes <skimmed.root> <config.yaml>\n";
        return 1;
    }

    gErrorIgnoreLevel = kWarning;

    const std::string infile = argv[1];
    const std::string yaml = argv[2];
    const std::string logoPath = "ePIC_logo.png";
    const std::string simCamp = ExtractSimulationCampaignFromFilename(infile);
    const std::string hdrLabel = simCamp.empty() ? "Simulation 26.07.1" : ("Simulation " + simCamp);

    // Extract energy tag (e.g. "10x100") from filename
    auto extractEnergyTag = [](const std::string& path) -> std::string {
        size_t slash = path.rfind('/');
        std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
        size_t s = fname.find('_');
        size_t e = fname.rfind('_');
        if (s != std::string::npos && e != std::string::npos && s != e) return fname.substr(s + 1, e - s - 1);
        return "unknown";
    };

    const std::string energyTag = extractEnergyTag(infile);
    const std::string outdir = energyTag + "/fig_MomentumRes";

    gSystem->mkdir(outdir.c_str(), kTRUE);
    setupStyle();

    std::vector<double> q2edges;
    try {
        q2edges = LoadConfig(yaml);
    } catch (const std::exception& e) {
        std::cerr << "YAML error: " << e.what() << "\n";
        return 1;
    }

    std::cout << "Loaded Q2 binning: " << q2edges.size() - 1 << " bins. Range: ["
              << q2edges.front() << ", " << q2edges.back() << "] GeV^2\n";

    double eBeamGeV = 0.0, pBeamGeV = 0.0;
    if (!ExtractBeamEnergiesFromFilename(infile, eBeamGeV, pBeamGeV)) {
        eBeamGeV = 10.0;
        pBeamGeV = 100.0;
    }

    TFile* fin = TFile::Open(infile.c_str(), "READ");
    if (!fin || fin->IsZombie()) {
        std::cerr << "Error opening file: " << infile << "\n";
        return 1;
    }

    TTree* tr = dynamic_cast<TTree*>(fin->Get("Events"));
    if (!tr) tr = dynamic_cast<TTree*>(fin->Get("events"));
    if (!tr) {
        std::cerr << "TTree 'Events'/'events' not found\n";
        fin->Close();
        delete fin;
        return 1;
    }

    // Configure forward proton detectors
    const std::vector<std::string> protTaggers = {"RP", "B0"};
    const std::vector<int> protColors = {kBlue + 1, kRed + 1};

    // Initialize resolution structures for proton pT and total energy E
    MomentumPlots p_pT = MakemPlots("pT", "p_{T}", "[GeV]", 0.0, 2.0, false, -0.5, 0.5,
                                   {-0.2, -0.1}, {0.2, 0.1}, protTaggers, protColors, q2edges);

    MomentumPlots p_E = MakemPlots("E", "E", "[GeV]", 60.0, 120.0, true, -0.05, 0.05,
                                  {-0.03, -0.01}, {0.03, 0.01}, protTaggers, protColors, q2edges);

    // Book 1D component distributions
    TH1D* h_px_truth = new TH1D("h_px_truth", ";p_{x} [GeV];Number of events", 200, -2.0, 2.0);
    TH1D* h_px_rp    = new TH1D("h_px_rp", ";p_{x} [GeV];Number of events", 200, -2.0, 2.0);
    TH1D* h_px_b0    = new TH1D("h_px_b0", ";p_{x} [GeV];Number of events", 200, -2.0, 2.0);

    TH1D* h_py_truth = new TH1D("h_py_truth", ";p_{y} [GeV];Number of events", 200, -2.0, 2.0);
    TH1D* h_py_rp    = new TH1D("h_py_rp", ";p_{y} [GeV];Number of events", 200, -2.0, 2.0);
    TH1D* h_py_b0    = new TH1D("h_py_b0", ";p_{y} [GeV];Number of events", 200, -2.0, 2.0);

    TH1D* h_sumEPz_truth = new TH1D("h_sumEPz_truth", ";#sum(E - p_{z}) [GeV];Number of events", 200, 0.0, 45.0);
    TH1D* h_sumEPz_reco  = new TH1D("h_sumEPz_reco", ";#sum(E - p_{z}) [GeV];Number of events", 200, 0.0, 45.0);

    TH1D* h_pz_truth = new TH1D("h_pz_truth", ";p_{z} [GeV];Number of events", 200, 0.0, pBeamGeV * 1.2);
    TH1D* h_pz_rp    = new TH1D("h_pz_rp", ";p_{z} [GeV];Number of events", 200, 0.0, pBeamGeV * 1.2);
    TH1D* h_pz_b0    = new TH1D("h_pz_b0", ";p_{z} [GeV];Number of events", 200, 0.0, pBeamGeV * 1.2);

    TH1D* h_Ep_truth = new TH1D("h_Ep_truth", ";E [GeV];Number of events", 200, 0.0, pBeamGeV * 1.2);
    TH1D* h_Ep_rp    = new TH1D("h_Ep_rp", ";E [GeV];Number of events", 200, 0.0, pBeamGeV * 1.2);
    TH1D* h_Ep_b0    = new TH1D("h_Ep_b0", ";E [GeV];Number of events", 200, 0.0, pBeamGeV * 1.2);

    float Q2_truth         = BADVAL;
    float sumEPz_truth     = BADVAL;
    float sumEPz_reco      = BADVAL;
    float pprime_truth_px  = BADVAL;
    float pprime_truth_py  = BADVAL;
    float pprime_truth_pz  = BADVAL;
    float E_scatt_prot     = BADVAL;

    float pprime_rp_px     = BADVAL;
    float pprime_rp_py     = BADVAL;
    float pprime_rp_pz     = BADVAL;
    float E_scatt_prot_rp  = BADVAL;

    float pprime_b0_px     = BADVAL;
    float pprime_b0_py     = BADVAL;
    float pprime_b0_pz     = BADVAL;
    float E_scatt_prot_b0  = BADVAL;

    tr->SetBranchStatus("*", 0);
    auto attachBranch = [&](const char* name, void* addr) {
        if (tr->GetBranch(name)) {
            tr->SetBranchStatus(name, 1);
            tr->SetBranchAddress(name, addr);
        }
    };

    attachBranch("Q2_truth",         &Q2_truth);
    attachBranch("pprime_truth_px",  &pprime_truth_px);
    attachBranch("pprime_truth_py",  &pprime_truth_py);
    attachBranch("pprime_truth_pz",  &pprime_truth_pz);
    attachBranch("E_scatt_prot",     &E_scatt_prot);

    attachBranch("pprime_rp_px",     &pprime_rp_px);
    attachBranch("pprime_rp_py",     &pprime_rp_py);
    attachBranch("pprime_rp_pz",     &pprime_rp_pz);
    attachBranch("E_scatt_prot_rp",  &E_scatt_prot_rp);

    attachBranch("pprime_b0_px",     &pprime_b0_px);
    attachBranch("pprime_b0_py",     &pprime_b0_py);
    attachBranch("pprime_b0_pz",     &pprime_b0_pz);
    attachBranch("E_scatt_prot_b0",  &E_scatt_prot_b0);
    attachBranch("sumEPz_truth",     &sumEPz_truth);
    attachBranch("sumEPz_reco",      &sumEPz_reco);

    const Long64_t nEntries = tr->GetEntries();
    std::cout << "Processing " << nEntries << " events...\n";

    for (Long64_t ie = 0; ie < nEntries; ++ie) {
        tr->GetEntry(ie);

        if (!good(Q2_truth)) continue;

        // Calculate Proton Truth kinematics
        float pT_truth = BADVAL;
        if (good(pprime_truth_px) && good(pprime_truth_py)) {
            pT_truth = std::hypot(pprime_truth_px, pprime_truth_py);
        }

        if (good(pT_truth)) {
            p_pT.hTruth_fine->Fill(pT_truth);
            p_pT.hTruth_yaml->Fill(Q2_truth);
        }
        if (good(E_scatt_prot)) {
            p_E.hTruth_fine->Fill(E_scatt_prot);
            p_E.hTruth_yaml->Fill(Q2_truth);
        }

        // Fill Roman Pots (RP) proton measurements
        float pT_rp = BADVAL;
        if (good(pprime_rp_px) && good(pprime_rp_py)) {
            pT_rp = std::hypot(pprime_rp_px, pprime_rp_py);
        }

        if (good(pT_rp)) {
            p_pT.hReco_fine[0]->Fill(pT_rp);
            p_pT.hReco_yaml[0]->Fill(Q2_truth);
            const float rr = relres(pT_rp, pT_truth);
            if (good(rr)) {
                p_pT.hRelDist[0]->Fill(rr);
                const int ib = FindEdgeBin(q2edges, Q2_truth);
                if (ib >= 0) p_pT.hSlices[0][ib]->Fill(rr);
            }
        }
        if (good(E_scatt_prot_rp)) {
            p_E.hReco_fine[0]->Fill(E_scatt_prot_rp);
            p_E.hReco_yaml[0]->Fill(Q2_truth);
            const float rr = relres(E_scatt_prot_rp, E_scatt_prot);
            if (good(rr)) {
                p_E.hRelDist[0]->Fill(rr);
                const int ib = FindEdgeBin(q2edges, Q2_truth);
                if (ib >= 0) p_E.hSlices[0][ib]->Fill(rr);
            }
        }

        // Fill B0 spectrometer proton measurements
        float pT_b0 = BADVAL;
        if (good(pprime_b0_px) && good(pprime_b0_py)) {
            pT_b0 = std::hypot(pprime_b0_px, pprime_b0_py);
        }

        if (good(pT_b0)) {
            p_pT.hReco_fine[1]->Fill(pT_b0);
            p_pT.hReco_yaml[1]->Fill(Q2_truth);
            const float rr = relres(pT_b0, pT_truth);
            if (good(rr)) {
                p_pT.hRelDist[1]->Fill(rr);
                const int ib = FindEdgeBin(q2edges, Q2_truth);
                if (ib >= 0) p_pT.hSlices[1][ib]->Fill(rr);
            }
        }
        if (good(E_scatt_prot_b0)) {
            p_E.hReco_fine[1]->Fill(E_scatt_prot_b0);
            p_E.hReco_yaml[1]->Fill(Q2_truth);
            const float rr = relres(E_scatt_prot_b0, E_scatt_prot);
            if (good(rr)) {
                p_E.hRelDist[1]->Fill(rr);
                const int ib = FindEdgeBin(q2edges, Q2_truth);
                if (ib >= 0) p_E.hSlices[1][ib]->Fill(rr);
            }
        }

        if (good(pprime_truth_px)) h_px_truth->Fill(pprime_truth_px);
        if (good(pprime_rp_px))    h_px_rp->Fill(pprime_rp_px);
        if (good(pprime_b0_px))    h_px_b0->Fill(pprime_b0_px);

        if (good(pprime_truth_py)) h_py_truth->Fill(pprime_truth_py);
        if (good(pprime_rp_py))    h_py_rp->Fill(pprime_rp_py);
        if (good(pprime_b0_py))    h_py_b0->Fill(pprime_b0_py);

        if (good(sumEPz_truth)) h_sumEPz_truth->Fill(sumEPz_truth);
        if (good(sumEPz_reco))  h_sumEPz_reco->Fill(sumEPz_reco);

        if (good(pprime_truth_pz)) h_pz_truth->Fill(pprime_truth_pz);
        if (good(pprime_rp_pz))    h_pz_rp->Fill(pprime_rp_pz);
        if (good(pprime_b0_pz))    h_pz_b0->Fill(pprime_b0_pz);

        if (good(E_scatt_prot))    h_Ep_truth->Fill(E_scatt_prot);
        if (good(E_scatt_prot_rp)) h_Ep_rp->Fill(E_scatt_prot_rp);
        if (good(E_scatt_prot_b0)) h_Ep_b0->Fill(E_scatt_prot_b0);
    }

    std::cout << "Event loop completed. Extracting resolution profiles for pT and E...\n";
    RunAnalysis(p_pT, outdir, logoPath, infile, hdrLabel);
    RunAnalysis(p_E, outdir, logoPath, infile, hdrLabel);

    std::cout << "Rendering transverse momentum (px, py) distributions...\n";
    draw1DVarThree(h_px_truth, h_px_rp, h_px_b0, outdir, "px_proton_1d", "p_{x} [GeV]", logoPath, infile, hdrLabel);
    draw1DVarThree(h_py_truth, h_py_rp, h_py_b0, outdir, "py_proton_1d", "p_{y} [GeV]", logoPath, infile, hdrLabel);

    std::cout << "Rendering pz vs Ep distributions...\n";
    drawPzEp(h_pz_truth, h_Ep_truth, outdir, "pz_Ep_truth_1d", "truth", logoPath, infile, hdrLabel);
    drawPzEp(h_pz_rp, h_Ep_rp, outdir, "pz_Ep_RP_1d", "RP", logoPath, infile, hdrLabel);
    drawPzEp(h_pz_b0, h_Ep_b0, outdir, "pz_Ep_B0_1d", "B0", logoPath, infile, hdrLabel);

    std::cout << "Rendering sum(E - Pz) distributions...\n";
    draw1DVar(h_sumEPz_truth, h_sumEPz_reco, outdir, "sumEPz_1d", "#sum(E - p_{z}) [GeV]", logoPath, infile, hdrLabel, false);
    draw1DVar(h_sumEPz_truth, h_sumEPz_reco, outdir, "sumEPz", "#sum(E - p_{z}) [GeV]", logoPath, infile, hdrLabel, true);

    // Release all dynamically allocated histogram memory
    delete h_px_truth;
    delete h_px_rp;
    delete h_px_b0;
    delete h_py_truth;
    delete h_py_rp;
    delete h_py_b0;
    delete h_sumEPz_truth;
    delete h_sumEPz_reco;
    delete h_pz_truth;
    delete h_pz_rp;
    delete h_pz_b0;
    delete h_Ep_truth;
    delete h_Ep_rp;
    delete h_Ep_b0;

    p_pT.clear();
    p_E.clear();

    fin->Close();
    delete fin;

    std::cout << "All plots saved in: " << outdir << "/\n";
    return 0;
}
