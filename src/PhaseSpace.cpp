// ==============================================================================
// PhaseSpace.cpp
//
// Produces 2D event density distributions illustrating the Monte Carlo Truth
// kinematic phase space coverage in deep inelastic scattering (DIS) variables:
//   - Q^2 vs. x_Bj, y, x_pom, beta, |t|
//   - Q^2 vs. scattered electron energy (E_e) and polar angle (theta_e)
//
// Compilation:
//   g++ src/PhaseSpace.cpp -Iinclude -o PhaseSpace $(root-config --cflags --glibs)
//
// Usage:
//   ./PhaseSpace <skimmed_file.root>
// ==============================================================================

#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "TCanvas.h"
#include "TH2.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TFile.h"
#include "TTree.h"
#include "TTreeReader.h"
#include "TTreeReaderValue.h"

#include "PlotHeader.hpp"

// ------------------------------------------------------------------------------
// Binning and Math Utilities
// ------------------------------------------------------------------------------

static constexpr float BADVAL = -999.0f;
static inline bool good(float x) { return std::isfinite(x) && x != BADVAL; }

// Generates logarithmically spaced bin edges
static std::vector<double> GetLogBins(double min_val, double max_val, int n_bins) {
    std::vector<double> bin_edges;
    if (min_val <= 0.0) {
        std::cerr << "Error: Minimum value for logarithmic binning must be > 0.\n";
        return bin_edges;
    }
    bin_edges.reserve(n_bins + 1);
    const double log_min  = std::log10(min_val);
    const double log_max  = std::log10(max_val);
    const double log_step = (log_max - log_min) / n_bins;
    for (int i = 0; i <= n_bins; ++i) {
        bin_edges.push_back(std::pow(10.0, log_min + i * log_step));
    }
    return bin_edges;
}

// Generates linearly spaced bin edges
static std::vector<double> GetLinBins(double min_val, double max_val, int n_bins) {
    std::vector<double> bin_edges;
    bin_edges.reserve(n_bins + 1);
    const double lin_step = (max_val - min_val) / n_bins;
    for (int i = 0; i <= n_bins; ++i) {
        bin_edges.push_back(min_val + i * lin_step);
    }
    return bin_edges;
}

template <typename T>
static inline T read_or_default(const std::unique_ptr<TTreeReaderValue<T>>& v, const T& def) {
    return v ? **v : def;
}

static inline bool has_branch(TTree* t, const char* name) {
    return t && t->GetBranch(name);
}

// ------------------------------------------------------------------------------
// Histogram Styling & Diagnostic Printing
// ------------------------------------------------------------------------------

// Reports populated non-zero axis ranges for 2D phase-space histograms
static void PrintNonZeroRanges(TH2D* h, const std::string& name) {
    if (!h) return;

    auto* ax = h->GetXaxis();
    auto* ay = h->GetYaxis();

    int firstX = -1, lastX = -1;
    int firstY = -1, lastY = -1;

    for (int ix = 1; ix <= ax->GetNbins(); ++ix) {
        bool nonzero = false;
        for (int iy = 1; iy <= ay->GetNbins(); ++iy) {
            if (h->GetBinContent(ix, iy) > 0.0) { nonzero = true; break; }
        }
        if (nonzero) {
            if (firstX < 0) firstX = ix;
            lastX = ix;
        }
    }

    for (int iy = 1; iy <= ay->GetNbins(); ++iy) {
        bool nonzero = false;
        for (int ix = 1; ix <= ax->GetNbins(); ++ix) {
            if (h->GetBinContent(ix, iy) > 0.0) { nonzero = true; break; }
        }
        if (nonzero) {
            if (firstY < 0) firstY = iy;
            lastY = iy;
        }
    }

    std::cout << "=== " << name << " ===\n";
    if (firstX >= 0) std::cout << "  X non-zero range: [" << ax->GetBinLowEdge(firstX) << ", " << ax->GetBinUpEdge(lastX) << "]\n";
    else             std::cout << "  X non-zero range: None\n";

    if (firstY >= 0) std::cout << "  Y non-zero range: [" << ay->GetBinLowEdge(firstY) << ", " << ay->GetBinUpEdge(lastY) << "]\n";
    else             std::cout << "  Y non-zero range: None\n";
}

// Configures standard publication aesthetics for 2D COLZ density plots
static void StyleDensityHist(TH2D* h) {
    if (!h) return;
    h->SetStats(0);
    h->SetMinimum(1.0);
    h->SetMaximum(2000.0);
    h->SetContour(120);
    h->GetZaxis()->SetTitle("Number of Events");
    h->GetXaxis()->SetTitleSize(0.05);
    h->GetXaxis()->SetLabelSize(0.042);
    h->GetXaxis()->SetTitleOffset(1.10);
    h->GetYaxis()->SetTitleSize(0.05);
    h->GetYaxis()->SetLabelSize(0.042);
    h->GetYaxis()->SetTitleOffset(1.25);
    h->GetZaxis()->SetTitleSize(0.045);
    h->GetZaxis()->SetLabelSize(0.038);
    h->GetZaxis()->SetTitleOffset(1.15);
}

// Saves a 2D density histogram to image with standard canvas margins and header banner
static void SavePlot(TH2D* h, const std::string& folder, const std::string& name,
                     bool logx, bool logy, bool logz,
                     const std::string& rootFile = "", const std::string& logoPath = "") {
    if (!h) return;

    TCanvas c("c", "", 1100, 1000);
    c.SetRightMargin(0.18);
    c.SetLeftMargin(0.14);
    c.SetBottomMargin(0.12);
    c.SetTopMargin(0.12);
    c.SetLogx(logx);
    c.SetLogy(logy);
    c.SetLogz(logz);

    StyleDensityHist(h);
    h->Draw("COLZ");

    if (!logoPath.empty()) {
        DrawEPICHeader(&c, logoPath, rootFile);
    }

    c.SaveAs((folder + "/" + name + ".png").c_str());
}

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ./PhaseSpace <skimmed_file.root>\n";
        return 1;
    }

    gStyle->SetOptStat(0);
    gStyle->SetOptTitle(0);
    gStyle->SetNumberContours(120);
    gStyle->SetPalette(kBlueRedYellow);

    const std::string infile = argv[1];
    std::string logoPath = "";
    if (!gSystem->AccessPathName("ePIC_logo.png")) {
        logoPath = "ePIC_logo.png";
    }

    // Extract collision energy tag (e.g. "10x100") from filename
    auto extractEnergyTag = [](const std::string& path) -> std::string {
        size_t slash = path.rfind('/');
        std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
        size_t s = fname.find('_');
        size_t e = fname.rfind('_');
        if (s != std::string::npos && e != std::string::npos && s != e) return fname.substr(s + 1, e - s - 1);
        return "unknown";
    };

    const std::string energyTag   = extractEnergyTag(infile);
    const std::string baseOutDir  = energyTag + "/Phasespace";
    const std::string truthOutDir = baseOutDir + "/truth";

    gSystem->mkdir(baseOutDir.c_str(), kTRUE);
    gSystem->mkdir(truthOutDir.c_str(), kTRUE);

    TFile* fIn = TFile::Open(infile.c_str(), "READ");
    if (!fIn || fIn->IsZombie()) {
        std::cerr << "Error: Cannot open " << infile << "\n";
        return 1;
    }

    TTree* tree = dynamic_cast<TTree*>(fIn->Get("Events"));
    if (!tree) tree = dynamic_cast<TTree*>(fIn->Get("events"));
    if (!tree) {
        std::cerr << "Error: TTree 'Events'/'events' not found in " << infile << "\n";
        fIn->Close();
        delete fIn;
        return 1;
    }

    TTreeReader reader(tree);

    auto q2_tru        = has_branch(tree, "Q2_truth")      ? std::make_unique<TTreeReaderValue<float>>(reader, "Q2_truth")      : nullptr;
    auto x_tru         = has_branch(tree, "x_truth")       ? std::make_unique<TTreeReaderValue<float>>(reader, "x_truth")       : nullptr;
    auto y_tru         = has_branch(tree, "y_truth")       ? std::make_unique<TTreeReaderValue<float>>(reader, "y_truth")       : nullptr;
    auto t_tru         = has_branch(tree, "t_truth")       ? std::make_unique<TTreeReaderValue<float>>(reader, "t_truth")       : nullptr;
    auto xl_tru        = has_branch(tree, "xL_truth")      ? std::make_unique<TTreeReaderValue<float>>(reader, "xL_truth")      : nullptr;
    auto e_tru         = has_branch(tree, "E_truth_e")     ? std::make_unique<TTreeReaderValue<float>>(reader, "E_truth_e")     : nullptr;
    auto theta_tru     = has_branch(tree, "theta_truth_e") ? std::make_unique<TTreeReaderValue<float>>(reader, "theta_truth_e") : nullptr;

    const auto b_q2        = GetLogBins(1.0, 1000.0, 120);
    const auto b_x         = GetLogBins(2.0e-4, 1.0, 120);
    const auto b_xp        = GetLogBins(1.0e-4, 0.5, 120);
    const auto b_be        = GetLinBins(-0.01, 1.0, 120);
    const auto b_y         = GetLinBins(-0.01, 1.0, 120);
    const auto b_t         = GetLogBins(5.0e-5, 2.0, 120);
    const auto b_ele_e     = GetLinBins(0.0, 15.0, 120);
    const auto b_ele_theta = GetLinBins(0.0, 3.15, 120);

    TH2D* h_q2x_tru          = new TH2D("h_q2x_tru",          "Event Density; x_{Bj}; Q^{2} [GeV^{2}]",            b_x.size() - 1, b_x.data(), b_q2.size() - 1, b_q2.data());
    TH2D* h_q2y_tru          = new TH2D("h_q2y_tru",          "Event Density; y; Q^{2} [GeV^{2}]",                b_y.size() - 1, b_y.data(), b_q2.size() - 1, b_q2.data());
    TH2D* h_q2xp_tru         = new TH2D("h_q2xp_tru",         "Event Density; x_{I#kern[-0.3]{P}}; Q^{2} [GeV^{2}]", b_xp.size() - 1, b_xp.data(), b_q2.size() - 1, b_q2.data());
    TH2D* h_q2be_tru         = new TH2D("h_q2be_tru",         "Event Density; #beta; Q^{2} [GeV^{2}]",            b_be.size() - 1, b_be.data(), b_q2.size() - 1, b_q2.data());
    TH2D* h_q2t_tru          = new TH2D("h_q2t_tru",          "Event Density; |t| [GeV^{2}]; Q^{2} [GeV^{2}]",    b_t.size() - 1, b_t.data(), b_q2.size() - 1, b_q2.data());
    TH2D* h_q2ele_e_tru      = new TH2D("h_q2ele_e_tru",      "Event Density; E_{e} [GeV]; Q^{2} [GeV^{2}]",      b_ele_e.size() - 1, b_ele_e.data(), b_q2.size() - 1, b_q2.data());
    TH2D* h_q2ele_theta_tru  = new TH2D("h_q2ele_theta_tru",  "Event Density; #theta_{e} [rad]; Q^{2} [GeV^{2}]",  b_ele_theta.size() - 1, b_ele_theta.data(), b_q2.size() - 1, b_q2.data());

    while (reader.Next()) {
        const float v_q2_tru        = read_or_default(q2_tru, BADVAL);
        const float v_x_tru         = read_or_default(x_tru, BADVAL);
        const float v_y_tru         = read_or_default(y_tru, BADVAL);
        const float v_t_tru         = read_or_default(t_tru, BADVAL);
        const float v_xl_tru        = read_or_default(xl_tru, BADVAL);
        const float v_ele_e_tru     = read_or_default(e_tru, BADVAL);
        const float v_ele_theta_tru = read_or_default(theta_tru, BADVAL);

        float v_xp_tru = BADVAL;
        if (good(v_xl_tru)) v_xp_tru = 1.0f - v_xl_tru;

        float v_be_tru = BADVAL;
        if (good(v_x_tru) && good(v_xl_tru) && (1.0f - v_xl_tru) > 1e-6f) {
            v_be_tru = v_x_tru / (1.0f - v_xl_tru);
        }

        if (good(v_q2_tru) && v_q2_tru > 0.0f && good(v_x_tru) && v_x_tru > 0.0f) {
            h_q2x_tru->Fill(v_x_tru, v_q2_tru);
        }
        if (good(v_q2_tru) && v_q2_tru > 0.0f && good(v_y_tru) && v_y_tru > 0.0f && v_y_tru < 1.0f) {
            h_q2y_tru->Fill(v_y_tru, v_q2_tru);
        }
        if (good(v_q2_tru) && v_q2_tru > 0.0f && good(v_xp_tru) && v_xp_tru > 0.0f) {
            h_q2xp_tru->Fill(v_xp_tru, v_q2_tru);
        }
        if (good(v_q2_tru) && v_q2_tru > 0.0f && good(v_be_tru) && v_be_tru > 0.0f && v_be_tru <= 1.0f) {
            h_q2be_tru->Fill(v_be_tru, v_q2_tru);
        }
        if (good(v_q2_tru) && v_q2_tru > 0.0f && good(v_t_tru) && v_t_tru > 0.0f) {
            h_q2t_tru->Fill(v_t_tru, v_q2_tru);
        }
        if (good(v_q2_tru) && v_q2_tru > 0.0f && good(v_ele_e_tru) && v_ele_e_tru >= 0.0f) {
            h_q2ele_e_tru->Fill(v_ele_e_tru, v_q2_tru);
        }
        if (good(v_q2_tru) && v_q2_tru > 0.0f && good(v_ele_theta_tru) && v_ele_theta_tru >= 0.0f) {
            h_q2ele_theta_tru->Fill(v_ele_theta_tru, v_q2_tru);
        }
    }

    PrintNonZeroRanges(h_q2x_tru,         "truth_Q2_vs_xbj");
    PrintNonZeroRanges(h_q2y_tru,         "truth_Q2_vs_y");
    PrintNonZeroRanges(h_q2xp_tru,        "truth_Q2_vs_xpom");
    PrintNonZeroRanges(h_q2be_tru,        "truth_Q2_vs_beta");
    PrintNonZeroRanges(h_q2t_tru,         "truth_Q2_vs_t");
    PrintNonZeroRanges(h_q2ele_e_tru,     "truth_Q2_vs_ele_E");
    PrintNonZeroRanges(h_q2ele_theta_tru, "truth_Q2_vs_ele_theta");

    SavePlot(h_q2x_tru,         truthOutDir, "Q2_vs_xbj",       true,  true, true, infile, logoPath);
    SavePlot(h_q2y_tru,         truthOutDir, "Q2_vs_y",         false, true, true, infile, logoPath);
    SavePlot(h_q2xp_tru,        truthOutDir, "Q2_vs_xpom",      true,  true, true, infile, logoPath);
    SavePlot(h_q2be_tru,        truthOutDir, "Q2_vs_beta",      false, true, true, infile, logoPath);
    SavePlot(h_q2t_tru,         truthOutDir, "Q2_vs_t",         true,  true, true, infile, logoPath);
    SavePlot(h_q2ele_e_tru,     truthOutDir, "Q2_vs_ele_E",     false, true, true, infile, logoPath);
    SavePlot(h_q2ele_theta_tru, truthOutDir, "Q2_vs_ele_theta", false, true, true, infile, logoPath);

    delete h_q2x_tru;
    delete h_q2y_tru;
    delete h_q2xp_tru;
    delete h_q2be_tru;
    delete h_q2t_tru;
    delete h_q2ele_e_tru;
    delete h_q2ele_theta_tru;

    fIn->Close();
    delete fIn;

    std::cout << "All phase space density plots successfully saved in " << truthOutDir << "/\n";
    return 0;
}