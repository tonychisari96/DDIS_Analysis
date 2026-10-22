// ==============================================================================
// CuttedPhaseSpace.cpp
//
// Generates and plots 2D kinematic phase-space event-density distributions for
// reconstructed Diffractive Deep Inelastic Scattering (DDIS) events after applying
// the full selection criteria (DIS, energy-momentum conservation, forward proton
// cuts, Roman Pots / B0 spectrometer tagging).
//
// Compilation:
//   g++ src/CuttedPhaseSpace.cpp -Iinclude -o CuttedPhaseSpace $(root-config --cflags --glibs)
//
// Usage:
//   ./CuttedPhaseSpace <skimmed_file.root>
// ==============================================================================

#include <iostream>
#include <string>
#include <cmath>
#include <vector>

#include "TFile.h"
#include "TTree.h"
#include "TTreeReader.h"
#include "TTreeReaderValue.h"
#include "TH2.h"
#include "TCanvas.h"
#include "TStyle.h"
#include "TSystem.h"

#include "PlotHeader.hpp"

// ------------------------------------------------------------------------------
// Helper Functions: Histogram Binning
// ------------------------------------------------------------------------------

// Generates logarithmically spaced bin edges between min_val and max_val
static std::vector<double> GetLogBins(double min_val, double max_val, int n_bins) {
    std::vector<double> bin_edges;
    if (min_val <= 0.0) {
        std::cerr << "GetLogBins: Minimum value for log binning must be > 0." << std::endl;
        return bin_edges;
    }
    bin_edges.reserve(n_bins + 1);
    const double log_min = std::log10(min_val);
    const double log_max = std::log10(max_val);
    const double log_step = (log_max - log_min) / n_bins;
    for (int i = 0; i <= n_bins; ++i) {
        bin_edges.push_back(std::pow(10.0, log_min + i * log_step));
    }
    return bin_edges;
}

// Generates linearly spaced bin edges between min_val and max_val
static std::vector<double> GetLinBins(double min_val, double max_val, int n_bins) {
    std::vector<double> bin_edges;
    bin_edges.reserve(n_bins + 1);
    const double lin_step = (max_val - min_val) / n_bins;
    for (int i = 0; i <= n_bins; ++i) {
        bin_edges.push_back(min_val + i * lin_step);
    }
    return bin_edges;
}

// ------------------------------------------------------------------------------
// Validation and Sanity Checks
// ------------------------------------------------------------------------------

static constexpr float BADVAL = -999.0f;

// Verifies that a kinematic variable is finite and not equal to the default BADVAL flag
static inline bool good(float x) { return std::isfinite(x) && x != BADVAL; }

// Verifies that a fractional kinematic quantity is bounded in [0, 1]
static inline bool good_unit(float x) { return good(x) && x >= 0.0f && x <= 1.0f; }

// Inspects and prints non-empty bin ranges along X and Y axes for validation
void PrintNonZeroRanges(TH2D* h, const std::string& name) {
    if (!h) return;
    auto* ax = h->GetXaxis();
    auto* ay = h->GetYaxis();
    int firstX = -1, lastX = -1, firstY = -1, lastY = -1;

    for (int ix = 1; ix <= ax->GetNbins(); ++ix) {
        for (int iy = 1; iy <= ay->GetNbins(); ++iy) {
            if (h->GetBinContent(ix, iy) > 0.0) {
                if (firstX < 0) firstX = ix;
                lastX = ix;
                break;
            }
        }
    }

    for (int iy = 1; iy <= ay->GetNbins(); ++iy) {
        for (int ix = 1; ix <= ax->GetNbins(); ++ix) {
            if (h->GetBinContent(ix, iy) > 0.0) {
                if (firstY < 0) firstY = iy;
                lastY = iy;
                break;
            }
        }
    }

    std::cout << "=== " << name << " ===\n";
    if (firstX >= 0) std::cout << "  X range non-zero: [" << ax->GetBinLowEdge(firstX) << ", " << ax->GetBinUpEdge(lastX) << "]\n";
    else std::cout << "  X range non-zero: none\n";

    if (firstY >= 0) std::cout << "  Y range non-zero: [" << ay->GetBinLowEdge(firstY) << ", " << ay->GetBinUpEdge(lastY) << "]\n";
    else std::cout << "  Y range non-zero: none\n";
}

// ------------------------------------------------------------------------------
// Styling and Plot Rendering
// ------------------------------------------------------------------------------

// Sets standardized visual attributes for 2D phase-space density plots
void StyleDensityHist(TH2D* h) {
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

// Configures pad geometry, logarithmic axes, styles, and writes plot to PNG
void SavePlot(TH2D* h, const std::string& folder, const std::string& name, bool logx, bool logy, bool logz, const std::string& rootFile = "", const std::string& logoPath = "") {
    if (!h) return;
    TCanvas c("c", "", 1100, 1000);
    gPad->SetRightMargin(0.18);
    gPad->SetLeftMargin(0.14);
    gPad->SetBottomMargin(0.12);
    gPad->SetTopMargin(0.12);
    gPad->SetLogx(logx);
    gPad->SetLogy(logy);
    gPad->SetLogz(logz);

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
        std::cerr << "Usage: ./CuttedPhaseSpace <skimmed_file.root>" << std::endl;
        return 1;
    }

    gStyle->SetOptStat(0);
    gStyle->SetOptTitle(0);
    gStyle->SetNumberContours(120);
    gStyle->SetPalette(kBlueRedYellow);

    std::string logoPath = "";
    if (!gSystem->AccessPathName("ePIC_logo.png")) {
        logoPath = "ePIC_logo.png";
    }

    // Extract beam energy tag (e.g. "18x275") from input filename "skimmed_NNxNNN_DDIS.root"
    auto extractEnergyTag = [](const std::string& path) -> std::string {
        size_t slash = path.rfind('/');
        std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
        size_t s = fname.find('_');
        size_t e = fname.rfind('_');
        if (s != std::string::npos && e != std::string::npos && s != e) return fname.substr(s + 1, e - s - 1);
        return "unknown";
    };

    const std::string energyTag = extractEnergyTag(argv[1]);
    const std::string baseOutDir = energyTag + "/figs_phasespace";
    const std::string recoOutDir = baseOutDir + "/reco";
    gSystem->mkdir(baseOutDir.c_str(), kTRUE);
    gSystem->mkdir(recoOutDir.c_str(), kTRUE);

    TFile* fIn = TFile::Open(argv[1]);
    if (!fIn || fIn->IsZombie()) {
        std::cerr << "Error: Unable to open input ROOT file: " << argv[1] << std::endl;
        return 1;
    }

    // Read the processed events tree
    TTree* tree = dynamic_cast<TTree*>(fIn->Get("events"));
    if (!tree) {
        std::cerr << "Error: TTree 'events' not found in input file.\n";
        fIn->Close();
        return 1;
    }

    TTreeReader reader(tree);

    // Kinematic variables
    TTreeReaderValue<Float_t> q2(reader, "Q2");
    TTreeReaderValue<Float_t> xbj(reader, "xbj");
    TTreeReaderValue<Float_t> y(reader, "y");
    TTreeReaderValue<Float_t> t_RP(reader, "t_RP");
    TTreeReaderValue<Float_t> t_B0(reader, "t_B0");
    TTreeReaderValue<Float_t> xpom_RP(reader, "xpom_RP");
    TTreeReaderValue<Float_t> xpom_B0(reader, "xpom_B0");
    TTreeReaderValue<Float_t> beta_RP(reader, "beta_RP");
    TTreeReaderValue<Float_t> beta_B0(reader, "beta_B0");

    // Event selection flags
    TTreeReaderValue<Bool_t> passCuts_RP(reader, "passCuts_RP");
    TTreeReaderValue<Bool_t> passCuts_B0(reader, "passCuts_B0");
    TTreeReaderValue<Bool_t> passAllCuts(reader, "passAllCuts");

    // Kinematic bin edges
    const auto b_q2 = GetLogBins(1.0, 1000.0, 100);
    const auto b_x  = GetLogBins(2.0e-4, 1.0, 100);
    const auto b_xp = GetLogBins(1.0e-3, 0.5, 100);
    const auto b_be = GetLinBins(-0.01, 1.0, 100);
    const auto b_y  = GetLinBins(-0.01, 1.0, 100);
    const auto b_t  = GetLogBins(5.0e-5, 2.0, 100);

    // 2D Phase-space event density histograms
    TH2D* h_q2x_rec  = new TH2D("h_q2x_rec",  "Event Density; x_{Bj}; Q^{2} [GeV^{2}]",              b_x.size()-1,  b_x.data(),  b_q2.size()-1, b_q2.data());
    TH2D* h_q2y_rec  = new TH2D("h_q2y_rec",  "Event Density; y; Q^{2} [GeV^{2}]",                   b_y.size()-1,  b_y.data(),  b_q2.size()-1, b_q2.data());
    TH2D* h_q2xp_rec = new TH2D("h_q2xp_rec", "Event Density; x_{I#kern[-0.3]{P}}; Q^{2} [GeV^{2}]", b_xp.size()-1, b_xp.data(), b_q2.size()-1, b_q2.data());
    TH2D* h_q2be_rec = new TH2D("h_q2be_rec", "Event Density; #beta; Q^{2} [GeV^{2}]",               b_be.size()-1, b_be.data(), b_q2.size()-1, b_q2.data());
    TH2D* h_q2t_rec  = new TH2D("h_q2t_rec",  "Event Density; |t| [GeV^{2}]; Q^{2} [GeV^{2}]",       b_t.size()-1,  b_t.data(),  b_q2.size()-1, b_q2.data());

    // Event loop
    while (reader.Next()) {
        // Enforce full DDIS selection (DIS cuts + energy-momentum balance + forward proton tagging)
        if (!(*passAllCuts)) continue;

        const float v_q2 = *q2;
        const float v_x  = *xbj;
        const float v_y  = *y;

        float v_t  = BADVAL;
        float v_xp = BADVAL;
        float v_be = BADVAL;

        if (*passCuts_RP) {
            v_t  = *t_RP;
            v_xp = *xpom_RP;
            v_be = *beta_RP;
        } else if (*passCuts_B0) {
            v_t  = *t_B0;
            v_xp = *xpom_B0;
            v_be = *beta_B0;
        }

        if (good(v_q2)) {
            if (good(v_x))  h_q2x_rec->Fill(v_x, v_q2);
            if (good(v_y))  h_q2y_rec->Fill(v_y, v_q2);
            if (good(v_xp)) h_q2xp_rec->Fill(v_xp, v_q2);
            if (good(v_be)) h_q2be_rec->Fill(v_be, v_q2);
            if (good(v_t))  h_q2t_rec->Fill(v_t, v_q2);
        }
    }

    // Print active non-zero ranges
    PrintNonZeroRanges(h_q2x_rec,  "reco_Q2_vs_xbj");
    PrintNonZeroRanges(h_q2y_rec,  "reco_Q2_vs_y");
    PrintNonZeroRanges(h_q2xp_rec, "reco_Q2_vs_xpom");
    PrintNonZeroRanges(h_q2be_rec, "reco_Q2_vs_beta");
    PrintNonZeroRanges(h_q2t_rec,  "reco_Q2_vs_t");

    // Save output figures
    SavePlot(h_q2x_rec,  recoOutDir, "Q2_vs_xbj",  true,  true, true, argv[1], logoPath);
    SavePlot(h_q2y_rec,  recoOutDir, "Q2_vs_y",    false, true, true, argv[1], logoPath);
    SavePlot(h_q2xp_rec, recoOutDir, "Q2_vs_xpom", true,  true, true, argv[1], logoPath);
    SavePlot(h_q2be_rec, recoOutDir, "Q2_vs_beta", false, true, true, argv[1], logoPath);
    SavePlot(h_q2t_rec,  recoOutDir, "Q2_vs_t",    true,  true, true, argv[1], logoPath);

    fIn->Close();
    delete fIn;
    return 0;
}
