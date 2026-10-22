// ==============================================================================
// DensityPairs.cpp
//
// Generates and plots 2D correlation and response density histograms for
// Diffractive Deep Inelastic Scattering (DDIS) events, comparing generated (Truth)
// and reconstructed (Reco) kinematic variables across central DIS, Roman Pots (RP),
// and B0 forward spectrometers.
//
// Compilation:
//   g++ src/DensityPairs.cpp -Iinclude -o DensityPairs $(root-config --cflags --glibs)
//
// Usage:
//   ./DensityPairs <steered_file.root>
// ==============================================================================

#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "TCanvas.h"
#include "TError.h"
#include "TFile.h"
#include "TH2.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TTreeReader.h"
#include "TTreeReaderValue.h"

#include "PlotHeader.hpp"

// ------------------------------------------------------------------------------
// Helper Functions: Histogram Binning
// ------------------------------------------------------------------------------

// Generates linearly spaced bin edges between min and max
static std::vector<double> GetLinBins(double min, double max, int nbins) {
    std::vector<double> bins(nbins + 1);
    const double step = (max - min) / nbins;
    for (int i = 0; i <= nbins; ++i) bins[i] = min + i * step;
    return bins;
}

// Generates logarithmically spaced bin edges between min and max
static std::vector<double> GetLogBins(double min, double max, int nbins) {
    std::vector<double> bins(nbins + 1);
    const double logmin = std::log10(min);
    const double logmax = std::log10(max);
    const double step = (logmax - logmin) / nbins;
    for (int i = 0; i <= nbins; ++i) bins[i] = std::pow(10.0, logmin + i * step);
    return bins;
}

// ------------------------------------------------------------------------------
// Data Structures and Kinematic Families
// ------------------------------------------------------------------------------

static constexpr float BADVAL = -999.0f;

// Definition for 1D variable extraction used in pairwise correlation combinations
struct VarDef {
    std::string key;
    std::string axisTitle;
    std::vector<double> bins;
    bool logAxis;
    int family;
    std::function<float()> getValue;
};

// Definition for Reco vs Truth response pairs
struct RecoTruthPair {
    std::string key;
    std::string titleX;        // Truth axis label
    std::string titleY;        // Reco axis label
    std::vector<double> binsX; // Truth binning
    std::vector<double> binsY; // Reco binning
    bool logX;
    bool logY;
    std::function<float()> getTruth;
    std::function<float()> getReco;
    int familyX;
    int familyY;
    TH2D* h;
    std::string recoVarName;
    std::string truthVarName;
};

// Validates variable values based on physical domain and detector acceptance families
bool IsValidValue(int family, float v) {
    if (v == BADVAL || !std::isfinite(v)) return false;
    // Family 0: x_Bj, 5: Q2, 6: E, 7: theta
    if (family == 0 || family == 5 || family == 6 || family == 7) return v > 0.0f;
    // Family 1: x_pom (diffractive momentum loss fraction, domain: (0, 0.6])
    if (family == 1) return (v > 0.0f && v <= 0.6f);
    // Family 2: beta, 3: y (domain: (0, 1] with detector smearing allowance up to 1.15)
    if (family == 2 || family == 3) return (v > 0.0f && v <= 1.15f);
    // Family 4: |t|
    if (family == 4) return v > 0.0f;
    // Family 8: phi
    if (family == 8) return true;
    // Family 9: x_L (diffractive proton fraction, domain: [0.4, 1.0] with smearing up to 1.15)
    if (family == 9) return (v >= 0.4f && v <= 1.15f);
    // Family 10, 11: px, py (finite)
    if (family == 10 || family == 11) return true;
    // Family 12, 13: pz, pT
    if (family == 12 || family == 13) return v > 0.0f;
    return false;
}

// Checks if a ROOT tree branch value is finite and valid
static inline bool good_branch(TTreeReaderValue<float>& v) { return std::isfinite(*v) && *v != BADVAL; }

// ------------------------------------------------------------------------------
// Styling and Plot Rendering
// ------------------------------------------------------------------------------

// Sets standard formatting for 2D density histograms
void StyleDensityHist(TH2D* h) {
    if (!h) return;
    h->SetStats(0);
    h->SetContour(120);
    h->SetMinimum(1.0);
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

// Configures canvas margins, log scales, renders 2D COLZ map with ePIC header, and saves plot
void SavePlot(TH2D* h, const std::string& folder, const std::string& name, bool logx, bool logy, bool logz, const std::string& rootFile = "", const std::string& logoPath = "ePIC_logo.png") {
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

    DrawEPICHeader(&c, logoPath, rootFile);
    c.SaveAs((folder + "/" + name + ".png").c_str());
}

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ./DensityPairs <steered_file.root>" << std::endl;
        return 1;
    }

    gErrorIgnoreLevel = kError;
    gStyle->SetOptStat(0);
    gStyle->SetOptTitle(0);
    gStyle->SetNumberContours(120);
    gStyle->SetPalette(kBlueRedYellow);

    // Extract energy tag (e.g., "10x100") from input filename
    auto extractEnergyTag = [](const std::string& path) -> std::string {
        size_t slash = path.rfind('/');
        std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
        size_t s = fname.find('_');
        size_t e = fname.rfind('_');
        if (s != std::string::npos && e != std::string::npos && s != e) return fname.substr(s + 1, e - s - 1);
        return "unknown";
    };

    TFile* fIn = TFile::Open(argv[1]);
    if (!fIn || fIn->IsZombie()) {
        std::cerr << "Error: Unable to open input ROOT file: " << argv[1] << std::endl;
        return 1;
    }

    TTree* events = dynamic_cast<TTree*>(fIn->Get("Events"));
    bool has_B0 = false;
    if (events && events->GetBranch("t_B0")) {
        has_B0 = events->GetEntries("t_B0 > -900") >= 100;
    }

    const std::string energyTag = extractEnergyTag(argv[1]);
    double beam_energy = 100.0;
    if (energyTag == "9x275") beam_energy = 275.0;
    else if (energyTag == "9x130") beam_energy = 130.0;
    else if (energyTag == "10x100") beam_energy = 100.0;
    else {
        size_t x_pos = energyTag.find('x');
        if (x_pos != std::string::npos && x_pos + 1 < energyTag.size()) {
            try { beam_energy = std::stod(energyTag.substr(x_pos + 1)); }
            catch (...) { beam_energy = 100.0; }
        }
    }
    const double scale_E = beam_energy / 100.0;

    // Output directory hierarchy
    const std::string outDir = energyTag + "/figs_Correlations";
    gSystem->mkdir(outDir.c_str(), kTRUE);
    gSystem->mkdir((outDir + "/truth_vs_truth").c_str(), kTRUE);
    gSystem->mkdir((outDir + "/reco_vs_truth_DIS").c_str(), kTRUE);
    gSystem->mkdir((outDir + "/reco_vs_truth_RP").c_str(), kTRUE);
    gSystem->mkdir((outDir + "/reco_vs_reco_RP").c_str(), kTRUE);
    if (has_B0) {
        gSystem->mkdir((outDir + "/reco_vs_truth_B0").c_str(), kTRUE);
        gSystem->mkdir((outDir + "/reco_vs_truth_both").c_str(), kTRUE);
        gSystem->mkdir((outDir + "/reco_vs_reco_B0").c_str(), kTRUE);
        gSystem->mkdir((outDir + "/reco_vs_reco_both").c_str(), kTRUE);
    }

    TTreeReader reader("Events", fIn);

    // Global binning definitions
    const auto b_Q2         = GetLogBins(5.0, 600.0, 150);
    const auto b_x          = GetLogBins(1.0e-3, 0.20, 150);
    const auto b_y          = GetLinBins(0.0, 1.0, 150);
    const auto b_t          = GetLogBins(1.0e-5, 3.0, 150);
    const auto b_xL         = GetLinBins(0.75, 1.00, 150);
    const auto b_xpom       = GetLogBins(1.0e-4, 0.25, 150);
    const auto b_beta       = GetLinBins(0.0, 1.0, 150);
    const auto b_E          = GetLinBins(75.0 * scale_E, 100.0 * scale_E, 150);
    const auto b_theta_mrad = GetLinBins(0.0, 20.0, 150);
    const auto b_phi        = GetLinBins(-3.15, 3.15, 150);
    const auto b_px         = GetLinBins(-1.5, 1.5, 150);
    const auto b_py         = GetLinBins(-1.5, 1.5, 150);
    const auto b_pz         = GetLinBins(75.0 * scale_E, 100.0 * scale_E, 150);
    const auto b_pT         = GetLinBins(0.0, 1.6, 150);

    // RP spectrometer binning
    const auto b_t_RP          = b_t;
    const auto b_xL_RP         = b_xL;
    const auto b_xpom_RP       = b_xpom;
    const auto b_beta_RP       = b_beta;
    const auto b_E_RP          = b_E;
    const auto b_theta_mrad_RP = b_theta_mrad;
    const auto b_px_RP         = b_px;
    const auto b_py_RP         = b_py;
    const auto b_pz_RP         = b_pz;
    const auto b_pT_RP         = b_pT;

    // B0 spectrometer binning
    const auto b_t_B0          = b_t;
    const auto b_xL_B0         = b_xL;
    const auto b_xpom_B0       = b_xpom;
    const auto b_beta_B0       = b_beta;
    const auto b_E_B0          = b_E;
    const auto b_theta_mrad_B0 = b_theta_mrad;
    const auto b_px_B0         = b_px;
    const auto b_py_B0         = b_py;
    const auto b_pz_B0         = b_pz;
    const auto b_pT_B0         = b_pT;

    // Truth variable readers
    TTreeReaderValue<float> Q2_truth(reader, "Q2_truth");
    TTreeReaderValue<float> x_truth(reader, "x_truth");
    TTreeReaderValue<float> y_truth(reader, "y_truth");
    TTreeReaderValue<float> t_truth(reader, "t_truth");
    TTreeReaderValue<float> xL_truth(reader, "xL_truth");
    TTreeReaderValue<float> E_scatt_prot(reader, "E_scatt_prot");
    TTreeReaderValue<float> theta_truth_p(reader, "theta_truth_p");
    TTreeReaderValue<float> phi_truth_p(reader, "phi_truth_p");
    TTreeReaderValue<float> pprime_truth_px(reader, "pprime_truth_px");
    TTreeReaderValue<float> pprime_truth_py(reader, "pprime_truth_py");
    TTreeReaderValue<float> pprime_truth_pz(reader, "pprime_truth_pz");

    // Reco variable readers (Central DIS)
    TTreeReaderValue<float> Q2_EM(reader, "Q2_EM");
    TTreeReaderValue<float> x_EM(reader, "x_EM");
    TTreeReaderValue<float> y_EM(reader, "y_EM");

    // Reco variable readers (Roman Pots)
    TTreeReaderValue<float> t_RP(reader, "t_RP");
    TTreeReaderValue<float> xL_RP(reader, "xL_RP");
    TTreeReaderValue<float> E_scatt_prot_rp(reader, "E_scatt_prot_rp");
    TTreeReaderValue<float> theta_RP_mrad(reader, "theta_RP_mrad");
    TTreeReaderValue<float> phi_rp_p(reader, "phi_rp_p");
    TTreeReaderValue<float> pprime_rp_px(reader, "pprime_rp_px");
    TTreeReaderValue<float> pprime_rp_py(reader, "pprime_rp_py");
    TTreeReaderValue<float> pprime_rp_pz(reader, "pprime_rp_pz");
    TTreeReaderValue<bool> passRP(reader, "passRP");

    // Reco variable readers (B0 Spectrometer)
    TTreeReaderValue<float> t_B0(reader, "t_B0");
    TTreeReaderValue<float> xL_B0(reader, "xL_B0");
    TTreeReaderValue<float> E_scatt_prot_b0(reader, "E_scatt_prot_b0");
    TTreeReaderValue<float> theta_b0_p(reader, "theta_b0_p");
    TTreeReaderValue<float> phi_b0_p(reader, "phi_b0_p");
    TTreeReaderValue<float> pprime_b0_px(reader, "pprime_b0_px");
    TTreeReaderValue<float> pprime_b0_py(reader, "pprime_b0_py");
    TTreeReaderValue<float> pprime_b0_pz(reader, "pprime_b0_pz");
    TTreeReaderValue<bool> passB0(reader, "passB0");

    // Truth variable definitions
    std::vector<VarDef> truthVars = {
        {"x_Truth", "x_{Bj}^{Truth}", b_x, true, 0, [&]() { return *x_truth; }},
        {"y_Truth", "y^{Truth}", b_y, false, 3, [&]() { return *y_truth; }},
        {"t_Truth", "|t|^{Truth} [GeV^{2}]", b_t, true, 4, [&]() { return *t_truth; }},
        {"xL_Truth", "x_{L}^{Truth}", b_xL, false, 9, [&]() { return *xL_truth; }},
        {"xpom_Truth", "x_{pom}^{Truth}", b_xpom, true, 1, [&]() { return 1.0f - *xL_truth; }},
        {"beta_Truth", "#beta^{Truth}", b_beta, false, 2, [&]() { return *x_truth / (1.0f - *xL_truth); }},
        {"E_scatt_prot", "E'_{Truth} [GeV]", b_E, false, 6, [&]() { return *E_scatt_prot; }},
        {"theta_Truth_p", "#theta^{Truth} [mrad]", b_theta_mrad, false, 7, [&]() { return *theta_truth_p * 1000.0f; }},
        {"phi_Truth_p", "#phi^{Truth} [rad]", b_phi, false, 8, [&]() { return *phi_truth_p; }},
        {"pprime_Truth_px", "p_{x}^{Truth} [GeV]", b_px, false, 10, [&]() { return *pprime_truth_px; }},
        {"pprime_Truth_py", "p_{y}^{Truth} [GeV]", b_py, false, 11, [&]() { return *pprime_truth_py; }},
        {"pprime_Truth_pz", "p_{z}^{Truth} [GeV]", b_pz, false, 12, [&]() { return *pprime_truth_pz; }},
        {"pprime_Truth_pT", "p_{T}^{Truth} [GeV]", b_pT, false, 13, [&]() {
            return std::sqrt((*pprime_truth_px) * (*pprime_truth_px) + (*pprime_truth_py) * (*pprime_truth_py));
        }}
    };

    // Central DIS Reco vs Truth pairs
    std::vector<RecoTruthPair> disPairs = {
        {"Q2", "Q_{Truth}^{2} [GeV^{2}]", "Q_{reco}^{2} [GeV^{2}]", b_Q2, b_Q2, true, true,
         [&]() { return *Q2_truth; }, [&]() { return *Q2_EM; }, 5, 5, nullptr, "Q2", "Q2_Truth"},
        {"xbj", "x_{Bj}^{Truth}", "x_{Bj}^{Reco}", b_x, b_x, true, true,
         [&]() { return *x_truth; }, [&]() { return *x_EM; }, 0, 0, nullptr, "xbj", "x_Truth"},
        {"y", "y^{Truth}", "y^{Reco}", b_y, b_y, false, false,
         [&]() { return *y_truth; }, [&]() { return *y_EM; }, 3, 3, nullptr, "y", "y_Truth"}
    };

    // RP Reco vs Truth pairs
    std::vector<RecoTruthPair> rpPairs = {
        {"t", "|t|^{Truth} [GeV^{2}]", "|t|^{RP} [GeV^{2}]", b_t_RP, b_t_RP, true, true,
         [&]() { return *t_truth; }, [&]() { return *t_RP; }, 4, 4, nullptr, "t_RP", "t_Truth"},
        {"xL", "x_{L}^{Truth}", "x_{L}^{RP}", b_xL_RP, b_xL_RP, false, false,
         [&]() { return *xL_truth; }, [&]() { return *xL_RP; }, 9, 9, nullptr, "xL_RP", "xL_Truth"},
        {"xpom", "x_{pom}^{Truth}", "x_{pom}^{RP}", b_xpom_RP, b_xpom_RP, true, true,
         [&]() { return 1.0f - *xL_truth; }, [&]() { return 1.0f - *xL_RP; }, 1, 1, nullptr, "xpom_RP", "xpom_Truth"},
        {"beta", "#beta^{Truth}", "#beta^{RP}", b_beta, b_beta_RP, false, false,
         [&]() { return *x_truth / (1.0f - *xL_truth); }, [&]() { return *x_EM / (1.0f - *xL_RP); }, 2, 2, nullptr, "beta_RP", "beta_Truth"},
        {"E_scatt_prot", "E'_{Truth} [GeV]", "E'_{RP} [GeV]", b_E_RP, b_E_RP, false, false,
         [&]() { return *E_scatt_prot; }, [&]() { return *E_scatt_prot_rp; }, 6, 6, nullptr, "E_scatt_prot_rp", "E_scatt_prot_Truth"},
        {"theta_mrad", "#theta^{Truth} [mrad]", "#theta^{RP} [mrad]", b_theta_mrad_RP, b_theta_mrad_RP, false, false,
         [&]() { return *theta_truth_p * 1000.0f; }, [&]() { return *theta_RP_mrad; }, 7, 7, nullptr, "theta_RP_mrad", "theta_Truth_p"},
        {"phi_p", "#phi^{Truth} [rad]", "#phi^{RP} [rad]", b_phi, b_phi, false, false,
         [&]() { return *phi_truth_p; }, [&]() { return *phi_rp_p; }, 8, 8, nullptr, "phi_rp_p", "phi_Truth_p"},
        {"px", "p_{x}^{Truth} [GeV]", "p_{x}^{RP} [GeV]", b_px_RP, b_px_RP, false, false,
         [&]() { return *pprime_truth_px; }, [&]() { return *pprime_rp_px; }, 10, 10, nullptr, "pprime_rp_px", "pprime_Truth_px"},
        {"py", "p_{y}^{Truth} [GeV]", "p_{y}^{RP} [GeV]", b_py_RP, b_py_RP, false, false,
         [&]() { return *pprime_truth_py; }, [&]() { return *pprime_rp_py; }, 11, 11, nullptr, "pprime_rp_py", "pprime_Truth_py"},
        {"pz", "p_{z}^{Truth} [GeV]", "p_{z}^{RP} [GeV]", b_pz_RP, b_pz_RP, false, false,
         [&]() { return *pprime_truth_pz; }, [&]() { return *pprime_rp_pz; }, 12, 12, nullptr, "pprime_rp_pz", "pprime_Truth_pz"},
        {"pT", "p_{T}^{Truth} [GeV]", "p_{T}^{RP} [GeV]", b_pT_RP, b_pT_RP, false, false,
         [&]() { return std::hypot(*pprime_truth_px, *pprime_truth_py); },
         [&]() { return std::hypot(*pprime_rp_px, *pprime_rp_py); },
         13, 13, nullptr, "pprime_rp_pT", "pprime_Truth_pT"}
    };

    // B0 Reco vs Truth pairs
    std::vector<RecoTruthPair> b0Pairs = {
        {"t", "|t|^{Truth} [GeV^{2}]", "|t|^{B0} [GeV^{2}]", b_t_B0, b_t_B0, true, true,
         [&]() { return *t_truth; }, [&]() { return *t_B0; }, 4, 4, nullptr, "t_B0", "t_Truth"},
        {"xL", "x_{L}^{Truth}", "x_{L}^{B0}", b_xL_B0, b_xL_B0, false, false,
         [&]() { return *xL_truth; }, [&]() { return *xL_B0; }, 9, 9, nullptr, "xL_B0", "xL_Truth"},
        {"xpom", "x_{pom}^{Truth}", "x_{pom}^{B0}", b_xpom_B0, b_xpom_B0, true, true,
         [&]() { return 1.0f - *xL_truth; }, [&]() { return 1.0f - *xL_B0; }, 1, 1, nullptr, "xpom_B0", "xpom_Truth"},
        {"beta", "#beta^{Truth}", "#beta^{B0}", b_beta, b_beta_B0, false, false,
         [&]() { return *x_truth / (1.0f - *xL_truth); }, [&]() { return *x_EM / (1.0f - *xL_B0); }, 2, 2, nullptr, "beta_B0", "beta_Truth"},
        {"E_scatt_prot", "E'_{Truth} [GeV]", "E'_{B0} [GeV]", b_E_B0, b_E_B0, false, false,
         [&]() { return *E_scatt_prot; }, [&]() { return *E_scatt_prot_b0; }, 6, 6, nullptr, "E_scatt_prot_b0", "E_scatt_prot_Truth"},
        {"theta_mrad", "#theta^{Truth} [mrad]", "#theta^{B0} [mrad]", b_theta_mrad_B0, b_theta_mrad_B0, false, false,
         [&]() { return *theta_truth_p * 1000.0f; }, [&]() { return *theta_b0_p * 1000.0f; }, 7, 7, nullptr, "theta_b0_p_mrad", "theta_Truth_p"},
        {"phi_p", "#phi^{Truth} [rad]", "#phi^{B0} [rad]", b_phi, b_phi, false, false,
         [&]() { return *phi_truth_p; }, [&]() { return *phi_b0_p; }, 8, 8, nullptr, "phi_b0_p", "phi_Truth_p"},
        {"px", "p_{x}^{Truth} [GeV]", "p_{x}^{B0} [GeV]", b_px_B0, b_px_B0, false, false,
         [&]() { return *pprime_truth_px; }, [&]() { return *pprime_b0_px; }, 10, 10, nullptr, "pprime_b0_px", "pprime_Truth_px"},
        {"py", "p_{y}^{Truth} [GeV]", "p_{y}^{B0} [GeV]", b_py_B0, b_py_B0, false, false,
         [&]() { return *pprime_truth_py; }, [&]() { return *pprime_b0_py; }, 11, 11, nullptr, "pprime_b0_py", "pprime_Truth_py"},
        {"pz", "p_{z}^{Truth} [GeV]", "p_{z}^{B0} [GeV]", b_pz_B0, b_pz_B0, false, false,
         [&]() { return *pprime_truth_pz; }, [&]() { return *pprime_b0_pz; }, 12, 12, nullptr, "pprime_b0_pz", "pprime_Truth_pz"},
        {"pT", "p_{T}^{Truth} [GeV]", "p_{T}^{B0} [GeV]", b_pT_B0, b_pT_B0, false, false,
         [&]() { return std::hypot(*pprime_truth_px, *pprime_truth_py); },
         [&]() { return std::hypot(*pprime_b0_px, *pprime_b0_py); },
         13, 13, nullptr, "pprime_b0_pT", "pprime_Truth_pT"}
    };

    // RP Reco variables definitions for pairwise Reco vs Reco combinations
    std::vector<VarDef> rpRecoVars = {
        {"xbj", "x_{Bj}^{RP}", b_x, true, 0, [&]() { return *x_EM; }},
        {"y", "y^{RP}", b_y, false, 3, [&]() { return *y_EM; }},
        {"t", "|t|^{RP} [GeV^{2}]", b_t_RP, true, 4, [&]() { return *t_RP; }},
        {"xL", "x_{L}^{RP}", b_xL_RP, false, 9, [&]() { return *xL_RP; }},
        {"xpom", "x_{pom}^{RP}", b_xpom_RP, true, 1, [&]() { return 1.0f - *xL_RP; }},
        {"beta", "#beta^{RP}", b_beta_RP, false, 2, [&]() { return *x_EM / (1.0f - *xL_RP); }},
        {"E_scatt_prot", "E'_{RP} [GeV]", b_E_RP, false, 6, [&]() { return *E_scatt_prot_rp; }},
        {"theta_mrad", "#theta^{RP} [mrad]", b_theta_mrad_RP, false, 7, [&]() { return *theta_RP_mrad; }},
        {"phi_p", "#phi^{RP} [rad]", b_phi, false, 8, [&]() { return *phi_rp_p; }},
        {"pprime_rp_px", "p_{x}^{RP} [GeV]", b_px_RP, false, 10, [&]() { return *pprime_rp_px; }},
        {"pprime_rp_py", "p_{y}^{RP} [GeV]", b_py_RP, false, 11, [&]() { return *pprime_rp_py; }},
        {"pprime_rp_pz", "p_{z}^{RP} [GeV]", b_pz_RP, false, 12, [&]() { return *pprime_rp_pz; }},
        {"pprime_rp_pT", "p_{T}^{RP} [GeV]", b_pT_RP, false, 13, [&]() {
            return std::hypot(*pprime_rp_px, *pprime_rp_py);
        }}
    };

    // B0 Reco variables definitions for pairwise Reco vs Reco combinations
    std::vector<VarDef> b0RecoVars = {
        {"xbj", "x_{Bj}^{B0}", b_x, true, 0, [&]() { return *x_EM; }},
        {"y", "y^{B0}", b_y, false, 3, [&]() { return *y_EM; }},
        {"t", "|t|^{B0} [GeV^{2}]", b_t_B0, true, 4, [&]() { return *t_B0; }},
        {"xL", "x_{L}^{B0}", b_xL_B0, false, 9, [&]() { return *xL_B0; }},
        {"xpom", "x_{pom}^{B0}", b_xpom_B0, true, 1, [&]() { return 1.0f - *xL_B0; }},
        {"beta", "#beta^{B0}", b_beta_B0, false, 2, [&]() { return *x_EM / (1.0f - *xL_B0); }},
        {"E_scatt_prot", "E'_{B0} [GeV]", b_E_B0, false, 6, [&]() { return *E_scatt_prot_b0; }},
        {"theta_mrad", "#theta^{B0} [mrad]", b_theta_mrad_B0, false, 7, [&]() { return *theta_b0_p * 1000.0f; }},
        {"phi_p", "#phi^{B0} [rad]", b_phi, false, 8, [&]() { return *phi_b0_p; }},
        {"pprime_b0_px", "p_{x}^{B0} [GeV]", b_px_B0, false, 10, [&]() { return *pprime_b0_px; }},
        {"pprime_b0_py", "p_{y}^{B0} [GeV]", b_py_B0, false, 11, [&]() { return *pprime_b0_py; }},
        {"pprime_b0_pz", "p_{z}^{B0} [GeV]", b_pz_B0, false, 12, [&]() { return *pprime_b0_pz; }},
        {"pprime_b0_pT", "p_{T}^{B0} [GeV]", b_pT_B0, false, 13, [&]() {
            return std::hypot(*pprime_b0_px, *pprime_b0_py);
        }}
    };

    // Both (RP+B0) Reco vs Truth pairs
    std::vector<RecoTruthPair> bothPairs = {
        {"t", "|t|^{Truth} [GeV^{2}]", "|t|^{Reco} [GeV^{2}]", b_t, b_t, true, true,
         [&]() { return *t_truth; }, [&]() { return *passRP ? *t_RP : *t_B0; }, 4, 4, nullptr, "t_both", "t_Truth"},
        {"xL", "x_{L}^{Truth}", "x_{L}^{Reco}", b_xL, b_xL, false, false,
         [&]() { return *xL_truth; }, [&]() { return *passRP ? *xL_RP : *xL_B0; }, 9, 9, nullptr, "xL_both", "xL_Truth"},
        {"xpom", "x_{pom}^{Truth}", "x_{pom}^{Reco}", b_xpom, b_xpom, true, true,
         [&]() { return 1.0f - *xL_truth; }, [&]() { return *passRP ? (1.0f - *xL_RP) : (1.0f - *xL_B0); }, 1, 1, nullptr, "xpom_both", "xpom_Truth"},
        {"beta", "#beta^{Truth}", "#beta^{Reco}", b_beta, b_beta, false, false,
         [&]() { return *x_truth / (1.0f - *xL_truth); }, [&]() { return *passRP ? (*x_EM / (1.0f - *xL_RP)) : (*x_EM / (1.0f - *xL_B0)); }, 2, 2, nullptr, "beta_both", "beta_Truth"},
        {"E_scatt_prot", "E'_{Truth} [GeV]", "E'_{Reco} [GeV]", b_E, b_E, false, false,
         [&]() { return *E_scatt_prot; }, [&]() { return *passRP ? *E_scatt_prot_rp : *E_scatt_prot_b0; }, 6, 6, nullptr, "E_scatt_prot_both", "E_scatt_prot_Truth"},
        {"theta_mrad", "#theta^{Truth} [mrad]", "#theta^{Reco} [mrad]", b_theta_mrad, b_theta_mrad, false, false,
         [&]() { return *theta_truth_p * 1000.0f; }, [&]() { return *passRP ? *theta_RP_mrad : (*theta_b0_p * 1000.0f); }, 7, 7, nullptr, "theta_both_mrad", "theta_Truth_p"},
        {"phi_p", "#phi^{Truth} [rad]", "#phi^{Reco} [rad]", b_phi, b_phi, false, false,
         [&]() { return *phi_truth_p; }, [&]() { return *passRP ? *phi_rp_p : *phi_b0_p; }, 8, 8, nullptr, "phi_both_p", "phi_Truth_p"},
        {"px", "p_{x}^{Truth} [GeV]", "p_{x}^{Reco} [GeV]", b_px, b_px, false, false,
         [&]() { return *pprime_truth_px; }, [&]() { return *passRP ? *pprime_rp_px : *pprime_b0_px; }, 10, 10, nullptr, "pprime_both_px", "pprime_Truth_px"},
        {"py", "p_{y}^{Truth} [GeV]", "p_{y}^{Reco} [GeV]", b_py, b_py, false, false,
         [&]() { return *pprime_truth_py; }, [&]() { return *passRP ? *pprime_rp_py : *pprime_b0_py; }, 11, 11, nullptr, "pprime_both_py", "pprime_Truth_py"},
        {"pz", "p_{z}^{Truth} [GeV]", "p_{z}^{Reco} [GeV]", b_pz, b_pz, false, false,
         [&]() { return *pprime_truth_pz; }, [&]() { return *passRP ? *pprime_rp_pz : *pprime_b0_pz; }, 12, 12, nullptr, "pprime_both_pz", "pprime_Truth_pz"},
        {"pT", "p_{T}^{Truth} [GeV]", "p_{T}^{Reco} [GeV]", b_pT, b_pT, false, false,
         [&]() { return std::hypot(*pprime_truth_px, *pprime_truth_py); },
         [&]() { return *passRP ? std::hypot(*pprime_rp_px, *pprime_rp_py) : std::hypot(*pprime_b0_px, *pprime_b0_py); },
         13, 13, nullptr, "pprime_both_pT", "pprime_Truth_pT"}
    };

    // Both (RP+B0) Reco variables definitions for pairwise Reco vs Reco combinations
    std::vector<VarDef> bothRecoVars = {
        {"xbj", "x_{Bj}^{Reco}", b_x, true, 0, [&]() { return *x_EM; }},
        {"y", "y^{Reco}", b_y, false, 3, [&]() { return *y_EM; }},
        {"t", "|t|^{Reco} [GeV^{2}]", b_t, true, 4, [&]() { return *passRP ? *t_RP : *t_B0; }},
        {"xL", "x_{L}^{Reco}", b_xL, false, 9, [&]() { return *passRP ? *xL_RP : *xL_B0; }},
        {"xpom", "x_{pom}^{Reco}", b_xpom, true, 1, [&]() { return *passRP ? (1.0f - *xL_RP) : (1.0f - *xL_B0); }},
        {"beta", "#beta^{Reco}", b_beta, false, 2, [&]() { return *passRP ? (*x_EM / (1.0f - *xL_RP)) : (*x_EM / (1.0f - *xL_B0)); }},
        {"E_scatt_prot", "E'_{Reco} [GeV]", b_E, false, 6, [&]() { return *passRP ? *E_scatt_prot_rp : *E_scatt_prot_b0; }},
        {"theta_mrad", "#theta^{Reco} [mrad]", b_theta_mrad, false, 7, [&]() { return *passRP ? *theta_RP_mrad : (*theta_b0_p * 1000.0f); }},
        {"phi_p", "#phi^{Reco} [rad]", b_phi, false, 8, [&]() { return *passRP ? *phi_rp_p : *phi_b0_p; }},
        {"pprime_both_px", "p_{x}^{Reco} [GeV]", b_px, false, 10, [&]() { return *passRP ? *pprime_rp_px : *pprime_b0_px; }},
        {"pprime_both_py", "p_{y}^{Reco} [GeV]", b_py, false, 11, [&]() { return *passRP ? *pprime_rp_py : *pprime_b0_py; }},
        {"pprime_both_pz", "p_{z}^{Reco} [GeV]", b_pz, false, 12, [&]() { return *passRP ? *pprime_rp_pz : *pprime_b0_pz; }},
        {"pprime_both_pT", "p_{T}^{Reco} [GeV]", b_pT, false, 13, [&]() {
            return *passRP ? std::hypot(*pprime_rp_px, *pprime_rp_py) : std::hypot(*pprime_b0_px, *pprime_b0_py);
        }}
    };

    // Instantiate Truth vs Truth pairwise histograms
    std::vector<TH2D*> h_truth_vs_truth;
    for (size_t i = 0; i < truthVars.size(); ++i) {
        for (size_t j = i + 1; j < truthVars.size(); ++j) {
            std::string name = "h_truth_" + truthVars[i].key + "_vs_" + truthVars[j].key;
            std::string title = "Truth Density; " + truthVars[i].axisTitle + "; " + truthVars[j].axisTitle;
            TH2D* h = new TH2D(name.c_str(), title.c_str(), truthVars[i].bins.size() - 1, truthVars[i].bins.data(), truthVars[j].bins.size() - 1, truthVars[j].bins.data());
            h->SetDirectory(nullptr);
            h_truth_vs_truth.push_back(h);
        }
    }

    // Instantiate RP Reco vs Reco pairwise histograms
    std::vector<TH2D*> h_rp_reco_vs_reco;
    for (size_t i = 0; i < rpRecoVars.size(); ++i) {
        for (size_t j = i + 1; j < rpRecoVars.size(); ++j) {
            std::string name = "h_RP_reco_" + rpRecoVars[i].key + "_vs_" + rpRecoVars[j].key;
            std::string title = "RP Reco Density; " + rpRecoVars[i].axisTitle + "; " + rpRecoVars[j].axisTitle;
            TH2D* h = new TH2D(name.c_str(), title.c_str(), rpRecoVars[i].bins.size() - 1, rpRecoVars[i].bins.data(), rpRecoVars[j].bins.size() - 1, rpRecoVars[j].bins.data());
            h->SetDirectory(nullptr);
            h_rp_reco_vs_reco.push_back(h);
        }
    }

    // Instantiate B0 Reco vs Reco pairwise histograms
    std::vector<TH2D*> h_b0_reco_vs_reco;
    for (size_t i = 0; i < b0RecoVars.size(); ++i) {
        for (size_t j = i + 1; j < b0RecoVars.size(); ++j) {
            std::string name = "h_B0_reco_" + b0RecoVars[i].key + "_vs_" + b0RecoVars[j].key;
            std::string title = "B0 Reco Density; " + b0RecoVars[i].axisTitle + "; " + b0RecoVars[j].axisTitle;
            TH2D* h = new TH2D(name.c_str(), title.c_str(), b0RecoVars[i].bins.size() - 1, b0RecoVars[i].bins.data(), b0RecoVars[j].bins.size() - 1, b0RecoVars[j].bins.data());
            h->SetDirectory(nullptr);
            h_b0_reco_vs_reco.push_back(h);
        }
    }

    // Instantiate Both Reco vs Reco pairwise histograms
    std::vector<TH2D*> h_both_reco_vs_reco;
    for (size_t i = 0; i < bothRecoVars.size(); ++i) {
        for (size_t j = i + 1; j < bothRecoVars.size(); ++j) {
            std::string name = "h_both_reco_" + bothRecoVars[i].key + "_vs_" + bothRecoVars[j].key;
            std::string title = "Both Reco Density; " + bothRecoVars[i].axisTitle + "; " + bothRecoVars[j].axisTitle;
            TH2D* h = new TH2D(name.c_str(), title.c_str(), bothRecoVars[i].bins.size() - 1, bothRecoVars[i].bins.data(), bothRecoVars[j].bins.size() - 1, bothRecoVars[j].bins.data());
            h->SetDirectory(nullptr);
            h_both_reco_vs_reco.push_back(h);
        }
    }

    // Helper to initialize Reco vs Truth response histograms
    auto initPairs = [](std::vector<RecoTruthPair>& pairs, const std::string& prefix, const std::string& label) {
        for (auto& pair : pairs) {
            std::string histName = "h_" + prefix + "_reco_vs_truth_" + pair.key;
            std::string title = label + " Response; " + pair.titleX + "; " + pair.titleY;
            pair.h = new TH2D(histName.c_str(), title.c_str(), pair.binsX.size() - 1, pair.binsX.data(), pair.binsY.size() - 1, pair.binsY.data());
            pair.h->SetDirectory(nullptr);
        }
    };

    initPairs(disPairs, "DIS", "DIS");
    initPairs(rpPairs, "RP", "RP");
    initPairs(b0Pairs, "B0", "B0");
    initPairs(bothPairs, "both", "Both");

    std::cout << "Filling density correlation histograms..." << std::endl;

    // Event loop
    while (reader.Next()) {
        // 1. Truth vs Truth correlations
        if (good_branch(x_truth) && good_branch(y_truth)) {
            int idx = 0;
            for (size_t i = 0; i < truthVars.size(); ++i) {
                for (size_t j = i + 1; j < truthVars.size(); ++j) {
                    const float valX = truthVars[i].getValue();
                    const float valY = truthVars[j].getValue();
                    if (IsValidValue(truthVars[i].family, valX) && IsValidValue(truthVars[j].family, valY)) {
                        h_truth_vs_truth[idx]->Fill(valX, valY);
                    }
                    idx++;
                }
            }
        }

        // 2. Central DIS Reco vs Truth response
        if (good_branch(x_EM) && good_branch(y_EM) && good_branch(Q2_EM)) {
            for (auto& pair : disPairs) {
                const float valX = pair.getTruth();
                const float valY = pair.getReco();
                if (IsValidValue(pair.familyX, valX) && IsValidValue(pair.familyY, valY)) {
                    pair.h->Fill(valX, valY);
                }
            }
        }

        // 3. Roman Pots tagged events: Reco vs Truth and Reco vs Reco
        if (*passRP) {
            for (auto& pair : rpPairs) {
                const float valX = pair.getTruth();
                const float valY = pair.getReco();
                if (IsValidValue(pair.familyX, valX) && IsValidValue(pair.familyY, valY)) {
                    pair.h->Fill(valX, valY);
                }
            }
            int idx = 0;
            for (size_t i = 0; i < rpRecoVars.size(); ++i) {
                for (size_t j = i + 1; j < rpRecoVars.size(); ++j) {
                    const float valX = rpRecoVars[i].getValue();
                    const float valY = rpRecoVars[j].getValue();
                    if (IsValidValue(rpRecoVars[i].family, valX) && IsValidValue(rpRecoVars[j].family, valY)) {
                        h_rp_reco_vs_reco[idx]->Fill(valX, valY);
                    }
                    idx++;
                }
            }
        }

        // 4. B0 Spectrometer tagged events: Reco vs Truth and Reco vs Reco
        if (has_B0 && *passB0) {
            for (auto& pair : b0Pairs) {
                const float valX = pair.getTruth();
                const float valY = pair.getReco();
                if (IsValidValue(pair.familyX, valX) && IsValidValue(pair.familyY, valY)) {
                    pair.h->Fill(valX, valY);
                }
            }
            int idx = 0;
            for (size_t i = 0; i < b0RecoVars.size(); ++i) {
                for (size_t j = i + 1; j < b0RecoVars.size(); ++j) {
                    const float valX = b0RecoVars[i].getValue();
                    const float valY = b0RecoVars[j].getValue();
                    if (IsValidValue(b0RecoVars[i].family, valX) && IsValidValue(b0RecoVars[j].family, valY)) {
                        h_b0_reco_vs_reco[idx]->Fill(valX, valY);
                    }
                    idx++;
                }
            }
        }

        // 5. Combined RP + B0 tagged events: Reco vs Truth and Reco vs Reco
        if (has_B0 && (*passRP || *passB0)) {
            for (auto& pair : bothPairs) {
                const float valX = pair.getTruth();
                const float valY = pair.getReco();
                if (IsValidValue(pair.familyX, valX) && IsValidValue(pair.familyY, valY)) {
                    pair.h->Fill(valX, valY);
                }
            }
            int idx = 0;
            for (size_t i = 0; i < bothRecoVars.size(); ++i) {
                for (size_t j = i + 1; j < bothRecoVars.size(); ++j) {
                    const float valX = bothRecoVars[i].getValue();
                    const float valY = bothRecoVars[j].getValue();
                    if (IsValidValue(bothRecoVars[i].family, valX) && IsValidValue(bothRecoVars[j].family, valY)) {
                        h_both_reco_vs_reco[idx]->Fill(valX, valY);
                    }
                    idx++;
                }
            }
        }
    }

    std::cout << "Saving plots..." << std::endl;

    // Save Truth vs Truth correlations
    int idx = 0;
    for (size_t i = 0; i < truthVars.size(); ++i) {
        for (size_t j = i + 1; j < truthVars.size(); ++j) {
            std::string outName = truthVars[i].key + "_vs_" + truthVars[j].key;
            SavePlot(h_truth_vs_truth[idx], outDir + "/truth_vs_truth", outName, truthVars[i].logAxis, truthVars[j].logAxis, true, argv[1]);
            idx++;
        }
    }

    // Save Central DIS Reco vs Truth
    for (auto& pair : disPairs) {
        std::string outName = pair.recoVarName + "_vs_" + pair.truthVarName;
        SavePlot(pair.h, outDir + "/reco_vs_truth_DIS", outName, pair.logX, pair.logY, true, argv[1]);
    }

    // Save RP Reco vs Truth
    for (auto& pair : rpPairs) {
        std::string outName = pair.recoVarName + "_vs_" + pair.truthVarName;
        SavePlot(pair.h, outDir + "/reco_vs_truth_RP", outName, pair.logX, pair.logY, true, argv[1]);
    }

    // Save B0 Reco vs Truth
    if (has_B0) {
        for (auto& pair : b0Pairs) {
            std::string outName = pair.recoVarName + "_vs_" + pair.truthVarName;
            SavePlot(pair.h, outDir + "/reco_vs_truth_B0", outName, pair.logX, pair.logY, true, argv[1]);
        }
    }

    // Save Both Reco vs Truth
    if (has_B0) {
        for (auto& pair : bothPairs) {
            std::string outName = pair.recoVarName + "_vs_" + pair.truthVarName;
            SavePlot(pair.h, outDir + "/reco_vs_truth_both", outName, pair.logX, pair.logY, true, argv[1]);
        }
    }

    // Save RP Reco vs Reco
    idx = 0;
    for (size_t i = 0; i < rpRecoVars.size(); ++i) {
        for (size_t j = i + 1; j < rpRecoVars.size(); ++j) {
            std::string outName = rpRecoVars[i].key + "_vs_" + rpRecoVars[j].key;
            SavePlot(h_rp_reco_vs_reco[idx], outDir + "/reco_vs_reco_RP", outName, rpRecoVars[i].logAxis, rpRecoVars[j].logAxis, true, argv[1]);
            idx++;
        }
    }

    // Save B0 Reco vs Reco
    if (has_B0) {
        idx = 0;
        for (size_t i = 0; i < b0RecoVars.size(); ++i) {
            for (size_t j = i + 1; j < b0RecoVars.size(); ++j) {
                std::string outName = b0RecoVars[i].key + "_vs_" + b0RecoVars[j].key;
                SavePlot(h_b0_reco_vs_reco[idx], outDir + "/reco_vs_reco_B0", outName, b0RecoVars[i].logAxis, b0RecoVars[j].logAxis, true, argv[1]);
                idx++;
            }
        }
    }

    // Save Both Reco vs Reco
    if (has_B0) {
        idx = 0;
        for (size_t i = 0; i < bothRecoVars.size(); ++i) {
            for (size_t j = i + 1; j < bothRecoVars.size(); ++j) {
                std::string outName = bothRecoVars[i].key + "_vs_" + bothRecoVars[j].key;
                SavePlot(h_both_reco_vs_reco[idx], outDir + "/reco_vs_reco_both", outName, bothRecoVars[i].logAxis, bothRecoVars[j].logAxis, true, argv[1]);
                idx++;
            }
        }
    }

    // Resource deallocation
    for (auto* h : h_truth_vs_truth) delete h;
    for (auto& pair : disPairs) delete pair.h;
    for (auto& pair : rpPairs) delete pair.h;
    for (auto& pair : b0Pairs) delete pair.h;
    for (auto& pair : bothPairs) delete pair.h;
    for (auto* h : h_rp_reco_vs_reco) delete h;
    for (auto* h : h_b0_reco_vs_reco) delete h;
    for (auto* h : h_both_reco_vs_reco) delete h;

    fIn->Close();
    delete fIn;

    std::cout << "Done! All plots saved in: " << outDir << "/" << std::endl;
    return 0;
}