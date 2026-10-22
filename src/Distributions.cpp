// ==============================================================================
// Distributions.cpp
//
// Produces 1D kinematic distribution comparison plots between generated (Truth)
// and reconstructed (Reco) observables, as well as multi-detector overlays
// combining Roman Pots (RP) and B0 forward spectrometers with Monte Carlo Truth.
//
// Compilation:
//   g++ src/Distributions.cpp -Iinclude -o Distributions $(root-config --cflags --glibs)
//
// Usage:
//   ./Distributions <skimmed_file.root>
// ==============================================================================

#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "TBranch.h"
#include "TCanvas.h"
#include "TError.h"
#include "TFile.h"
#include "TGaxis.h"
#include "TH1.h"
#include "TLegend.h"
#include "TLine.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TTree.h"

#include "PlotHeader.hpp"

// ------------------------------------------------------------------------------
// Data Structures and Configuration Helpers
// ------------------------------------------------------------------------------

static constexpr float BADVAL = -999.0f;

// Container for dynamic ROOT tree branch reading and stored event values
struct BranchVar {
    std::string name;
    std::string type; // "float", "bool", "int", "vector_float"
    float fVal = BADVAL;
    bool bVal = false;
    int iVal = -999;
    std::vector<float>* vecVal = nullptr;
    bool isAttached = false;
    std::vector<double> values;
};

// Sets global ROOT style configuration for 1D distribution plots
static void setupStyle() {
    gStyle->SetOptStat(0);
    gStyle->SetTitleFontSize(0.045);
    gStyle->SetPadTopMargin(0.12);
    gStyle->SetPadRightMargin(0.06);
    gStyle->SetPadLeftMargin(0.14);
    gStyle->SetPadBottomMargin(0.13);
    gStyle->SetEndErrorSize(0);
    TGaxis::SetMaxDigits(3);
}

// Generates logarithmically spaced bin edges between min and max
static std::vector<double> getLogBins(double min, double max, int nbins) {
    std::vector<double> bins(nbins + 1);
    const double logmin = std::log10(min);
    const double logmax = std::log10(max);
    const double step = (logmax - logmin) / nbins;
    for (int i = 0; i <= nbins; ++i) bins[i] = std::pow(10.0, logmin + i * step);
    return bins;
}

struct RangeDef {
    double min;
    double max;
    bool logX;
};

// ------------------------------------------------------------------------------
// Standard Ranges and Label Mappings
// ------------------------------------------------------------------------------

// Returns standardized plot axis range and logarithmic scale setting for known variables
static bool getStandardRange(const std::string& name, double& plotMin, double& plotMax, bool& useLogX, double pBeam = 130.0) {
    const double pzMin = (pBeam > 200.0) ? 160.0 : (pBeam < 110.0 ? 60.0 : 75.0);
    const double pzMax = (pBeam > 200.0) ? 285.0 : (pBeam < 110.0 ? 105.0 : 135.0);

    static const std::map<std::string, RangeDef> ranges = {
        // DIS kinematics - Truth
        {"Q2_truth", {5.0, 600.0, true}}, {"x_truth", {1e-3, 0.20, true}},
        {"y_truth", {0.0, 1.0, false}}, {"W2_truth", {1.0, 5000.0, true}},
        // DIS kinematics - EM
        {"Q2_EM", {5.0, 600.0, true}}, {"x_EM", {1e-3, 0.20, true}},
        {"y_EM", {0.0, 1.0, false}}, {"W2_EM", {1.0, 5000.0, true}},
        // DIS kinematics - DA
        {"Q2_DA", {5.0, 600.0, true}}, {"x_DA", {1e-3, 0.20, true}},
        {"y_DA", {0.0, 1.0, false}}, {"W2_DA", {1.0, 5000.0, true}},
        // DIS kinematics - Sigma
        {"Q2_Sigma", {5.0, 600.0, true}}, {"x_Sigma", {1e-3, 0.20, true}},
        {"y_Sigma", {0.0, 1.0, false}}, {"W2_Sigma", {1.0, 5000.0, true}},
        // DIS kinematics - ESigma
        {"Q2_ESigma", {5.0, 600.0, true}}, {"x_ESigma", {1e-3, 0.20, true}},
        {"y_ESigma", {0.0, 1.0, false}}, {"W2_ESigma", {1.0, 5000.0, true}},
        // Electron kinematics
        {"E_truth_e", {0.0, 15.0, false}}, {"E_reco_e", {0.0, 15.0, false}},
        {"theta_truth_e", {0.0, 3.2, false}}, {"theta_reco_e", {0.0, 3.2, false}},
        {"eta_truth_e", {-4.5, 4.5, false}}, {"eta_reco_e", {-4.5, 4.5, false}},
        {"px_truth_e", {-15.0, 15.0, false}}, {"px_reco_e", {-15.0, 15.0, false}},
        {"py_truth_e", {-15.0, 15.0, false}}, {"py_reco_e", {-15.0, 15.0, false}},
        {"phi_truth_e", {-3.15, 3.15, false}}, {"phi_reco_e", {-3.15, 3.15, false}},
        // Longitudinal balance
        {"sumEPz_truth", {0.0, 50.0, false}}, {"sumEPz_reco", {0.0, 50.0, false}},
        {"sumEPz_reco_only", {0.0, 50.0, false}},
        // Diffractive systems
        {"MX2_truth", {1e-4, 1000.0, true}}, {"MX2_reco", {1e-4, 1000.0, true}},
        {"t_truth", {1e-5, 3.0, true}},
        // Forward proton - Truth
        {"theta_truth_p", {0.0, 20.0, false}}, {"phi_truth_p", {-3.15, 3.15, false}},
        {"pprime_truth_px", {-1.5, 1.5, false}}, {"pprime_truth_py", {-1.5, 1.5, false}},
        {"pprime_truth_pz", {pzMin, pzMax, false}}, {"E_scatt_prot", {pzMin, pzMax, false}},
        // Roman Pots detector
        {"t_RP", {1e-4, 0.35, true}}, {"xL_RP", {0.60, 1.05, false}},
        {"pprime_rp_px", {-2.0, 2.0, false}}, {"pprime_rp_py", {-2.0, 2.0, false}},
        {"pprime_rp_pz", {pzMin, pzMax, false}}, {"E_scatt_prot_rp", {pzMin, pzMax, false}},
        {"theta_rp_p", {0.0, 5.0, false}}, {"theta_RP_mrad", {0.0, 5.0, false}},
        {"phi_rp_p", {-3.15, 3.15, false}},
        // B0 spectrometer
        {"t_B0", {0.01, 3.0, true}}, {"xL_B0", {0.70, 1.05, false}},
        {"pprime_b0_px", {-2.0, 2.0, false}}, {"pprime_b0_py", {-2.0, 2.0, false}},
        {"pprime_b0_pz", {pzMin, pzMax, false}}, {"E_scatt_prot_b0", {pzMin, pzMax, false}},
        {"theta_b0_p", {3.0, 20.0, false}}, {"theta_B0_mrad", {5.5, 20.0, false}},
        {"theta_truth_b0_mrad", {5.5, 20.0, false}}, {"phi_b0_p", {-3.15, 3.15, false}},
        // Proton momentum fraction
        {"xL_truth", {0.75, 1.05, false}},
        // RP silicon hits
        {"rp_x", {-1300.0, -1000.0, false}}, {"rp_y", {-60.0, 60.0, false}},
        {"rp_z", {32535.0, 32555.0, false}}
    };

    if (name == "pprime_truth_pz" || name == "E_scatt_prot" ||
        name == "pprime_rp_pz" || name == "E_scatt_prot_rp" ||
        name == "pprime_b0_pz" || name == "E_scatt_prot_b0") {
        plotMin = pzMin;
        plotMax = pzMax;
        useLogX = false;
        return true;
    }

    auto it = ranges.find(name);
    if (it != ranges.end()) {
        plotMin = it->second.min;
        plotMax = it->second.max;
        useLogX = it->second.logX;
        return true;
    }
    return false;
}

// Maps branch variable names to publication-grade ROOT LaTeX axis titles
static std::string getPrettyLabel(const std::string& name) {
    static const std::map<std::string, std::string> labels = {
        // DIS kinematics - Truth
        {"Q2_truth", "Q_{Truth}^{2} [GeV^{2}]"}, {"x_truth", "x_{Bj}^{Truth}"},
        {"y_truth", "y^{Truth}"}, {"W2_truth", "W_{Truth}^{2} [GeV^{2}]"},
        // DIS kinematics - Reconstruction methods
        {"Q2_EM", "Q_{EM}^{2} [GeV^{2}]"}, {"x_EM", "x_{EM}"},
        {"y_EM", "y_{EM}"}, {"W2_EM", "W_{EM}^{2} [GeV^{2}]"},
        {"Q2_DA", "Q_{DA}^{2} [GeV^{2}]"}, {"x_DA", "x_{DA}"},
        {"y_DA", "y_{DA}"}, {"W2_DA", "W_{DA}^{2} [GeV^{2}]"},
        {"Q2_Sigma", "Q_{#Sigma}^{2} [GeV^{2}]"}, {"x_Sigma", "x_{#Sigma}"},
        {"y_Sigma", "y_{#Sigma}"}, {"W2_Sigma", "W_{#Sigma}^{2} [GeV^{2}]"},
        {"Q2_ESigma", "Q_{e#Sigma}^{2} [GeV^{2}]"}, {"x_ESigma", "x_{e#Sigma}"},
        {"y_ESigma", "y_{e#Sigma}"}, {"W2_ESigma", "W_{e#Sigma}^{2} [GeV^{2}]"},
        // Scattered electron
        {"E_truth_e", "E_{e}^{Truth} [GeV]"}, {"E_reco_e", "E_{e}^{Reco} [GeV]"},
        {"theta_truth_e", "#theta_{e}^{Truth} [rad]"}, {"theta_reco_e", "#theta_{e}^{Reco} [rad]"},
        {"eta_truth_e", "#eta_{e}^{Truth}"}, {"eta_reco_e", "#eta_{e}^{Reco}"},
        {"px_truth_e", "p_{x, e}^{Truth} [GeV]"}, {"px_reco_e", "p_{x, e}^{Reco} [GeV]"},
        {"py_truth_e", "p_{y, e}^{Truth} [GeV]"}, {"py_reco_e", "p_{y, e}^{Reco} [GeV]"},
        {"phi_truth_e", "#phi_{e}^{Truth} [rad]"}, {"phi_reco_e", "#phi_{e}^{Reco} [rad]"},
        // Longitudinal balance
        {"sumEPz_truth", "#sum(E - p_{z})^{Truth} [GeV]"},
        {"sumEPz_reco", "#sum(E - p_{z})^{Reco} [GeV]"},
        {"sumEPz_reco_only", "#sum(E - p_{z})^{Reco} [GeV]"},
        // Diffractive quantities
        {"MX2_truth", "M_{X, Truth}^{2} [GeV^{2}]"}, {"MX2_reco", "M_{X, Reco}^{2} [GeV^{2}]"},
        {"t_truth", "|t|^{Truth} [GeV^{2}]"},
        // Scattered proton - Truth
        {"theta_truth_p", "#theta_{p}^{Truth} [mrad]"}, {"phi_truth_p", "#phi_{p}^{Truth} [rad]"},
        {"pprime_truth_px", "p_{x, p}^{Truth} [GeV]"}, {"pprime_truth_py", "p_{y, p}^{Truth} [GeV]"},
        {"pprime_truth_pz", "p_{z, p}^{Truth} [GeV]"}, {"E_scatt_prot", "E'_{Truth} [GeV]"},
        // Roman Pots
        {"t_RP", "|t|_{RP}^{Reco} [GeV^{2}]"}, {"xL_RP", "x_{L, RP}^{Reco}"},
        {"pprime_rp_px", "p_{x, RP}^{Reco} [GeV]"}, {"pprime_rp_py", "p_{y, RP}^{Reco} [GeV]"},
        {"pprime_rp_pz", "p_{z, RP}^{Reco} [GeV]"}, {"E_scatt_prot_rp", "E'_{RP} [GeV]"},
        {"theta_rp_p", "#theta_{RP}^{Reco} [mrad]"}, {"theta_RP_mrad", "#theta_{RP}^{Reco} [mrad]"},
        {"phi_rp_p", "#phi_{RP}^{Reco} [rad]"},
        // B0 spectrometer
        {"t_B0", "|t|_{B0}^{Reco} [GeV^{2}]"}, {"xL_B0", "x_{L, B0}^{Reco}"},
        {"pprime_b0_px", "p_{x, B0}^{Reco} [GeV]"}, {"pprime_b0_py", "p_{y, B0}^{Reco} [GeV]"},
        {"pprime_b0_pz", "p_{z, B0}^{Reco} [GeV]"}, {"E_scatt_prot_b0", "E'_{B0} [GeV]"},
        {"theta_b0_p", "#theta_{B0}^{Reco} [mrad]"}, {"theta_B0_mrad", "#theta_{B0}^{Reco} [mrad]"},
        {"theta_truth_b0_mrad", "#theta_{B0}^{Truth} [mrad]"}, {"phi_b0_p", "#phi_{B0}^{Reco} [rad]"},
        // xL truth
        {"xL_truth", "x_{L}^{Truth}"},
        // RP detector hits
        {"rp_hit_x_truth", "RP x hit (true) [mm]"}, {"rp_hit_y_truth", "RP y hit (true) [mm]"},
        {"rp_hit_z_truth", "RP z hit (true) [mm]"}, {"rp_hit_x_reco", "RP x hit (reco) [mm]"},
        {"rp_hit_y_reco", "RP y hit (reco) [mm]"}, {"rp_hit_z_reco", "RP z hit (reco) [mm]"},
        {"rp_size", "RP Clusters"}, {"passB0", "pass B0"}, {"passRP", "pass RP"}
    };
    auto it = labels.find(name);
    return (it != labels.end()) ? it->second : name;
}

// Determines if a variable represents pure Monte Carlo generator truth
static inline bool isPureTruthVar(const std::string& name) {
    return (name.find("_truth") != std::string::npos || name.find("truth_") != std::string::npos || name == "E_scatt_prot");
}

// Maps a reconstructed observable name to its corresponding generator Truth observable
static std::string getAssociatedTruthName(const std::string& name) {
    if (name == "Q2_EM" || name == "Q2_DA" || name == "Q2_Sigma" || name == "Q2_ESigma") return "Q2_truth";
    if (name == "x_EM" || name == "x_DA" || name == "x_Sigma" || name == "x_ESigma")     return "x_truth";
    if (name == "y_EM" || name == "y_DA" || name == "y_Sigma" || name == "y_ESigma")     return "y_truth";
    if (name == "W2_EM" || name == "W2_DA" || name == "W2_Sigma" || name == "W2_ESigma") return "W2_truth";
    if (name == "E_reco_e")      return "E_truth_e";
    if (name == "theta_reco_e")  return "theta_truth_e";
    if (name == "eta_reco_e")    return "eta_truth_e";
    if (name == "px_reco_e")     return "px_truth_e";
    if (name == "py_reco_e")     return "py_truth_e";
    if (name == "phi_reco_e")    return "phi_truth_e";
    if (name == "sumEPz_reco")   return "sumEPz_truth";
    if (name == "sumEPz_reco_only") return "";
    if (name == "MX2_reco")      return "MX2_truth";
    if (name == "t_RP" || name == "t_B0")   return "t_truth";
    if (name == "xL_RP" || name == "xL_B0") return "xL_truth";
    if (name == "pprime_rp_px" || name == "pprime_b0_px") return "pprime_truth_px";
    if (name == "pprime_rp_py" || name == "pprime_b0_py") return "pprime_truth_py";
    if (name == "pprime_rp_pz" || name == "pprime_b0_pz") return "pprime_truth_pz";
    if (name == "E_scatt_prot_rp" || name == "E_scatt_prot_b0") return "E_scatt_prot";
    if (name == "theta_rp_p" || name == "theta_b0_p" || name == "theta_RP_mrad") return "theta_truth_p";
    if (name == "theta_B0_mrad") return "theta_truth_b0_mrad";
    if (name == "phi_rp_p" || name == "phi_b0_p") return "phi_truth_p";
    if (name == "rp_hit_x_reco") return "rp_hit_x_truth";
    if (name == "rp_hit_y_reco") return "rp_hit_y_truth";
    if (name == "rp_hit_z_reco") return "rp_hit_z_truth";
    return "";
}

// Selects standard color conventions for reconstructed observable histograms
static int getVarColor(const std::string& name) {
    if (name.find("_EM") != std::string::npos || name.find("EM_") != std::string::npos)         return kRed + 1;
    if (name.find("_DA") != std::string::npos || name.find("DA_") != std::string::npos)         return kBlue + 1;
    if (name.find("_ESigma") != std::string::npos || name.find("ESigma_") != std::string::npos) return kMagenta + 1;
    if (name.find("_Sigma") != std::string::npos || name.find("Sigma_") != std::string::npos)   return kGreen + 2;
    if (name.find("_RP") != std::string::npos || name.find("_rp") != std::string::npos ||
        name.find("rp_") != std::string::npos || name == "passRP") return kBlue + 1;
    if (name.find("_B0") != std::string::npos || name.find("_b0") != std::string::npos ||
        name.find("b0_") != std::string::npos || name == "passB0") return kRed + 1;
    return kRed + 1;
}

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char** argv) {
    std::string infile = "skimmed_10x100_DDIS.root";
    if (argc > 1) infile = argv[1];

    gErrorIgnoreLevel = kWarning;
    setupStyle();

    const std::string logoPath = "ePIC_logo.png";
    const std::string simCamp = ExtractSimulationCampaignFromFilename(infile);
    const std::string hdrLabel = simCamp.empty() ? "Simulation 26.07.1" : ("Simulation " + simCamp);

    // Extract energy tag (e.g., "10x100") from filename
    auto extractEnergyTag = [](const std::string& path) -> std::string {
        size_t slash = path.rfind('/');
        std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
        size_t s = fname.find('_');
        size_t e = fname.rfind('_');
        if (s != std::string::npos && e != std::string::npos && s != e) return fname.substr(s + 1, e - s - 1);
        return "unknown";
    };

    const std::string energyTag = extractEnergyTag(infile);
    const std::string outdir = energyTag + "/Distributions";
    gSystem->mkdir(outdir.c_str(), kTRUE);

    std::cout << "Opening input file: " << infile << std::endl;
    TFile* fin = TFile::Open(infile.c_str(), "READ");
    if (!fin || fin->IsZombie()) {
        std::cerr << "Error: Cannot open file " << infile << std::endl;
        return 1;
    }

    TTree* tr = dynamic_cast<TTree*>(fin->Get("Events"));
    if (!tr) tr = dynamic_cast<TTree*>(fin->Get("events"));
    if (!tr) {
        std::cerr << "Error: TTree 'Events'/'events' not found" << std::endl;
        fin->Close();
        return 1;
    }

    std::cout << "Processing tree: " << tr->GetName() << " with " << tr->GetEntries() << " entries." << std::endl;

    std::vector<BranchVar> vars = {
        {"Q2_truth", "float"}, {"x_truth", "float"}, {"y_truth", "float"}, {"W2_truth", "float"},
        {"Q2_EM", "float"}, {"x_EM", "float"}, {"y_EM", "float"}, {"W2_EM", "float"},
        {"Q2_DA", "float"}, {"x_DA", "float"}, {"y_DA", "float"}, {"W2_DA", "float"},
        {"Q2_Sigma", "float"}, {"x_Sigma", "float"}, {"y_Sigma", "float"}, {"W2_Sigma", "float"},
        {"Q2_ESigma", "float"}, {"x_ESigma", "float"}, {"y_ESigma", "float"}, {"W2_ESigma", "float"},
        {"E_truth_e", "float"}, {"E_reco_e", "float"},
        {"theta_truth_e", "float"}, {"theta_reco_e", "float"},
        {"px_truth_e", "float"}, {"px_reco_e", "float"},
        {"py_truth_e", "float"}, {"py_reco_e", "float"},
        {"sumEPz_truth", "float"}, {"sumEPz_reco", "float"}, {"sumEPz_reco_only", "float"},
        {"MX2_truth", "float"}, {"MX2_reco", "float"},
        {"t_truth", "float"}, {"passB0", "bool"}, {"passRP", "bool"},
        {"t_RP", "float"}, {"t_B0", "float"},
        {"xL_truth", "float"}, {"xL_RP", "float"}, {"xL_B0", "float"},
        {"pprime_truth_px", "float"}, {"pprime_truth_py", "float"}, {"pprime_truth_pz", "float"},
        {"E_scatt_prot", "float"},
        {"pprime_rp_px", "float"}, {"pprime_rp_py", "float"}, {"pprime_rp_pz", "float"},
        {"E_scatt_prot_rp", "float"},
        {"pprime_b0_px", "float"}, {"pprime_b0_py", "float"}, {"pprime_b0_pz", "float"},
        {"E_scatt_prot_b0", "float"},
        {"rp_hit_x_truth", "vector_float"}, {"rp_hit_y_truth", "vector_float"}, {"rp_hit_z_truth", "vector_float"},
        {"rp_hit_x_reco", "vector_float"}, {"rp_hit_y_reco", "vector_float"}, {"rp_hit_z_reco", "vector_float"},
        {"rp_size", "int"},
        {"phi_truth_e", "float"}, {"phi_reco_e", "float"},
        {"eta_truth_e", "float"}, {"eta_reco_e", "float"},
        {"theta_truth_p", "float"}, {"phi_truth_p", "float"},
        {"theta_rp_p", "float"}, {"phi_rp_p", "float"},
        {"theta_b0_p", "float"}, {"phi_b0_p", "float"},
        {"theta_RP_mrad", "float"}, {"theta_B0_mrad", "float"}, {"theta_truth_b0_mrad", "float"}
    };

    tr->SetBranchStatus("*", 0);

    for (auto& var : vars) {
        if (var.name == "sumEPz_reco_only" || var.name == "eta_truth_e" || var.name == "eta_reco_e") continue;
        if (!tr->GetBranch(var.name.c_str())) {
            std::cout << "Warning: Branch " << var.name << " not found in tree. Skipping." << std::endl;
            continue;
        }
        tr->SetBranchStatus(var.name.c_str(), 1);
        if (var.type == "float") tr->SetBranchAddress(var.name.c_str(), &var.fVal);
        else if (var.type == "bool") tr->SetBranchAddress(var.name.c_str(), &var.bVal);
        else if (var.type == "int") tr->SetBranchAddress(var.name.c_str(), &var.iVal);
        else if (var.type == "vector_float") tr->SetBranchAddress(var.name.c_str(), &var.vecVal);
        var.isAttached = true;
    }

    float* p_theta_truth_e = nullptr;
    float* p_theta_reco_e = nullptr;
    BranchVar* p_eta_truth_e = nullptr;
    BranchVar* p_eta_reco_e = nullptr;
    for (auto& var : vars) {
        if (var.name == "theta_truth_e") p_theta_truth_e = &var.fVal;
        if (var.name == "theta_reco_e")  p_theta_reco_e  = &var.fVal;
        if (var.name == "eta_truth_e")   p_eta_truth_e   = &var;
        if (var.name == "eta_reco_e")    p_eta_reco_e    = &var;
    }

    const Long64_t nEntries = tr->GetEntries();
    std::cout << "Looping over tree to read values..." << std::endl;
    for (Long64_t ie = 0; ie < nEntries; ++ie) {
        tr->GetEntry(ie);
        for (auto& var : vars) {
            if (!var.isAttached) continue;
            if (var.type == "float") {
                if (std::isfinite(var.fVal) && std::abs(var.fVal - BADVAL) > 1e-3) {
                    double val = var.fVal;
                    if (var.name.find("theta") != std::string::npos &&
                        var.name.find("_e") == std::string::npos &&
                        var.name.find("mrad") == std::string::npos) {
                        val *= 1000.0;
                    }
                    var.values.push_back(val);
                }
            } else if (var.type == "int") {
                if (var.iVal != static_cast<int>(BADVAL)) var.values.push_back(var.iVal);
            } else if (var.type == "bool") {
                var.values.push_back(var.bVal ? 1.0 : 0.0);
            } else if (var.type == "vector_float") {
                if (var.vecVal) {
                    for (float f : *(var.vecVal)) {
                        if (std::isfinite(f) && std::abs(f - BADVAL) > 1e-3) var.values.push_back(f);
                    }
                }
            }
        }
        if (p_theta_truth_e && p_eta_truth_e) {
            float theta = *p_theta_truth_e;
            if (std::isfinite(theta) && std::abs(theta - BADVAL) > 1e-3 && theta > 0.0f && theta < M_PI) {
                p_eta_truth_e->values.push_back(-std::log(std::tan(theta / 2.0)));
            }
        }
        if (p_theta_reco_e && p_eta_reco_e) {
            float theta = *p_theta_reco_e;
            if (std::isfinite(theta) && std::abs(theta - BADVAL) > 1e-3 && theta > 0.0f && theta < M_PI) {
                p_eta_reco_e->values.push_back(-std::log(std::tan(theta / 2.0)));
            }
        }
    }

    for (auto& var : vars) {
        if (var.name == "sumEPz_reco_only") {
            for (auto& v : vars) {
                if (v.name == "sumEPz_reco") {
                    var.values = v.values;
                    break;
                }
            }
        }
    }

    std::cout << "Creating standalone distribution plots..." << std::endl;
    for (auto& var : vars) {
        if (isPureTruthVar(var.name)) continue;
        if (var.values.empty()) {
            std::cout << "Skipping branch " << var.name << " (no valid entries)" << std::endl;
            continue;
        }

        std::string truthName = getAssociatedTruthName(var.name);
        BranchVar* truthVar = nullptr;
        if (!truthName.empty()) {
            for (auto& v : vars) {
                if (v.name == truthName) {
                    truthVar = &v;
                    break;
                }
            }
        }

        double valMin = std::numeric_limits<double>::max();
        double valMax = -std::numeric_limits<double>::max();
        std::set<double> uniqueVals;

        for (double v : var.values) {
            if (v < valMin) valMin = v;
            if (v > valMax) valMax = v;
            if (uniqueVals.size() < 10) uniqueVals.insert(v);
        }
        if (truthVar) {
            for (double v : truthVar->values) {
                if (v < valMin) valMin = v;
                if (v > valMax) valMax = v;
                if (uniqueVals.size() < 10) uniqueVals.insert(v);
            }
        }

        int nBins = 100;
        double plotMin = valMin;
        double plotMax = valMax;
        bool useLogX = false;
        const bool isBool = (uniqueVals.size() == 2 && uniqueVals.count(0) && uniqueVals.count(1));

        if (isBool) {
            nBins = 2;
            plotMin = -0.5;
            plotMax = 1.5;
        } else if (uniqueVals.size() == 1) {
            nBins = 1;
            plotMin = valMin - 0.5;
            plotMax = valMin + 0.5;
        } else {
            if (getStandardRange(var.name, plotMin, plotMax, useLogX)) {
                nBins = (var.name == "sumEPz_reco_only") ? 500 : 100;
            } else {
                bool isInt = true;
                for (double v : uniqueVals) {
                    if (std::floor(v) != v) { isInt = false; break; }
                }
                if (isInt && (valMax - valMin) >= 0.0 && (valMax - valMin) <= 100.0) {
                    nBins = static_cast<int>(valMax - valMin) + 1;
                    plotMin = valMin - 0.5;
                    plotMax = valMax + 0.5;
                } else {
                    nBins = 100;
                    double margin = (valMax - valMin) * 0.05;
                    if (margin == 0.0) margin = 0.5;
                    plotMin = valMin - margin;
                    plotMax = valMax + margin;
                }
            }
        }

        const std::string histName = "h_" + var.name;
        TH1D* h = nullptr;
        TH1D* hTruth = nullptr;
        if (useLogX) {
            auto bins = getLogBins(plotMin, plotMax, nBins);
            h = new TH1D(histName.c_str(), Form(";%s;Number of events", var.name.c_str()), nBins, bins.data());
            if (truthVar && !truthVar->values.empty()) {
                hTruth = new TH1D((histName + "_truth").c_str(), ";;Number of events", nBins, bins.data());
            }
        } else {
            h = new TH1D(histName.c_str(), Form(";%s;Number of events", var.name.c_str()), nBins, plotMin, plotMax);
            if (truthVar && !truthVar->values.empty()) {
                hTruth = new TH1D((histName + "_truth").c_str(), ";;Number of events", nBins, plotMin, plotMax);
            }
        }
        h->Sumw2();
        h->GetXaxis()->SetTitle(getPrettyLabel(var.name).c_str());

        for (double v : var.values) h->Fill(v);
        if (hTruth) {
            hTruth->Sumw2();
            for (double v : truthVar->values) hTruth->Fill(v);
        }

        TCanvas c("c", "", 1100, 1000);
        c.SetTopMargin((var.name == "sumEPz_reco_only") ? 0.16 : 0.12);
        c.SetRightMargin(0.06);
        c.SetLeftMargin(0.14);
        c.SetBottomMargin(0.13);
        if (useLogX) c.SetLogx();

        h->SetLineColor(getVarColor(var.name));
        h->SetLineWidth(3);
        h->GetXaxis()->SetTitleOffset(1.4);
        h->GetYaxis()->SetTitleOffset(1.4);
        h->GetXaxis()->SetTitleSize(0.04);
        h->GetYaxis()->SetTitleSize(0.04);
        h->GetXaxis()->SetLabelSize(0.035);
        h->GetYaxis()->SetLabelSize(0.035);

        if (hTruth) {
            hTruth->SetLineColor(kBlack);
            hTruth->SetLineWidth(3);
        }

        double maxBinVal = h->GetBinContent(h->GetMaximumBin());
        if (hTruth) {
            double maxTruth = hTruth->GetBinContent(hTruth->GetMaximumBin());
            if (maxTruth > maxBinVal) maxBinVal = maxTruth;
        }

        const bool useLogY = (!isBool && var.name != "sumEPz_reco_only");
        if (useLogY) {
            c.SetLogy();
            h->SetMinimum(1.0);
            h->SetMaximum(maxBinVal * 30.0);
        } else {
            h->SetMinimum(0.0);
            h->SetMaximum(maxBinVal * 1.35);
        }

        h->Draw("hist");
        if (hTruth) hTruth->Draw("hist same");

        if (var.name == "sumEPz_reco_only") {
            TLine line(18.0, 0.0, 18.0, maxBinVal * 1.35);
            line.SetLineStyle(2);
            line.SetLineColor(kGray + 2);
            line.SetLineWidth(3);
            line.Draw("same");
            c.Update();
        }

        TLegend* leg = nullptr;
        if (hTruth) {
            leg = new TLegend(0.7, 0.75, 0.9, 0.88);
            leg->SetBorderSize(0);
            leg->SetFillStyle(0);
            leg->SetTextSize(0.035);
            leg->AddEntry(h, "Reco", "l");
            leg->AddEntry(hTruth, "Truth", "l");
            leg->Draw();
        }

        DrawEPICHeader(&c, logoPath, infile, hdrLabel);
        c.SaveAs((outdir + "/" + var.name + ".png").c_str());

        if (leg) delete leg;
        if (hTruth) delete hTruth;
        delete h;
    }

    // Helper lambda to create combined Truth + Roman Pots + B0 spectrometer overlays
    auto makeCombinedPlot = [&](const std::string& plotName, const std::string& xTitle,
                                const std::vector<double>& vals_truth,
                                const std::vector<double>& vals_rp,
                                const std::vector<double>& vals_b0,
                                int nBins, double xMin, double xMax, bool logY = true, bool logX = false) {
        if (vals_truth.empty() && vals_rp.empty() && vals_b0.empty()) return;

        TH1D* h_truth = nullptr;
        TH1D* h_rp    = nullptr;
        TH1D* h_b0    = nullptr;

        if (logX) {
            auto bins = getLogBins(xMin, xMax, nBins);
            h_truth = new TH1D(("h_" + plotName + "_truth").c_str(), Form(";%s;Number of events", xTitle.c_str()), nBins, bins.data());
            h_rp    = new TH1D(("h_" + plotName + "_rp").c_str(), ";;Number of events", nBins, bins.data());
            h_b0    = new TH1D(("h_" + plotName + "_b0").c_str(), ";;Number of events", nBins, bins.data());
        } else {
            h_truth = new TH1D(("h_" + plotName + "_truth").c_str(), Form(";%s;Number of events", xTitle.c_str()), nBins, xMin, xMax);
            h_rp    = new TH1D(("h_" + plotName + "_rp").c_str(), ";;Number of events", nBins, xMin, xMax);
            h_b0    = new TH1D(("h_" + plotName + "_b0").c_str(), ";;Number of events", nBins, xMin, xMax);
        }

        h_truth->Sumw2();
        h_rp->Sumw2();
        h_b0->Sumw2();

        for (double val : vals_truth) h_truth->Fill(val);
        for (double val : vals_rp)    h_rp->Fill(val);
        for (double val : vals_b0)    h_b0->Fill(val);

        TCanvas c_comb(("c_" + plotName).c_str(), "", 1100, 1000);
        c_comb.SetTopMargin(0.12);
        c_comb.SetRightMargin(0.04);
        c_comb.SetLeftMargin(0.14);
        c_comb.SetBottomMargin(0.13);
        if (logX) c_comb.SetLogx();

        h_truth->SetLineColor(kBlack);
        h_truth->SetLineWidth(3);
        h_truth->GetXaxis()->SetTitleOffset(1.4);
        h_truth->GetYaxis()->SetTitleOffset(1.4);
        h_truth->GetXaxis()->SetTitleSize(0.04);
        h_truth->GetYaxis()->SetTitleSize(0.04);
        h_truth->GetXaxis()->SetLabelSize(0.035);
        h_truth->GetYaxis()->SetLabelSize(0.035);

        h_rp->SetLineColor(kBlue + 1);
        h_rp->SetLineWidth(3);

        h_b0->SetLineColor(kRed + 1);
        h_b0->SetLineWidth(3);

        double maxVal = h_truth->GetBinContent(h_truth->GetMaximumBin());
        double maxRp  = h_rp->GetBinContent(h_rp->GetMaximumBin());
        if (maxRp > maxVal) maxVal = maxRp;

        const bool hasB0 = (energyTag.find("275") == std::string::npos && !vals_b0.empty());
        if (hasB0) {
            double maxB0 = h_b0->GetBinContent(h_b0->GetMaximumBin());
            if (maxB0 > maxVal) maxVal = maxB0;
        }

        if (logY) {
            c_comb.SetLogy();
            h_truth->SetMinimum(1.0);
            h_truth->SetMaximum(std::max(10.0, maxVal * 30.0));
        } else {
            h_truth->SetMinimum(0.0);
            h_truth->SetMaximum(maxVal * 1.35);
        }

        h_truth->Draw("hist");
        h_rp->Draw("hist same");
        if (hasB0) h_b0->Draw("hist same");

        TLegend* leg = new TLegend(0.7, 0.75, 0.9, 0.88);
        leg->SetBorderSize(0);
        leg->SetFillStyle(0);
        leg->SetTextSize(0.035);
        leg->AddEntry(h_truth, "Truth", "l");
        leg->AddEntry(h_rp, "RP Reco", "l");
        if (hasB0) leg->AddEntry(h_b0, "B0 Reco", "l");
        leg->Draw();

        DrawEPICHeader(&c_comb, logoPath, infile, hdrLabel);
        c_comb.SaveAs((outdir + "/" + plotName + ".png").c_str());

        delete leg;
        delete h_truth;
        delete h_rp;
        delete h_b0;
    };

    auto getVar = [&](const std::string& name) -> BranchVar* {
        for (auto& v : vars) {
            if (v.name == name) return &v;
        }
        return nullptr;
    };

    double pBeam = 130.0;
    if (energyTag.find("275") != std::string::npos) pBeam = 275.0;
    else if (energyTag.find("100") != std::string::npos) pBeam = 100.0;

    const double pzMin = (pBeam > 200.0) ? 160.0 : (pBeam < 110.0 ? 60.0 : 75.0);
    const double pzMax = (pBeam > 200.0) ? 285.0 : (pBeam < 110.0 ? 105.0 : 135.0);

    // 1. Theta_p combined
    BranchVar* v_th_truth = getVar("theta_truth_p");
    BranchVar* v_th_rp    = getVar("theta_RP_mrad");
    BranchVar* v_th_b0    = getVar("theta_B0_mrad");
    if (v_th_truth && v_th_rp && v_th_b0) {
        makeCombinedPlot("theta_p_combined", "#theta_{p} [mrad]", v_th_truth->values, v_th_rp->values, v_th_b0->values, 100, 0.0, 20.0, true, false);
    }

    // 2. E_p combined
    BranchVar* v_e_truth = getVar("E_scatt_prot");
    BranchVar* v_e_rp    = getVar("E_scatt_prot_rp");
    BranchVar* v_e_b0    = getVar("E_scatt_prot_b0");
    if (v_e_truth && v_e_rp && v_e_b0) {
        makeCombinedPlot("E_p_combined", "E'_{p} [GeV]", v_e_truth->values, v_e_rp->values, v_e_b0->values, 100, pzMin, pzMax, true, false);
    }

    // 3. pz_p combined
    BranchVar* v_pz_truth = getVar("pprime_truth_pz");
    BranchVar* v_pz_rp    = getVar("pprime_rp_pz");
    BranchVar* v_pz_b0    = getVar("pprime_b0_pz");
    if (v_pz_truth && v_pz_rp && v_pz_b0) {
        makeCombinedPlot("pz_p_combined", "p_{z, p} [GeV]", v_pz_truth->values, v_pz_rp->values, v_pz_b0->values, 100, pzMin, pzMax, true, false);
    }

    // 4. px_p combined
    BranchVar* v_px_truth = getVar("pprime_truth_px");
    BranchVar* v_px_rp    = getVar("pprime_rp_px");
    BranchVar* v_px_b0    = getVar("pprime_b0_px");
    if (v_px_truth && v_px_rp && v_px_b0) {
        makeCombinedPlot("px_p_combined", "p_{x, p} [GeV]", v_px_truth->values, v_px_rp->values, v_px_b0->values, 100, -2.0, 2.0, true, false);
    }

    // 5. py_p combined
    BranchVar* v_py_truth = getVar("pprime_truth_py");
    BranchVar* v_py_rp    = getVar("pprime_rp_py");
    BranchVar* v_py_b0    = getVar("pprime_b0_py");
    if (v_py_truth && v_py_rp && v_py_b0) {
        makeCombinedPlot("py_p_combined", "p_{y, p} [GeV]", v_py_truth->values, v_py_rp->values, v_py_b0->values, 100, -2.0, 2.0, true, false);
    }

    // 6. pT_p combined
    std::vector<double> pT_truth_vals, pT_rp_vals, pT_b0_vals;
    if (v_px_truth && v_py_truth && v_px_truth->values.size() == v_py_truth->values.size()) {
        for (size_t i = 0; i < v_px_truth->values.size(); ++i) pT_truth_vals.push_back(std::hypot(v_px_truth->values[i], v_py_truth->values[i]));
    }
    if (v_px_rp && v_py_rp && v_px_rp->values.size() == v_py_rp->values.size()) {
        for (size_t i = 0; i < v_px_rp->values.size(); ++i) pT_rp_vals.push_back(std::hypot(v_px_rp->values[i], v_py_rp->values[i]));
    }
    if (v_px_b0 && v_py_b0 && v_px_b0->values.size() == v_py_b0->values.size()) {
        for (size_t i = 0; i < v_px_b0->values.size(); ++i) pT_b0_vals.push_back(std::hypot(v_px_b0->values[i], v_py_b0->values[i]));
    }
    makeCombinedPlot("pt_p_combined", "p_{T, p} [GeV]", pT_truth_vals, pT_rp_vals, pT_b0_vals, 100, 0.0, 2.5, true, false);

    // 7. xL combined
    BranchVar* v_xl_truth = getVar("xL_truth");
    BranchVar* v_xl_rp    = getVar("xL_RP");
    BranchVar* v_xl_b0    = getVar("xL_B0");
    if (v_xl_truth && v_xl_rp && v_xl_b0) {
        makeCombinedPlot("xL_p_combined", "x_{L}", v_xl_truth->values, v_xl_rp->values, v_xl_b0->values, 100, 0.6, 1.5, true, false);
    }

    // 8. t combined
    BranchVar* v_t_truth = getVar("t_truth");
    BranchVar* v_t_rp    = getVar("t_RP");
    BranchVar* v_t_b0    = getVar("t_B0");
    if (v_t_truth && v_t_rp && v_t_b0) {
        makeCombinedPlot("t_p_combined", "|t| [GeV^{2}]", v_t_truth->values, v_t_rp->values, v_t_b0->values, 100, 1e-4, 2.0, true, true);
    }

    // Clean up dynamic vector memory
    for (auto& var : vars) {
        if (var.type == "vector_float" && var.vecVal) {
            delete var.vecVal;
            var.vecVal = nullptr;
        }
    }

    fin->Close();
    delete fin;

    std::cout << "All plots successfully saved in " << outdir << "/" << std::endl;
    return 0;
}
