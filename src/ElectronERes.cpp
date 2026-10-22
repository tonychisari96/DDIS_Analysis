// ==============================================================================
// ElectronERes.cpp
//
// Computes electron energy reconstruction resolutions without analysis cuts.
// Slices reconstructed energy vs. truth energy according to YAML binning,
// performs Gaussian fits, and extracts RMS and relative resolution curves.
//
// Compilation:
//   g++ src/ElectronERes.cpp -Iinclude -lyaml-cpp -o ElectronERes $(root-config --cflags --glibs)
//
// Usage:
//   ./ElectronERes <skimmed_file.root> <config.yaml>
// ==============================================================================

#include <iostream>
#include <string>

#include "TError.h"
#include "TFile.h"
#include "TSystem.h"
#include "TTree.h"

#include <yaml-cpp/yaml.h>

#include "NoMethodRes.hpp"

// ------------------------------------------------------------------------------
// Analysis Parameters & Fitting Ranges
// ------------------------------------------------------------------------------

static constexpr int RELRES_FINEBINS = 500;
static constexpr int RELRES_SLICE_NBINS = 30;
static constexpr int GLOBAL_REBIN_MINBINS = 450;
static constexpr double REBIN_THRESHOLD_FRAC = 0.01;
static constexpr double GLOBAL_REBIN_THRESHOLD_FRAC = 0.05;
static constexpr double GLOBAL_FIT_RANGE_LO = -0.05;
static constexpr double GLOBAL_FIT_RANGE_HI = 0.05;
static constexpr double E_PLOT_MIN = 1e-1;
static constexpr double E_PLOT_MAX = 15.0;
static constexpr bool E_LOG_SCALE = true;

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./ElectronERes <skimmed.root> <config.yaml>\n";
        return 1;
    }

    gErrorIgnoreLevel = kWarning;

    const std::string infile = argv[1];
    const std::string yaml = argv[2];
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
    const std::string outdir = energyTag + "/Resolutions/NoCuts/electronEnergyResolution";
    gSystem->mkdir(outdir.c_str(), kTRUE);
    setupStyle();

    BinningConfig cfg;
    try {
        cfg = LoadConfig(yaml, "Ee");
    } catch (const std::exception& e) {
        std::cerr << "YAML error: " << e.what() << "\n";
        return 1;
    }
    cfg.res.min = -0.1;
    cfg.res.max = 0.1;
    cfg.res.nbins = RELRES_FINEBINS;

    std::cout << "Loaded Ee binning: " << cfg.edges.size() - 1
              << " bins. Range: [" << cfg.edges.front() << ", "
              << cfg.edges.back() << "] GeV\n";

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

    // Initialize resolution plot containers for scattered electron energy
    ResPlots p_E_ele = MakeResPlots(cfg, "E_ele", E_PLOT_MIN, E_PLOT_MAX, E_LOG_SCALE, RELRES_FINEBINS);

    float Q2_truth  = BADVAL;
    float E_truth_e = BADVAL;
    float E_reco_e  = BADVAL;

    tr->SetBranchStatus("*", 0);
    tr->SetBranchStatus("Q2_truth", 1);
    tr->SetBranchStatus("E_truth_e", 1);
    tr->SetBranchStatus("E_reco_e", 1);

    tr->SetBranchAddress("Q2_truth", &Q2_truth);
    tr->SetBranchAddress("E_truth_e", &E_truth_e);
    tr->SetBranchAddress("E_reco_e", &E_reco_e);

    const Long64_t nEntries = tr->GetEntries();
    std::cout << "Processing " << nEntries << " events...\n";

    for (Long64_t ie = 0; ie < nEntries; ++ie) {
        tr->GetEntry(ie);

        if (!good(Q2_truth)) continue;

        // Fill Electron Truth distributions
        if (good(E_truth_e)) {
            p_E_ele.hTruth_fine->Fill(E_truth_e);
            p_E_ele.hTruth_yaml->Fill(E_truth_e);
        }

        // Fill Electron Reco distributions and relative resolution
        if (good(E_reco_e)) {
            p_E_ele.hReco_fine->Fill(E_reco_e);
            p_E_ele.hReco_yaml->Fill(E_reco_e);
            const float rr = relres(E_reco_e, E_truth_e);
            if (good(rr)) {
                p_E_ele.hRelDist->Fill(rr);
                if (good(E_truth_e)) {
                    const int ib = FindEdgeBin(p_E_ele.edges_yaml, E_truth_e);
                    if (ib >= 0) p_E_ele.hSlices[ib]->Fill(rr);
                }
            }
        }
    }

    std::cout << "Loop completed. Analyzing and fitting resolution slices for E_ele...\n";
    BuildGraphs(p_E_ele);
    BuildGraphsFit(p_E_ele, REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, -0.05, 0.05);

    const std::string varOutdir = outdir + "/E_ele";
    gSystem->mkdir(varOutdir.c_str(), kTRUE);

    // Generate output plots and resolution diagnostics
    drawTruth(p_E_ele, "E_ele", "E_{e} [GeV]", E_PLOT_MIN, E_PLOT_MAX, E_LOG_SCALE, true, varOutdir);
    drawReco(p_E_ele, "E_ele", "E_{e} [GeV]", E_PLOT_MIN, E_PLOT_MAX, E_LOG_SCALE, true, varOutdir);
    drawTruthAndReco(p_E_ele, "E_ele", "E_{e} [GeV]", E_PLOT_MIN, E_PLOT_MAX, E_LOG_SCALE, true, varOutdir);
    drawRelResSlices(p_E_ele, "E_ele", "E_{e}", REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, -0.05, 0.05, varOutdir, logoPath, infile, hdrLabel);
    drawGlobalRelRes(p_E_ele, "E_ele", "E_{e}", GLOBAL_REBIN_THRESHOLD_FRAC, GLOBAL_REBIN_MINBINS, -0.05, 0.05, varOutdir, logoPath, infile, hdrLabel, GLOBAL_FIT_RANGE_LO, GLOBAL_FIT_RANGE_HI);
    drawMeanRmsVsTruth(p_E_ele, "E_ele", "E_{e}", true, varOutdir, logoPath, infile, hdrLabel);
    drawFitVsTruth(p_E_ele, "E_ele", "E_{e}", true, varOutdir, logoPath, infile, hdrLabel);
    drawTruthBinned(p_E_ele, "E_ele", "E_{e} [GeV]", true, true, varOutdir);
    drawRecoBinned(p_E_ele, "E_ele", "E_{e} [GeV]", true, true, varOutdir);
    drawTruthAndRecoBinned(p_E_ele, "E_ele", "E_{e} [GeV]", true, true, varOutdir);
    drawBinWidthVsResolutionBins(p_E_ele, "E_ele", "E_{e}", varOutdir, logoPath, infile, hdrLabel);

    fin->Close();
    delete fin;

    std::cout << "All plots saved in: " << outdir << "/\n";
    return 0;
}