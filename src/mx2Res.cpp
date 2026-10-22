// ==============================================================================
// mx2Res.cpp
//
// Evaluates reconstructed missing mass squared M_X^2 resolutions in diffractive
// DIS events without selection cuts. Performs binned relative resolution slicing,
// Double-Sided Crystal Ball (DSCB) fits, and checks bin width vs. resolution
// criteria across YAML-configured bin boundaries.
//
// Compilation:
//   g++ src/mx2Res.cpp -Iinclude -lyaml-cpp -o mX2Res $(root-config --cflags --glibs)
//
// Usage:
//   ./mX2Res <skimmed_file.root> <config.yaml>
// ==============================================================================

#include <iostream>
#include <string>

#include "TError.h"
#include "TFile.h"
#include "TSystem.h"
#include "TTree.h"

#include "NoMethodRes.hpp"

// ------------------------------------------------------------------------------
// Analysis Parameters & Fitting Limits
// ------------------------------------------------------------------------------

static constexpr double MX2_PLOT_MIN               = 1e-4;
static constexpr double MX2_PLOT_MAX               = 1000.0;
static constexpr int    RELRES_FINEBINS            = 5000;
static constexpr int    RELRES_SLICE_NBINS         = 50;
static constexpr int    GLOBAL_REBIN_MINBINS       = 450;
static constexpr double REBIN_THRESHOLD_FRAC       = 0.01;
static constexpr double GLOBAL_REBIN_THRESHOLD_FRAC= 0.05;
static constexpr double FIT_RANGE_LO               = -1.0;
static constexpr double FIT_RANGE_HI               = 1.0;
static constexpr double GLOBAL_FIT_RANGE_LO        = -1.0;
static constexpr double GLOBAL_FIT_RANGE_HI        = 1.0;

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./mX2Res <skimmed.root> <config.yaml>\n";
        return 1;
    }

    gErrorIgnoreLevel = kWarning;
    const std::string infile   = argv[1];
    const std::string yaml     = argv[2];
    const std::string logoPath = "ePIC_logo.png";
    const std::string simCamp  = ExtractSimulationCampaignFromFilename(infile);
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
    const std::string outdir    = energyTag + "/Resolutions/NoCuts/MX2Resolution";

    gSystem->mkdir(outdir.c_str(), kTRUE);
    setupStyle();

    // Load M_X^2 binning from YAML configuration
    BinningConfig cfg;
    try {
        cfg = LoadConfig(yaml, "mx2");
    } catch (const std::exception& e) {
        std::cerr << "YAML error: " << e.what() << "\n";
        return 1;
    }

    std::cout << "Loaded MX2 binning: " << static_cast<int>(cfg.edges.size()) - 1 << " bins. Range: ["
              << cfg.edges.front() << ", " << cfg.edges.back() << "] GeV^2\n";

    TFile* fin = TFile::Open(infile.c_str(), "READ");
    if (!fin || fin->IsZombie()) {
        std::cerr << "Error opening file: " << infile << "\n";
        return 1;
    }

    TTree* tr = dynamic_cast<TTree*>(fin->Get("Events"));
    if (!tr) tr = dynamic_cast<TTree*>(fin->Get("events"));
    if (!tr) {
        std::cerr << "Error: TTree 'Events'/'events' not found in " << infile << "\n";
        fin->Close();
        delete fin;
        return 1;
    }

    // Initialize histogram and graph resolution structures for M_X^2
    ResPlots p = MakeResPlots(cfg, "MX2", MX2_PLOT_MIN, MX2_PLOT_MAX, true, RELRES_FINEBINS);

    float mx2_truth = BADVAL;
    float mx2_reco  = BADVAL;

    tr->SetBranchStatus("*", 0);
    tr->SetBranchStatus("MX2_truth", 1);
    tr->SetBranchStatus("MX2_reco", 1);

    tr->SetBranchAddress("MX2_truth", &mx2_truth);
    tr->SetBranchAddress("MX2_reco",  &mx2_reco);

    const Long64_t nEntries = tr->GetEntries();
    std::cout << "Processing " << nEntries << " events...\n";

    for (Long64_t ie = 0; ie < nEntries; ++ie) {
        tr->GetEntry(ie);

        if (good(mx2_truth) && mx2_truth > 0.0f) {
            p.hTruth_fine->Fill(mx2_truth);
            p.hTruth_yaml->Fill(mx2_truth);
        }

        if (good(mx2_reco) && mx2_reco > 0.0f) {
            p.hReco_fine->Fill(mx2_reco);
            p.hReco_yaml->Fill(mx2_reco);

            if (good(mx2_truth) && mx2_truth > 0.0f) {
                const float rr = relres(mx2_reco, mx2_truth);
                if (good(rr)) {
                    p.hRelDist->Fill(rr);
                    const int ib = FindEdgeBin(p.edges_yaml, mx2_truth);
                    if (ib >= 0) p.hSlices[ib]->Fill(rr);
                }
            }
        }
    }

    std::cout << "Loop completed. Analyzing resolution profiles and parametric fits for MX2...\n";
    BuildGraphs(p);
    BuildGraphsFit(p, REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, FIT_RANGE_LO, FIT_RANGE_HI);

    // Render resolution plots and diagnostic comparisons
    drawTruth(p, "MX2", "M_{X}^{2} [GeV^{2}]", MX2_PLOT_MIN, MX2_PLOT_MAX, true, true, outdir, logoPath, infile, hdrLabel);
    drawReco(p, "MX2", "M_{X}^{2} [GeV^{2}]", MX2_PLOT_MIN, MX2_PLOT_MAX, true, true, outdir, logoPath, infile, hdrLabel);
    drawTruthAndReco(p, "MX2", "M_{X}^{2} [GeV^{2}]", MX2_PLOT_MIN, MX2_PLOT_MAX, true, true, outdir, logoPath, infile, hdrLabel);
    drawRelResSlices(p, "MX2", "M_{X}^{2}", REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, FIT_RANGE_LO, FIT_RANGE_HI, outdir, logoPath, infile, hdrLabel);
    drawGlobalRelRes(p, "MX2", "M_{X}^{2}", GLOBAL_REBIN_THRESHOLD_FRAC, GLOBAL_REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI, outdir, logoPath, infile, hdrLabel, GLOBAL_FIT_RANGE_LO, GLOBAL_FIT_RANGE_HI);
    drawMeanRmsVsTruth(p, "MX2", "M_{X}^{2}", true, outdir, logoPath, infile, hdrLabel);
    drawFitVsTruth(p, "MX2", "M_{X}^{2}", true, outdir, logoPath, infile, hdrLabel);
    drawTruthBinned(p, "MX2", "M_{X}^{2} [GeV^{2}]", true, true, outdir, logoPath, infile, hdrLabel);
    drawRecoBinned(p, "MX2", "M_{X}^{2} [GeV^{2}]", true, true, outdir, logoPath, infile, hdrLabel);
    drawTruthAndRecoBinned(p, "MX2", "M_{X}^{2} [GeV^{2}]", true, true, outdir, logoPath, infile, hdrLabel);
    drawBinWidthVsResolutionBins(p, "MX2", "M_{X}^{2}", outdir, logoPath, infile, hdrLabel);

    fin->Close();
    delete fin;

    std::cout << "All plots successfully saved in: " << outdir << "/\n";
    return 0;
}
