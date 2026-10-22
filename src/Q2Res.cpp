// ==============================================================================
// Q2Res.cpp
//
// Computes and visualizes Q^2 reconstruction resolution and bias across the four
// standard DIS reconstruction methods:
//   1. Electron Method (EM)
//   2. Double Angle (DA)
//   3. Sigma Method
//   4. eSigma Method
// Slices resolutions across Q^2 truth bins, performs Double-Sided Crystal Ball
// (DSCB) fits, and checks bin width vs. resolution criteria.
//
// Compilation:
//   g++ src/Q2Res.cpp -Iinclude -lyaml-cpp -o Q2Res $(root-config --cflags --glibs)
//
// Usage:
//   ./Q2Res <skimmed_file.root> <config.yaml>
// ==============================================================================

#include <array>
#include <iostream>
#include <string>

#include "TFile.h"
#include "TSystem.h"
#include "TTree.h"

#include "4MethodRes.hpp"

// ------------------------------------------------------------------------------
// Analysis Parameters & Fit Boundaries
// ------------------------------------------------------------------------------

static constexpr double Q2_PLOT_MIN                = 5.0;
static constexpr double Q2_PLOT_MAX                = 200.0;
static constexpr int    RELRES_FINEBINS            = 2000;
static constexpr int    REBIN_MINBINS              = 50;
static constexpr int    GLOBAL_REBIN_MINBINS       = 450;
static constexpr double REBIN_THRESHOLD_FRAC       = 0.05;
static constexpr bool   Q2_LOG_SCALE               = true;

static constexpr std::array<double, NMETHODS> FIT_RANGE_LO        = {-0.02,  -1.0, -1.0, -1.0};
static constexpr std::array<double, NMETHODS> FIT_RANGE_HI        = { 0.02,   1.0,  1.0,  1.0};
static constexpr std::array<double, NMETHODS> GLOBAL_FIT_RANGE_LO = {-0.015, -1.0, -1.0, -1.0};
static constexpr std::array<double, NMETHODS> GLOBAL_FIT_RANGE_HI = { 0.015,  1.0,  1.0,  1.0};

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./Q2Res <skimmed.root> <bins.yaml>\n";
        return 1;
    }

    gErrorIgnoreLevel = kWarning;
    const std::string infile   = argv[1];
    const std::string yaml     = argv[2];
    const std::string logoPath = "ePIC_logo.png";
    const std::string simCamp  = ExtractSimulationCampaignFromFilename(infile);
    const std::string hdrLabel = simCamp.empty() ? "Simulation 26.07.1" : ("Simulation " + simCamp);

    // Extract collision energy tag (e.g. "10x100") from filename
    auto extractEnergyTag = [](const std::string& path) -> std::string {
        size_t slash = path.rfind('/');
        std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
        size_t s = fname.find('_');
        size_t e = fname.rfind('_');
        if (s != std::string::npos && e != std::string::npos && s != e) return fname.substr(s + 1, e - s - 1);
        return "unknown";
    };

    const std::string energyTag = extractEnergyTag(infile);
    const std::string outdir    = energyTag + "/Resolutions/NoCuts/Q2Resolution";

    gSystem->mkdir(outdir.c_str(), kTRUE);
    setupStyle();

    // Load Q2 binning from YAML configuration
    BinningConfig cfg;
    try {
        cfg = LoadConfig(yaml, "Q2");
    } catch (const std::exception& e) {
        std::cerr << "YAML error: " << e.what() << "\n";
        return 1;
    }

    std::cout << "Loaded Q2 binning: " << static_cast<int>(cfg.edges.size()) - 1 << " bins. Range: ["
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

    // Initialize histogram and graph resolution structures for Q^2 across all 4 methods
    ResPlots p = MakeResPlots(cfg, "Q2", Q2_PLOT_MIN, Q2_PLOT_MAX, Q2_LOG_SCALE, RELRES_FINEBINS);

    float Q2_truth  = BADVAL;
    float Q2_EM     = BADVAL;
    float Q2_DA     = BADVAL;
    float Q2_Sigma  = BADVAL;
    float Q2_ESigma = BADVAL;

    tr->SetBranchStatus("*", 0);
    auto attachBranch = [&](const char* name, void* addr) {
        if (tr->GetBranch(name)) {
            tr->SetBranchStatus(name, 1);
            tr->SetBranchAddress(name, addr);
        }
    };

    attachBranch("Q2_truth",  &Q2_truth);
    attachBranch("Q2_EM",     &Q2_EM);
    attachBranch("Q2_DA",     &Q2_DA);
    attachBranch("Q2_Sigma",  &Q2_Sigma);
    attachBranch("Q2_ESigma", &Q2_ESigma);

    const std::array<float*, NMETHODS> q2r = {&Q2_EM, &Q2_DA, &Q2_Sigma, &Q2_ESigma};
    const Long64_t nEntries = tr->GetEntries();
    std::cout << "Processing " << nEntries << " events...\n";

    for (Long64_t ie = 0; ie < nEntries; ++ie) {
        tr->GetEntry(ie);

        if (good(Q2_truth)) {
            p.hTruth_fine->Fill(Q2_truth);
            p.hTruth_yaml->Fill(Q2_truth);
        }

        for (int im = 0; im < NMETHODS; ++im) {
            const float q2rec = *q2r[im];
            if (good(q2rec)) {
                p.hReco_fine[im]->Fill(q2rec);
                p.hReco_yaml[im]->Fill(q2rec);
            }

            const float rr = relres(q2rec, Q2_truth);
            if (good(rr)) {
                p.hRelDist[im]->Fill(rr);
                const int ib = FindEdgeBin(p.edges_yaml, Q2_truth);
                if (ib >= 0) p.hSlices[im][ib]->Fill(rr);
            }
        }
    }

    std::cout << "Loop completed. Building resolution profiles and DSCB fits...\n";
    BuildGraphs(p);
    BuildGraphsFit(p, REBIN_THRESHOLD_FRAC, REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI);

    // Render resolution plots and diagnostic comparisons
    drawTruth(p, "Q2", "Q^{2} [GeV^{2}]", Q2_PLOT_MIN, Q2_PLOT_MAX, Q2_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
    drawReco(p, "Q2", "Q^{2} [GeV^{2}]", Q2_PLOT_MIN, Q2_PLOT_MAX, Q2_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
    drawTruthAndReco(p, "Q2", "Q^{2} [GeV^{2}]", Q2_PLOT_MIN, Q2_PLOT_MAX, Q2_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
    drawRelResSlices(p, "Q2", "Q^{2}", REBIN_THRESHOLD_FRAC, REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI, outdir, logoPath, infile, hdrLabel);
    drawGlobalRelRes(p, "Q2", "Q^{2}", REBIN_THRESHOLD_FRAC, GLOBAL_REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI, outdir, logoPath, infile, hdrLabel, GLOBAL_FIT_RANGE_LO, GLOBAL_FIT_RANGE_HI);
    drawMeanRmsVsTruth(p, "Q2", "Q^{2}", Q2_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
    drawFitVsTruth(p, "Q2", "Q^{2}", Q2_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
    drawTruthBinned(p, "Q2", "Q^{2} [GeV^{2}]", Q2_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
    drawRecoBinned(p, "Q2", "Q^{2} [GeV^{2}]", Q2_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
    drawTruthAndRecoBinned(p, "Q2", "Q^{2} [GeV^{2}]", Q2_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
    drawBinWidthVsResolutionBins(p, "Q2", "Q^{2} [GeV^{2}]", outdir, logoPath, infile, hdrLabel);

    fin->Close();
    delete fin;

    std::cout << "All plots successfully saved in: " << outdir << "/\n";
    return 0;
}