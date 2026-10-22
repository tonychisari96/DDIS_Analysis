// ==============================================================================
// yRes.cpp
//
// Computes and visualizes the inelasticity y reconstruction resolution and bias
// across the four standard DIS reconstruction methods:
//   1. Electron Method (EM)
//   2. Double Angle (DA)
//   3. Sigma Method
//   4. eSigma Method
// Slices resolutions across y truth bins, performs Double-Sided Crystal Ball
// (DSCB) fits, and checks bin width vs. resolution criteria.
//
// Compilation:
//   g++ -std=c++17 src/yRes.cpp -Iinclude -lyaml-cpp -o yRes $(root-config --cflags --glibs)
//
// Usage:
//   ./yRes <skimmed_file.root> <config.yaml>
// ==============================================================================

#include <array>
#include <iostream>
#include <string>

#include "TError.h"
#include "TFile.h"
#include "TSystem.h"
#include "TTree.h"

#include "4MethodRes.hpp"

// ------------------------------------------------------------------------------
// Analysis Parameters & Fit Boundaries
// ------------------------------------------------------------------------------

static constexpr double y_PLOT_MIN                  = 0.001;
static constexpr double y_PLOT_MAX                  = 1.1;
static constexpr int    RELRES_FINEBINS             = 10000;
static constexpr int    RELRES_SLICE_NBINS          = 50;
static constexpr int    GLOBAL_REBIN_MINBINS        = 450;
static constexpr double REBIN_THRESHOLD_FRAC        = 0.01;
static constexpr double GLOBAL_REBIN_THRESHOLD_FRAC = 0.20;
static constexpr bool   y_LOG_SCALE                 = false;

static constexpr std::array<double, NMETHODS> FIT_RANGE_LO        = {-0.5,  -1.0, -1.0, -1.0};
static constexpr std::array<double, NMETHODS> FIT_RANGE_HI        = { 0.5,   1.0,  1.0,  1.0};
static constexpr std::array<double, NMETHODS> GLOBAL_FIT_RANGE_LO = {-0.01, -1.0, -1.0, -1.0};
static constexpr std::array<double, NMETHODS> GLOBAL_FIT_RANGE_HI = { 0.01,  1.0,  1.0,  1.0};

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: ./yRes <skimmed.root> <bins.yaml>\n";
    return 1;
  }

  gErrorIgnoreLevel = kWarning;
  const std::string infile   = argv[1];
  const std::string yaml     = argv[2];
  const std::string logoPath = "ePIC_logo.png";

  std::string simCamp = ExtractSimulationCampaignFromFilename(infile);
  const std::string hdrLabel = simCamp.empty() ? "Simulation 26.07.1" : ("Simulation " + simCamp);

  // Extract energy tag (NNxNNN) from "skimmed_NNxNNN_DDIS.root"
  auto extractEnergyTag = [](const std::string &path) -> std::string {
    size_t slash = path.rfind('/');
    std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t s = fname.find('_');
    size_t e = fname.rfind('_');
    if (s != std::string::npos && e != std::string::npos && s != e) {
      return fname.substr(s + 1, e - s - 1);
    }
    return "unknown";
  };
  const std::string energyTag = extractEnergyTag(infile);
  const std::string outdir    = energyTag + "/Resolutions/NoCuts/yResolution";

  gSystem->mkdir(outdir.c_str(), kTRUE);
  setupStyle();

  BinningConfig cfg;
  try {
    cfg = LoadConfig(yaml, "y");
  } catch (const std::exception &e) {
    std::cerr << "YAML error: " << e.what() << "\n";
    return 1;
  }

  TFile *fin = TFile::Open(infile.c_str(), "READ");
  if (!fin || fin->IsZombie()) {
    std::cerr << "Error opening file: " << infile << "\n";
    return 1;
  }

  TTree *tr = dynamic_cast<TTree *>(fin->Get("Events"));
  if (!tr) tr = dynamic_cast<TTree *>(fin->Get("events"));
  if (!tr) {
    std::cerr << "TTree 'Events'/'events' not found\n";
    fin->Close();
    delete fin;
    return 1;
  }

  ResPlots p = MakeResPlots(cfg, "y", y_PLOT_MIN, y_PLOT_MAX, y_LOG_SCALE, RELRES_FINEBINS);

  float y_truth  = BADVAL;
  float y_EM     = BADVAL;
  float y_DA     = BADVAL;
  float y_Sigma  = BADVAL;
  float y_ESigma = BADVAL;

  tr->SetBranchAddress("y_truth", &y_truth);
  tr->SetBranchAddress("y_EM", &y_EM);
  tr->SetBranchAddress("y_DA", &y_DA);
  tr->SetBranchAddress("y_Sigma", &y_Sigma);
  tr->SetBranchAddress("y_ESigma", &y_ESigma);

  const std::array<float *, NMETHODS> yr = {&y_EM, &y_DA, &y_Sigma, &y_ESigma};
  const Long64_t nEntries = tr->GetEntries();
  std::cout << "Processing " << nEntries << " events...\n";

  for (Long64_t ie = 0; ie < nEntries; ++ie) {
    tr->GetEntry(ie);

    if (good(y_truth)) {
      p.hTruth_fine->Fill(y_truth);
      p.hTruth_yaml->Fill(y_truth);
    }

    for (int im = 0; im < NMETHODS; ++im) {
      float yrec = *yr[im];
      if (good(yrec)) {
        p.hReco_fine[im]->Fill(yrec);
        p.hReco_yaml[im]->Fill(yrec);
      }
      const float rr = relres(yrec, y_truth);
      if (good(rr)) {
        p.hRelDist[im]->Fill(rr);
        const int ib = FindEdgeBin(p.edges_yaml, y_truth);
        if (ib >= 0) {
          p.hSlices[im][ib]->Fill(rr);
        }
      }
    }
  }

  std::cout << "Loop completed. Building graphs and DSCB fits...\n";
  BuildGraphs(p);
  BuildGraphsFit(p, REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, FIT_RANGE_LO, FIT_RANGE_HI);

  drawTruth(p, "y", "y", y_PLOT_MIN, y_PLOT_MAX, false, true, outdir, logoPath, infile, hdrLabel);
  drawReco(p, "y", "y", y_PLOT_MIN, y_PLOT_MAX, false, true, outdir, logoPath, infile, hdrLabel);
  drawTruthAndReco(p, "y", "y", y_PLOT_MIN, y_PLOT_MAX, false, true, outdir, logoPath, infile, hdrLabel);
  drawRelResSlices(p, "y", "y", REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, FIT_RANGE_LO, FIT_RANGE_HI, outdir, logoPath, infile, hdrLabel);
  drawGlobalRelRes(p, "y", "y", GLOBAL_REBIN_THRESHOLD_FRAC, GLOBAL_REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI, outdir, logoPath, infile, hdrLabel, GLOBAL_FIT_RANGE_LO, GLOBAL_FIT_RANGE_HI);
  drawMeanRmsVsTruth(p, "y", "y", false, outdir, logoPath, infile, hdrLabel);
  drawFitVsTruth(p, "y", "y", false, outdir, logoPath, infile, hdrLabel);
  drawTruthBinned(p, "y", "y", false, true, outdir, logoPath, infile, hdrLabel);
  drawRecoBinned(p, "y", "y", false, true, outdir, logoPath, infile, hdrLabel);
  drawTruthAndRecoBinned(p, "y", "y", false, true, outdir, logoPath, infile, hdrLabel);
  drawBinWidthVsResolutionBins(p, "y", "y", outdir, logoPath, infile, hdrLabel);

  fin->Close();
  delete fin;

  std::cout << "All plots successfully saved in: " << outdir << "/\n";
  return 0;
}