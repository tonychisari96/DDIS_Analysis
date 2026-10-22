// ==============================================================================
// W2Res.cpp
//
// Computes and visualizes W^2 (hadronic center-of-mass energy squared) reconstruction
// resolution and bias across the four standard DIS reconstruction methods:
//   1. Electron Method (EM)
//   2. Double Angle (DA)
//   3. Sigma Method
//   4. eSigma Method
// Slices resolutions across W^2 truth bins, performs Double-Sided Crystal Ball
// (DSCB) fits, and checks bin width vs. resolution criteria.
//
// Compilation:
//   g++ -std=c++17 src/W2Res.cpp -Iinclude -lyaml-cpp -o W2Res $(root-config --cflags --glibs)
//
// Usage:
//   ./W2Res <skimmed_file.root> <config.yaml>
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

static constexpr double W2_PLOT_MIN          = 1.0;
static constexpr double W2_PLOT_MAX          = 5000.0;
static constexpr int    RELRES_FINEBINS      = 5000;
static constexpr int    REBIN_MINBINS        = 20;
static constexpr double REBIN_THRESHOLD_FRAC = 0.02;
static constexpr bool   W2_LOG_SCALE         = true;

static constexpr std::array<double, NMETHODS> FIT_RANGE_LO = {-1.0, -1.0, -1.0, -1.0};
static constexpr std::array<double, NMETHODS> FIT_RANGE_HI = { 1.0,  1.0,  1.0,  1.0};

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: ./W2Res <skimmed.root> <bins.yaml>\n";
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
  const std::string outdir    = energyTag + "/Resolutions/NoCuts/W2Resolution";

  gSystem->mkdir(outdir.c_str(), kTRUE);
  setupStyle();

  BinningConfig cfg;
  try {
    cfg = LoadConfig(yaml, "W2");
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

  ResPlots p = MakeResPlots(cfg, "W2", W2_PLOT_MIN, W2_PLOT_MAX, W2_LOG_SCALE, RELRES_FINEBINS);

  float W2_truth  = BADVAL;
  float W2_EM     = BADVAL;
  float W2_DA     = BADVAL;
  float W2_Sigma  = BADVAL;
  float W2_ESigma = BADVAL;

  tr->SetBranchAddress("W2_truth", &W2_truth);
  tr->SetBranchAddress("W2_EM", &W2_EM);
  tr->SetBranchAddress("W2_DA", &W2_DA);
  tr->SetBranchAddress("W2_Sigma", &W2_Sigma);
  tr->SetBranchAddress("W2_ESigma", &W2_ESigma);

  const std::array<float *, NMETHODS> W2r = {&W2_EM, &W2_DA, &W2_Sigma, &W2_ESigma};
  const Long64_t nEntries = tr->GetEntries();
  std::cout << "Processing " << nEntries << " events...\n";

  for (Long64_t ie = 0; ie < nEntries; ++ie) {
    tr->GetEntry(ie);

    if (good(W2_truth)) {
      p.hTruth_fine->Fill(W2_truth);
      p.hTruth_yaml->Fill(W2_truth);
    }

    for (int im = 0; im < NMETHODS; ++im) {
      float W2rec = *W2r[im];
      if (good(W2rec)) {
        p.hReco_fine[im]->Fill(W2rec);
        p.hReco_yaml[im]->Fill(W2rec);
      }
      const float rr = relres(W2rec, W2_truth);
      if (good(rr)) {
        p.hRelDist[im]->Fill(rr);
        const int ib = FindEdgeBin(p.edges_yaml, W2_truth);
        if (ib >= 0) {
          p.hSlices[im][ib]->Fill(rr);
        }
      }
    }
  }

  std::cout << "Loop completed. Building graphs and DSCB fits...\n";
  BuildGraphs(p);
  BuildGraphsFit(p, REBIN_THRESHOLD_FRAC, REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI);

  drawTruth(p, "W2", "W^{2} [GeV^{2}]", W2_PLOT_MIN, W2_PLOT_MAX, W2_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawReco(p, "W2", "W^{2} [GeV^{2}]", W2_PLOT_MIN, W2_PLOT_MAX, W2_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawTruthAndReco(p, "W2", "W^{2} [GeV^{2}]", W2_PLOT_MIN, W2_PLOT_MAX, W2_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawRelResSlices(p, "W2", "W^{2}", REBIN_THRESHOLD_FRAC, REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI, outdir, logoPath, infile, hdrLabel);
  drawGlobalRelRes(p, "W2", "W^{2}", REBIN_THRESHOLD_FRAC, REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI, outdir, logoPath, infile, hdrLabel);
  drawMeanRmsVsTruth(p, "W2", "W^{2}", W2_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
  drawFitVsTruth(p, "W2", "W^{2}", W2_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
  drawTruthBinned(p, "W2", "W^{2} [GeV^{2}]", W2_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawRecoBinned(p, "W2", "W^{2} [GeV^{2}]", W2_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawTruthAndRecoBinned(p, "W2", "W^{2} [GeV^{2}]", W2_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawBinWidthVsResolutionBins(p, "W2", "W^{2} [GeV^{2}]", outdir, logoPath, infile, hdrLabel);

  fin->Close();
  delete fin;

  std::cout << "All plots successfully saved in: " << outdir << "/\n";
  return 0;
}