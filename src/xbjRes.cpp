// ==============================================================================
// xbjRes.cpp
//
// Computes and visualizes Bjorken x (x_Bj) reconstruction resolution and bias
// across the four standard DIS reconstruction methods:
//   1. Electron Method (EM)
//   2. Double Angle (DA)
//   3. Sigma Method
//   4. eSigma Method
// Slices resolutions across x_Bj truth bins, performs Double-Sided Crystal Ball
// (DSCB) fits, and checks bin width vs. resolution criteria.
//
// Compilation:
//   g++ -std=c++17 src/xbjRes.cpp -Iinclude -lyaml-cpp -o xbjRes $(root-config --cflags --glibs)
//
// Usage:
//   ./xbjRes <skimmed_file.root> <config.yaml>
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

static constexpr double xbj_PLOT_MIN          = 1e-5;
static constexpr double xbj_PLOT_MAX          = 10.0;
static constexpr int    RELRES_FINEBINS       = 1000;
static constexpr int    REBIN_MINBINS         = 50;
static constexpr int    GLOBAL_REBIN_MINBINS  = 450;
static constexpr double REBIN_THRESHOLD_FRAC  = 0.05;
static constexpr bool   xbj_LOG_SCALE         = true;

static constexpr std::array<double, NMETHODS> FIT_RANGE_LO        = {-1.0, -1.0, -1.0, -1.0};
static constexpr std::array<double, NMETHODS> FIT_RANGE_HI        = { 1.0,  1.0,  1.0,  1.0};
static constexpr std::array<double, NMETHODS> GLOBAL_FIT_RANGE_LO = {-1.0, -1.0, -1.0, -1.0};
static constexpr std::array<double, NMETHODS> GLOBAL_FIT_RANGE_HI = { 1.0,  1.0,  1.0,  1.0};

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: ./xbjRes <skimmed.root> <bins.yaml>\n";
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
  const std::string outdir    = energyTag + "/Resolutions/NoCuts/xbjResolution";

  gSystem->mkdir(outdir.c_str(), kTRUE);
  setupStyle();

  BinningConfig cfg;
  try {
    cfg = LoadConfig(yaml, "xbj");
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

  ResPlots p = MakeResPlots(cfg, "xbj", xbj_PLOT_MIN, xbj_PLOT_MAX, xbj_LOG_SCALE, RELRES_FINEBINS);

  float xbj_truth  = BADVAL;
  float xbj_EM     = BADVAL;
  float xbj_DA     = BADVAL;
  float xbj_Sigma  = BADVAL;
  float xbj_ESigma = BADVAL;

  tr->SetBranchAddress("x_truth", &xbj_truth);
  tr->SetBranchAddress("x_EM", &xbj_EM);
  tr->SetBranchAddress("x_DA", &xbj_DA);
  tr->SetBranchAddress("x_Sigma", &xbj_Sigma);
  tr->SetBranchAddress("x_ESigma", &xbj_ESigma);

  const std::array<float *, NMETHODS> xbjr = {&xbj_EM, &xbj_DA, &xbj_Sigma, &xbj_ESigma};
  const Long64_t nEntries = tr->GetEntries();
  std::cout << "Processing " << nEntries << " events...\n";

  for (Long64_t ie = 0; ie < nEntries; ++ie) {
    tr->GetEntry(ie);

    if (good(xbj_truth)) {
      p.hTruth_fine->Fill(xbj_truth);
      p.hTruth_yaml->Fill(xbj_truth);
    }

    for (int im = 0; im < NMETHODS; ++im) {
      float xbjrec = *xbjr[im];
      if (good(xbjrec)) {
        p.hReco_fine[im]->Fill(xbjrec);
        p.hReco_yaml[im]->Fill(xbjrec);
      }
      const float rr = relres(xbjrec, xbj_truth);
      if (good(rr)) {
        p.hRelDist[im]->Fill(rr);
        const int ib = FindEdgeBin(p.edges_yaml, xbj_truth);
        if (ib >= 0) {
          p.hSlices[im][ib]->Fill(rr);
        }
      }
    }
  }

  std::cout << "Loop completed. Building graphs and DSCB fits...\n";
  BuildGraphs(p);
  BuildGraphsFit(p, REBIN_THRESHOLD_FRAC, REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI);

  drawTruth(p, "xbj", "x_{Bj}", xbj_PLOT_MIN, xbj_PLOT_MAX, xbj_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
  drawReco(p, "xbj", "x_{Bj}", xbj_PLOT_MIN, xbj_PLOT_MAX, xbj_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
  drawTruthAndReco(p, "xbj", "x_{Bj}", xbj_PLOT_MIN, xbj_PLOT_MAX, xbj_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
  drawRelResSlices(p, "xbj", "x_{Bj}", REBIN_THRESHOLD_FRAC, REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI, outdir, logoPath, infile, hdrLabel);
  drawGlobalRelRes(p, "xbj", "x_{Bj}", REBIN_THRESHOLD_FRAC, GLOBAL_REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI, outdir, logoPath, infile, hdrLabel, GLOBAL_FIT_RANGE_LO, GLOBAL_FIT_RANGE_HI);
  drawMeanRmsVsTruth(p, "xbj", "x_{Bj}", xbj_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
  drawFitVsTruth(p, "xbj", "x_{Bj}", xbj_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
  drawTruthBinned(p, "xbj", "x_{Bj}", xbj_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
  drawRecoBinned(p, "xbj", "x_{Bj}", xbj_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
  drawTruthAndRecoBinned(p, "xbj", "x_{Bj}", xbj_LOG_SCALE, true, outdir, logoPath, infile, hdrLabel);
  drawBinWidthVsResolutionBins(p, "xbj", "x_{Bj}", outdir, logoPath, infile, hdrLabel);

  fin->Close();
  delete fin;

  std::cout << "All plots successfully saved in: " << outdir << "/\n";
  return 0;
}