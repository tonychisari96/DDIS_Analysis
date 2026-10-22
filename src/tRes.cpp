// ==============================================================================
// tRes.cpp
//
// Computes and visualizes the four-momentum transfer squared |t| reconstruction
// resolution and bias across Far-Forward taggers (Roman Pots and B0 tracker).
// Slices resolutions across |t| truth bins, performs Double-Sided Crystal Ball
// (DSCB) fits, and checks bin width vs. resolution criteria.
//
// Compilation:
//   g++ -std=c++17 src/tRes.cpp -Iinclude -lyaml-cpp -o tRes $(root-config --cflags --glibs)
//
// Usage:
//   ./tRes <skimmed_file.root> <config.yaml>
// ==============================================================================

#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "TFile.h"
#include "TSystem.h"
#include "TTree.h"

#include "TaggedRes.hpp"

using namespace Tagged;

// ------------------------------------------------------------------------------
// Analysis Parameters & Fit Boundaries
// ------------------------------------------------------------------------------

static constexpr double t_PLOT_MIN                  = 1e-4;
static constexpr double t_PLOT_MAX                  = 2.0;
static constexpr int    RELRES_FINEBINS             = 100;
static constexpr int    RELRES_SLICE_NBINS          = 30;
static constexpr std::array<int, NTAGGERS> GLOBAL_REBIN_MINBINS = {150, 150};
static constexpr double REBIN_THRESHOLD_FRAC        = 0.01;
static constexpr double GLOBAL_REBIN_THRESHOLD_FRAC = 0.05;
static constexpr bool   t_LOG_SCALE                 = true;

static constexpr std::array<double, NTAGGERS> FIT_RANGE_LO        = {-0.9, -0.1};
static constexpr std::array<double, NTAGGERS> FIT_RANGE_HI        = { 0.9,  0.1};
static constexpr std::array<double, NTAGGERS> GLOBAL_FIT_RANGE_LO = {-0.4, -0.1};
static constexpr std::array<double, NTAGGERS> GLOBAL_FIT_RANGE_HI = { 0.4,  0.1};

// ------------------------------------------------------------------------------
// Configuration Loader
// ------------------------------------------------------------------------------

static TagBinningConfig LoadConfig(const std::string &yamlFile, bool use_generic, bool use_B0) {
  TagBinningConfig cfg;
  YAML::Node root = YAML::LoadFile(yamlFile);

  if (!use_B0 || use_generic) {
    std::vector<double> edges;
    if (root["t_bins"] && root["t_bins"].IsSequence()) {
      for (const auto &n : root["t_bins"]) edges.push_back(n.as<double>());
    } else if (root["trp_bins"] && root["trp_bins"].IsSequence()) {
      for (const auto &n : root["trp_bins"]) edges.push_back(n.as<double>());
    }
    if (edges.size() < 2) {
      throw std::runtime_error("Missing t_bins or trp_bins in YAML");
    }
    cfg.edges[RP] = edges;
    cfg.edges[B0] = edges;
  } else {
    const std::array<std::string, NTAGGERS> keys = {"trp_bins", "tb0_bins"};
    for (int it = 0; it < NTAGGERS; ++it) {
      if (!root[keys[it]] || !root[keys[it]].IsSequence()) {
        throw std::runtime_error("Missing " + keys[it] + " in YAML");
      }
      for (const auto &n : root[keys[it]]) {
        cfg.edges[it].push_back(n.as<double>());
      }
      if (cfg.edges[it].size() < 2) {
        throw std::runtime_error(keys[it] + " must have at least 2 entries");
      }
    }
  }

  if (root["resolution_ranges"] && root["resolution_ranges"]["t"]) {
    auto rr = root["resolution_ranges"]["t"];
    if (rr["min"])   cfg.res.min   = rr["min"].as<double>();
    if (rr["max"])   cfg.res.max   = rr["max"].as<double>();
    if (rr["nbins"]) cfg.res.nbins = rr["nbins"].as<int>();
  }
  return cfg;
}

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: ./tRes <skimmed.root> <config.yaml>\n";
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
  const std::string outdir    = energyTag + "/Resolutions/NoCuts/tResolution";

  gSystem->mkdir(outdir.c_str(), kTRUE);
  setupStyle();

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

  // Parse B0 tagger configuration
  bool use_B0 = true;
  YAML::Node rootYaml = YAML::LoadFile(yaml);
  if (rootYaml["use_B0"])            use_B0 = rootYaml["use_B0"].as<bool>();
  else if (rootYaml["enable_B0"])    use_B0 = rootYaml["enable_B0"].as<bool>();
  else if (rootYaml["disable_B0"])   use_B0 = !rootYaml["disable_B0"].as<bool>();
  else if (rootYaml["cuts"] && rootYaml["cuts"]["use_B0"])     use_B0 = rootYaml["cuts"]["use_B0"].as<bool>();
  else if (rootYaml["cuts"] && rootYaml["cuts"]["enable_B0"])  use_B0 = rootYaml["cuts"]["enable_B0"].as<bool>();
  else if (rootYaml["cuts"] && rootYaml["cuts"]["disable_B0"]) use_B0 = !rootYaml["cuts"]["disable_B0"].as<bool>();

  if (use_B0) {
    if (rootYaml["use_t_B0"])            use_B0 = rootYaml["use_t_B0"].as<bool>();
    else if (rootYaml["use_B0_t"])       use_B0 = rootYaml["use_B0_t"].as<bool>();
    else if (rootYaml["use_t_b0"])       use_B0 = rootYaml["use_t_b0"].as<bool>();
    else if (rootYaml["enable_t_B0"])    use_B0 = rootYaml["enable_t_B0"].as<bool>();
    else if (rootYaml["disable_t_B0"])   use_B0 = !rootYaml["disable_t_B0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["use_t_B0"])     use_B0 = rootYaml["cuts"]["use_t_B0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["use_B0_t"])     use_B0 = rootYaml["cuts"]["use_B0_t"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["use_t_b0"])     use_B0 = rootYaml["cuts"]["use_t_b0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["enable_t_B0"])  use_B0 = rootYaml["cuts"]["enable_t_B0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["disable_t_B0"]) use_B0 = !rootYaml["cuts"]["disable_t_B0"].as<bool>();
  }

  std::cout << "tRes B0 tagger status: " << (use_B0 ? "ENABLED" : "DISABLED") << "\n";

  bool empty_RP = is_branch_empty(tr, "t_RP");
  bool empty_B0 = !use_B0 || is_branch_empty(tr, "t_B0");
  bool use_generic = empty_RP || empty_B0;

  TagBinningConfig cfg;
  try {
    cfg = LoadConfig(yaml, use_generic, use_B0);
  } catch (const std::exception &e) {
    std::cerr << "YAML error: " << e.what() << "\n";
    fin->Close();
    delete fin;
    return 1;
  }

  if (use_generic) {
    std::cout << "Using generic t_bins because one of the branches (t_RP or t_B0) is empty/missing or disabled.\n";
  }

  for (int it = 0; it < NTAGGERS; ++it) {
    if (it == B0 && !use_B0) continue;
    std::cout << "Tagger " << TNAME[it] << ": " << (int)cfg.edges[it].size() - 1
              << " bins  [" << cfg.edges[it].front() << ", "
              << cfg.edges[it].back() << "] GeV^2\n";
  }

  TagPlots p = MakeTagPlots(cfg, "t", "|t|", t_PLOT_MIN, t_PLOT_MAX,
                            t_LOG_SCALE, RELRES_FINEBINS, false);

  float t_truth = BADVAL;
  float t_rp    = BADVAL;
  float t_b0    = BADVAL;

  tr->SetBranchAddress("t_truth", &t_truth);
  if (tr->GetBranch("t_RP")) {
    tr->SetBranchAddress("t_RP", &t_rp);
  }
  if (use_B0 && tr->GetBranch("t_B0")) {
    tr->SetBranchAddress("t_B0", &t_b0);
  }

  const Long64_t nEntries = tr->GetEntries();
  std::cout << "Processing " << nEntries << " events...\n";

  for (Long64_t ie = 0; ie < nEntries; ++ie) {
    tr->GetEntry(ie);

    const float t_abs = good(t_truth) ? std::fabs(t_truth) : BADVAL;

    if (good(t_abs)) {
      p.hTruth_fine->Fill(t_abs);
      p.hTruth_yaml->Fill(t_abs);
    }

    if (good(t_rp)) {
      p.hReco_fine[RP]->Fill(t_rp);
      p.hReco_yaml[RP]->Fill(t_rp);
      const float rr = relres(t_rp, t_abs);
      if (good(rr)) {
        const int ib = FindEdgeBin(p.edges_yaml[RP], t_abs);
        if (ib >= 0) {
          p.hRelDist[RP]->Fill(rr);
          p.hSlices[RP][ib]->Fill(rr);
        }
      }
    }

    if (use_B0 && good(t_b0)) {
      p.hReco_fine[B0]->Fill(t_b0);
      p.hReco_yaml[B0]->Fill(t_b0);
      const float rr = relres(t_b0, t_abs);
      if (good(rr)) {
        const int ib = FindEdgeBin(p.edges_yaml[B0], t_abs);
        if (ib >= 0) {
          p.hRelDist[B0]->Fill(rr);
          p.hSlices[B0][ib]->Fill(rr);
        }
      }
    }
  }

  std::cout << "Loop completed. Building graphs and DSCB fits...\n";
  BuildGraphs(p);
  BuildGraphsFit(p, REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, FIT_RANGE_LO, FIT_RANGE_HI);

  const std::string U = "[GeV^{2}]";

  drawTruth(p, "t", t_PLOT_MIN, t_PLOT_MAX, t_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
  drawReco(p, "t", "|t| [GeV^{2}]", t_PLOT_MIN, t_PLOT_MAX, t_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawTruthAndReco(p, "t", "|t| [GeV^{2}]", t_PLOT_MIN, t_PLOT_MAX, t_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawRelResSlices(p, "t", "|t|", REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, FIT_RANGE_LO, FIT_RANGE_HI, U, outdir, logoPath, infile, hdrLabel);
  drawGlobalRelRes(p, "t", "|t|", GLOBAL_REBIN_THRESHOLD_FRAC, GLOBAL_REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI, U, outdir, logoPath, infile, hdrLabel, GLOBAL_FIT_RANGE_LO, GLOBAL_FIT_RANGE_HI);
  drawMeanRmsVsTruth(p, "t", "|t|", t_LOG_SCALE, t_PLOT_MIN * 300.0, t_PLOT_MAX, outdir, logoPath, infile, hdrLabel, U);
  drawFitVsTruth(p, "t", "|t|", t_LOG_SCALE, t_PLOT_MIN * 300.0, t_PLOT_MAX, outdir, logoPath, infile, hdrLabel, U);
  drawTruthBinned(p, "t", t_PLOT_MIN, t_PLOT_MAX, t_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
  drawRecoBinned(p, "t", "|t| [GeV^{2}]", t_LOG_SCALE, false, t_PLOT_MIN, t_PLOT_MAX, outdir, logoPath, infile, hdrLabel);
  drawTruthAndRecoBinned(p, "t", "|t| [GeV^{2}]", t_LOG_SCALE, false, t_PLOT_MIN * 300.0, t_PLOT_MAX, outdir, logoPath, infile, hdrLabel);
  drawMeanRmsBoth(p, "t", "|t|", t_LOG_SCALE, t_PLOT_MIN * 300.0, t_PLOT_MAX, 1.05, outdir, logoPath, infile, hdrLabel, U);
  drawFitBoth(p, "t", "|t|", t_LOG_SCALE, t_PLOT_MIN * 300.0, t_PLOT_MAX, 1.05, outdir, logoPath, infile, hdrLabel, U);
  drawBinWidthVsResolutionBins(p, "t", "|t|", outdir, logoPath, infile, hdrLabel, false);

  fin->Close();
  delete fin;

  std::cout << "All plots successfully saved in: " << outdir << "/\n";
  return 0;
}