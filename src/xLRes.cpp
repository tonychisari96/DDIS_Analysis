// ==============================================================================
// xLRes.cpp
//
// Computes and visualizes the longitudinal proton momentum fraction x_L
// reconstruction resolution and bias across Far-Forward taggers (Roman Pots and
// B0 tracker). Slices resolutions across x_L truth bins, performs Double-Sided
// Crystal Ball (DSCB) fits, generates logarithmic slice distributions, and checks
// bin width vs. resolution criteria.
//
// Compilation:
//   g++ -std=c++17 src/xLRes.cpp -Iinclude -lyaml-cpp -o xLRes $(root-config --cflags --glibs)
//
// Usage:
//   ./xLRes <skimmed_file.root> <config.yaml>
// ==============================================================================

#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "TCanvas.h"
#include "TError.h"
#include "TFile.h"
#include "TH1.h"
#include "TPaveText.h"
#include "TSystem.h"
#include "TTree.h"

#include "TaggedRes.hpp"

using namespace Tagged;

// ------------------------------------------------------------------------------
// Analysis Parameters & Fit Boundaries
// ------------------------------------------------------------------------------

static constexpr double xL_PLOT_MIN                  = 0.6;
static constexpr double xL_PLOT_MAX                  = 1.1;
static constexpr int    RELRES_FINEBINS              = 100;
static constexpr int    RELRES_SLICE_NBINS           = 30;
static constexpr std::array<int, NTAGGERS> GLOBAL_REBIN_MINBINS = {200, 200};
static constexpr double REBIN_THRESHOLD_FRAC         = 0.01;
static constexpr double GLOBAL_REBIN_THRESHOLD_FRAC  = 0.05;
static constexpr bool   xL_LOG_SCALE                 = true;

static constexpr std::array<double, NTAGGERS> FIT_RANGE_LO        = {-0.02, -0.2};
static constexpr std::array<double, NTAGGERS> FIT_RANGE_HI        = { 0.02,  0.2};
static constexpr std::array<double, NTAGGERS> GLOBAL_FIT_RANGE_LO = {-0.01, -0.1};
static constexpr std::array<double, NTAGGERS> GLOBAL_FIT_RANGE_HI = { 0.01,  0.1};

// ------------------------------------------------------------------------------
// Configuration Loader
// ------------------------------------------------------------------------------

static TagBinningConfig LoadConfig(const std::string &yamlFile, bool use_generic, bool use_B0) {
  TagBinningConfig cfg;
  YAML::Node root = YAML::LoadFile(yamlFile);

  if (!use_B0 || use_generic) {
    std::vector<double> edges;
    if (root["xL_bins"] && root["xL_bins"].IsSequence()) {
      for (const auto &n : root["xL_bins"]) edges.push_back(n.as<double>());
    } else if (root["xL_RP_bins"] && root["xL_RP_bins"].IsSequence()) {
      for (const auto &n : root["xL_RP_bins"]) edges.push_back(n.as<double>());
    }
    if (edges.size() < 2) {
      throw std::runtime_error("Missing xL_bins or xL_RP_bins in YAML");
    }
    cfg.edges[RP] = edges;
    cfg.edges[B0] = edges;
  } else {
    const std::array<std::string, NTAGGERS> keys = {"xL_RP_bins", "xL_B0_bins"};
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

  if (root["resolution_ranges"] && root["resolution_ranges"]["xL"]) {
    auto rr = root["resolution_ranges"]["xL"];
    if (rr["min"])   cfg.res.min   = rr["min"].as<double>();
    if (rr["max"])   cfg.res.max   = rr["max"].as<double>();
    if (rr["nbins"]) cfg.res.nbins = rr["nbins"].as<int>();
  }
  return cfg;
}

// ------------------------------------------------------------------------------
// Logarithmic Slices of Relative Resolution
// ------------------------------------------------------------------------------

static void drawRelResSlicesLog(const TagPlots &p, const std::string &varName,
                                const std::string &axisLabel, double thresholdFrac,
                                int sliceNBins, const std::string &outdir,
                                const std::string &logo, const std::string &infile,
                                const std::string &hdrLabel) {
  (void)thresholdFrac;
  (void)sliceNBins;
  const std::string logdir = outdir + "/log";
  gSystem->mkdir(logdir.c_str(), kTRUE);

  for (int it = 0; it < NTAGGERS; ++it) {
    if (!is_tagger_active(p, it)) continue;

    const std::string tagger_logdir = logdir + "/Res_Bins_" + TNAME[it];
    gSystem->mkdir(tagger_logdir.c_str(), kTRUE);

    const int ny = (int)p.edges_yaml[it].size() - 1;
    for (int ib = 0; ib < ny; ++ib) {
      TH1D *h = p.hSlices[it][ib];
      if (!h || h->GetEntries() <= 0) continue;

      TH1D *hz = dynamic_cast<TH1D *>(h->Clone(Form("%s_log_bin%d", h->GetName(), ib)));
      if (!hz) continue;
      hz->SetDirectory(nullptr);
      hz->GetXaxis()->SetRangeUser(-1.0, 1.0);

      TCanvas c(Form("cSliceLog_%s_%s_bin%d", varName.c_str(), TNAME[it].c_str(), ib), "", 1100, 1000);
      applyPadMargins(c);
      c.SetLogy(1);

      styleReco(hz, it);

      hz->GetXaxis()->SetTitle(Form("(%s_{%s} - %s_{truth})/%s_{truth}",
                                    axisLabel.c_str(), TNAME[it].c_str(),
                                    axisLabel.c_str(), axisLabel.c_str()));
      hz->GetYaxis()->SetTitle("Number of events");
      hz->GetXaxis()->SetTitleOffset(1.4);

      hz->SetMinimum(0.5);
      hz->SetMaximum(hz->GetMaximum() * 10.0);

      hz->Draw("hist");

      DrawHeader(&c, logo, infile, hdrLabel);

      TPaveText *pt = new TPaveText(0.55, 0.80, 0.85, 0.86, "NDC");
      pt->SetFillStyle(0);
      pt->SetBorderSize(0);
      pt->SetTextAlign(22);
      pt->SetTextSize(0.025);
      pt->AddText(Form("%s: %s_{truth} #in [%g, %g]",
                       (TNAME[it] == "RP" ? "Roman Pots (RP)" : "B0 Tracker"),
                       axisLabel.c_str(), p.edges_yaml[it][ib], p.edges_yaml[it][ib + 1]));
      pt->Draw();

      c.SaveAs(Form("%s/relres_log_%s_bin%d.png", tagger_logdir.c_str(), varName.c_str(), ib));

      delete pt;
      delete hz;
    }
  }
}

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: ./xLRes <skimmed.root> <config.yaml>\n";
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
  const std::string outdir    = energyTag + "/Resolutions/NoCuts/xLResolution";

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
    if (rootYaml["use_xL_B0"])            use_B0 = rootYaml["use_xL_B0"].as<bool>();
    else if (rootYaml["use_B0_xL"])       use_B0 = rootYaml["use_B0_xL"].as<bool>();
    else if (rootYaml["use_xl_b0"])       use_B0 = rootYaml["use_xl_b0"].as<bool>();
    else if (rootYaml["use_xl_B0"])       use_B0 = rootYaml["use_xl_B0"].as<bool>();
    else if (rootYaml["enable_xL_B0"])    use_B0 = rootYaml["enable_xL_B0"].as<bool>();
    else if (rootYaml["disable_xL_B0"])   use_B0 = !rootYaml["disable_xL_B0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["use_xL_B0"])     use_B0 = rootYaml["cuts"]["use_xL_B0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["use_B0_xL"])     use_B0 = rootYaml["cuts"]["use_B0_xL"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["use_xl_b0"])     use_B0 = rootYaml["cuts"]["use_xl_b0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["use_xl_B0"])     use_B0 = rootYaml["cuts"]["use_xl_B0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["enable_xL_B0"])  use_B0 = rootYaml["cuts"]["enable_xL_B0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["disable_xL_B0"]) use_B0 = !rootYaml["cuts"]["disable_xL_B0"].as<bool>();
  }

  std::cout << "xLRes B0 tagger status: " << (use_B0 ? "ENABLED" : "DISABLED") << "\n";

  bool empty_RP = is_branch_empty(tr, "xL_RP");
  bool empty_B0 = !use_B0 || is_branch_empty(tr, "xL_B0");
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
    std::cout << "Using generic xL_bins because one of the branches (xL_RP or xL_B0) is empty/missing or disabled.\n";
  }

  for (int it = 0; it < NTAGGERS; ++it) {
    if (it == B0 && !use_B0) continue;
    std::cout << "Tagger " << TNAME[it] << ": " << (int)cfg.edges[it].size() - 1
              << " bins  [" << cfg.edges[it].front() << ", "
              << cfg.edges[it].back() << "]\n";
  }

  TagPlots p = MakeTagPlots(cfg, "xL", "xL", xL_PLOT_MIN, xL_PLOT_MAX,
                            xL_LOG_SCALE, RELRES_FINEBINS, false);

  float xL_truth = BADVAL;
  float xL_rp    = BADVAL;
  float xL_b0    = BADVAL;

  tr->SetBranchAddress("xL_truth", &xL_truth);
  if (tr->GetBranch("xL_RP")) {
    tr->SetBranchAddress("xL_RP", &xL_rp);
  }
  if (use_B0 && tr->GetBranch("xL_B0")) {
    tr->SetBranchAddress("xL_B0", &xL_b0);
  }

  const Long64_t nEntries = tr->GetEntries();
  std::cout << "Processing " << nEntries << " events...\n";

  for (Long64_t ie = 0; ie < nEntries; ++ie) {
    tr->GetEntry(ie);

    const float xL_abs = good(xL_truth) ? xL_truth : BADVAL;

    if (good(xL_abs)) {
      p.hTruth_fine->Fill(xL_abs);
      p.hTruth_yaml->Fill(xL_abs);
    }

    if (good(xL_rp)) {
      p.hReco_fine[RP]->Fill(xL_rp);
      p.hReco_yaml[RP]->Fill(xL_rp);
      if (p.hReco_fine_comb) p.hReco_fine_comb->Fill(xL_rp);
      if (p.hReco_yaml_comb) p.hReco_yaml_comb->Fill(xL_rp);
      const float rr = relres(xL_rp, xL_abs);
      if (good(rr)) {
        const int ib = FindEdgeBin(p.edges_yaml[RP], xL_abs);
        if (ib >= 0) {
          p.hRelDist[RP]->Fill(rr);
          p.hSlices[RP][ib]->Fill(rr);
        }
      }
    }

    if (use_B0 && good(xL_b0)) {
      p.hReco_fine[B0]->Fill(xL_b0);
      p.hReco_yaml[B0]->Fill(xL_b0);
      if (p.hReco_fine_comb) p.hReco_fine_comb->Fill(xL_b0);
      if (p.hReco_yaml_comb) p.hReco_yaml_comb->Fill(xL_b0);
      const float rr = relres(xL_b0, xL_abs);
      if (good(rr)) {
        const int ib = FindEdgeBin(p.edges_yaml[B0], xL_abs);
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

  drawTruth(p, "xL", xL_PLOT_MIN, xL_PLOT_MAX, xL_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
  drawReco(p, "xL", "xL", xL_PLOT_MIN, xL_PLOT_MAX, xL_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawTruthAndReco(p, "xL", "xL", xL_PLOT_MIN, xL_PLOT_MAX, xL_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawRelResSlices(p, "xL", "xL", REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, FIT_RANGE_LO, FIT_RANGE_HI, "", outdir, logoPath, infile, hdrLabel);
  drawRelResSlicesLog(p, "xL", "xL", REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, outdir, logoPath, infile, hdrLabel);
  drawGlobalRelRes(p, "xL", "xL", GLOBAL_REBIN_THRESHOLD_FRAC, GLOBAL_REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI, "", outdir, logoPath, infile, hdrLabel, GLOBAL_FIT_RANGE_LO, GLOBAL_FIT_RANGE_HI);
  drawMeanRmsVsTruth(p, "xL", "xL", xL_LOG_SCALE, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), outdir, logoPath, infile, hdrLabel);
  drawFitVsTruth(p, "xL", "xL", xL_LOG_SCALE, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), outdir, logoPath, infile, hdrLabel);
  drawTruthBinned(p, "xL", p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), xL_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
  drawRecoBinned(p, "xL", "xL", xL_LOG_SCALE, false, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), outdir, logoPath, infile, hdrLabel);
  drawTruthAndRecoBinned(p, "xL", "xL", xL_LOG_SCALE, false, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), outdir, logoPath, infile, hdrLabel);
  drawMeanRmsBoth(p, "xL", "xL", xL_LOG_SCALE, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), 1.002, outdir, logoPath, infile, hdrLabel);
  drawFitBoth(p, "xL", "xL", xL_LOG_SCALE, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), 1.002, outdir, logoPath, infile, hdrLabel);
  drawBinWidthVsResolutionBins(p, "xL", "xL", outdir, logoPath, infile, hdrLabel);

  fin->Close();
  delete fin;

  std::cout << "All plots successfully saved in: " << outdir << "/\n";
  return 0;
}
