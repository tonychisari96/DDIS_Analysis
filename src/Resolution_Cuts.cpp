// ==============================================================================
// Resolution_Cuts.cpp
//
// Analysis of reconstruction resolutions for kinematic and diffractive variables
// (beta, |t|, xL, y, x_Bj, Q^2) after applying event selection and detector cuts.
// Supports both Far-Forward proton taggers (Roman Pots & B0 tracker) and
// DIS electron/hadronic reconstruction methods.
//
// Compilation:
//   g++ -std=c++17 src/Resolution_Cuts.cpp -Iinclude -I/opt/local/include \
//       -L/opt/local/lib -lyaml-cpp -o Resolution_Cuts $(root-config --cflags --glibs)
//
// Usage:
//   ./Resolution_Cuts steered_10x100_DDIS.root bin1D.yaml
// ==============================================================================

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// IWYU pragma: begin_keep
#include "TCanvas.h"      // IWYU pragma: keep
#include "TError.h"       // IWYU pragma: keep
#include "TF1.h"          // IWYU pragma: keep
#include "TFile.h"        // IWYU pragma: keep
#include "TGraphErrors.h" // IWYU pragma: keep - required in global scope before FourMethod namespace
#include "TH1.h"          // IWYU pragma: keep
#include "TH1D.h"         // IWYU pragma: keep
#include "TImage.h"       // IWYU pragma: keep
#include "TLatex.h"       // IWYU pragma: keep
#include "TLegend.h"      // IWYU pragma: keep
#include "TLine.h"        // IWYU pragma: keep
#include "TMarker.h"      // IWYU pragma: keep
#include "TMath.h"        // IWYU pragma: keep
#include "TPad.h"         // IWYU pragma: keep
#include "TPaveText.h"    // IWYU pragma: keep
#include "TStyle.h"       // IWYU pragma: keep
#include "TSystem.h"      // IWYU pragma: keep
#include "TTree.h"        // IWYU pragma: keep
// IWYU pragma: end_keep

#include <yaml-cpp/yaml.h>

#include "PlotHeader.hpp"

namespace FourMethod {
#define NMETHODS_CUSTOM 1
#include "4MethodRes.hpp"
#undef NMETHODS_CUSTOM
} // namespace FourMethod
#include "TaggedRes.hpp"

// ------------------------------------------------------------------------------
// Kinematic and Fit Constants
// ------------------------------------------------------------------------------

// beta constants
static constexpr double BETA_PLOT_MIN = 1e-4;
static constexpr double BETA_PLOT_MAX = 1.0;
static constexpr int RELRES_FINEBINS_beta = 10000;
static constexpr int RELRES_SLICE_NBINS_beta = 10;
static constexpr double REBIN_THRESHOLD_FRAC_beta = 0.01;
static constexpr bool BETA_LOG_SCALE = true;
static constexpr std::array<double, Tagged::NTAGGERS> FIT_RANGE_LO_beta = {-1.0, -1.0};
static constexpr std::array<double, Tagged::NTAGGERS> FIT_RANGE_HI_beta = {1.0, 1.0};

// |t| constants
static constexpr double t_PLOT_MIN = 1e-4;
static constexpr double t_PLOT_MAX = 2.0;
static constexpr int RELRES_FINEBINS_t = 1500;
static constexpr int RELRES_SLICE_NBINS_t = 30;
static constexpr double REBIN_THRESHOLD_FRAC_t = 0.01;
static constexpr bool t_LOG_SCALE = true;
static constexpr std::array<double, Tagged::NTAGGERS> FIT_RANGE_LO_t = {-0.9, -0.1};
static constexpr std::array<double, Tagged::NTAGGERS> FIT_RANGE_HI_t = {0.9, 0.1};

// y constants
static constexpr double y_PLOT_MIN = 0.001;
static constexpr double y_PLOT_MAX = 1.1;
static constexpr int RELRES_FINEBINS_y = 10000;
static constexpr int RELRES_SLICE_NBINS_y = 50;
static constexpr double REBIN_THRESHOLD_FRAC_y = 0.01;
static constexpr bool y_LOG_SCALE = false;
static constexpr std::array<double, FourMethod::NMETHODS> FIT_RANGE_LO_y = {-0.5};
static constexpr std::array<double, FourMethod::NMETHODS> FIT_RANGE_HI_y = {0.5};

// xL constants
static constexpr double xL_PLOT_MIN = 0.6;
static constexpr double xL_PLOT_MAX = 1.1;
static constexpr int RELRES_FINEBINS_xL = 10000;
static constexpr int RELRES_SLICE_NBINS_xL = 30;
static constexpr double REBIN_THRESHOLD_FRAC_xL = 0.01;
static constexpr bool xL_LOG_SCALE = true;
static constexpr std::array<double, Tagged::NTAGGERS> FIT_RANGE_LO_xL = {-0.02, -0.2};
static constexpr std::array<double, Tagged::NTAGGERS> FIT_RANGE_HI_xL = {0.02, 0.2};

// x_Bj constants
static constexpr double xbj_PLOT_MIN = 1e-5;
static constexpr double xbj_PLOT_MAX = 10.0;
static constexpr int RELRES_FINEBINS_xbj = 1000;
static constexpr int REBIN_MINBINS_xbj = 50;
static constexpr double REBIN_THRESHOLD_FRAC_xbj = 0.05;
static constexpr bool xbj_LOG_SCALE = true;
static constexpr std::array<double, FourMethod::NMETHODS> FIT_RANGE_LO_xbj = {-1.0};
static constexpr std::array<double, FourMethod::NMETHODS> FIT_RANGE_HI_xbj = {1.0};

// Q^2 constants
static constexpr double Q2_PLOT_MIN = 5.0;
static constexpr double Q2_PLOT_MAX = 200.0;
static constexpr int RELRES_FINEBINS_Q2 = 2000;
static constexpr int REBIN_MINBINS_Q2 = 50;
static constexpr double REBIN_THRESHOLD_FRAC_Q2 = 0.05;
static constexpr bool Q2_LOG_SCALE = true;
static constexpr std::array<double, FourMethod::NMETHODS> FIT_RANGE_LO_Q2 = {-0.02};
static constexpr std::array<double, FourMethod::NMETHODS> FIT_RANGE_HI_Q2 = {0.02};

// ------------------------------------------------------------------------------
// YAML Binning Configuration Loaders
// ------------------------------------------------------------------------------

static Tagged::TagBinningConfig LoadTaggedConfig(const std::string &yamlFile, const std::string &varName,
                                                 const std::vector<std::string> &rp_keys,
                                                 const std::vector<std::string> &b0_keys,
                                                 bool has_B0) {
  Tagged::TagBinningConfig cfg;
  YAML::Node root = YAML::LoadFile(yamlFile);

  auto findKey = [&](const std::vector<std::string> &keys) -> std::string {
    for (const auto &k : keys) {
      if (root[k] && root[k].IsSequence()) return k;
    }
    return "";
  };

  if (!has_B0) {
    std::string key = findKey(rp_keys);
    if (key.empty())
      throw std::runtime_error("Missing " + varName + " bins in YAML");
    for (auto n : root[key])
      cfg.edges[Tagged::RP].push_back(n.as<double>());
    cfg.edges[Tagged::B0] = cfg.edges[Tagged::RP];
  } else {
    std::string rp_key = findKey(rp_keys);
    std::string b0_key = findKey(b0_keys);
    if (rp_key.empty() && root[varName + "_bins"] && root[varName + "_bins"].IsSequence())
      rp_key = varName + "_bins";
    if (b0_key.empty() && root[varName + "_bins"] && root[varName + "_bins"].IsSequence())
      b0_key = varName + "_bins";

    if (rp_key.empty())
      throw std::runtime_error("Missing " + varName + " bins for RP in YAML");
    for (auto n : root[rp_key])
      cfg.edges[Tagged::RP].push_back(n.as<double>());
    if (cfg.edges[Tagged::RP].size() < 2)
      throw std::runtime_error(rp_key + " must have at least 2 entries");

    if (b0_key.empty())
      throw std::runtime_error("Missing " + varName + " bins for B0 in YAML");
    for (auto n : root[b0_key])
      cfg.edges[Tagged::B0].push_back(n.as<double>());
    if (cfg.edges[Tagged::B0].size() < 2)
      throw std::runtime_error(b0_key + " must have at least 2 entries");
  }

  if (root["resolution_ranges"] && root["resolution_ranges"][varName]) {
    auto rr = root["resolution_ranges"][varName];
    if (rr["min"]) cfg.res.min = rr["min"].as<double>();
    if (rr["max"]) cfg.res.max = rr["max"].as<double>();
    if (rr["nbins"]) cfg.res.nbins = rr["nbins"].as<int>();
  }
  return cfg;
}

static Tagged::TagBinningConfig LoadConfigBeta(const std::string &yamlFile, bool has_B0) {
  return LoadTaggedConfig(yamlFile, "beta", {"beta_RP_bins", "betarp_bins", "beta_bins"},
                          {"beta_B0_bins", "betab0_bins", "beta_bins"}, has_B0);
}

static Tagged::TagBinningConfig LoadConfigT(const std::string &yamlFile, bool has_B0) {
  return LoadTaggedConfig(yamlFile, "t", {"trp_bins", "t_bins"}, {"tb0_bins", "t_bins"}, has_B0);
}

static Tagged::TagBinningConfig LoadConfigXL(const std::string &yamlFile, bool has_B0) {
  return LoadTaggedConfig(yamlFile, "xL", {"xL_RP_bins", "xL_bins"}, {"xL_B0_bins", "xL_bins"}, has_B0);
}

// ------------------------------------------------------------------------------
// Main Function
// ------------------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " steered.root config.yaml\n";
    return 1;
  }

  int count = 0;
  gErrorIgnoreLevel = kWarning;
  const std::string infile = argv[1];
  const std::string yaml = argv[2];
  const std::string logoPath = "ePIC_logo.png";
  std::string simCamp = ExtractSimulationCampaignFromFilename(infile);
  const std::string hdrLabel = simCamp.empty() ? "Simulation 26.07.1" : ("Simulation " + simCamp);

  // Extract beam energy tag (e.g. 10x100) from file name
  auto extractEnergyTag = [](const std::string &path) -> std::string {
    size_t slash = path.rfind('/');
    std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t s = fname.find('_');
    size_t e = fname.rfind('_');
    if (s != std::string::npos && e != std::string::npos && s != e)
      return fname.substr(s + 1, e - s - 1);
    return "unknown";
  };
  const std::string energyTag = extractEnergyTag(infile);
  const std::string outdir_base = energyTag + "/Resolutions/WithCuts";

  gSystem->mkdir(outdir_base.c_str(), kTRUE);
  FourMethod::setupStyle();
  Tagged::setupStyle();

  std::cout << "Input steered file: " << infile << "\n";

  // Open input ROOT file and access event tree
  TFile *fin = TFile::Open(infile.c_str(), "READ");
  if (!fin || fin->IsZombie()) {
    std::cerr << "Error opening file: " << infile << "\n";
    return 1;
  }
  TTree *tr = dynamic_cast<TTree *>(fin->Get("events"));
  if (!tr) tr = dynamic_cast<TTree *>(fin->Get("Events"));
  if (!tr) {
    std::cerr << "TTree 'events'/'Events' not found in steered file\n";
    fin->Close();
    delete fin;
    return 1;
  }

  // Parse B0 detector configuration flags from YAML
  YAML::Node rootYaml = YAML::LoadFile(yaml);
  auto readFlag = [&](const std::vector<std::string> &posKeys, const std::vector<std::string> &negKeys, bool defaultVal) -> bool {
    for (const auto &k : posKeys) {
      if (rootYaml[k]) return rootYaml[k].as<bool>();
      if (rootYaml["cuts"] && rootYaml["cuts"][k]) return rootYaml["cuts"][k].as<bool>();
    }
    for (const auto &k : negKeys) {
      if (rootYaml[k]) return !rootYaml[k].as<bool>();
      if (rootYaml["cuts"] && rootYaml["cuts"][k]) return !rootYaml["cuts"][k].as<bool>();
    }
    return defaultVal;
  };

  bool use_B0 = readFlag({"use_B0", "enable_B0"}, {"disable_B0"}, true);
  bool use_t_B0 = false;
  bool use_xL_B0 = false;
  bool use_beta_B0 = false;

  if (use_B0) {
    use_t_B0 = readFlag({"use_t_B0", "use_B0_t", "use_t_b0", "enable_t_B0"}, {"disable_t_B0"}, true);
    use_xL_B0 = readFlag({"use_xL_B0", "use_B0_xL", "use_xl_b0", "use_xl_B0", "enable_xL_B0"}, {"disable_xL_B0"}, true);
    use_beta_B0 = readFlag({"use_beta_B0", "use_B0_beta", "use_beta_b0", "enable_beta_B0"}, {"disable_beta_B0"}, true);
  }

  bool branch_t_B0 = tr->GetBranch("t_B0") && (tr->GetEntries("t_B0 > -900") >= 100);
  bool branch_xL_B0 = tr->GetBranch("xL_B0") && (tr->GetEntries("xL_B0 > -900") >= 100);
  bool branch_beta_B0 = tr->GetBranch("beta_B0") && (tr->GetEntries("beta_B0 > -900") >= 100);

  bool has_t_B0 = use_t_B0 && branch_t_B0;
  bool has_xL_B0 = use_xL_B0 && branch_xL_B0;
  bool has_beta_B0 = use_beta_B0 && branch_beta_B0;

  std::cout << "Resolution_Cuts B0 status: t_B0=" << (has_t_B0 ? "ON" : "OFF")
            << ", xL_B0=" << (has_xL_B0 ? "ON" : "OFF")
            << ", beta_B0=" << (has_beta_B0 ? "ON" : "OFF") << "\n";

  // Load binning configurations for all 6 variables
  Tagged::TagBinningConfig cfg_beta;
  Tagged::TagBinningConfig cfg_t;
  Tagged::TagBinningConfig cfg_xL;
  FourMethod::BinningConfig cfg_y;
  FourMethod::BinningConfig cfg_xbj;
  FourMethod::BinningConfig cfg_Q2;

  try {
    cfg_beta = LoadConfigBeta(yaml, has_beta_B0);
    cfg_t = LoadConfigT(yaml, has_t_B0);
    cfg_xL = LoadConfigXL(yaml, has_xL_B0);
    cfg_y = FourMethod::LoadConfig(yaml, "y");
    cfg_xbj = FourMethod::LoadConfig(yaml, "xbj");
    cfg_Q2 = FourMethod::LoadConfig(yaml, "Q2");
  } catch (const std::exception &e) {
    std::cerr << "YAML error: " << e.what() << "\n";
    fin->Close();
    delete fin;
    return 1;
  }

  // Instantiate histogram containers
  Tagged::TagPlots p_beta = Tagged::MakeTagPlots(
      cfg_beta, "beta", "#beta", BETA_PLOT_MIN, BETA_PLOT_MAX, BETA_LOG_SCALE,
      RELRES_FINEBINS_beta, false, 500);

  TH1D *hBestTruth_fine = new TH1D("beta_best_truth_fine", ";#beta;Number of events",
                                   p_beta.N_FINE, p_beta.edges_fine.data());
  hBestTruth_fine->Sumw2(false);

  Tagged::TagPlots p_t = Tagged::MakeTagPlots(
      cfg_t, "t", "|t|", t_PLOT_MIN, t_PLOT_MAX, t_LOG_SCALE, RELRES_FINEBINS_t, false);

  Tagged::TagPlots p_xL = Tagged::MakeTagPlots(
      cfg_xL, "xL", "xL", xL_PLOT_MIN, xL_PLOT_MAX, xL_LOG_SCALE, RELRES_FINEBINS_xL, false);

  FourMethod::ResPlots p_y = FourMethod::MakeResPlots(
      cfg_y, "y", y_PLOT_MIN, y_PLOT_MAX, y_LOG_SCALE, RELRES_FINEBINS_y);

  FourMethod::ResPlots p_xbj = FourMethod::MakeResPlots(
      cfg_xbj, "xbj", xbj_PLOT_MIN, xbj_PLOT_MAX, xbj_LOG_SCALE, RELRES_FINEBINS_xbj);

  FourMethod::ResPlots p_Q2 = FourMethod::MakeResPlots(
      cfg_Q2, "Q2", Q2_PLOT_MIN, Q2_PLOT_MAX, Q2_LOG_SCALE, RELRES_FINEBINS_Q2);

  // Set Branch Addresses
  Bool_t passCuts_RP = false;
  Bool_t passCuts_B0 = false;
  Bool_t passStation1 = false;
  Bool_t passStation2 = false;
  Bool_t passAllCuts = false;
  Bool_t passTruthVisibleTagged = false;

  tr->SetBranchAddress("passCuts_RP", &passCuts_RP);
  tr->SetBranchAddress("passCuts_B0", &passCuts_B0);
  tr->SetBranchAddress("passStation1", &passStation1);
  tr->SetBranchAddress("passStation2", &passStation2);
  tr->SetBranchAddress("passAllCuts", &passAllCuts);
  tr->SetBranchAddress("passTruthVisibleTagged", &passTruthVisibleTagged);

  // beta branches
  float beta_truth = Tagged::BADVAL;
  float beta_RP = Tagged::BADVAL;
  float beta_B0 = Tagged::BADVAL;
  tr->SetBranchAddress("beta_gen", &beta_truth);
  tr->SetBranchAddress("beta_RP", &beta_RP);
  tr->SetBranchAddress("beta_B0", &beta_B0);

  // xL branches
  float xL_truth = Tagged::BADVAL;
  float xL_RP = Tagged::BADVAL;
  float xL_B0 = Tagged::BADVAL;
  tr->SetBranchAddress("xL_gen", &xL_truth);
  tr->SetBranchAddress("xL_RP", &xL_RP);
  tr->SetBranchAddress("xL_B0", &xL_B0);

  // t branches
  float t_truth = Tagged::BADVAL;
  float t_rp = Tagged::BADVAL;
  float t_b0 = Tagged::BADVAL;
  tr->SetBranchAddress("t_gen", &t_truth);
  tr->SetBranchAddress("t_RP", &t_rp);
  tr->SetBranchAddress("t_B0", &t_b0);

  // y branches
  float y_truth = FourMethod::BADVAL;
  float y = FourMethod::BADVAL;
  tr->SetBranchAddress("y_gen", &y_truth);
  tr->SetBranchAddress("y", &y);

  // x_Bj branches
  float xbj_truth = FourMethod::BADVAL;
  float xbj = FourMethod::BADVAL;
  tr->SetBranchAddress("x_gen", &xbj_truth);
  tr->SetBranchAddress("xbj", &xbj);

  // Q^2 branches
  float Q2_truth = FourMethod::BADVAL;
  float Q2 = FourMethod::BADVAL;
  tr->SetBranchAddress("Q2_gen", &Q2_truth);
  tr->SetBranchAddress("Q2", &Q2);

  // ----------------------------------------------------------------------------
  // Event Loop
  // ----------------------------------------------------------------------------
  const Long64_t nEntries = tr->GetEntries();
  std::cout << "Processing " << nEntries << " events with cuts...\n";

  for (Long64_t ie = 0; ie < nEntries; ++ie) {
    tr->GetEntry(ie);

    if (passAllCuts) count++;

    const bool passCuts_RP_coinc = passCuts_RP && passStation1 && passStation2;

    // 1. Fill beta
    if (passTruthVisibleTagged && Tagged::good(beta_truth)) {
      p_beta.hTruth_fine->Fill(beta_truth);
      p_beta.hTruth_yaml->Fill(beta_truth);
      hBestTruth_fine->Fill(beta_truth);
    }
    if (passAllCuts) {
      if ((passCuts_RP_coinc && !passCuts_B0) && Tagged::good(beta_RP)) {
        p_beta.hReco_fine[Tagged::RP]->Fill(beta_RP);
        p_beta.hReco_yaml[Tagged::RP]->Fill(beta_RP);
        const float rr = Tagged::relres(beta_RP, beta_truth);
        if (Tagged::good(rr)) {
          p_beta.hRelDist[Tagged::RP]->Fill(rr);
          const int ib = Tagged::FindEdgeBin(p_beta.edges_yaml[Tagged::RP], beta_truth);
          if (ib >= 0) p_beta.hSlices[Tagged::RP][ib]->Fill(rr);
        }
      }
      if (has_beta_B0 && (passCuts_B0 && !passCuts_RP_coinc) && Tagged::good(beta_B0)) {
        p_beta.hReco_fine[Tagged::B0]->Fill(beta_B0);
        p_beta.hReco_yaml[Tagged::B0]->Fill(beta_B0);
        const float rr = Tagged::relres(beta_B0, beta_truth);
        if (Tagged::good(rr)) {
          p_beta.hRelDist[Tagged::B0]->Fill(rr);
          const int ib = Tagged::FindEdgeBin(p_beta.edges_yaml[Tagged::B0], beta_truth);
          if (ib >= 0) p_beta.hSlices[Tagged::B0][ib]->Fill(rr);
        }
      }
    }

    // 2. Fill |t|
    const float t_abs = Tagged::good(t_truth) ? std::fabs(t_truth) : Tagged::BADVAL;
    if (passTruthVisibleTagged && Tagged::good(t_abs)) {
      p_t.hTruth_fine->Fill(t_abs);
      p_t.hTruth_yaml->Fill(t_abs);
    }
    if (passAllCuts) {
      if ((passCuts_RP_coinc && !passCuts_B0) && Tagged::good(t_rp)) {
        p_t.hReco_fine[Tagged::RP]->Fill(t_rp);
        p_t.hReco_yaml[Tagged::RP]->Fill(t_rp);
        const float rr = Tagged::relres(t_rp, t_abs);
        if (Tagged::good(rr)) {
          p_t.hRelDist[Tagged::RP]->Fill(rr);
          const int ib = Tagged::FindEdgeBin(p_t.edges_yaml[Tagged::RP], t_abs);
          if (ib >= 0) p_t.hSlices[Tagged::RP][ib]->Fill(rr);
        }
      }
      if (has_t_B0 && (passCuts_B0 && !passCuts_RP_coinc) && Tagged::good(t_b0)) {
        p_t.hReco_fine[Tagged::B0]->Fill(t_b0);
        p_t.hReco_yaml[Tagged::B0]->Fill(t_b0);
        const float rr = Tagged::relres(t_b0, t_abs);
        if (Tagged::good(rr)) {
          p_t.hRelDist[Tagged::B0]->Fill(rr);
          const int ib = Tagged::FindEdgeBin(p_t.edges_yaml[Tagged::B0], t_abs);
          if (ib >= 0) p_t.hSlices[Tagged::B0][ib]->Fill(rr);
        }
      }
    }

    // 3. Fill xL
    const float xL_abs = Tagged::good(xL_truth) ? xL_truth : Tagged::BADVAL;
    if (passTruthVisibleTagged && Tagged::good(xL_abs)) {
      p_xL.hTruth_fine->Fill(xL_abs);
      p_xL.hTruth_yaml->Fill(xL_abs);
    }
    if (passAllCuts) {
      if ((passCuts_RP_coinc && !passCuts_B0) && Tagged::good(xL_RP)) {
        p_xL.hReco_fine[Tagged::RP]->Fill(xL_RP);
        p_xL.hReco_yaml[Tagged::RP]->Fill(xL_RP);
        if (p_xL.hReco_fine_comb) p_xL.hReco_fine_comb->Fill(xL_RP);
        if (p_xL.hReco_yaml_comb) p_xL.hReco_yaml_comb->Fill(xL_RP);
        const float rr = Tagged::relres(xL_RP, xL_abs);
        if (Tagged::good(rr)) {
          p_xL.hRelDist[Tagged::RP]->Fill(rr);
          const int ib = Tagged::FindEdgeBin(p_xL.edges_yaml[Tagged::RP], xL_abs);
          if (ib >= 0) p_xL.hSlices[Tagged::RP][ib]->Fill(rr);
        }
      }
      if (has_xL_B0 && (passCuts_B0 && !passCuts_RP_coinc) && Tagged::good(xL_B0)) {
        p_xL.hReco_fine[Tagged::B0]->Fill(xL_B0);
        p_xL.hReco_yaml[Tagged::B0]->Fill(xL_B0);
        if (p_xL.hReco_fine_comb) p_xL.hReco_fine_comb->Fill(xL_B0);
        if (p_xL.hReco_yaml_comb) p_xL.hReco_yaml_comb->Fill(xL_B0);
        const float rr = Tagged::relres(xL_B0, xL_abs);
        if (Tagged::good(rr)) {
          p_xL.hRelDist[Tagged::B0]->Fill(rr);
          const int ib = Tagged::FindEdgeBin(p_xL.edges_yaml[Tagged::B0], xL_abs);
          if (ib >= 0) p_xL.hSlices[Tagged::B0][ib]->Fill(rr);
        }
      }
    }

    // 4. Fill y
    if (passTruthVisibleTagged && FourMethod::good(y_truth)) {
      p_y.hTruth_fine->Fill(y_truth);
      p_y.hTruth_yaml->Fill(y_truth);
    }
    if (passAllCuts) {
      const std::array<float, FourMethod::NMETHODS> yr = {y};
      for (int im = 0; im < FourMethod::NMETHODS; ++im) {
        float yrec = yr[im];
        if (FourMethod::good(yrec)) {
          p_y.hReco_fine[im]->Fill(yrec);
          p_y.hReco_yaml[im]->Fill(yrec);
        }
        const float rr = FourMethod::relres(yrec, y_truth);
        if (FourMethod::good(rr)) {
          p_y.hRelDist[im]->Fill(rr);
          const int ib = FourMethod::FindEdgeBin(p_y.edges_yaml, y_truth);
          if (ib >= 0) p_y.hSlices[im][ib]->Fill(rr);
        }
      }
    }

    // 5. Fill x_Bj
    if (passTruthVisibleTagged && FourMethod::good(xbj_truth)) {
      p_xbj.hTruth_fine->Fill(xbj_truth);
      p_xbj.hTruth_yaml->Fill(xbj_truth);
    }
    if (passAllCuts) {
      const std::array<float, FourMethod::NMETHODS> xbjr = {xbj};
      for (int im = 0; im < FourMethod::NMETHODS; ++im) {
        float xbjrec = xbjr[im];
        if (FourMethod::good(xbjrec)) {
          p_xbj.hReco_fine[im]->Fill(xbjrec);
          p_xbj.hReco_yaml[im]->Fill(xbjrec);
        }
        const float rr = FourMethod::relres(xbjrec, xbj_truth);
        if (FourMethod::good(rr)) {
          p_xbj.hRelDist[im]->Fill(rr);
          const int ib = FourMethod::FindEdgeBin(p_xbj.edges_yaml, xbj_truth);
          if (ib >= 0) p_xbj.hSlices[im][ib]->Fill(rr);
        }
      }
    }

    // 6. Fill Q^2
    if (passTruthVisibleTagged && FourMethod::good(Q2_truth)) {
      p_Q2.hTruth_fine->Fill(Q2_truth);
      p_Q2.hTruth_yaml->Fill(Q2_truth);
    }
    if (passAllCuts) {
      const std::array<float, FourMethod::NMETHODS> q2r = {Q2};
      for (int im = 0; im < FourMethod::NMETHODS; ++im) {
        float q2rec = q2r[im];
        if (FourMethod::good(q2rec)) {
          p_Q2.hReco_fine[im]->Fill(q2rec);
          p_Q2.hReco_yaml[im]->Fill(q2rec);
        }
        const float rr = FourMethod::relres(q2rec, Q2_truth);
        if (FourMethod::good(rr)) {
          p_Q2.hRelDist[im]->Fill(rr);
          const int ib = FourMethod::FindEdgeBin(p_Q2.edges_yaml, Q2_truth);
          if (ib >= 0) p_Q2.hSlices[im][ib]->Fill(rr);
        }
      }
    }
  }

  std::cout << "Number of events with cuts: " << count << "\n";
  std::cout << "Total number of events: " << nEntries << "\n";
  std::cout << "Percentage of events with cuts: "
            << (float)count / nEntries * 100.0f << "%\n";
  std::cout << "Loop done. Building graphs and fitting...\n";

  // ----------------------------------------------------------------------------
  // 1. beta Fits & Plots
  // ----------------------------------------------------------------------------
  std::cout << "  --> Processing beta...\n";
  Tagged::BuildGraphs(p_beta);
  Tagged::BuildGraphsFit(p_beta, REBIN_THRESHOLD_FRAC_beta, RELRES_SLICE_NBINS_beta,
                         FIT_RANGE_LO_beta, FIT_RANGE_HI_beta);

  std::string outdir_beta = outdir_base + "/betaResolution";
  gSystem->mkdir(outdir_beta.c_str(), kTRUE);

  Tagged::drawTruth(p_beta, "beta", BETA_PLOT_MIN, BETA_PLOT_MAX, BETA_LOG_SCALE,
                    outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawReco(p_beta, "beta", "#beta", BETA_PLOT_MIN, BETA_PLOT_MAX, BETA_LOG_SCALE,
                   false, outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawTruthAndReco(p_beta, "beta", "#beta", BETA_PLOT_MIN, BETA_PLOT_MAX,
                           BETA_LOG_SCALE, false, outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawRelResSlices(p_beta, "beta", "#beta", REBIN_THRESHOLD_FRAC_beta,
                           RELRES_SLICE_NBINS_beta, FIT_RANGE_LO_beta, FIT_RANGE_HI_beta,
                           "", outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawGlobalRelRes(p_beta, "beta", "#beta", REBIN_THRESHOLD_FRAC_beta,
                           RELRES_SLICE_NBINS_beta, FIT_RANGE_LO_beta, FIT_RANGE_HI_beta,
                           "", outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawMeanRmsVsTruth(p_beta, "beta", "#beta", BETA_LOG_SCALE,
                             p_beta.edges_yaml[Tagged::RP].front(),
                             p_beta.edges_yaml[Tagged::RP].back(),
                             outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawFitVsTruth(p_beta, "beta", "#beta", BETA_LOG_SCALE,
                         p_beta.edges_yaml[Tagged::RP].front(),
                         p_beta.edges_yaml[Tagged::RP].back(),
                         outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawTruthBinned(p_beta, "beta", p_beta.edges_yaml[Tagged::RP].front(),
                          p_beta.edges_yaml[Tagged::RP].back(), BETA_LOG_SCALE,
                          outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawRecoBinned(p_beta, "beta", "#beta", BETA_LOG_SCALE, false,
                         p_beta.edges_yaml[Tagged::RP].front(),
                         p_beta.edges_yaml[Tagged::RP].back(),
                         outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawTruthAndRecoBinned(p_beta, "beta", "#beta", BETA_LOG_SCALE, false,
                                 p_beta.edges_yaml[Tagged::RP].front(),
                                 p_beta.edges_yaml[Tagged::RP].back(),
                                 outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawMeanRmsBoth(p_beta, "beta", "#beta", BETA_LOG_SCALE,
                          p_beta.edges_yaml[Tagged::RP].front(),
                          p_beta.edges_yaml[Tagged::RP].back(), 1.02,
                          outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawFitBoth(p_beta, "beta", "#beta", BETA_LOG_SCALE,
                      p_beta.edges_yaml[Tagged::RP].front(),
                      p_beta.edges_yaml[Tagged::RP].back(), 1.02,
                      outdir_beta, logoPath, infile, hdrLabel);
  Tagged::drawBinWidthVsResolutionBins(p_beta, "beta", "#beta", outdir_beta,
                                       logoPath, infile, hdrLabel);

  // ----------------------------------------------------------------------------
  // 2. |t| Fits & Plots
  // ----------------------------------------------------------------------------
  std::cout << "  --> Processing t...\n";
  Tagged::BuildGraphs(p_t);
  Tagged::BuildGraphsFit(p_t, REBIN_THRESHOLD_FRAC_t, RELRES_SLICE_NBINS_t,
                         FIT_RANGE_LO_t, FIT_RANGE_HI_t);

  std::string outdir_t = outdir_base + "/tResolution";
  gSystem->mkdir(outdir_t.c_str(), kTRUE);
  const std::string U_t = "[GeV^{2}]";

  Tagged::drawTruth(p_t, "t", t_PLOT_MIN, t_PLOT_MAX, t_LOG_SCALE, outdir_t,
                    logoPath, infile, hdrLabel);
  Tagged::drawReco(p_t, "t", "|t|", t_PLOT_MIN, t_PLOT_MAX, t_LOG_SCALE, false,
                   outdir_t, logoPath, infile, hdrLabel);
  Tagged::drawTruthAndReco(p_t, "t", "|t|", t_PLOT_MIN, t_PLOT_MAX, t_LOG_SCALE,
                           false, outdir_t, logoPath, infile, hdrLabel);
  Tagged::drawRelResSlices(p_t, "t", "|t|", REBIN_THRESHOLD_FRAC_t, RELRES_SLICE_NBINS_t,
                           FIT_RANGE_LO_t, FIT_RANGE_HI_t, U_t, outdir_t, logoPath,
                           infile, hdrLabel);
  Tagged::drawGlobalRelRes(p_t, "t", "|t|", REBIN_THRESHOLD_FRAC_t, RELRES_SLICE_NBINS_t,
                           FIT_RANGE_LO_t, FIT_RANGE_HI_t, U_t, outdir_t, logoPath,
                           infile, hdrLabel);
  Tagged::drawMeanRmsVsTruth(p_t, "t", "|t|", t_LOG_SCALE, t_PLOT_MIN * 300.0,
                             t_PLOT_MAX, outdir_t, logoPath, infile, hdrLabel, U_t);
  Tagged::drawFitVsTruth(p_t, "t", "|t|", t_LOG_SCALE, t_PLOT_MIN * 300.0,
                         t_PLOT_MAX, outdir_t, logoPath, infile, hdrLabel, U_t);
  Tagged::drawTruthBinned(p_t, "t", t_PLOT_MIN, t_PLOT_MAX, t_LOG_SCALE,
                          outdir_t, logoPath, infile, hdrLabel);
  Tagged::drawRecoBinned(p_t, "t", "|t|", t_LOG_SCALE, false, t_PLOT_MIN * 300.0,
                         t_PLOT_MAX, outdir_t, logoPath, infile, hdrLabel);
  Tagged::drawTruthAndRecoBinned(p_t, "t", "|t|", t_LOG_SCALE, false,
                                 t_PLOT_MIN * 300.0, t_PLOT_MAX, outdir_t, logoPath,
                                 infile, hdrLabel);
  Tagged::drawMeanRmsBoth(p_t, "t", "|t|", t_LOG_SCALE, t_PLOT_MIN * 300.0,
                          t_PLOT_MAX, 1.05, outdir_t, logoPath, infile, hdrLabel, U_t);
  Tagged::drawFitBoth(p_t, "t", "|t|", t_LOG_SCALE, t_PLOT_MIN * 300.0,
                      t_PLOT_MAX, 1.05, outdir_t, logoPath, infile, hdrLabel, U_t);
  Tagged::drawBinWidthVsResolutionBins(p_t, "t", "|t|", outdir_t, logoPath,
                                       infile, hdrLabel, false);

  // ----------------------------------------------------------------------------
  // DIS Kinematics: Build Graphs & Fits for y, x_Bj, Q^2
  // ----------------------------------------------------------------------------
  FourMethod::BuildGraphs(p_y);
  FourMethod::BuildGraphsFit(p_y, REBIN_THRESHOLD_FRAC_y, RELRES_SLICE_NBINS_y,
                             FIT_RANGE_LO_y, FIT_RANGE_HI_y);

  FourMethod::BuildGraphs(p_xbj);
  FourMethod::BuildGraphsFit(p_xbj, REBIN_THRESHOLD_FRAC_xbj, REBIN_MINBINS_xbj,
                             FIT_RANGE_LO_xbj, FIT_RANGE_HI_xbj);

  FourMethod::BuildGraphs(p_Q2);
  FourMethod::BuildGraphsFit(p_Q2, REBIN_THRESHOLD_FRAC_Q2, REBIN_MINBINS_Q2,
                             FIT_RANGE_LO_Q2, FIT_RANGE_HI_Q2);

  const double global_yMax_EM = 0.5;
  const double global_yMax_EM_fit = 0.5;

  // ----------------------------------------------------------------------------
  // 3. y Fits & Plots
  // ----------------------------------------------------------------------------
  std::cout << "  --> Processing y...\n";
  std::string outdir_y = outdir_base + "/yResolution";
  gSystem->mkdir(outdir_y.c_str(), kTRUE);

  FourMethod::drawTruth(p_y, "y", "y", y_PLOT_MIN, y_PLOT_MAX, false, true,
                        outdir_y, logoPath, infile, hdrLabel);
  FourMethod::drawReco(p_y, "y", "y", y_PLOT_MIN, y_PLOT_MAX, false, true,
                       outdir_y, logoPath, infile, hdrLabel);
  FourMethod::drawTruthAndReco(p_y, "y", "y", y_PLOT_MIN, y_PLOT_MAX, false,
                               true, outdir_y, logoPath, infile, hdrLabel);
  FourMethod::drawRelResSlices(p_y, "y", "y", REBIN_THRESHOLD_FRAC_y, RELRES_SLICE_NBINS_y,
                               FIT_RANGE_LO_y, FIT_RANGE_HI_y, outdir_y, logoPath, infile, hdrLabel);
  FourMethod::drawGlobalRelRes(p_y, "y", "y", REBIN_THRESHOLD_FRAC_y, RELRES_SLICE_NBINS_y,
                               FIT_RANGE_LO_y, FIT_RANGE_HI_y, outdir_y, logoPath, infile, hdrLabel);
  FourMethod::drawMeanRmsVsTruth(p_y, "y", "y", false, outdir_y, logoPath,
                                 infile, hdrLabel, global_yMax_EM);
  FourMethod::drawFitVsTruth(p_y, "y", "y", false, outdir_y, logoPath, infile,
                             hdrLabel, global_yMax_EM_fit);
  FourMethod::drawTruthBinned(p_y, "y", "y", false, true, outdir_y, logoPath, infile, hdrLabel);
  FourMethod::drawRecoBinned(p_y, "y", "y", false, true, outdir_y, logoPath, infile, hdrLabel);
  FourMethod::drawTruthAndRecoBinned(p_y, "y", "y", false, true, outdir_y, logoPath, infile, hdrLabel);
  FourMethod::drawBinWidthVsResolutionBins(p_y, "y", "y", outdir_y, logoPath, infile, hdrLabel);

  // ----------------------------------------------------------------------------
  // 4. xL Fits & Plots
  // ----------------------------------------------------------------------------
  std::cout << "  --> Processing xL...\n";
  Tagged::BuildGraphs(p_xL);
  Tagged::BuildGraphsFit(p_xL, REBIN_THRESHOLD_FRAC_xL, RELRES_SLICE_NBINS_xL,
                         FIT_RANGE_LO_xL, FIT_RANGE_HI_xL);

  std::string outdir_xL = outdir_base + "/xLResolution";
  gSystem->mkdir(outdir_xL.c_str(), kTRUE);

  Tagged::drawTruth(p_xL, "xL", xL_PLOT_MIN, xL_PLOT_MAX, xL_LOG_SCALE,
                    outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawReco(p_xL, "xL", "xL", xL_PLOT_MIN, xL_PLOT_MAX, xL_LOG_SCALE,
                   true, outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawTruthAndReco(p_xL, "xL", "xL", xL_PLOT_MIN, xL_PLOT_MAX,
                           xL_LOG_SCALE, true, outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawRelResSlices(p_xL, "xL", "xL", REBIN_THRESHOLD_FRAC_xL, RELRES_SLICE_NBINS_xL,
                           FIT_RANGE_LO_xL, FIT_RANGE_HI_xL, "", outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawGlobalRelRes(p_xL, "xL", "xL", REBIN_THRESHOLD_FRAC_xL, RELRES_SLICE_NBINS_xL,
                           FIT_RANGE_LO_xL, FIT_RANGE_HI_xL, "", outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawMeanRmsVsTruth(p_xL, "xL", "xL", xL_LOG_SCALE,
                             p_xL.edges_yaml[Tagged::RP].front(),
                             p_xL.edges_yaml[Tagged::RP].back(),
                             outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawFitVsTruth(p_xL, "xL", "xL", xL_LOG_SCALE,
                         p_xL.edges_yaml[Tagged::RP].front(),
                         p_xL.edges_yaml[Tagged::RP].back(),
                         outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawTruthBinned(p_xL, "xL", p_xL.edges_yaml[Tagged::RP].front(),
                          p_xL.edges_yaml[Tagged::RP].back(), xL_LOG_SCALE,
                          outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawRecoBinned(p_xL, "xL", "xL", xL_LOG_SCALE, true,
                         p_xL.edges_yaml[Tagged::RP].front(),
                         p_xL.edges_yaml[Tagged::RP].back(),
                         outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawTruthAndRecoBinned(p_xL, "xL", "xL", xL_LOG_SCALE, true,
                                 p_xL.edges_yaml[Tagged::RP].front(),
                                 p_xL.edges_yaml[Tagged::RP].back(),
                                 outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawMeanRmsBoth(p_xL, "xL", "xL", xL_LOG_SCALE,
                          p_xL.edges_yaml[Tagged::RP].front(),
                          p_xL.edges_yaml[Tagged::RP].back(), 1.002,
                          outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawFitBoth(p_xL, "xL", "xL", xL_LOG_SCALE,
                      p_xL.edges_yaml[Tagged::RP].front(),
                      p_xL.edges_yaml[Tagged::RP].back(), 1.002,
                      outdir_xL, logoPath, infile, hdrLabel);
  Tagged::drawBinWidthVsResolutionBins(p_xL, "xL", "xL", outdir_xL, logoPath,
                                       infile, hdrLabel);

  // ----------------------------------------------------------------------------
  // 5. x_Bj Fits & Plots
  // ----------------------------------------------------------------------------
  std::cout << "  --> Processing xbj...\n";
  std::string outdir_xbj = outdir_base + "/xbjResolution";
  gSystem->mkdir(outdir_xbj.c_str(), kTRUE);

  FourMethod::drawTruth(p_xbj, "xbj", "x_{Bj}", xbj_PLOT_MIN, xbj_PLOT_MAX,
                        xbj_LOG_SCALE, true, outdir_xbj, logoPath, infile, hdrLabel);
  FourMethod::drawReco(p_xbj, "xbj", "x_{Bj}", xbj_PLOT_MIN, xbj_PLOT_MAX,
                       xbj_LOG_SCALE, true, outdir_xbj, logoPath, infile, hdrLabel);
  FourMethod::drawTruthAndReco(p_xbj, "xbj", "x_{Bj}", xbj_PLOT_MIN, xbj_PLOT_MAX,
                               xbj_LOG_SCALE, true, outdir_xbj, logoPath, infile, hdrLabel);
  FourMethod::drawRelResSlices(p_xbj, "xbj", "x_{Bj}", REBIN_THRESHOLD_FRAC_xbj,
                               REBIN_MINBINS_xbj, FIT_RANGE_LO_xbj, FIT_RANGE_HI_xbj,
                               outdir_xbj, logoPath, infile, hdrLabel);
  FourMethod::drawGlobalRelRes(p_xbj, "xbj", "x_{Bj}", REBIN_THRESHOLD_FRAC_xbj,
                               REBIN_MINBINS_xbj, FIT_RANGE_LO_xbj, FIT_RANGE_HI_xbj,
                               outdir_xbj, logoPath, infile, hdrLabel);
  FourMethod::drawMeanRmsVsTruth(p_xbj, "xbj", "x_{Bj}", xbj_LOG_SCALE,
                                 outdir_xbj, logoPath, infile, hdrLabel, global_yMax_EM);
  FourMethod::drawFitVsTruth(p_xbj, "xbj", "x_{Bj}", xbj_LOG_SCALE, outdir_xbj,
                             logoPath, infile, hdrLabel, global_yMax_EM_fit);
  FourMethod::drawTruthBinned(p_xbj, "xbj", "x_{Bj}", xbj_LOG_SCALE, true,
                              outdir_xbj, logoPath, infile, hdrLabel);
  FourMethod::drawRecoBinned(p_xbj, "xbj", "x_{Bj}", xbj_LOG_SCALE, true,
                             outdir_xbj, logoPath, infile, hdrLabel);
  FourMethod::drawTruthAndRecoBinned(p_xbj, "xbj", "x_{Bj}", xbj_LOG_SCALE, true,
                                     outdir_xbj, logoPath, infile, hdrLabel);
  FourMethod::drawBinWidthVsResolutionBins(p_xbj, "xbj", "x_{Bj}", outdir_xbj,
                                           logoPath, infile, hdrLabel);

  // ----------------------------------------------------------------------------
  // 6. Q^2 Fits & Plots
  // ----------------------------------------------------------------------------
  std::cout << "  --> Processing Q2...\n";
  std::string outdir_Q2 = outdir_base + "/Q2Resolution";
  gSystem->mkdir(outdir_Q2.c_str(), kTRUE);

  FourMethod::drawTruth(p_Q2, "Q2", "Q^{2} [GeV^{2}]", Q2_PLOT_MIN, Q2_PLOT_MAX,
                        Q2_LOG_SCALE, true, outdir_Q2, logoPath, infile, hdrLabel);
  FourMethod::drawReco(p_Q2, "Q2", "Q^{2} [GeV^{2}]", Q2_PLOT_MIN, Q2_PLOT_MAX,
                       Q2_LOG_SCALE, true, outdir_Q2, logoPath, infile, hdrLabel);
  FourMethod::drawTruthAndReco(p_Q2, "Q2", "Q^{2} [GeV^{2}]", Q2_PLOT_MIN, Q2_PLOT_MAX,
                               Q2_LOG_SCALE, true, outdir_Q2, logoPath, infile, hdrLabel);
  FourMethod::drawRelResSlices(p_Q2, "Q2", "Q^{2} [GeV^{2}]", REBIN_THRESHOLD_FRAC_Q2,
                               REBIN_MINBINS_Q2, FIT_RANGE_LO_Q2, FIT_RANGE_HI_Q2,
                               outdir_Q2, logoPath, infile, hdrLabel);
  FourMethod::drawGlobalRelRes(p_Q2, "Q2", "Q^{2}", REBIN_THRESHOLD_FRAC_Q2,
                               REBIN_MINBINS_Q2, FIT_RANGE_LO_Q2, FIT_RANGE_HI_Q2,
                               outdir_Q2, logoPath, infile, hdrLabel);
  FourMethod::drawMeanRmsVsTruth(p_Q2, "Q2", "Q^{2} [GeV^{2}]", Q2_LOG_SCALE,
                                 outdir_Q2, logoPath, infile, hdrLabel, global_yMax_EM);
  FourMethod::drawFitVsTruth(p_Q2, "Q2", "Q^{2} [GeV^{2}]", Q2_LOG_SCALE,
                             outdir_Q2, logoPath, infile, hdrLabel, global_yMax_EM_fit);
  FourMethod::drawTruthBinned(p_Q2, "Q2", "Q^{2} [GeV^{2}]", Q2_LOG_SCALE, true,
                              outdir_Q2, logoPath, infile, hdrLabel);
  FourMethod::drawRecoBinned(p_Q2, "Q2", "Q^{2} [GeV^{2}]", Q2_LOG_SCALE, true,
                             outdir_Q2, logoPath, infile, hdrLabel);
  FourMethod::drawTruthAndRecoBinned(p_Q2, "Q2", "Q^{2} [GeV^{2}]", Q2_LOG_SCALE,
                                     true, outdir_Q2, logoPath, infile, hdrLabel);
  FourMethod::drawBinWidthVsResolution(p_Q2, "Q2", "Q^{2} [GeV^{2}]", Q2_LOG_SCALE,
                                       outdir_Q2, logoPath, infile, hdrLabel);
  FourMethod::drawBinWidthVsResolutionBins(p_Q2, "Q2", "Q^{2} [GeV^{2}]", outdir_Q2,
                                           logoPath, infile, hdrLabel);

  // Clean up
  delete hBestTruth_fine;
  fin->Close();
  delete fin;

  std::cout << "\nAll plots saved successfully in subdirectories of: "
            << outdir_base << "/\n";

  return 0;
}
