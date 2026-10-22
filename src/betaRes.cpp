// ==============================================================================
// Diffractive beta (x_pom * beta = x_bj) Resolution Analysis Framework
//
// Description:
//   Evaluates reconstruction performance and relative resolution for diffractive
//   beta, defined as beta = x_bj / (1 - x_L), using Roman Pots (RP) and B0
//   spectrometer far-forward proton taggers at the Electron-Ion Collider (EIC).
//
// Compilation:
//   g++ src/betaRes.cpp -Iinclude -I/opt/local/include -L/opt/local/lib -lyaml-cpp -o betaRes $(root-config --cflags --glibs)
//
// Usage:
//   ./betaRes skimmed.root config.yaml
// ==============================================================================

#include "TFile.h"
#include "TSystem.h"
#include "TTree.h"
#include "TaggedRes.hpp"

using namespace Tagged;

// ------------------------------------------------------------------------------
// Kinematic and Plotting Configuration Parameters
// ------------------------------------------------------------------------------
static constexpr double BETA_PLOT_MIN = 1e-4;                               // Minimum beta value for plots
static constexpr double BETA_PLOT_MAX = 1.0;                                // Maximum beta value for plots
static constexpr int RELRES_FINEBINS = 20;                                  // Number of fine relative resolution bins
static constexpr int RELRES_SLICE_NBINS = 20;                               // Number of bins per kinematic slice
static constexpr std::array<int, NTAGGERS> GLOBAL_REBIN_MINBINS = {150, 50}; // Minimum bins for global rebinning [RP, B0]
static constexpr double REBIN_THRESHOLD_FRAC = 0.01;                        // Threshold fraction for slice rebinning
static constexpr double GLOBAL_REBIN_THRESHOLD_FRAC = 0.05;                 // Threshold fraction for global rebinning
static constexpr bool BETA_LOG_SCALE = true;                                // Use logarithmic scale on beta axis
static constexpr std::array<double, NTAGGERS> FIT_RANGE_LO = {-1.0, -1.0};  // Low fit limit for relative resolution [RP, B0]
static constexpr std::array<double, NTAGGERS> FIT_RANGE_HI = {1.0, 1.0};    // High fit limit for relative resolution [RP, B0]
static constexpr std::array<double, NTAGGERS> GLOBAL_FIT_RANGE_LO = {-0.8, -0.5}; // Global low fit limit [RP, B0]
static constexpr std::array<double, NTAGGERS> GLOBAL_FIT_RANGE_HI = {0.8, 1.0};  // Global high fit limit [RP, B0]

// ------------------------------------------------------------------------------
// Helper: LoadConfig
// Parses bin edges and resolution ranges for beta from a YAML configuration file.
// ------------------------------------------------------------------------------
static TagBinningConfig LoadConfig(const std::string &yamlFile, bool use_generic, bool use_B0) {
  TagBinningConfig cfg;
  YAML::Node root = YAML::LoadFile(yamlFile);

  if (!use_B0 || use_generic || !root["beta_RP_bins"] || !root["beta_B0_bins"]) {
    std::vector<double> edges;
    if (root["beta_bins"] && root["beta_bins"].IsSequence()) {
      for (auto n : root["beta_bins"]) edges.push_back(n.as<double>());
    } else if (root["beta_RP_bins"] && root["beta_RP_bins"].IsSequence()) {
      for (auto n : root["beta_RP_bins"]) edges.push_back(n.as<double>());
    }
    if (edges.size() < 2) {
      throw std::runtime_error("Missing beta_bins or beta_RP_bins in YAML");
    }
    cfg.edges[RP] = edges;
    cfg.edges[B0] = edges;
  } else {
    const std::array<std::string, NTAGGERS> keys = {"beta_RP_bins", "beta_B0_bins"};
    for (int it = 0; it < NTAGGERS; ++it) {
      if (!root[keys[it]] || !root[keys[it]].IsSequence()) {
        throw std::runtime_error("Missing " + keys[it] + " in YAML");
      }
      for (auto n : root[keys[it]]) cfg.edges[it].push_back(n.as<double>());
      if (cfg.edges[it].size() < 2) {
        throw std::runtime_error(keys[it] + " must have at least 2 entries");
      }
    }
  }

  if (root["resolution_ranges"] && root["resolution_ranges"]["beta"]) {
    auto rr = root["resolution_ranges"]["beta"];
    if (rr["min"]) cfg.res.min = rr["min"].as<double>();
    if (rr["max"]) cfg.res.max = rr["max"].as<double>();
    if (rr["nbins"]) cfg.res.nbins = rr["nbins"].as<int>();
  }
  return cfg;
}

// ------------------------------------------------------------------------------
// Main Program
// ------------------------------------------------------------------------------
int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: ./betaRes skimmed.root config.yaml\n";
    return 1;
  }

  gErrorIgnoreLevel = kWarning;
  const std::string infile = argv[1];
  const std::string yaml = argv[2];
  const std::string logoPath = "ePIC_logo.png";

  // Extract simulation campaign name from filename for plot watermarks
  std::string simCamp = ExtractSimulationCampaignFromFilename(infile);
  const std::string hdrLabel = simCamp.empty() ? "Simulation 26.07.1" : ("Simulation " + simCamp);

  // Extract beam energy tag (e.g. 10x100, 9x130, 9x275) from filename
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
  const std::string outdir = energyTag + "/Resolutions/NoCuts/betaResolution";
  gSystem->mkdir(outdir.c_str(), kTRUE);
  setupStyle();

  // Open input skimmed ROOT file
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
    return 1;
  }

  // Determine whether B0 tagger analysis is enabled from YAML config
  bool use_B0 = true;
  YAML::Node rootYaml = YAML::LoadFile(yaml);
  if (rootYaml["use_B0"]) use_B0 = rootYaml["use_B0"].as<bool>();
  else if (rootYaml["enable_B0"]) use_B0 = rootYaml["enable_B0"].as<bool>();
  else if (rootYaml["disable_B0"]) use_B0 = !rootYaml["disable_B0"].as<bool>();
  else if (rootYaml["cuts"] && rootYaml["cuts"]["use_B0"]) use_B0 = rootYaml["cuts"]["use_B0"].as<bool>();
  else if (rootYaml["cuts"] && rootYaml["cuts"]["enable_B0"]) use_B0 = rootYaml["cuts"]["enable_B0"].as<bool>();
  else if (rootYaml["cuts"] && rootYaml["cuts"]["disable_B0"]) use_B0 = !rootYaml["cuts"]["disable_B0"].as<bool>();

  if (use_B0) {
    if (rootYaml["use_beta_B0"]) use_B0 = rootYaml["use_beta_B0"].as<bool>();
    else if (rootYaml["use_B0_beta"]) use_B0 = rootYaml["use_B0_beta"].as<bool>();
    else if (rootYaml["use_beta_b0"]) use_B0 = rootYaml["use_beta_b0"].as<bool>();
    else if (rootYaml["enable_beta_B0"]) use_B0 = rootYaml["enable_beta_B0"].as<bool>();
    else if (rootYaml["disable_beta_B0"]) use_B0 = !rootYaml["disable_beta_B0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["use_beta_B0"]) use_B0 = rootYaml["cuts"]["use_beta_B0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["use_B0_beta"]) use_B0 = rootYaml["cuts"]["use_B0_beta"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["use_beta_b0"]) use_B0 = rootYaml["cuts"]["use_beta_b0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["enable_beta_B0"]) use_B0 = rootYaml["cuts"]["enable_beta_B0"].as<bool>();
    else if (rootYaml["cuts"] && rootYaml["cuts"]["disable_beta_B0"]) use_B0 = !rootYaml["cuts"]["disable_beta_B0"].as<bool>();
  }
  std::cout << "betaRes B0 tagger status: " << (use_B0 ? "ENABLED" : "DISABLED") << "\n";

  // Check branch availability
  bool empty_RP = is_branch_empty(tr, "xL_RP");
  bool empty_B0 = !use_B0 || is_branch_empty(tr, "xL_B0");
  bool use_generic = empty_RP || empty_B0;

  TagBinningConfig cfg;
  try {
    cfg = LoadConfig(yaml, use_generic, use_B0);
  } catch (const std::exception &e) {
    std::cerr << "YAML error: " << e.what() << "\n";
    fin->Close();
    return 1;
  }

  if (use_generic) {
    std::cout << "Using generic beta_bins because one of the branches (xL_RP or xL_B0) is empty/missing or disabled.\n";
  }
  std::cout << "#beta bins: " << cfg.edges[RP].size() - 1 << "  ["
            << cfg.edges[RP].front() << ", " << cfg.edges[RP].back() << "]\n";

  // Initialize histogram framework for tagged resolution
  TagPlots p = MakeTagPlots(cfg, "beta", "#beta", BETA_PLOT_MIN, BETA_PLOT_MAX, BETA_LOG_SCALE, RELRES_FINEBINS, false, 500);

  // Extra fine histogram for truth reference comparison
  TH1D *hBestTruth_fine = new TH1D("beta_best_truth_fine", ";#beta;Number of events", p.N_FINE, p.edges_fine.data());
  hBestTruth_fine->Sumw2(false);

  // Set up branch addresses
  float xL_truth = BADVAL;
  float x_truth = BADVAL;
  float xL_RP = BADVAL, xL_B0 = BADVAL;
  float xbj_EM = BADVAL;

  if (tr->GetBranch("xL_RP")) tr->SetBranchAddress("xL_RP", &xL_RP);
  if (use_B0 && tr->GetBranch("xL_B0")) tr->SetBranchAddress("xL_B0", &xL_B0);
  tr->SetBranchAddress("xL_truth", &xL_truth);
  tr->SetBranchAddress("x_EM", &xbj_EM);
  tr->SetBranchAddress("x_truth", &x_truth);

  // Event processing loop
  const Long64_t nEntries = tr->GetEntries();
  std::cout << "Processing " << nEntries << " events...\n";

  for (Long64_t ie = 0; ie < nEntries; ++ie) {
    tr->GetEntry(ie);

    // Calculate derived beta = x_bj / (1 - x_L)
    float beta_RP = good(xL_RP) ? (xbj_EM / (1.0f - xL_RP)) : BADVAL;
    float beta_B0 = (use_B0 && good(xL_B0)) ? (xbj_EM / (1.0f - xL_B0)) : BADVAL;
    float beta_truth = good(xL_truth) ? (x_truth / (1.0f - xL_truth)) : BADVAL;

    if (good(beta_truth)) {
      p.hTruth_fine->Fill(beta_truth);
      p.hTruth_yaml->Fill(beta_truth);
      hBestTruth_fine->Fill(beta_truth);
    }

    const std::array<float, NTAGGERS> betaReco = {beta_RP, beta_B0};
    for (int im = 0; im < NTAGGERS; ++im) {
      if (im == B0 && !use_B0) continue;
      const float beta_rec = betaReco[im];
      if (good(beta_rec)) {
        p.hReco_fine[im]->Fill(beta_rec);
        p.hReco_yaml[im]->Fill(beta_rec);
      }
      const float rr = relres(beta_rec, beta_truth);
      if (good(rr)) {
        p.hRelDist[im]->Fill(rr);
        const int ib = FindEdgeBin(p.edges_yaml[im], beta_truth);
        if (ib >= 0) p.hSlices[im][ib]->Fill(rr);
      }
    }
  }

  std::cout << "Loop done, building graphs...\n";

  // Compute profile graphs (mean, RMS) and perform Crystal Ball fits
  BuildGraphs(p);
  BuildGraphsFit(p, REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, FIT_RANGE_LO, FIT_RANGE_HI);

  // Generate publication-quality plots
  drawTruth(p, "beta", BETA_PLOT_MIN, BETA_PLOT_MAX, BETA_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
  drawReco(p, "beta", "#beta", BETA_PLOT_MIN, BETA_PLOT_MAX, BETA_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawTruthAndReco(p, "beta", "#beta", BETA_PLOT_MIN, BETA_PLOT_MAX, BETA_LOG_SCALE, false, outdir, logoPath, infile, hdrLabel);
  drawRelResSlices(p, "beta", "#beta", REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, FIT_RANGE_LO, FIT_RANGE_HI, "", outdir, logoPath, infile, hdrLabel);
  drawGlobalRelRes(p, "beta", "#beta", GLOBAL_REBIN_THRESHOLD_FRAC, GLOBAL_REBIN_MINBINS, FIT_RANGE_LO, FIT_RANGE_HI, "", outdir, logoPath, infile, hdrLabel, GLOBAL_FIT_RANGE_LO, GLOBAL_FIT_RANGE_HI);
  drawMeanRmsVsTruth(p, "beta", "#beta", BETA_LOG_SCALE, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), outdir, logoPath, infile, hdrLabel);
  drawFitVsTruth(p, "beta", "#beta", BETA_LOG_SCALE, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), outdir, logoPath, infile, hdrLabel);
  drawTruthBinned(p, "beta", p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), BETA_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
  drawRecoBinned(p, "beta", "#beta", BETA_LOG_SCALE, false, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), outdir, logoPath, infile, hdrLabel);
  drawTruthAndRecoBinned(p, "beta", "#beta", BETA_LOG_SCALE, false, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), outdir, logoPath, infile, hdrLabel);
  drawMeanRmsBoth(p, "beta", "#beta", BETA_LOG_SCALE, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), 1.02, outdir, logoPath, infile, hdrLabel);
  drawFitBoth(p, "beta", "#beta", BETA_LOG_SCALE, p.edges_yaml[RP].front(), p.edges_yaml[RP].back(), 1.02, outdir, logoPath, infile, hdrLabel);
  drawBinWidthVsResolutionBins(p, "beta", "#beta", outdir, logoPath, infile, hdrLabel);

  fin->Close();
  std::cout << "Plots saved in: " << outdir << "/\n";
  return 0;
}
