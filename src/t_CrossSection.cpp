// ==============================================================================
// t_CrossSection.cpp
//
// Reconstructs and fits the differential cross section dsigma/dt for diffractive
// DIS events at the Electron-Ion Collider (ePIC). Combines Far-Forward tagger
// acceptances (Roman Pots & B0 tracker), applies bin-by-bin unfolding/acceptance
// corrections, incorporates systematic uncertainties from the ePIC Early Science /
// Yellow Report framework, and performs exponential fits (ln(dsigma/dt) = p0 + p1*|t|).
//
// Compilation:
//   g++ -std=c++17 src/t_CrossSection.cpp -Iinclude -o t_CrossSection $(root-config --cflags --glibs)
//
// Usage:
//   ./t_CrossSection steered_10x100_DDIS.root bin1D.yaml
// ==============================================================================

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "TCanvas.h"
#include "TEfficiency.h"
#include "TError.h"
#include "TF1.h"
#include "TFile.h"
#include "TGaxis.h"
#include "TGraphErrors.h"
#include "TH1.h"
#include "TLatex.h"
#include "TLegend.h"
#include "TLine.h"
#include "TPad.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TTree.h"

#include "InclusiveSystematics.hpp"
#include "PlotHeader.hpp"

// ------------------------------------------------------------------------------
// Constants and Style Setup
// ------------------------------------------------------------------------------

static constexpr float BADVAL = -999.f;
static inline bool good(float v) { return std::isfinite(v) && v > -900.f; }

static void setupStyle() {
  gStyle->SetOptStat(0);
  gStyle->SetTitleFontSize(0.045);
  gStyle->SetPadTopMargin(0.12);
  gStyle->SetPadRightMargin(0.06);
  gStyle->SetPadLeftMargin(0.14);
  gStyle->SetPadBottomMargin(0.13);
  gStyle->SetErrorX(0);
  gStyle->SetEndErrorSize(0);
  TGaxis::SetMaxDigits(3);
}

// ------------------------------------------------------------------------------
// Lightweight YAML Parsing Functions
// ------------------------------------------------------------------------------

static bool parseYamlBool(const std::string &filepath, const std::string &key, bool default_val = true) {
  std::ifstream f(filepath);
  if (!f.is_open()) return default_val;
  std::string line;
  while (std::getline(f, line)) {
    size_t hash_pos = line.find('#');
    if (hash_pos != std::string::npos) line = line.substr(0, hash_pos);
    size_t key_pos = line.find(key + ":");
    if (key_pos != std::string::npos) {
      std::string val_str = line.substr(key_pos + key.length() + 1);
      for (char &c : val_str) c = std::tolower(c);
      if (val_str.find("false") != std::string::npos || val_str.find("0") != std::string::npos || val_str.find("no") != std::string::npos) {
        return false;
      }
      if (val_str.find("true") != std::string::npos || val_str.find("1") != std::string::npos || val_str.find("yes") != std::string::npos) {
        return true;
      }
    }
  }
  return default_val;
}

static double parseYamlDouble(const std::string &filepath, const std::string &key, double default_val = -1.0) {
  std::ifstream f(filepath);
  if (!f.is_open()) return default_val;
  std::string line;
  while (std::getline(f, line)) {
    size_t hash_pos = line.find('#');
    if (hash_pos != std::string::npos) line = line.substr(0, hash_pos);

    size_t colon_pos = line.find(key + ":");
    if (colon_pos != std::string::npos) {
      std::string val_str = line.substr(colon_pos + key.length() + 1);
      for (char &c : val_str) {
        if (c == '[' || c == ']' || c == ',' || c == '\n' || c == '\r' || c == '\t') c = ' ';
      }
      std::stringstream ss(val_str);
      double val;
      if (ss >> val) return val;
    }
  }
  return default_val;
}

static std::vector<double> parseYamlBins(const std::string &filepath, const std::string &key) {
  std::vector<double> bins;
  std::ifstream f(filepath);
  if (!f.is_open()) {
    std::cerr << "WARNING: Could not open YAML file: " << filepath << "\n";
    return bins;
  }
  std::string line;
  bool found = false;
  std::string accumulated = "";
  while (std::getline(f, line)) {
    size_t hash_pos = line.find('#');
    if (hash_pos != std::string::npos) line = line.substr(0, hash_pos);

    if (!found) {
      size_t key_pos = line.find(key + ":");
      if (key_pos != std::string::npos) {
        found = true;
        accumulated += line.substr(key_pos + key.length() + 1);
        if (accumulated.find(']') != std::string::npos) break;
      }
    } else {
      if (line.find(':') != std::string::npos && line.find('[') == std::string::npos && line.find(']') == std::string::npos)
        break;
      accumulated += " " + line;
      if (accumulated.find(']') != std::string::npos) break;
    }
  }

  size_t start = accumulated.find('[');
  size_t end = accumulated.find(']');
  if (start != std::string::npos && end != std::string::npos && end > start) {
    std::string content = accumulated.substr(start + 1, end - start - 1);
    for (char &c : content) {
      if (c == ',' || c == '\n' || c == '\r' || c == '\t') c = ' ';
    }
    std::stringstream ss(content);
    double val;
    while (ss >> val) bins.push_back(val);
  } else if (!accumulated.empty()) {
    for (char &c : accumulated) {
      if (c == ',' || c == '\n' || c == '\r' || c == '\t') c = ' ';
    }
    std::stringstream ss(accumulated);
    double val;
    while (ss >> val) bins.push_back(val);
  }
  return bins;
}

// ------------------------------------------------------------------------------
// Main Function
// ------------------------------------------------------------------------------

int main(int argc, char **argv) {
  std::string rootFileName = "steered_10x100_DDIS.root";
  if (argc > 1) rootFileName = argv[1];

  std::string yamlFileName = "bin1D.yaml";
  if (argc > 2) yamlFileName = argv[2];

  gErrorIgnoreLevel = kError;
  const std::string logoPath = "ePIC_logo.png";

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
  const std::string energyTag = extractEnergyTag(rootFileName);
  const std::string outdir = energyTag + "/t_CrossSection";

  setupStyle();
  gSystem->mkdir(outdir.c_str(), kTRUE);

  // Check if B0 is enabled in YAML
  bool use_B0 = parseYamlBool(yamlFileName, "use_B0", true);
  if (!use_B0) use_B0 = parseYamlBool(yamlFileName, "enable_B0", false);
  if (use_B0)  use_B0 = !parseYamlBool(yamlFileName, "disable_B0", false);

  bool use_t_B0 = use_B0;
  if (use_t_B0) {
    use_t_B0 = parseYamlBool(yamlFileName, "use_t_B0", true);
    if (use_t_B0) use_t_B0 = parseYamlBool(yamlFileName, "use_B0_t", true);
    if (use_t_B0) use_t_B0 = parseYamlBool(yamlFileName, "enable_t_B0", true);
    if (use_t_B0) use_t_B0 = !parseYamlBool(yamlFileName, "disable_t_B0", false);
  }
  std::cout << "t_CrossSection B0 tagger status: " << (use_t_B0 ? "ENABLED" : "DISABLED") << "\n";

  // Load custom t bins from YAML
  std::vector<double> trp_raw = parseYamlBins(yamlFileName, "trp_bins");
  std::vector<double> tb0_raw = use_t_B0 ? parseYamlBins(yamlFileName, "tb0_bins") : std::vector<double>{};
  std::vector<double> t_raw   = parseYamlBins(yamlFileName, "t_bins");

  std::vector<double> edges;
  if (!trp_raw.empty() && !tb0_raw.empty()) {
    edges = trp_raw;
    for (double val : tb0_raw) {
      if (edges.empty() || val > edges.back() + 1e-6) edges.push_back(val);
    }
    std::cout << "Using dual tagger binning (RP + B0): " << edges.size() - 1
              << " bins combined from trp_bins and tb0_bins in " << yamlFileName << "\n";
  } else if (!t_raw.empty()) {
    edges = t_raw;
    std::cout << "Using t_bins: " << edges.size() - 1 << " bins in " << yamlFileName << "\n";
  } else if (!trp_raw.empty()) {
    edges = trp_raw;
    std::cout << "Using trp_bins: " << edges.size() - 1 << " bins in " << yamlFileName << "\n";
  } else if (!tb0_raw.empty()) {
    edges = tb0_raw;
    std::cout << "Using tb0_bins: " << edges.size() - 1 << " bins in " << yamlFileName << "\n";
  }

  if (edges.empty()) {
    std::cerr << "ERROR: t_bins, trp_bins, or tb0_bins not found in " << yamlFileName << "\n";
    return 1;
  }

  // Determine tagger boundaries
  double t_RP_max = (!trp_raw.empty()) ? trp_raw.back() : 0.3;
  double t_B0_min = (!tb0_raw.empty()) ? tb0_raw.front() : 0.3;

  // Systematic uncertainties from ePIC Early Science / Yellow Report framework
  InclusiveSystematics syst;
  double yaml_val = parseYamlDouble(yamlFileName, "syst_lumi_norm", -1.0);
  if (yaml_val > 0.0) syst.lumi_norm = (yaml_val >= 1.0) ? yaml_val / 100.0 : yaml_val;
  yaml_val = parseYamlDouble(yamlFileName, "syst_elec_purity_norm", -1.0);
  if (yaml_val > 0.0) syst.elec_purity_norm = (yaml_val >= 1.0) ? yaml_val / 100.0 : yaml_val;
  yaml_val = parseYamlDouble(yamlFileName, "syst_bin_centering_norm", -1.0);
  if (yaml_val > 0.0) syst.bin_centering_norm = (yaml_val >= 1.0) ? yaml_val / 100.0 : yaml_val;
  yaml_val = parseYamlDouble(yamlFileName, "syst_acc_eff_bkg_norm", -1.0);
  if (yaml_val > 0.0) syst.acc_eff_bkg_norm = (yaml_val >= 1.0) ? yaml_val / 100.0 : yaml_val;
  yaml_val = parseYamlDouble(yamlFileName, "syst_elec_purity_p2p", -1.0);
  if (yaml_val > 0.0) syst.elec_purity_p2p = (yaml_val >= 1.0) ? yaml_val / 100.0 : yaml_val;
  yaml_val = parseYamlDouble(yamlFileName, "syst_rad_corr_p2p", -1.0);
  if (yaml_val > 0.0) syst.rad_corr_p2p = (yaml_val >= 1.0) ? yaml_val / 100.0 : yaml_val;
  yaml_val = parseYamlDouble(yamlFileName, "syst_acc_eff_bkg_p2p", -1.0);
  if (yaml_val > 0.0) syst.acc_eff_bkg_p2p = (yaml_val >= 1.0) ? yaml_val / 100.0 : yaml_val;
  yaml_val = parseYamlDouble(yamlFileName, "syst_low_y_p2p", -1.0);
  if (yaml_val > 0.0) syst.low_y_p2p = (yaml_val >= 1.0) ? yaml_val / 100.0 : yaml_val;

  syst.print();

  // Load plot and fit ranges from YAML
  double t_plot_min = edges.front(), t_plot_max = edges.back();
  std::vector<double> t_plot_range = parseYamlBins(yamlFileName, "t_plot_range");
  if (t_plot_range.size() >= 2) {
    t_plot_min = t_plot_range[0];
    t_plot_max = t_plot_range[1];
    std::cout << "Plot range set to [" << t_plot_min << ", " << t_plot_max << "] from " << yamlFileName << "\n";
  }

  double t_fit_min = edges.front(), t_fit_max = edges.back();
  std::vector<double> t_fit_range = parseYamlBins(yamlFileName, "t_fit_range");
  if (t_fit_range.size() >= 2) {
    t_fit_min = t_fit_range[0];
    t_fit_max = t_fit_range[1];
    std::cout << "Fit range set to [" << t_fit_min << ", " << t_fit_max << "] from " << yamlFileName << "\n";
  }

  double dsigma_plot_min = 0.001, dsigma_plot_max = -1.0;
  std::vector<double> dsigma_range = parseYamlBins(yamlFileName, "dsigma_plot_range");
  if (dsigma_range.empty()) dsigma_range = parseYamlBins(yamlFileName, "dsigma_range");
  if (dsigma_range.size() >= 1) dsigma_plot_min = dsigma_range[0];
  if (dsigma_range.size() >= 2) {
    dsigma_plot_max = dsigma_range[1];
    std::cout << "dsigma/dt Y-axis range set to [" << dsigma_plot_min << ", " << dsigma_plot_max << "] from " << yamlFileName << "\n";
  }

  // Load total cross section
  double sigma_total = parseYamlDouble(yamlFileName, "sigma_total", -1.0);
  if (sigma_total <= 0.0) sigma_total = parseYamlDouble(yamlFileName, "sigma_tot", 4.22);
  std::cout << "Loaded sigma_total = " << sigma_total << " nb from " << yamlFileName << "\n";

  // Target integrated luminosity
  double L_target = 10.0e6;
  double yaml_lumi = parseYamlDouble(yamlFileName, "lumi", -1.0);
  if (yaml_lumi < 0.0) yaml_lumi = parseYamlDouble(yamlFileName, "L_target", -1.0);
  if (yaml_lumi < 0.0) yaml_lumi = parseYamlDouble(yamlFileName, "luminosity", -1.0);
  if (yaml_lumi < 0.0) yaml_lumi = parseYamlDouble(yamlFileName, "integrated_lumi", -1.0);
  if (yaml_lumi > 0.0) {
    if (yaml_lumi <= 1000.0) {
      L_target = yaml_lumi * 1.0e6;
    } else {
      L_target = yaml_lumi;
    }
  }
  std::cout << "Loaded L_target = " << L_target << " nb^-1 (" << L_target / 1.0e6 << " fb^-1) from " << yamlFileName << "\n";

  TFile *fIn = TFile::Open(rootFileName.c_str(), "READ");
  if (!fIn || fIn->IsZombie()) {
    std::cerr << "ERROR: cannot open " << rootFileName << "\n";
    return 1;
  }

  TTree *tr = dynamic_cast<TTree *>(fIn->Get("events"));
  if (!tr) tr = dynamic_cast<TTree *>(fIn->Get("Events"));
  if (!tr) {
    std::cerr << "ERROR: TTree 'events'/'Events' not found\n";
    fIn->Close();
    delete fIn;
    return 1;
  }

  // Branch variables
  Float_t SumEPz_MC = BADVAL, SumEPz_data = BADVAL;
  Float_t t_gen = BADVAL, xL_gen = BADVAL;
  Float_t Q2_gen = BADVAL, y_gen = BADVAL, theta_truth_p = BADVAL, eta_e_gen = BADVAL;
  Float_t t_RP_MC = BADVAL, t_B0_MC = BADVAL, t_RP_data = BADVAL, t_B0_data = BADVAL;
  Float_t t_generic_MC = BADVAL, t_generic_data = BADVAL;
  Bool_t passDIS = false, passCuts_RP = false, passCuts_B0 = false;
  Bool_t passStation1 = false, passStation2 = false, passAllCuts = false;
  Bool_t passTruthFid = false, passTruthVisibleTagged = false;

  tr->SetBranchStatus("*", 0);
  auto Attach = [&](const char *name, void *addr) -> bool {
    if (tr->GetBranch(name)) {
      tr->SetBranchStatus(name, 1);
      tr->SetBranchAddress(name, addr);
      return true;
    }
    return false;
  };

  Attach("SumEPz_MC", &SumEPz_MC);
  Attach("SumEPz_data", &SumEPz_data);
  if (!Attach("t_gen", &t_gen)) {
    if (!Attach("t_truth", &t_gen)) Attach("t_true", &t_gen);
  }
  Attach("xL_gen", &xL_gen);
  Attach("Q2_gen", &Q2_gen);
  Attach("y_gen", &y_gen);
  Attach("theta_truth_p", &theta_truth_p);
  Attach("eta_e_gen", &eta_e_gen);
  Attach("t_RP_MC", &t_RP_MC);
  Attach("t_B0_MC", &t_B0_MC);
  Attach("t_RP_data", &t_RP_data);
  Attach("t_B0_data", &t_B0_data);

  if (!Attach("t_MC", &t_generic_MC)) {
    if (!Attach("t_reco_MC", &t_generic_MC)) {
      if (!Attach("t_reco", &t_generic_MC)) Attach("t", &t_generic_MC);
    }
  }

  if (!Attach("t_data", &t_generic_data)) {
    if (!Attach("t_reco_data", &t_generic_data)) {
      if (!Attach("t_reco", &t_generic_data)) Attach("t", &t_generic_data);
    }
  }

  Attach("passDIS", &passDIS);
  Attach("passCuts_RP", &passCuts_RP);
  Attach("passCuts_B0", &passCuts_B0);
  Attach("passStation1", &passStation1);
  Attach("passStation2", &passStation2);
  bool hasPassAllCuts = Attach("passAllCuts", &passAllCuts);
  Attach("passTruthFid", &passTruthFid);
  Attach("passTruthVisibleTagged", &passTruthVisibleTagged);

  bool hasTruthVisibleBranch = (tr->GetBranch("passTruthVisibleTagged") != nullptr);
  bool has_RP = (tr->GetBranch("t_RP_MC") != nullptr) || (tr->GetBranch("t_RP_data") != nullptr);
  bool has_B0 = (tr->GetBranch("t_B0_MC") != nullptr) || (tr->GetBranch("t_B0_data") != nullptr);
  bool use_dual_tagger = has_RP && has_B0 && !trp_raw.empty() && !tb0_raw.empty();

  // Initialize histograms
  TH1D *h_t_truth_MC_full   = new TH1D("t_truth_MC_full", "", edges.size() - 1, edges.data());
  TH1D *h_t_pass_MC_total   = new TH1D("t_pass_MC_total", "", edges.size() - 1, edges.data());
  TH1D *h_t_pass_MC_B0      = new TH1D("t_pass_MC_B0", "", edges.size() - 1, edges.data());
  TH1D *h_t_pass_MC_RP      = new TH1D("t_pass_MC_RP", "", edges.size() - 1, edges.data());
  TH1D *h_t_same_MC_total   = new TH1D("t_same_MC_total", "", edges.size() - 1, edges.data());
  TH1D *h_t_reco_MC_total   = new TH1D("t_reco_MC_total", "", edges.size() - 1, edges.data());
  TH1D *h_t_reco_MC_B0      = new TH1D("h_t_reco_MC_B0", "", edges.size() - 1, edges.data());
  TH1D *h_t_reco_MC_RP      = new TH1D("h_t_reco_MC_RP", "", edges.size() - 1, edges.data());
  TH1D *h_t_reco_data_total = new TH1D("t_reco_data_total", "", edges.size() - 1, edges.data());

  h_t_truth_MC_full->Sumw2();
  h_t_pass_MC_total->Sumw2();
  h_t_pass_MC_B0->Sumw2();
  h_t_pass_MC_RP->Sumw2();
  h_t_same_MC_total->Sumw2();
  h_t_reco_MC_total->Sumw2();
  h_t_reco_MC_B0->Sumw2();
  h_t_reco_MC_RP->Sumw2();
  h_t_reco_data_total->Sumw2();

  // Event loop
  const Long64_t nEntries = tr->GetEntries();
  std::cout << "Processing " << nEntries << " events to reconstruct cross section...\n";
  Long64_t nMC_total = 0;
  Long64_t nData_total = 0;

  for (Long64_t i = 0; i < nEntries; ++i) {
    tr->GetEntry(i);

    const bool passCuts_RP_coinc  = passCuts_RP && passStation1 && passStation2 && !passCuts_B0;
    const bool passCuts_B0_excl   = passCuts_B0 && !passCuts_RP;
    const bool isMC               = (SumEPz_MC > -900.f);
    const bool isData             = (SumEPz_data > -900.f);
    const bool passRecoSelection  = hasPassAllCuts ? passAllCuts : (passDIS || passCuts_RP || passCuts_B0);

    if (isMC) {
      nMC_total++;

      bool isTruthVisible = false;
      if (hasTruthVisibleBranch) {
        isTruthVisible = passTruthVisibleTagged;
      } else {
        bool cutTruthDIS = good(Q2_gen) && (Q2_gen > 5.5f) && good(y_gen) &&
                           (y_gen > 0.01f && y_gen < 0.95f) &&
                           good(eta_e_gen) &&
                           (eta_e_gen >= -2.4f && eta_e_gen <= 2.4f);
        bool cutTruthxL = good(xL_gen) && (xL_gen > 0.8f && xL_gen < 1.0f);
        double theta_mrad = theta_truth_p * 1000.0;
        bool cutTheta = (theta_mrad > 0.0) && (theta_mrad < 20.0);
        isTruthVisible = cutTruthDIS && cutTruthxL && cutTheta;
      }

      const bool goodTruthT = good(t_gen) && (t_gen >= edges.front() && t_gen <= edges.back());
      int bin_truth = -1;
      if (isTruthVisible && goodTruthT) {
        h_t_truth_MC_full->Fill(t_gen);
        bin_truth = h_t_truth_MC_full->FindBin(t_gen);
      }

      if (passRecoSelection) {
        bool passReco = false;
        bool isRP = false, isB0 = false;
        double t_reco_val = BADVAL;

        if (use_dual_tagger) {
          isB0 = passCuts_B0_excl && good(t_B0_MC) && (t_B0_MC >= t_B0_min);
          isRP = passCuts_RP_coinc && good(t_RP_MC) && (t_RP_MC < t_RP_max);

          if (isB0 && !isRP) {
            h_t_reco_MC_total->Fill(t_B0_MC);
            h_t_reco_MC_B0->Fill(t_B0_MC);
            passReco = true;
            t_reco_val = t_B0_MC;
          } else if (isRP && !isB0) {
            h_t_reco_MC_total->Fill(t_RP_MC);
            h_t_reco_MC_RP->Fill(t_RP_MC);
            passReco = true;
            t_reco_val = t_RP_MC;
          }
        } else {
          double t_val = good(t_generic_MC) ? t_generic_MC : (good(t_RP_MC) ? t_RP_MC : (good(t_B0_MC) ? t_B0_MC : BADVAL));
          if (good(t_val) && t_val >= edges.front() && t_val <= edges.back()) {
            h_t_reco_MC_total->Fill(t_val);
            passReco = true;
            t_reco_val = t_val;
          }
        }

        // Fill acceptance numerator with true t for events in fiducial
        if (passReco && isTruthVisible && goodTruthT) {
          h_t_pass_MC_total->Fill(t_gen);
          if (isRP) h_t_pass_MC_RP->Fill(t_gen);
          if (isB0) h_t_pass_MC_B0->Fill(t_gen);
        }

        if (passReco && bin_truth > 0 && good(t_reco_val)) {
          int bin_reco = h_t_reco_MC_total->FindBin(t_reco_val);
          if (bin_reco > 0 && bin_reco == bin_truth) {
            h_t_same_MC_total->Fill(t_gen);
          }
        }
      }
    } else if (isData) {
      nData_total++;
      if (passRecoSelection) {
        if (use_dual_tagger) {
          bool isB0 = passCuts_B0_excl && good(t_B0_data) && (t_B0_data >= t_B0_min);
          bool isRP = passCuts_RP_coinc && good(t_RP_data) && (t_RP_data < t_RP_max);

          if (isB0 && !isRP) {
            h_t_reco_data_total->Fill(t_B0_data);
          } else if (isRP && !isB0) {
            h_t_reco_data_total->Fill(t_RP_data);
          }
        } else {
          double t_val = good(t_generic_data) ? t_generic_data : (good(t_RP_data) ? t_RP_data : (good(t_B0_data) ? t_B0_data : BADVAL));
          if (good(t_val) && t_val >= edges.front() && t_val <= edges.back()) {
            h_t_reco_data_total->Fill(t_val);
          }
        }
      }
    }
  }

  // Actual luminosities of MC and pseudo-data
  const double L_MC   = (nMC_total > 0) ? static_cast<double>(nMC_total) / sigma_total : 1.0;
  const double L_data = (nData_total > 0) ? static_cast<double>(nData_total) / sigma_total : 1.0;

  std::cout << "\n--- Integrated Luminosities ---\n";
  std::cout << "MC:   " << L_MC << " nb^-1 (" << L_MC / 1.0e6 << " fb^-1)\n";
  std::cout << "Data: " << L_data << " nb^-1 (" << L_data / 1.0e6 << " fb^-1)\n";
  std::cout << "--------------------------------\n\n";

  // Initialize differential cross section histograms
  TH1D *h_dsigma_dt_MC        = new TH1D("dsigma_dt_MC", "Truth d#sigma/dt", edges.size() - 1, edges.data());
  TH1D *h_dsigma_dt_data_corr = new TH1D("dsigma_dt_data_corr", "Corrected Data d#sigma/dt", edges.size() - 1, edges.data());
  TH1D *h_dsigma_dt_data_raw  = new TH1D("dsigma_dt_data_raw", "Raw Data Yield", edges.size() - 1, edges.data());

  h_dsigma_dt_MC->Sumw2();
  h_dsigma_dt_data_corr->Sumw2();
  h_dsigma_dt_data_raw->Sumw2();

  // 1) Truth cross section
  for (int i = 1; i <= h_dsigma_dt_MC->GetNbinsX(); ++i) {
    double bin_width = h_dsigma_dt_MC->GetBinWidth(i);
    double N_sample = h_t_truth_MC_full->GetBinContent(i);
    double N_proj = N_sample * (L_target / L_MC);
    double dsigma = N_proj / (L_target * bin_width);
    double dsigma_err = std::sqrt(N_proj) / (L_target * bin_width);

    h_dsigma_dt_MC->SetBinContent(i, dsigma);
    h_dsigma_dt_MC->SetBinError(i, dsigma_err);
  }

  // 2) Corrected data cross section
  for (int i = 1; i <= h_dsigma_dt_data_corr->GetNbinsX(); ++i) {
    double bin_width = h_dsigma_dt_data_corr->GetBinWidth(i);
    double nTruth    = h_t_truth_MC_full->GetBinContent(i);
    double nReco     = h_t_reco_MC_total->GetBinContent(i);
    double nSame     = h_t_same_MC_total->GetBinContent(i);

    double corr    = (nReco > 0.0) ? (nTruth / nReco) : 0.0;
    double var_rel = (nTruth > 0.0 && nReco > 0.0)
                          ? (1.0 / nTruth + 1.0 / nReco - (2.0 * nSame) / (nTruth * nReco))
                          : 0.0;
    double sig_corr = (var_rel > 0.0) ? corr * std::sqrt(var_rel) : 0.0;

    double N_sample   = h_t_reco_data_total->GetBinContent(i);
    double N_proj     = N_sample * (L_target / L_data);
    double deltaN_proj = std::sqrt(N_proj);
    double term_data  = deltaN_proj * deltaN_proj * corr * corr;
    double term_corr  = N_proj * N_proj * sig_corr * sig_corr;

    double dsigma_err_stat = std::sqrt(term_data + term_corr) / (L_target * bin_width);
    double dsigma_val      = (N_proj * corr) / (L_target * bin_width);
    double dsigma_err_syst = dsigma_val * syst.getTotSystFrac();
    double dsigma_err_tot  = std::sqrt(dsigma_err_stat * dsigma_err_stat + dsigma_err_syst * dsigma_err_syst);

    h_dsigma_dt_data_corr->SetBinContent(i, dsigma_val);
    h_dsigma_dt_data_corr->SetBinError(i, dsigma_err_tot);
  }

  // 3) Raw yield
  for (int i = 1; i <= h_dsigma_dt_data_raw->GetNbinsX(); ++i) {
    double bin_width = h_dsigma_dt_data_raw->GetBinWidth(i);
    double N_sample  = h_t_reco_data_total->GetBinContent(i);
    double val       = N_sample / bin_width;
    double err       = std::sqrt(N_sample) / bin_width;

    h_dsigma_dt_data_raw->SetBinContent(i, val);
    h_dsigma_dt_data_raw->SetBinError(i, err);
  }

  // Diagnostic summary table
  std::cout << Form("\n===================================================================================================================================================================\n");
  std::cout << Form("%3s | %6s | %8s | %8s | %8s | %8s | %6s | %6s | %8s | %8s | %8s | %8s | %8s | %8s | %7s | %7s | %7s\n",
                    "Bin", "|t|", "N_truth", "N_pass", "N_recoMC", "N_data", "Accept", "C_corr",
                    "dsig/dt", "err_tot", "err_stat", "err_unc", "err_norm", "err_syst", "unc_%", "norm_%", "syst_%");
  std::cout << Form("===================================================================================================================================================================\n");

  for (int i = 1; i <= h_dsigma_dt_data_corr->GetNbinsX(); ++i) {
    double x       = h_dsigma_dt_data_corr->GetBinCenter(i);
    double y       = h_dsigma_dt_data_corr->GetBinContent(i);
    double err_tot = h_dsigma_dt_data_corr->GetBinError(i);

    double nTruth  = h_t_truth_MC_full->GetBinContent(i);
    double nPass   = h_t_pass_MC_total->GetBinContent(i);
    double nRecoMC = h_t_reco_MC_total->GetBinContent(i);
    double nData   = h_t_reco_data_total->GetBinContent(i);
    double acc     = (nTruth > 0.0) ? (nPass / nTruth) : 0.0;

    double bin_width = h_dsigma_dt_data_corr->GetBinWidth(i);
    double corr      = (nRecoMC > 0.0) ? (nTruth / nRecoMC) : 0.0;
    double nSame     = h_t_same_MC_total->GetBinContent(i);
    double var_rel   = (nTruth > 0.0 && nRecoMC > 0.0)
                          ? (1.0 / nTruth + 1.0 / nRecoMC - (2.0 * nSame) / (nTruth * nRecoMC))
                          : 0.0;
    double sig_corr  = (var_rel > 0.0) ? corr * std::sqrt(var_rel) : 0.0;

    double N_proj      = nData * (L_target / L_data);
    double deltaN_proj = std::sqrt(N_proj);
    double term_data   = deltaN_proj * deltaN_proj * corr * corr;
    double term_corr   = N_proj * N_proj * sig_corr * sig_corr;

    double err_stat   = std::sqrt(term_data + term_corr) / (L_target * bin_width);
    double err_uncorr = y * syst.getP2PFrac();
    double err_norm   = y * syst.getNormFrac();
    double err_syst   = y * syst.getTotSystFrac();

    std::cout << Form("%3d | %6.4f | %8.0f | %8.0f | %8.0f | %8.0f | %6.3f | %6.3f | %8.3f | %8.3f | %8.3f | %8.3f | %8.3f | %8.3f | %6.2f%% | %6.2f%% | %6.2f%%\n",
                      i, x, nTruth, nPass, nRecoMC, nData, acc, corr, y, err_tot,
                      err_stat, err_uncorr, err_norm, err_syst,
                      syst.getP2PFrac() * 100.0, syst.getNormFrac() * 100.0, syst.getTotSystFrac() * 100.0);
  }
  std::cout << Form("===================================================================================================================================================================\n\n");

  // Acceptance vs |t| plot
  TGraphErrors *gr_acc_RP     = new TGraphErrors();
  TGraphErrors *gr_acc_B0     = new TGraphErrors();
  TGraphErrors *gr_acc_single = new TGraphErrors();

  int n_pts_rp = 0, n_pts_b0 = 0, n_pts_single = 0;
  double max_acc_found = 0.0;

  for (int i = 1; i <= h_dsigma_dt_data_corr->GetNbinsX(); ++i) {
    double nTruth = h_t_truth_MC_full->GetBinContent(i);
    double x      = h_dsigma_dt_data_corr->GetBinCenter(i);
    double x_low  = h_dsigma_dt_data_corr->GetBinLowEdge(i);
    double x_high = x_low + h_dsigma_dt_data_corr->GetBinWidth(i);

    if (use_dual_tagger) {
      if (x_high <= t_RP_max + 1e-4) {
        double nPassRP = h_t_pass_MC_RP->GetBinContent(i);
        if (nTruth > 0.0 && nPassRP > 0.0) {
          double accRP     = nPassRP / nTruth;
          double accRP_err = (accRP <= 1.0) ? std::sqrt(accRP * (1.0 - accRP) / nTruth) : 0.0;
          gr_acc_RP->SetPoint(n_pts_rp, x, accRP);
          gr_acc_RP->SetPointError(n_pts_rp, 0.0, accRP_err);
          if (accRP + accRP_err > max_acc_found) max_acc_found = accRP + accRP_err;
          n_pts_rp++;
        }
      } else if (x_low >= t_B0_min - 1e-4) {
        double nPassB0 = h_t_pass_MC_B0->GetBinContent(i);
        if (nTruth > 0.0 && nPassB0 > 0.0) {
          double accB0     = nPassB0 / nTruth;
          double accB0_err = (accB0 <= 1.0) ? std::sqrt(accB0 * (1.0 - accB0) / nTruth) : 0.0;
          gr_acc_B0->SetPoint(n_pts_b0, x, accB0);
          gr_acc_B0->SetPointError(n_pts_b0, 0.0, accB0_err);
          if (accB0 + accB0_err > max_acc_found) max_acc_found = accB0 + accB0_err;
          n_pts_b0++;
        }
      }
    } else {
      double nPass = h_t_pass_MC_total->GetBinContent(i);
      if (nTruth > 0.0 && nPass > 0.0) {
        double acc     = nPass / nTruth;
        double acc_err = (acc <= 1.0) ? std::sqrt(acc * (1.0 - acc) / nTruth) : 0.0;
        gr_acc_single->SetPoint(n_pts_single, x, acc);
        gr_acc_single->SetPointError(n_pts_single, 0.0, acc_err);
        if (acc + acc_err > max_acc_found) max_acc_found = acc + acc_err;
        n_pts_single++;
      }
    }
  }

  TCanvas *c_acc = new TCanvas("c_acc", "", 1200, 1100);
  c_acc->SetTopMargin(0.12);
  c_acc->SetBottomMargin(0.13);
  c_acc->SetLeftMargin(0.14);
  c_acc->SetRightMargin(0.06);

  TH1F *frame_acc = c_acc->DrawFrame(t_plot_min, 0.0, t_plot_max, 1.0);
  frame_acc->GetXaxis()->SetTitle("|t| [GeV^{2}]");
  frame_acc->GetYaxis()->SetTitle("Acceptance");
  frame_acc->GetXaxis()->SetTitleOffset(1.1);
  frame_acc->GetYaxis()->SetTitleOffset(1.2);
  frame_acc->GetXaxis()->SetTitleSize(0.045);
  frame_acc->GetYaxis()->SetTitleSize(0.045);
  frame_acc->GetXaxis()->SetLabelSize(0.038);
  frame_acc->GetYaxis()->SetLabelSize(0.038);

  if (use_dual_tagger) {
    gr_acc_RP->SetMarkerStyle(20);
    gr_acc_RP->SetMarkerSize(2.2);
    gr_acc_RP->SetMarkerColor(kRed + 1);
    gr_acc_RP->SetLineColor(kRed + 1);
    gr_acc_RP->SetLineWidth(2);

    gr_acc_B0->SetMarkerStyle(20);
    gr_acc_B0->SetMarkerSize(2.2);
    gr_acc_B0->SetMarkerColor(kBlue + 1);
    gr_acc_B0->SetLineColor(kBlue + 1);
    gr_acc_B0->SetLineWidth(2);

    gr_acc_RP->Draw("PE SAME");
    gr_acc_B0->Draw("PE SAME");

    TLegend *leg_acc = new TLegend(0.65, 0.72, 0.92, 0.86);
    leg_acc->SetBorderSize(1);
    leg_acc->SetFillColor(kWhite);
    leg_acc->SetFillStyle(1001);
    leg_acc->SetTextSize(0.028);
    leg_acc->AddEntry(gr_acc_RP, "Roman Pots", "pe");
    leg_acc->AddEntry(gr_acc_B0, "B0 Tagger", "pe");
    leg_acc->Draw();
  } else {
    gr_acc_single->SetMarkerStyle(20);
    gr_acc_single->SetMarkerSize(2.2);
    gr_acc_single->SetMarkerColor(kRed + 1);
    gr_acc_single->SetLineColor(kRed + 1);
    gr_acc_single->SetLineWidth(2);
    gr_acc_single->Draw("PE SAME");
  }

  if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
    DrawEPICHeader(c_acc, logoPath, rootFileName);
  }

  std::string accSaveName = outdir + "/t_Acceptance.png";
  c_acc->SaveAs(accSaveName.c_str());

  delete c_acc;
  delete gr_acc_RP;
  delete gr_acc_B0;
  delete gr_acc_single;

  // Raw data yield plot
  TCanvas *c_raw = new TCanvas("c_raw", "Raw Data Yield", 1200, 1100);
  c_raw->SetTopMargin(0.12);
  c_raw->SetBottomMargin(0.13);
  c_raw->SetLeftMargin(0.14);
  c_raw->SetRightMargin(0.06);
  c_raw->SetLogy();

  double min_val_raw = 1e30;
  double max_val_raw = 0.0;
  for (int i = 1; i <= h_dsigma_dt_data_raw->GetNbinsX(); ++i) {
    double v = h_dsigma_dt_data_raw->GetBinContent(i);
    if (v > max_val_raw) max_val_raw = v;
    if (v > 0.0 && v < min_val_raw) min_val_raw = v;
  }
  double y_min_raw = (min_val_raw > 0.0 && min_val_raw < 1e29) ? min_val_raw * 0.1 : 1.0;
  double y_max_raw = max_val_raw * 5.0;

  TH1F *frame_raw = c_raw->DrawFrame(t_plot_min, y_min_raw, t_plot_max, y_max_raw);
  frame_raw->GetXaxis()->SetTitle("|t| [GeV^{2}]");
  frame_raw->GetYaxis()->SetTitle("dN/d|t| [GeV^{-2}]");
  frame_raw->GetXaxis()->SetTitleOffset(1.1);
  frame_raw->GetYaxis()->SetTitleOffset(1.2);
  frame_raw->GetXaxis()->SetTitleSize(0.045);
  frame_raw->GetYaxis()->SetTitleSize(0.045);
  frame_raw->GetXaxis()->SetLabelSize(0.038);
  frame_raw->GetYaxis()->SetLabelSize(0.038);

  h_dsigma_dt_data_raw->SetMarkerStyle(20);
  h_dsigma_dt_data_raw->SetMarkerSize(1.0);
  h_dsigma_dt_data_raw->SetMarkerColor(kBlue);
  h_dsigma_dt_data_raw->SetLineColor(kBlue);
  h_dsigma_dt_data_raw->SetLineWidth(1);
  h_dsigma_dt_data_raw->Draw("PE SAME");

  if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
    DrawEPICHeader(c_raw, logoPath, rootFileName);
  }

  std::string saveName_raw = outdir + "/t_Yield_raw.png";
  c_raw->SaveAs(saveName_raw.c_str());
  delete c_raw;

  double max_val = 0.0;
  for (int i = 1; i <= h_dsigma_dt_data_corr->GetNbinsX(); ++i) {
    double v = h_dsigma_dt_data_corr->GetBinContent(i);
    if (v > max_val) max_val = v;
  }
  double y_min = (dsigma_plot_min > 0.0) ? dsigma_plot_min : 0.001;
  double y_max = (dsigma_plot_max > 0.0) ? dsigma_plot_max : max_val * 5.0;

  // Construct TGraphErrors for separate statistical and total/systematic error bars
  TGraphErrors *gr_stat    = new TGraphErrors();
  TGraphErrors *gr_tot     = new TGraphErrors();
  TGraphErrors *grDataLog  = new TGraphErrors();
  int grIndex = 0;
  int ptIndex = 0;

  for (int i = 1; i <= h_dsigma_dt_data_corr->GetNbinsX(); ++i) {
    double x      = h_dsigma_dt_data_corr->GetBinCenter(i);
    double y      = h_dsigma_dt_data_corr->GetBinContent(i);
    double ey_tot = h_dsigma_dt_data_corr->GetBinError(i);

    double nTruth    = h_t_truth_MC_full->GetBinContent(i);
    double nRecoMC   = h_t_reco_MC_total->GetBinContent(i);
    double nData     = h_t_reco_data_total->GetBinContent(i);
    double bin_width = h_dsigma_dt_data_corr->GetBinWidth(i);

    if (y > 1e-10 && nRecoMC > 0.0 && nData > 0.0) {
      double nSame    = h_t_same_MC_total->GetBinContent(i);
      double corr     = nTruth / nRecoMC;
      double var_rel  = (nTruth > 0.0 && nRecoMC > 0.0)
                            ? (1.0 / nTruth + 1.0 / nRecoMC - (2.0 * nSame) / (nTruth * nRecoMC))
                            : 0.0;
      double sig_corr = (var_rel > 0.0) ? corr * std::sqrt(var_rel) : 0.0;
      double N_proj   = nData * (L_target / L_data);
      double deltaN_proj = std::sqrt(N_proj);
      double term_data = deltaN_proj * deltaN_proj * corr * corr;
      double term_corr = N_proj * N_proj * sig_corr * sig_corr;

      double ey_stat = std::sqrt(term_data + term_corr) / (L_target * bin_width);

      gr_stat->SetPoint(ptIndex, x, y);
      gr_stat->SetPointError(ptIndex, 0.0, ey_stat);

      gr_tot->SetPoint(ptIndex, x, y);
      gr_tot->SetPointError(ptIndex, 0.0, ey_tot);
      ptIndex++;

      if (x >= t_fit_min && x <= t_fit_max && ey_tot > 1e-10) {
        grDataLog->SetPoint(grIndex, x, std::log(y));
        grDataLog->SetPointError(grIndex, 0.0, ey_tot / y);
        grIndex++;
      }
    }
  }

  std::cout << "Fit configuration:\n";
  std::cout << "  t_fit_range = [" << t_fit_min << ", " << t_fit_max << "]\n";
  std::cout << "  Points included in fit: " << grDataLog->GetN() << "\n";

  struct FitParamInfo {
    std::string name;
    double val;
    double err;
    std::string unit;
  };

  // Helper to draw the 2-pad cross section and ratio plot
  auto DrawFitPlot = [&](const std::string &canvasName, const std::string &savePath,
                         double t_min_p, double t_max_p, double y_min_p, double y_max_p,
                         TGraphErrors *g_stat, TGraphErrors *g_tot, TF1 *fit_f,
                         const std::string &fit_title, const std::vector<FitParamInfo> &params,
                         double chi2, int ndf, bool is_MC = false) {
    TGraphErrors *gr_ratio_stat = new TGraphErrors();
    TGraphErrors *gr_ratio_tot  = new TGraphErrors();
    int rIndex = 0;
    double r_min_data = 1e9, r_max_data = -1e9;

    for (int i = 0; i < g_stat->GetN(); ++i) {
      double x = 0, y = 0;
      g_stat->GetPoint(i, x, y);
      double ey_stat = g_stat->GetErrorY(i);
      double ey_tot  = g_tot->GetErrorY(i);

      double y_fit = fit_f->Eval(x);
      if (y_fit > 1e-12 && y > 1e-12) {
        double ratio      = y / y_fit;
        double r_err_stat = ey_stat / y_fit;
        double r_err_tot  = ey_tot / y_fit;

        gr_ratio_stat->SetPoint(rIndex, x, ratio);
        gr_ratio_stat->SetPointError(rIndex, 0.0, r_err_stat);

        gr_ratio_tot->SetPoint(rIndex, x, ratio);
        gr_ratio_tot->SetPointError(rIndex, 0.0, r_err_tot);

        if (ratio - r_err_tot < r_min_data) r_min_data = ratio - r_err_tot;
        if (ratio + r_err_tot > r_max_data) r_max_data = ratio + r_err_tot;
        rIndex++;
      }
    }

    TCanvas *c_fit = new TCanvas(canvasName.c_str(), "", 1200, 1200);
    c_fit->SetTopMargin(0.10);
    c_fit->SetLeftMargin(0.14);
    c_fit->SetRightMargin(0.06);

    TPad *pad1 = new TPad("pad1", "pad1", 0.0, 0.23, 1.0, 1.0);
    TPad *pad2 = new TPad("pad2", "pad2", 0.0, 0.00, 1.0, 0.23);

    pad1->SetLeftMargin(0.14);
    pad1->SetRightMargin(0.06);
    pad1->SetTopMargin(0.13);
    pad1->SetBottomMargin(0.02);
    pad1->SetTicks(0, 0);
    pad1->SetLogy(1);

    pad2->SetLeftMargin(0.14);
    pad2->SetRightMargin(0.06);
    pad2->SetTopMargin(0.02);
    pad2->SetBottomMargin(0.40);
    pad2->SetTicks(0, 0);

    pad1->Draw();
    pad2->Draw();

    // Upper Pad: Cross Section & Fit
    pad1->cd();

    TH1F *frame_dsigma = pad1->DrawFrame(t_min_p, y_min_p, t_max_p, y_max_p);
    frame_dsigma->GetXaxis()->SetTitle("");
    frame_dsigma->GetXaxis()->SetLabelSize(0.0);
    frame_dsigma->GetYaxis()->SetTitle("d#sigma/dt [nb/GeV^{2}]");
    frame_dsigma->GetYaxis()->SetTitleOffset(1.05);
    frame_dsigma->GetYaxis()->SetTitleSize(0.052);
    frame_dsigma->GetYaxis()->SetLabelSize(0.042);

    gStyle->SetEndErrorSize(5);
    g_tot->SetLineColor(kRed + 1);
    g_tot->SetLineWidth(2);
    g_tot->Draw("E SAME");

    g_stat->SetMarkerStyle(20);
    g_stat->SetMarkerSize(1.1);
    g_stat->SetMarkerColor(kBlue + 2);
    g_stat->SetLineColor(kBlue + 2);
    g_stat->SetLineWidth(2);
    g_stat->Draw("PE SAME");

    fit_f->SetLineColor(kGreen + 2);
    fit_f->SetLineWidth(3);
    fit_f->SetLineStyle(2);
    fit_f->Draw("SAME");

    double nEntriesLeg = 4.0 + params.size();
    double legY2 = 0.869;
    double legY1 = std::max(0.44, legY2 - 0.052 * nEntriesLeg);
    TLegend *leg = new TLegend(0.48, legY1, 0.94, legY2);
    leg->SetBorderSize(1);
    leg->SetFillColor(kWhite);
    leg->SetFillStyle(1001);
    leg->SetTextSize(0.030);
    leg->SetMargin(0.15);
    if (is_MC) {
      leg->AddEntry(g_stat, "Rapgap 3.310 (inner: stat. error)", "pe");
      leg->AddEntry(g_tot, Form("Rapgap 3.310 (outer: stat. #oplus syst. [%.1f%%])", syst.getTotSystFrac() * 100.0), "e");
    } else {
      leg->AddEntry(g_stat, "Data (inner: stat. error)", "pe");
      leg->AddEntry(g_tot, Form("Data (outer: stat. #oplus syst. [%.1f%%])", syst.getTotSystFrac() * 100.0), "e");
    }
    leg->AddEntry(fit_f, fit_title.c_str(), "l");
    for (const auto &p : params) {
      if (p.unit.empty()) {
        leg->AddEntry(static_cast<TObject *>(nullptr), Form("%s = %.2f #pm %.2f", p.name.c_str(), p.val, p.err), "");
      } else {
        leg->AddEntry(static_cast<TObject *>(nullptr), Form("%s = %.2f #pm %.2f %s", p.name.c_str(), p.val, p.err, p.unit.c_str()), "");
      }
    }
    if (ndf > 0) {
      double chi2ndf = chi2 / ndf;
      leg->AddEntry(static_cast<TObject *>(nullptr), Form("#chi^{2}/ndf = %.2f / %d = %.2f", chi2, ndf, chi2ndf), "");
    } else {
      leg->AddEntry(static_cast<TObject *>(nullptr), Form("#chi^{2} = %.2e (ndf = %d, N/A)", chi2, ndf), "");
    }
    leg->Draw();

    TLatex latex;
    latex.SetNDC();
    latex.SetTextSize(0.038);
    latex.SetTextAlign(31);
    double L_fb = L_target / 1.0e6;
    if (L_fb >= 0.01) {
      if (std::abs(L_fb - std::round(L_fb)) < 1e-4) {
        latex.DrawLatex(0.92, 0.44, Form("#int L dt = %.0f fb^{-1}", L_fb));
      } else {
        latex.DrawLatex(0.92, 0.44, Form("#int L dt = %.1f fb^{-1}", L_fb));
      }
    } else {
      latex.DrawLatex(0.92, 0.44, Form("#int L dt = %.0f pb^{-1}", L_target / 1.0e3));
    }

    // Lower Pad: Ratio plot
    pad2->cd();

    double y_ratio_min = 0.4;
    double y_ratio_max = 1.6;
    if (r_min_data < y_ratio_min && r_min_data > -2.0) y_ratio_min = std::max(-0.5, std::floor(r_min_data * 10.0) / 10.0 - 0.1);
    if (r_max_data > y_ratio_max && r_max_data < 5.0)  y_ratio_max = std::min(5.0, std::ceil(r_max_data * 10.0) / 10.0 + 0.1);

    TH1F *frame_ratio = pad2->DrawFrame(t_min_p, y_ratio_min, t_max_p, y_ratio_max);
    frame_ratio->GetXaxis()->SetTitle("|t| [GeV^{2}]");
    frame_ratio->GetYaxis()->SetTitle(is_MC ? "MC / Fit" : "Data / Fit");
    frame_ratio->GetXaxis()->SetTitleSize(0.15);
    frame_ratio->GetXaxis()->SetTitleOffset(1.10);
    frame_ratio->GetXaxis()->SetLabelSize(0.13);
    frame_ratio->GetYaxis()->SetTitleSize(0.14);
    frame_ratio->GetYaxis()->SetTitleOffset(0.46);
    frame_ratio->GetYaxis()->SetLabelSize(0.12);
    frame_ratio->GetYaxis()->CenterTitle(true);
    frame_ratio->GetYaxis()->SetNdivisions(505);

    TLine *line_one = new TLine(t_min_p, 1.0, t_max_p, 1.0);
    line_one->SetLineColor(kGreen + 2);
    line_one->SetLineWidth(2);
    line_one->SetLineStyle(2);
    line_one->Draw("SAME");

    gr_ratio_tot->SetLineColor(kRed + 1);
    gr_ratio_tot->SetLineWidth(2);
    gr_ratio_tot->Draw("E SAME");

    gr_ratio_stat->SetMarkerStyle(20);
    gr_ratio_stat->SetMarkerSize(1.1);
    gr_ratio_stat->SetMarkerColor(kBlue + 2);
    gr_ratio_stat->SetLineColor(kBlue + 2);
    gr_ratio_stat->SetLineWidth(2);
    gr_ratio_stat->Draw("PE SAME");

    c_fit->cd();
    if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
      DrawEPICHeader(c_fit, logoPath, rootFileName);
    }

    c_fit->SaveAs(savePath.c_str());

    delete leg;
    delete line_one;
    delete frame_ratio;
    delete frame_dsigma;
    delete gr_ratio_stat;
    delete gr_ratio_tot;
    delete pad1;
    delete pad2;
    delete c_fit;
  };

  // 1) Exponential fit on Data: ln(dsigma/dt) = p0 + p1 * |t|
  TF1 *fitLine = new TF1("fit_line", "[0] + [1]*x", t_fit_min, t_fit_max);
  fitLine->SetParameters(3.0, -6.0);
  grDataLog->Fit(fitLine, "RSQ");

  double p0_exp     = fitLine->GetParameter(0);
  double p0_exp_err = fitLine->GetParError(0);
  double p1_exp     = fitLine->GetParameter(1);
  double p1_exp_err = fitLine->GetParError(1);

  double aExp     = std::exp(p0_exp);
  double aExp_err = aExp * p0_exp_err;
  double bExp     = p1_exp;
  double bExp_err = p1_exp_err;

  TF1 *fitExp = new TF1("fit_exp", "[0]*TMath::Exp([1]*x)", t_plot_min, t_plot_max);
  fitExp->SetParameters(aExp, bExp);

  std::vector<FitParamInfo> paramsExp = {
    {"p_{0}", p0_exp, p0_exp_err, ""},
    {"p_{1}", p1_exp, p1_exp_err, "GeV^{-2}"}
  };

  std::string saveNameExp = outdir + "/t_CrossSection_log.png";
  DrawFitPlot("c_dsigma_fit_semilog", saveNameExp,
              t_plot_min, t_plot_max, y_min, y_max,
              gr_stat, gr_tot, fitExp,
              "Linear Fit: ln(d#sigma/dt) = p_{0} + p_{1} |t|",
              paramsExp, fitLine->GetChisquare(), fitLine->GetNDF(),
              false /* is_MC */);

  std::cout << "\n--- Linear Fit Results on Data (Exponential, log scale) ---\n";
  std::cout << "Formula:  ln(dsigma/dt) = p0 + p1 * |t|\n";
  std::cout << "p0 (intercept) = " << p0_exp << " +/- " << p0_exp_err << "\n";
  std::cout << "p1 (slope)     = " << p1_exp << " +/- " << p1_exp_err << " GeV^-2\n";
  std::cout << "A = exp(p0)    = " << aExp << " +/- " << aExp_err << " nb/GeV^2\n";
  std::cout << "b = -p1        = " << -bExp << " +/- " << bExp_err << " GeV^-2\n";
  if (fitLine->GetNDF() > 0) {
    std::cout << "chi2/ndf       = " << fitLine->GetChisquare() << " / " << fitLine->GetNDF() 
              << " = " << fitLine->GetChisquare() / fitLine->GetNDF() << "\n";
  } else {
    std::cout << "chi2/ndf       = " << fitLine->GetChisquare() << " / " << fitLine->GetNDF() 
              << " = N/A (ndf <= 0)\n";
  }
  std::cout << "-----------------------------------------------------------\n\n";

  // Construct TGraphErrors for MC Truth
  TGraphErrors *gr_stat_MC = new TGraphErrors();
  TGraphErrors *gr_tot_MC  = new TGraphErrors();
  TGraphErrors *grMCLog    = new TGraphErrors();
  int grIndexMC = 0;
  int ptIndexMC = 0;

  for (int i = 1; i <= h_dsigma_dt_MC->GetNbinsX(); ++i) {
    double x       = h_dsigma_dt_MC->GetBinCenter(i);
    double y       = h_dsigma_dt_MC->GetBinContent(i);
    double ey_stat = h_dsigma_dt_MC->GetBinError(i);

    if (y > 1e-10) {
      double ey_syst = y * syst.getTotSystFrac();
      double ey_tot  = std::sqrt(ey_stat * ey_stat + ey_syst * ey_syst);

      gr_stat_MC->SetPoint(ptIndexMC, x, y);
      gr_stat_MC->SetPointError(ptIndexMC, 0.0, ey_stat);

      gr_tot_MC->SetPoint(ptIndexMC, x, y);
      gr_tot_MC->SetPointError(ptIndexMC, 0.0, ey_tot);
      ptIndexMC++;

      if (x >= t_fit_min && x <= t_fit_max && ey_tot > 1e-10) {
        grMCLog->SetPoint(grIndexMC, x, std::log(y));
        grMCLog->SetPointError(grIndexMC, 0.0, ey_tot / y);
        grIndexMC++;
      }
    }
  }

  // 2) Exponential fit on MC Truth: ln(dsigma/dt) = p0 + p1 * |t|
  TF1 *fitLineMC = new TF1("fit_line_mc", "[0] + [1]*x", t_fit_min, t_fit_max);
  fitLineMC->SetParameters(3.0, -6.0);
  grMCLog->Fit(fitLineMC, "RSQ");

  double p0_mc     = fitLineMC->GetParameter(0);
  double p0_mc_err = fitLineMC->GetParError(0);
  double p1_mc     = fitLineMC->GetParameter(1);
  double p1_mc_err = fitLineMC->GetParError(1);

  double aMC     = std::exp(p0_mc);
  double aMC_err = aMC * p0_mc_err;
  double bMC     = p1_mc;
  double bMC_err = p1_mc_err;

  TF1 *fitExpMC = new TF1("fit_exp_mc", "[0]*TMath::Exp([1]*x)", t_plot_min, t_plot_max);
  fitExpMC->SetParameters(aMC, bMC);

  std::vector<FitParamInfo> paramsMC = {
    {"p_{0}", p0_mc, p0_mc_err, ""},
    {"p_{1}", p1_mc, p1_mc_err, "GeV^{-2}"}
  };

  std::string saveNameMC = outdir + "/t_CrossSection_log_MC.png";
  DrawFitPlot("c_dsigma_fit_semilog_mc", saveNameMC,
              t_plot_min, t_plot_max, y_min, y_max,
              gr_stat_MC, gr_tot_MC, fitExpMC,
              "Linear Fit: ln(d#sigma/dt) = p_{0} + p_{1} |t|",
              paramsMC, fitLineMC->GetChisquare(), fitLineMC->GetNDF(),
              true /* is_MC */);

  std::cout << "--- Linear Fit Results on MC Truth (Exponential, log scale) ---\n";
  std::cout << "Formula:  ln(dsigma/dt) = p0 + p1 * |t|\n";
  std::cout << "p0 (intercept) = " << p0_mc << " +/- " << p0_mc_err << "\n";
  std::cout << "p1 (slope)     = " << p1_mc << " +/- " << p1_mc_err << " GeV^-2\n";
  std::cout << "A = exp(p0)    = " << aMC << " +/- " << aMC_err << " nb/GeV^2\n";
  std::cout << "b = -p1        = " << -bMC << " +/- " << bMC_err << " GeV^-2\n";
  if (fitLineMC->GetNDF() > 0) {
    std::cout << "chi2/ndf       = " << fitLineMC->GetChisquare() << " / " << fitLineMC->GetNDF() 
              << " = " << fitLineMC->GetChisquare() / fitLineMC->GetNDF() << "\n";
  } else {
    std::cout << "chi2/ndf       = " << fitLineMC->GetChisquare() << " / " << fitLineMC->GetNDF() 
              << " = N/A (ndf <= 0)\n";
  }
  std::cout << "---------------------------------------------------------------\n\n";

  // Cleanup
  delete fitExp;
  delete fitLine;
  delete grDataLog;
  delete gr_stat;
  delete gr_tot;

  delete fitExpMC;
  delete fitLineMC;
  delete grMCLog;
  delete gr_stat_MC;
  delete gr_tot_MC;

  delete h_t_truth_MC_full;
  delete h_t_pass_MC_total;
  delete h_t_pass_MC_B0;
  delete h_t_pass_MC_RP;
  delete h_t_same_MC_total;
  delete h_t_reco_MC_total;
  delete h_t_reco_MC_B0;
  delete h_t_reco_MC_RP;
  delete h_t_reco_data_total;

  delete h_dsigma_dt_MC;
  delete h_dsigma_dt_data_corr;
  delete h_dsigma_dt_data_raw;

  fIn->Close();
  delete fIn;

  std::cout << "Successfully generated cross-section fit plots:\n"
            << "  [Data] " << saveNameExp << "\n"
            << "  [MC]   " << saveNameMC << "\n";

  return 0;
}
