// ==============================================================================
// Steering.cpp
//
// Event steering, selection, and kinematic variable reconstruction pipeline.
// Reads skimmed DDIS ROOT trees, applies configurable fiducial, detector (RP / B0),
// and DIS cuts from YAML or defaults, calculates derived quantities, splits events
// into pseudo-data / MC subsets, and writes standardized trees for downstream
// analysis.
//
// Compilation:
//   g++ -std=c++17 src/Steering.cpp -Iinclude -I/opt/local/include \
//       -L/opt/local/lib -lyaml-cpp -o Steering $(root-config --cflags --glibs)
//
// Usage:
//   ./Steering input.root [output.root] [config.yaml]
// ==============================================================================

#include <cmath>
#include <iostream>
#include <random>
#include <regex>
#include <string>
#include <vector>

#include "TFile.h"
#include "TKey.h"
#include "TSystem.h"
#include "TTree.h"

#include <yaml-cpp/yaml.h>

#include "PlotHeader.hpp"

// ------------------------------------------------------------------------------
// Selection Cuts Structure and Configuration Loader
// ------------------------------------------------------------------------------

struct SteeringCuts {
  bool use_RP = true;
  bool use_B0 = true;

  bool use_t_RP     = true;
  bool use_t_B0     = true;
  bool use_xL_RP    = true;
  bool use_xL_B0    = true;
  bool use_theta_RP = true;
  bool use_theta_B0 = true;
  bool use_beta_B0  = true;

  float Q2_min            = 5.5f;
  float y_min             = 0.01f;
  float y_max             = 0.95f;
  float Ee_min            = 0.5f;
  float etaE_min          = -2.4f;
  float etaE_max          = 2.4f;
  float sumEPz_min        = 15.0f;
  float sumEPz_max        = 22.0f;
  float xL_min            = 0.8f;
  float xL_max            = 1.0f;
  float theta_RP_mrad_min = 0.0f;
  float theta_RP_mrad_max = 5.0f;
  float theta_B0_mrad_min = 5.5f;
  float theta_B0_mrad_max = 20.0f;

  float t_min = -1.0f;
  float t_max = -1.0f;

  float t_RP_min = 0.04f;
  float t_RP_max = 0.4f;
  float t_B0_min = 0.43f;
  float t_B0_max = 1.8f;
};

static SteeringCuts LoadCutsFromYaml(const std::string &energyTag, const std::string &customYaml = "") {
  SteeringCuts cuts;
  std::string yamlFile = customYaml;

  if (yamlFile.empty()) {
    std::string candidates[] = {
        "bin_" + energyTag + ".yaml",
        "cuts_" + energyTag + ".yaml",
        "cuts.yaml"
    };
    for (const auto &c : candidates) {
      if (gSystem->AccessPathName(c.c_str()) == 0) {
        yamlFile = c;
        break;
      }
    }
  }

  if (yamlFile.empty() || gSystem->AccessPathName(yamlFile.c_str()) != 0) {
    std::cout << "INFO: No cut config file found for " << energyTag << ". Using default selection cuts.\n";
    return cuts;
  }

  try {
    YAML::Node root = YAML::LoadFile(yamlFile);
    YAML::Node cNode = root["cuts"] ? root["cuts"] : root;

    auto getBool = [&](const std::vector<std::string> &pos, const std::vector<std::string> &neg, bool defaultVal) -> bool {
      for (const auto &k : pos) {
        if (cNode[k]) return cNode[k].as<bool>();
        if (root[k])  return root[k].as<bool>();
      }
      for (const auto &k : neg) {
        if (cNode[k]) return !cNode[k].as<bool>();
        if (root[k])  return !root[k].as<bool>();
      }
      return defaultVal;
    };

    cuts.use_RP = getBool({"use_RP", "enable_RP"}, {"disable_RP"}, true);
    cuts.use_B0 = getBool({"use_B0", "enable_B0"}, {"disable_B0"}, true);

    cuts.use_t_RP     = cuts.use_RP;
    cuts.use_xL_RP    = cuts.use_RP;
    cuts.use_theta_RP = cuts.use_RP;

    if (cuts.use_B0) {
      cuts.use_t_B0     = getBool({"use_t_B0", "use_B0_t", "use_t_b0", "enable_t_B0"}, {"disable_t_B0"}, true);
      cuts.use_xL_B0    = getBool({"use_xL_B0", "use_B0_xL", "use_xl_b0", "use_xl_B0", "enable_xL_B0"}, {"disable_xL_B0"}, true);
      cuts.use_theta_B0 = getBool({"use_theta_B0", "use_B0_theta", "enable_theta_B0"}, {"disable_theta_B0"}, true);
      cuts.use_beta_B0  = getBool({"use_beta_B0", "use_B0_beta", "enable_beta_B0"}, {"disable_beta_B0"}, true);
    } else {
      cuts.use_t_B0     = false;
      cuts.use_xL_B0    = false;
      cuts.use_theta_B0 = false;
      cuts.use_beta_B0  = false;
    }

    if (!cuts.use_RP) {
      cuts.use_t_RP     = false;
      cuts.use_xL_RP    = false;
      cuts.use_theta_RP = false;
    }

    std::cout << "Selection configuration:\n"
              << "  RP: global=" << (cuts.use_RP ? "ON" : "OFF") << "\n"
              << "  B0: global=" << (cuts.use_B0 ? "ON" : "OFF")
              << " | t_B0=" << (cuts.use_t_B0 ? "ON" : "OFF")
              << ", xL_B0=" << (cuts.use_xL_B0 ? "ON" : "OFF")
              << ", theta_B0=" << (cuts.use_theta_B0 ? "ON" : "OFF")
              << ", beta_B0=" << (cuts.use_beta_B0 ? "ON" : "OFF") << "\n";

    if (cNode["Q2_min"]) cuts.Q2_min = cNode["Q2_min"].as<float>();
    if (cNode["y_min"]) cuts.y_min = cNode["y_min"].as<float>();
    if (cNode["y_max"]) cuts.y_max = cNode["y_max"].as<float>();
    if (cNode["Ee_min"]) cuts.Ee_min = cNode["Ee_min"].as<float>();
    if (cNode["etaE_min"]) cuts.etaE_min = cNode["etaE_min"].as<float>();
    if (cNode["etaE_max"]) cuts.etaE_max = cNode["etaE_max"].as<float>();
    if (cNode["sumEPz_min"]) cuts.sumEPz_min = cNode["sumEPz_min"].as<float>();
    if (cNode["sumEPz_max"]) cuts.sumEPz_max = cNode["sumEPz_max"].as<float>();
    if (cNode["xL_min"]) cuts.xL_min = cNode["xL_min"].as<float>();
    if (cNode["xL_max"]) cuts.xL_max = cNode["xL_max"].as<float>();
    if (cNode["theta_RP_mrad_min"]) cuts.theta_RP_mrad_min = cNode["theta_RP_mrad_min"].as<float>();
    if (cNode["theta_RP_mrad_max"]) cuts.theta_RP_mrad_max = cNode["theta_RP_mrad_max"].as<float>();
    if (cNode["theta_B0_mrad_min"]) cuts.theta_B0_mrad_min = cNode["theta_B0_mrad_min"].as<float>();
    if (cNode["theta_B0_mrad_max"]) cuts.theta_B0_mrad_max = cNode["theta_B0_mrad_max"].as<float>();

    if (cNode["t_min"]) cuts.t_min = cNode["t_min"].as<float>();
    if (cNode["t_max"]) cuts.t_max = cNode["t_max"].as<float>();

    if (cNode["t_RP_min"]) {
      cuts.t_RP_min = cNode["t_RP_min"].as<float>();
    } else if (cuts.t_min >= 0.0f) {
      cuts.t_RP_min = cuts.t_min;
    }

    if (cNode["t_RP_max"]) {
      cuts.t_RP_max = cNode["t_RP_max"].as<float>();
    } else if (cuts.t_max >= 0.0f) {
      cuts.t_RP_max = cuts.t_max;
    }

    if (cNode["t_B0_min"]) {
      cuts.t_B0_min = cNode["t_B0_min"].as<float>();
    } else if (cuts.t_min >= 0.0f) {
      cuts.t_B0_min = cuts.t_min;
    }

    if (cNode["t_B0_max"]) {
      cuts.t_B0_max = cNode["t_B0_max"].as<float>();
    } else if (cuts.t_max >= 0.0f) {
      cuts.t_B0_max = cuts.t_max;
    }

    if ((cuts.t_RP_min < 0.0f || cuts.t_RP_max < 0.0f) && cuts.t_min >= 0.0f && cuts.t_max >= 0.0f) {
      cuts.t_RP_min = cuts.t_min;
      cuts.t_RP_max = cuts.t_max;
    }
    if ((cuts.t_B0_min < 0.0f || cuts.t_B0_max < 0.0f) && cuts.t_min >= 0.0f && cuts.t_max >= 0.0f) {
      cuts.t_B0_min = cuts.t_min;
      cuts.t_B0_max = cuts.t_max;
    }

    std::cout << "Successfully loaded selection cuts for energy " << energyTag << " from " << yamlFile << "\n";
  } catch (const std::exception &e) {
    std::cerr << "WARNING: Could not parse cut config " << yamlFile << ": " << e.what() << ". Using defaults.\n";
  }

  return cuts;
}

// ------------------------------------------------------------------------------
// Main Function
// ------------------------------------------------------------------------------

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " input.root [output.root] [config.yaml]\n";
    return 1;
  }

  std::string inFileName = argv[1];

  size_t slash = inFileName.rfind('/');
  std::string fname = (slash == std::string::npos) ? inFileName : inFileName.substr(slash + 1);

  std::string energyTag = "Unknown";
  std::regex pat_ep(R"((\d+(?:\.\d+)?)x(\d+(?:\.\d+)?))", std::regex::icase);
  std::smatch m;
  if (std::regex_search(fname, m, pat_ep)) {
    energyTag = m[0].str();
  } else {
    size_t s = fname.find('_');
    size_t e = fname.rfind('_');
    if (s != std::string::npos && e != std::string::npos && s != e) {
      energyTag = fname.substr(s + 1, e - s - 1);
    }
  }

  std::string simCampaign = ExtractSimulationCampaignFromFilename(inFileName);

  std::string outFileName;
  if (argc >= 3 && std::string(argv[2]).find(".yaml") == std::string::npos) {
    outFileName = argv[2];
  } else {
    if (!simCampaign.empty()) {
      outFileName = "steered_" + energyTag + "_" + simCampaign + "_DDIS.root";
    } else {
      outFileName = "steered_" + energyTag + "_DDIS.root";
    }
  }

  std::string customYaml = "";
  if (argc >= 4) {
    customYaml = argv[3];
  } else if (argc >= 3 && std::string(argv[2]).find(".yaml") != std::string::npos) {
    customYaml = argv[2];
  }

  SteeringCuts cuts = LoadCutsFromYaml(energyTag, customYaml);

  // Open input file
  TFile *fIn = TFile::Open(inFileName.c_str(), "READ");
  if (!fIn || fIn->IsZombie()) {
    std::cerr << "ERROR: cannot open " << inFileName << "\n";
    return 1;
  }

  TTree *tIn = nullptr;
  TIter nextKey(fIn->GetListOfKeys());
  TKey *key = nullptr;
  while ((key = dynamic_cast<TKey *>(nextKey()))) {
    TObject *obj = fIn->Get(key->GetName());
    if (obj && obj->InheritsFrom("TTree")) {
      tIn = dynamic_cast<TTree *>(obj);
      break;
    }
  }
  if (!tIn) {
    std::cerr << "ERROR: no TTree found in " << inFileName << "\n";
    fIn->Close();
    delete fIn;
    return 1;
  }
  std::cout << "Using tree: " << tIn->GetName() << "  (" << tIn->GetEntries() << " entries)\n";

  // Input branches
  Float_t Q2_EM, x_EM, y_EM, Q2_truth, x_truth, y_truth, E_reco_e, sumEPz_truth, sumEPz_reco;
  Float_t E_truth_e_in, theta_truth_e_in, px_truth_e_in, py_truth_e_in, phi_truth_e_in;
  Float_t theta_reco_e_in, px_reco_e_in, py_reco_e_in, phi_reco_e_in;
  Float_t t_RP_in, t_B0_in, xL_RP_in, xL_B0_in, t_truth, xL_truth;
  Bool_t passRP_in, passB0_in;

  Float_t pprime_truth_px_in, pprime_truth_py_in, pprime_truth_pz_in, E_scatt_prot_in;
  Float_t pprime_rp_px_in, pprime_rp_py_in, pprime_rp_pz_in, E_scatt_prot_rp_in;
  Float_t pprime_b0_px_in, pprime_b0_py_in, pprime_b0_pz_in, E_scatt_prot_b0_in;

  Float_t theta_B0_mrad_in, theta_RP_mrad_in;
  Float_t theta_rp_p_in, phi_rp_p_in, theta_b0_p_in, phi_b0_p_in;
  Float_t theta_truth_p_in, phi_truth_p_in;

  std::vector<float> *rp_hit_z_reco = nullptr;
  std::vector<float> *rp_hit_z_truth = nullptr;
  Float_t rp_z_in = -999.f;

  tIn->SetBranchStatus("*", 0);

  auto Attach = [&](const char *name, void *addr) {
    if (tIn->GetBranch(name)) {
      tIn->SetBranchStatus(name, 1);
      tIn->SetBranchAddress(name, addr);
    } else {
      std::cerr << "WARNING: branch '" << name << "' not found\n";
    }
  };

  Attach("Q2_EM", &Q2_EM);
  Attach("x_EM", &x_EM);
  Attach("y_EM", &y_EM);
  Attach("Q2_truth", &Q2_truth);
  Attach("x_truth", &x_truth);
  Attach("y_truth", &y_truth);
  Attach("E_reco_e", &E_reco_e);
  Attach("E_truth_e", &E_truth_e_in);
  Attach("theta_reco_e", &theta_reco_e_in);
  Attach("px_reco_e", &px_reco_e_in);
  Attach("py_reco_e", &py_reco_e_in);
  Attach("phi_reco_e", &phi_reco_e_in);
  Attach("theta_truth_e", &theta_truth_e_in);
  Attach("px_truth_e", &px_truth_e_in);
  Attach("py_truth_e", &py_truth_e_in);
  Attach("phi_truth_e", &phi_truth_e_in);
  Attach("sumEPz_truth", &sumEPz_truth);
  Attach("sumEPz_reco", &sumEPz_reco);
  Attach("t_RP", &t_RP_in);
  Attach("t_B0", &t_B0_in);
  Attach("t_truth", &t_truth);
  Attach("xL_RP", &xL_RP_in);
  Attach("xL_B0", &xL_B0_in);
  Attach("xL_truth", &xL_truth);
  Attach("passRP", &passRP_in);
  Attach("passB0", &passB0_in);
  Attach("pprime_truth_px", &pprime_truth_px_in);
  Attach("pprime_truth_py", &pprime_truth_py_in);
  Attach("pprime_truth_pz", &pprime_truth_pz_in);
  Attach("E_scatt_prot", &E_scatt_prot_in);
  Attach("pprime_rp_px", &pprime_rp_px_in);
  Attach("pprime_rp_py", &pprime_rp_py_in);
  Attach("pprime_rp_pz", &pprime_rp_pz_in);
  Attach("E_scatt_prot_rp", &E_scatt_prot_rp_in);
  Attach("pprime_b0_px", &pprime_b0_px_in);
  Attach("pprime_b0_py", &pprime_b0_py_in);
  Attach("pprime_b0_pz", &pprime_b0_pz_in);
  Attach("E_scatt_prot_b0", &E_scatt_prot_b0_in);

  Attach("theta_B0_mrad", &theta_B0_mrad_in);
  Attach("theta_RP_mrad", &theta_RP_mrad_in);
  Attach("theta_rp_p", &theta_rp_p_in);
  Attach("phi_rp_p", &phi_rp_p_in);
  Attach("theta_b0_p", &theta_b0_p_in);
  Attach("phi_b0_p", &phi_b0_p_in);
  Attach("theta_truth_p", &theta_truth_p_in);
  Attach("phi_truth_p", &phi_truth_p_in);

  if (tIn->GetBranch("rp_hit_z_reco")) {
    tIn->SetBranchStatus("rp_hit_z_reco", 1);
    tIn->SetBranchAddress("rp_hit_z_reco", &rp_hit_z_reco);
  }
  if (tIn->GetBranch("rp_hit_z_truth")) {
    tIn->SetBranchStatus("rp_hit_z_truth", 1);
    tIn->SetBranchAddress("rp_hit_z_truth", &rp_hit_z_truth);
  }
  if (tIn->GetBranch("rp_z")) {
    tIn->SetBranchStatus("rp_z", 1);
    tIn->SetBranchAddress("rp_z", &rp_z_in);
  }

  // Create output file and tree
  TFile *fOut = TFile::Open(outFileName.c_str(), "RECREATE");
  TTree *tOut = new TTree("events", "");

  Float_t Q2, xbj, y, E_scatt_electron, SumEPz, eta_e;
  Float_t theta_reco_e_out, px_reco_e_out, py_reco_e_out, pz_reco_e_out, phi_reco_e_out;
  Float_t Q2_gen, x_gen, y_gen, t_gen, xL_gen, xpom_gen, beta_gen, SumEPz_gen, eta_e_gen;
  Float_t E_truth_e_out, theta_truth_e_out, px_truth_e_out, py_truth_e_out, pz_truth_e_out, phi_truth_e_out;
  Float_t t_RP_out, t_B0_out;
  Float_t xL_RP_out, xL_B0_out;
  Float_t xpom_RP_out, xpom_B0_out;
  Float_t beta_RP_out, beta_B0_out;
  Bool_t passRP_out, passB0_out, passCuts_RP, passCuts_B0;
  Bool_t passStation1, passStation2, passCuts_Station1, passCuts_Station2;
  Bool_t passDIS, passQ2, passY, passEe, passEtaE, passxLRP, passxLB0, passThetaRP, passThetaB0, passTRP, passTB0;
  Bool_t passTruthQ2, passTruthY, passTruthEe, passTruthEtaE, passTruthxL, passTruthFid;
  Bool_t passTruthVisibleRP, passTruthVisibleB0, passTruthVisibleTagged;
  Bool_t passTruthStation1, passTruthStation2;
  Bool_t passRP_DIS, passB0_DIS;
  Bool_t passAllCuts;

  Float_t pprime_truth_px_out, pprime_truth_py_out, pprime_truth_pz_out, E_scatt_prot_out;
  Float_t pprime_rp_px_out, pprime_rp_py_out, pprime_rp_pz_out, E_scatt_prot_rp_out;
  Float_t pprime_b0_px_out, pprime_b0_py_out, pprime_b0_pz_out, E_scatt_prot_b0_out;

  Float_t theta_B0_mrad_out, theta_RP_mrad_out;
  Float_t theta_rp_p_out, phi_rp_p_out, theta_b0_p_out, phi_b0_p_out;
  Float_t theta_truth_p_out, phi_truth_p_out;

  // MC pseudo-data split branches
  Float_t Q2_MC, xbj_MC, y_MC, E_scatt_electron_MC, SumEPz_MC;
  Float_t theta_reco_e_MC, px_reco_e_MC, py_reco_e_MC, pz_reco_e_MC, phi_reco_e_MC;
  Float_t t_RP_MC, t_B0_MC, xL_RP_MC, xL_B0_MC, xpom_RP_MC, xpom_B0_MC, beta_RP_MC, beta_B0_MC;
  Float_t pprime_rp_px_MC, pprime_rp_py_MC, pprime_rp_pz_MC, E_scatt_prot_rp_MC;
  Float_t pprime_b0_px_MC, pprime_b0_py_MC, pprime_b0_pz_MC, E_scatt_prot_b0_MC;

  Float_t theta_B0_mrad_MC, theta_RP_mrad_MC;
  Float_t theta_rp_p_MC, phi_rp_p_MC, theta_b0_p_MC, phi_b0_p_MC;

  // Experimental pseudo-data split branches
  Float_t SumEPz_data, Q2_data, y_data, t_RP_data, t_B0_data, xL_RP_data, xL_B0_data;
  Float_t xpom_RP_data, xpom_B0_data, beta_RP_data, beta_B0_data;
  Float_t theta_reco_e_data, px_reco_e_data, py_reco_e_data, pz_reco_e_data, phi_reco_e_data;
  Float_t pprime_rp_px_data, pprime_rp_py_data, pprime_rp_pz_data, E_scatt_prot_rp_data;
  Float_t pprime_b0_px_data, pprime_b0_py_data, pprime_b0_pz_data, E_scatt_prot_b0_data;

  Float_t theta_B0_mrad_data, theta_RP_mrad_data;
  Float_t theta_rp_p_data, phi_rp_p_data, theta_b0_p_data, phi_b0_p_data;

  // Configure output branches
  tOut->Branch("Q2", &Q2, "Q2/F");
  tOut->Branch("xbj", &xbj, "xbj/F");
  tOut->Branch("y", &y, "y/F");
  tOut->Branch("E_scatt_electron", &E_scatt_electron, "E_scatt_electron/F");
  tOut->Branch("theta_reco_e", &theta_reco_e_out, "theta_reco_e/F");
  tOut->Branch("px_reco_e", &px_reco_e_out, "px_reco_e/F");
  tOut->Branch("py_reco_e", &py_reco_e_out, "py_reco_e/F");
  tOut->Branch("pz_reco_e", &pz_reco_e_out, "pz_reco_e/F");
  tOut->Branch("phi_reco_e", &phi_reco_e_out, "phi_reco_e/F");
  tOut->Branch("eta_e", &eta_e, "eta_e/F");
  tOut->Branch("SumEPz", &SumEPz, "SumEPz/F");
  tOut->Branch("t_RP", &t_RP_out, "t_RP/F");
  tOut->Branch("t_B0", &t_B0_out, "t_B0/F");
  tOut->Branch("xL_RP", &xL_RP_out, "xL_RP/F");
  tOut->Branch("xL_B0", &xL_B0_out, "xL_B0/F");
  tOut->Branch("xpom_RP", &xpom_RP_out, "xpom_RP/F");
  tOut->Branch("xpom_B0", &xpom_B0_out, "xpom_B0/F");
  tOut->Branch("beta_RP", &beta_RP_out, "beta_RP/F");
  tOut->Branch("beta_B0", &beta_B0_out, "beta_B0/F");

  tOut->Branch("pprime_rp_px", &pprime_rp_px_out, "pprime_rp_px/F");
  tOut->Branch("pprime_rp_py", &pprime_rp_py_out, "pprime_rp_py/F");
  tOut->Branch("pprime_rp_pz", &pprime_rp_pz_out, "pprime_rp_pz/F");
  tOut->Branch("E_scatt_prot_rp", &E_scatt_prot_rp_out, "E_scatt_prot_rp/F");
  tOut->Branch("pprime_b0_px", &pprime_b0_px_out, "pprime_b0_px/F");
  tOut->Branch("pprime_b0_py", &pprime_b0_py_out, "pprime_b0_py/F");
  tOut->Branch("pprime_b0_pz", &pprime_b0_pz_out, "pprime_b0_pz/F");
  tOut->Branch("E_scatt_prot_b0", &E_scatt_prot_b0_out, "E_scatt_prot_b0/F");

  tOut->Branch("SumEPz_gen", &SumEPz_gen, "SumEPz_gen/F");
  tOut->Branch("Q2_gen", &Q2_gen, "Q2_gen/F");
  tOut->Branch("x_gen", &x_gen, "x_gen/F");
  tOut->Branch("y_gen", &y_gen, "y_gen/F");
  tOut->Branch("t_gen", &t_gen, "t_gen/F");
  tOut->Branch("xL_gen", &xL_gen, "xL_gen/F");
  tOut->Branch("xpom_gen", &xpom_gen, "xpom_gen/F");
  tOut->Branch("beta_gen", &beta_gen, "beta_gen/F");
  tOut->Branch("eta_e_gen", &eta_e_gen, "eta_e_gen/F");

  tOut->Branch("E_truth_e", &E_truth_e_out, "E_truth_e/F");
  tOut->Branch("theta_truth_e", &theta_truth_e_out, "theta_truth_e/F");
  tOut->Branch("px_truth_e", &px_truth_e_out, "px_truth_e/F");
  tOut->Branch("py_truth_e", &py_truth_e_out, "py_truth_e/F");
  tOut->Branch("pz_truth_e", &pz_truth_e_out, "pz_truth_e/F");
  tOut->Branch("phi_truth_e", &phi_truth_e_out, "phi_truth_e/F");

  tOut->Branch("pprime_truth_px", &pprime_truth_px_out, "pprime_truth_px/F");
  tOut->Branch("pprime_truth_py", &pprime_truth_py_out, "pprime_truth_py/F");
  tOut->Branch("pprime_truth_pz", &pprime_truth_pz_out, "pprime_truth_pz/F");
  tOut->Branch("E_scatt_prot", &E_scatt_prot_out, "E_scatt_prot/F");

  tOut->Branch("passRP", &passRP_out, "passRP/O");
  tOut->Branch("passB0", &passB0_out, "passB0/O");
  tOut->Branch("passStation1", &passStation1, "passStation1/O");
  tOut->Branch("passStation2", &passStation2, "passStation2/O");
  tOut->Branch("passCuts_RP", &passCuts_RP, "passCuts_RP/O");
  tOut->Branch("passCuts_B0", &passCuts_B0, "passCuts_B0/O");
  tOut->Branch("passCuts_Station1", &passCuts_Station1, "passCuts_Station1/O");
  tOut->Branch("passCuts_Station2", &passCuts_Station2, "passCuts_Station2/O");
  tOut->Branch("passDIS", &passDIS, "passDIS/O");
  tOut->Branch("passQ2", &passQ2, "passQ2/O");
  tOut->Branch("passY", &passY, "passY/O");
  tOut->Branch("passEe", &passEe, "passEe/O");
  tOut->Branch("passEtaE", &passEtaE, "passEtaE/O");
  tOut->Branch("passxLRP", &passxLRP, "passxLRP/O");
  tOut->Branch("passxLB0", &passxLB0, "passxLB0/O");
  tOut->Branch("passThetaRP", &passThetaRP, "passThetaRP/O");
  tOut->Branch("passThetaB0", &passThetaB0, "passThetaB0/O");
  tOut->Branch("passTRP", &passTRP, "passTRP/O");
  tOut->Branch("passTB0", &passTB0, "passTB0/O");
  tOut->Branch("passTruthQ2", &passTruthQ2, "passTruthQ2/O");
  tOut->Branch("passTruthY", &passTruthY, "passTruthY/O");
  tOut->Branch("passTruthEe", &passTruthEe, "passTruthEe/O");
  tOut->Branch("passTruthEtaE", &passTruthEtaE, "passTruthEtaE/O");
  tOut->Branch("passTruthxL", &passTruthxL, "passTruthxL/O");
  tOut->Branch("passTruthFid", &passTruthFid, "passTruthFid/O");
  tOut->Branch("passTruthVisibleRP", &passTruthVisibleRP, "passTruthVisibleRP/O");
  tOut->Branch("passTruthVisibleB0", &passTruthVisibleB0, "passTruthVisibleB0/O");
  tOut->Branch("passTruthVisibleTagged", &passTruthVisibleTagged, "passTruthVisibleTagged/O");
  tOut->Branch("passTruthStation1", &passTruthStation1, "passTruthStation1/O");
  tOut->Branch("passTruthStation2", &passTruthStation2, "passTruthStation2/O");
  tOut->Branch("passRP_DIS", &passRP_DIS, "passRP_DIS/O");
  tOut->Branch("passB0_DIS", &passB0_DIS, "passB0_DIS/O");
  tOut->Branch("passAllCuts", &passAllCuts, "passAllCuts/O");

  // MC split branches
  tOut->Branch("Q2_MC", &Q2_MC, "Q2_MC/F");
  tOut->Branch("xbj_MC", &xbj_MC, "xbj_MC/F");
  tOut->Branch("y_MC", &y_MC, "y_MC/F");
  tOut->Branch("E_scatt_electron_MC", &E_scatt_electron_MC, "E_scatt_electron_MC/F");
  tOut->Branch("theta_reco_e_MC", &theta_reco_e_MC, "theta_reco_e_MC/F");
  tOut->Branch("px_reco_e_MC", &px_reco_e_MC, "px_reco_e_MC/F");
  tOut->Branch("py_reco_e_MC", &py_reco_e_MC, "py_reco_e_MC/F");
  tOut->Branch("pz_reco_e_MC", &pz_reco_e_MC, "pz_reco_e_MC/F");
  tOut->Branch("phi_reco_e_MC", &phi_reco_e_MC, "phi_reco_e_MC/F");
  tOut->Branch("SumEPz_MC", &SumEPz_MC, "SumEPz_MC/F");
  tOut->Branch("t_RP_MC", &t_RP_MC, "t_RP_MC/F");
  tOut->Branch("t_B0_MC", &t_B0_MC, "t_B0_MC/F");
  tOut->Branch("xL_RP_MC", &xL_RP_MC, "xL_RP_MC/F");
  tOut->Branch("xL_B0_MC", &xL_B0_MC, "xL_B0_MC/F");
  tOut->Branch("xpom_RP_MC", &xpom_RP_MC, "xpom_RP_MC/F");
  tOut->Branch("xpom_B0_MC", &xpom_B0_MC, "xpom_B0_MC/F");
  tOut->Branch("beta_RP_MC", &beta_RP_MC, "beta_RP_MC/F");
  tOut->Branch("beta_B0_MC", &beta_B0_MC, "beta_B0_MC/F");

  tOut->Branch("pprime_rp_px_MC", &pprime_rp_px_MC, "pprime_rp_px_MC/F");
  tOut->Branch("pprime_rp_py_MC", &pprime_rp_py_MC, "pprime_rp_py_MC/F");
  tOut->Branch("pprime_rp_pz_MC", &pprime_rp_pz_MC, "pprime_rp_pz_MC/F");
  tOut->Branch("E_scatt_prot_rp_MC", &E_scatt_prot_rp_MC, "E_scatt_prot_rp_MC/F");
  tOut->Branch("pprime_b0_px_MC", &pprime_b0_px_MC, "pprime_b0_px_MC/F");
  tOut->Branch("pprime_b0_py_MC", &pprime_b0_py_MC, "pprime_b0_py_MC/F");
  tOut->Branch("pprime_b0_pz_MC", &pprime_b0_pz_MC, "pprime_b0_pz_MC/F");
  tOut->Branch("E_scatt_prot_b0_MC", &E_scatt_prot_b0_MC, "E_scatt_prot_b0_MC/F");

  // Data split branches
  tOut->Branch("SumEPz_data", &SumEPz_data, "SumEPz_data/F");
  tOut->Branch("Q2_data", &Q2_data, "Q2_data/F");
  tOut->Branch("y_data", &y_data, "y_data/F");
  tOut->Branch("theta_reco_e_data", &theta_reco_e_data, "theta_reco_e_data/F");
  tOut->Branch("px_reco_e_data", &px_reco_e_data, "px_reco_e_data/F");
  tOut->Branch("py_reco_e_data", &py_reco_e_data, "py_reco_e_data/F");
  tOut->Branch("pz_reco_e_data", &pz_reco_e_data, "pz_reco_e_data/F");
  tOut->Branch("phi_reco_e_data", &phi_reco_e_data, "phi_reco_e_data/F");
  tOut->Branch("t_RP_data", &t_RP_data, "t_RP_data/F");
  tOut->Branch("t_B0_data", &t_B0_data, "t_B0_data/F");
  tOut->Branch("xL_RP_data", &xL_RP_data, "xL_RP_data/F");
  tOut->Branch("xL_B0_data", &xL_B0_data, "xL_B0_data/F");
  tOut->Branch("xpom_RP_data", &xpom_RP_data, "xpom_RP_data/F");
  tOut->Branch("xpom_B0_data", &xpom_B0_data, "xpom_B0_data/F");
  tOut->Branch("beta_RP_data", &beta_RP_data, "beta_RP_data/F");
  tOut->Branch("beta_B0_data", &beta_B0_data, "beta_B0_data/F");

  tOut->Branch("pprime_rp_px_data", &pprime_rp_px_data, "pprime_rp_px_data/F");
  tOut->Branch("pprime_rp_py_data", &pprime_rp_py_data, "pprime_rp_py_data/F");
  tOut->Branch("pprime_rp_pz_data", &pprime_rp_pz_data, "pprime_rp_pz_data/F");
  tOut->Branch("E_scatt_prot_rp_data", &E_scatt_prot_rp_data, "E_scatt_prot_rp_data/F");
  tOut->Branch("pprime_b0_px_data", &pprime_b0_px_data, "pprime_b0_px_data/F");
  tOut->Branch("pprime_b0_py_data", &pprime_b0_py_data, "pprime_b0_py_data/F");
  tOut->Branch("pprime_b0_pz_data", &pprime_b0_pz_data, "pprime_b0_pz_data/F");
  tOut->Branch("E_scatt_prot_b0_data", &E_scatt_prot_b0_data, "E_scatt_prot_b0_data/F");

  // Angular branches
  tOut->Branch("theta_B0_mrad", &theta_B0_mrad_out, "theta_B0_mrad/F");
  tOut->Branch("theta_RP_mrad", &theta_RP_mrad_out, "theta_RP_mrad/F");
  tOut->Branch("theta_rp_p", &theta_rp_p_out, "theta_rp_p/F");
  tOut->Branch("phi_rp_p", &phi_rp_p_out, "phi_rp_p/F");
  tOut->Branch("theta_b0_p", &theta_b0_p_out, "theta_b0_p/F");
  tOut->Branch("phi_b0_p", &phi_b0_p_out, "phi_b0_p/F");
  tOut->Branch("theta_truth_p", &theta_truth_p_out, "theta_truth_p/F");
  tOut->Branch("phi_truth_p", &phi_truth_p_out, "phi_truth_p/F");

  tOut->Branch("theta_B0_mrad_MC", &theta_B0_mrad_MC, "theta_B0_mrad_MC/F");
  tOut->Branch("theta_RP_mrad_MC", &theta_RP_mrad_MC, "theta_RP_mrad_MC/F");
  tOut->Branch("theta_rp_p_MC", &theta_rp_p_MC, "theta_rp_p_MC/F");
  tOut->Branch("phi_rp_p_MC", &phi_rp_p_MC, "phi_rp_p_MC/F");
  tOut->Branch("theta_b0_p_MC", &theta_b0_p_MC, "theta_b0_p_MC/F");
  tOut->Branch("phi_b0_p_MC", &phi_b0_p_MC, "phi_b0_p_MC/F");

  tOut->Branch("theta_B0_mrad_data", &theta_B0_mrad_data, "theta_B0_mrad_data/F");
  tOut->Branch("theta_RP_mrad_data", &theta_RP_mrad_data, "theta_RP_mrad_data/F");
  tOut->Branch("theta_rp_p_data", &theta_rp_p_data, "theta_rp_p_data/F");
  tOut->Branch("phi_rp_p_data", &phi_rp_p_data, "phi_rp_p_data/F");
  tOut->Branch("theta_b0_p_data", &theta_b0_p_data, "theta_b0_p_data/F");
  tOut->Branch("phi_b0_p_data", &phi_b0_p_data, "phi_b0_p_data/F");

  Long64_t in_eventID = -1;
  bool has_in_eventID = (tIn->GetBranch("eventID") != nullptr);
  if (has_in_eventID) {
    tIn->SetBranchStatus("eventID", 1);
    tIn->SetBranchAddress("eventID", &in_eventID);
  }
  Long64_t eventID_out = -1;
  tOut->Branch("eventID", &eventID_out, "eventID/L");

  // Event steering loop
  Long64_t nEntries = tIn->GetEntries();
  Long64_t nPassed = 0;

  std::mt19937 gen(42);
  std::uniform_real_distribution<double> dist(0.0, 1.0);

  for (Long64_t i = 0; i < nEntries; ++i) {
    tIn->GetEntry(i);

    eventID_out = (has_in_eventID && in_eventID >= 0) ? in_eventID : static_cast<Long64_t>(i);

    passStation1 = false;
    passStation2 = false;
    if (rp_hit_z_reco && !rp_hit_z_reco->empty()) {
      for (float hz : *rp_hit_z_reco) {
        if ((hz >= 32000.0f && hz <= 32700.0f) || (hz >= 3200.0f && hz <= 3270.0f))
          passStation1 = true;
        if ((hz >= 34200.0f && hz <= 34500.0f) || (hz >= 3420.0f && hz <= 3450.0f))
          passStation2 = true;
      }
    }

    passTruthStation1 = false;
    passTruthStation2 = false;
    if (rp_hit_z_truth && !rp_hit_z_truth->empty()) {
      for (float hz : *rp_hit_z_truth) {
        if ((hz >= 32000.0f && hz <= 32700.0f) || (hz >= 3200.0f && hz <= 3270.0f))
          passTruthStation1 = true;
        if ((hz >= 34200.0f && hz <= 34500.0f) || (hz >= 3420.0f && hz <= 3450.0f))
          passTruthStation2 = true;
      }
    }

    Q2 = Q2_EM;
    xbj = x_EM;
    y = y_EM;
    Q2_gen = Q2_truth;
    x_gen = x_truth;
    y_gen = y_truth;
    t_gen = t_truth;
    xL_gen = xL_truth;
    xpom_gen = 1.0f - xL_truth;
    beta_gen = x_truth / (1.0f - xL_truth);
    E_scatt_electron = E_reco_e;
    theta_reco_e_out = theta_reco_e_in;
    px_reco_e_out = px_reco_e_in;
    py_reco_e_out = py_reco_e_in;
    phi_reco_e_out = phi_reco_e_in;

    static constexpr float MASS_E = 0.00051099895f;
    if (E_reco_e > MASS_E && std::isfinite(theta_reco_e_in)) {
      float p_reco = std::sqrt(E_reco_e * E_reco_e - MASS_E * MASS_E);
      pz_reco_e_out = p_reco * std::cos(theta_reco_e_in);
    } else {
      pz_reco_e_out = -999.f;
    }

    E_truth_e_out = E_truth_e_in;
    theta_truth_e_out = theta_truth_e_in;
    px_truth_e_out = px_truth_e_in;
    py_truth_e_out = py_truth_e_in;
    phi_truth_e_out = phi_truth_e_in;

    if (E_truth_e_in > MASS_E && std::isfinite(theta_truth_e_in)) {
      float p_truth = std::sqrt(E_truth_e_in * E_truth_e_in - MASS_E * MASS_E);
      pz_truth_e_out = p_truth * std::cos(theta_truth_e_in);
    } else {
      pz_truth_e_out = -999.f;
    }

    SumEPz = sumEPz_reco;
    SumEPz_gen = sumEPz_truth;
    t_RP_out = cuts.use_t_RP ? t_RP_in : -999.f;
    t_B0_out = cuts.use_t_B0 ? t_B0_in : -999.f;
    xL_RP_out = cuts.use_xL_RP ? xL_RP_in : -999.f;
    xL_B0_out = cuts.use_xL_B0 ? xL_B0_in : -999.f;
    passRP_out = passStation1 && passStation2;
    passB0_out = cuts.use_B0 && passB0_in;

    pprime_truth_px_out = pprime_truth_px_in;
    pprime_truth_py_out = pprime_truth_py_in;
    pprime_truth_pz_out = pprime_truth_pz_in;
    E_scatt_prot_out = E_scatt_prot_in;

    pprime_rp_px_out = pprime_rp_px_in;
    pprime_rp_py_out = pprime_rp_py_in;
    pprime_rp_pz_out = pprime_rp_pz_in;
    E_scatt_prot_rp_out = E_scatt_prot_rp_in;

    pprime_b0_px_out = cuts.use_B0 ? pprime_b0_px_in : -999.f;
    pprime_b0_py_out = cuts.use_B0 ? pprime_b0_py_in : -999.f;
    pprime_b0_pz_out = cuts.use_B0 ? pprime_b0_pz_in : -999.f;
    E_scatt_prot_b0_out = cuts.use_B0 ? E_scatt_prot_b0_in : -999.f;

    theta_B0_mrad_out = cuts.use_theta_B0 ? theta_B0_mrad_in : -999.f;
    theta_RP_mrad_out = cuts.use_theta_RP ? theta_RP_mrad_in : -999.f;
    theta_rp_p_out = cuts.use_theta_RP ? theta_rp_p_in : -999.f;
    phi_rp_p_out = cuts.use_theta_RP ? phi_rp_p_in : -999.f;
    theta_b0_p_out = cuts.use_theta_B0 ? theta_b0_p_in : -999.f;
    phi_b0_p_out = cuts.use_theta_B0 ? phi_b0_p_in : -999.f;
    theta_truth_p_out = theta_truth_p_in;
    phi_truth_p_out = phi_truth_p_in;

    if (cuts.use_RP && cuts.use_xL_RP && passRP_in && xL_RP_in > -900.f) {
      xpom_RP_out = 1.f - xL_RP_in;
      beta_RP_out = x_EM / xpom_RP_out;
    } else {
      xpom_RP_out = -999.f;
      beta_RP_out = -999.f;
    }

    if (cuts.use_B0 && cuts.use_xL_B0 && cuts.use_beta_B0 && passB0_in && xL_B0_in > -900.f) {
      xpom_B0_out = 1.f - xL_B0_in;
      beta_B0_out = x_EM / xpom_B0_out;
    } else {
      xpom_B0_out = -999.f;
      beta_B0_out = -999.f;
    }

    bool isMC = (dist(gen) < 0.5);

    if (isMC) {
      Q2_MC = Q2_EM;
      xbj_MC = x_EM;
      y_MC = y_EM;
      E_scatt_electron_MC = E_reco_e;
      theta_reco_e_MC = theta_reco_e_out;
      px_reco_e_MC = px_reco_e_out;
      py_reco_e_MC = py_reco_e_out;
      pz_reco_e_MC = pz_reco_e_out;
      phi_reco_e_MC = phi_reco_e_out;
      SumEPz_MC = sumEPz_reco;
      t_RP_MC = cuts.use_t_RP ? t_RP_in : -999.f;
      t_B0_MC = cuts.use_t_B0 ? t_B0_in : -999.f;
      xL_RP_MC = cuts.use_xL_RP ? xL_RP_in : -999.f;
      xL_B0_MC = cuts.use_xL_B0 ? xL_B0_in : -999.f;
      xpom_RP_MC = xpom_RP_out;
      xpom_B0_MC = xpom_B0_out;
      beta_RP_MC = beta_RP_out;
      beta_B0_MC = beta_B0_out;

      pprime_rp_px_MC = pprime_rp_px_in;
      pprime_rp_py_MC = pprime_rp_py_in;
      pprime_rp_pz_MC = pprime_rp_pz_in;
      E_scatt_prot_rp_MC = E_scatt_prot_rp_in;
      pprime_b0_px_MC = cuts.use_B0 ? pprime_b0_px_in : -999.f;
      pprime_b0_py_MC = cuts.use_B0 ? pprime_b0_py_in : -999.f;
      pprime_b0_pz_MC = cuts.use_B0 ? pprime_b0_pz_in : -999.f;
      E_scatt_prot_b0_MC = cuts.use_B0 ? E_scatt_prot_b0_in : -999.f;

      theta_B0_mrad_MC = cuts.use_theta_B0 ? theta_B0_mrad_in : -999.f;
      theta_RP_mrad_MC = cuts.use_theta_RP ? theta_RP_mrad_in : -999.f;
      theta_rp_p_MC = cuts.use_theta_RP ? theta_rp_p_in : -999.f;
      phi_rp_p_MC = cuts.use_theta_RP ? phi_rp_p_in : -999.f;
      theta_b0_p_MC = cuts.use_theta_B0 ? theta_b0_p_in : -999.f;
      phi_b0_p_MC = cuts.use_theta_B0 ? phi_b0_p_in : -999.f;

      theta_reco_e_data  = -999.f;
      px_reco_e_data     = -999.f;
      py_reco_e_data     = -999.f;
      pz_reco_e_data     = -999.f;
      phi_reco_e_data    = -999.f;
      theta_B0_mrad_data = -999.f;
      theta_RP_mrad_data = -999.f;
      theta_rp_p_data    = -999.f;
      phi_rp_p_data      = -999.f;
      theta_b0_p_data    = -999.f;
      phi_b0_p_data      = -999.f;

      SumEPz_data    = -999.f;
      Q2_data        = -999.f;
      y_data         = -999.f;
      t_RP_data      = -999.f;
      t_B0_data      = -999.f;
      xL_RP_data     = -999.f;
      xL_B0_data     = -999.f;
      xpom_RP_data   = -999.f;
      xpom_B0_data   = -999.f;
      beta_RP_data   = -999.f;
      beta_B0_data   = -999.f;

      pprime_rp_px_data    = -999.f;
      pprime_rp_py_data    = -999.f;
      pprime_rp_pz_data    = -999.f;
      E_scatt_prot_rp_data = -999.f;
      pprime_b0_px_data    = -999.f;
      pprime_b0_py_data    = -999.f;
      pprime_b0_pz_data    = -999.f;
      E_scatt_prot_b0_data = -999.f;
    } else {
      Q2_MC               = -999.f;
      xbj_MC              = -999.f;
      y_MC                = -999.f;
      E_scatt_electron_MC = -999.f;
      theta_reco_e_MC     = -999.f;
      px_reco_e_MC        = -999.f;
      py_reco_e_MC        = -999.f;
      pz_reco_e_MC        = -999.f;
      phi_reco_e_MC       = -999.f;
      SumEPz_MC           = -999.f;
      t_RP_MC             = -999.f;
      t_B0_MC             = -999.f;
      xL_RP_MC            = -999.f;
      xL_B0_MC            = -999.f;
      xpom_RP_MC          = -999.f;
      xpom_B0_MC          = -999.f;
      beta_RP_MC          = -999.f;
      beta_B0_MC          = -999.f;

      pprime_rp_px_MC    = -999.f;
      pprime_rp_py_MC    = -999.f;
      pprime_rp_pz_MC    = -999.f;
      E_scatt_prot_rp_MC = -999.f;
      pprime_b0_px_MC    = -999.f;
      pprime_b0_py_MC    = -999.f;
      pprime_b0_pz_MC    = -999.f;
      E_scatt_prot_b0_MC = -999.f;

      SumEPz_data      = sumEPz_reco;
      Q2_data          = Q2_EM;
      y_data           = y_EM;
      theta_reco_e_data = theta_reco_e_out;
      px_reco_e_data   = px_reco_e_out;
      py_reco_e_data   = py_reco_e_out;
      pz_reco_e_data   = pz_reco_e_out;
      phi_reco_e_data  = phi_reco_e_out;
      t_RP_data        = cuts.use_t_RP ? t_RP_in : -999.f;
      t_B0_data        = cuts.use_t_B0 ? t_B0_in : -999.f;
      xL_RP_data       = cuts.use_xL_RP ? xL_RP_in : -999.f;
      xL_B0_data       = cuts.use_xL_B0 ? xL_B0_in : -999.f;
      xpom_RP_data     = xpom_RP_out;
      xpom_B0_data     = xpom_B0_out;
      beta_RP_data     = beta_RP_out;
      beta_B0_data     = beta_B0_out;

      pprime_rp_px_data    = pprime_rp_px_in;
      pprime_rp_py_data    = pprime_rp_py_in;
      pprime_rp_pz_data    = pprime_rp_pz_in;
      E_scatt_prot_rp_data = E_scatt_prot_rp_in;
      pprime_b0_px_data    = cuts.use_B0 ? pprime_b0_px_in : -999.f;
      pprime_b0_py_data    = cuts.use_B0 ? pprime_b0_py_in : -999.f;
      pprime_b0_pz_data    = cuts.use_B0 ? pprime_b0_pz_in : -999.f;
      E_scatt_prot_b0_data = cuts.use_B0 ? E_scatt_prot_b0_in : -999.f;

      theta_B0_mrad_MC = -999.f;
      theta_RP_mrad_MC = -999.f;
      theta_rp_p_MC    = -999.f;
      phi_rp_p_MC      = -999.f;
      theta_b0_p_MC    = -999.f;
      phi_b0_p_MC      = -999.f;

      theta_B0_mrad_data = cuts.use_theta_B0 ? theta_B0_mrad_in : -999.f;
      theta_RP_mrad_data = cuts.use_theta_RP ? theta_RP_mrad_in : -999.f;
      theta_rp_p_data    = cuts.use_theta_RP ? theta_rp_p_in : -999.f;
      phi_rp_p_data      = cuts.use_theta_RP ? phi_rp_p_in : -999.f;
      theta_b0_p_data    = cuts.use_theta_B0 ? theta_b0_p_in : -999.f;
      phi_b0_p_data      = cuts.use_theta_B0 ? phi_b0_p_in : -999.f;
    }

    float eta_e_val = -999.f;
    if (std::isfinite(theta_reco_e_in) && theta_reco_e_in > 0.0f && theta_reco_e_in < M_PI) {
      eta_e_val = -std::log(std::tan(theta_reco_e_in / 2.0f));
    }
    eta_e = eta_e_val;

    float eta_e_gen_val = -999.f;
    if (std::isfinite(theta_truth_e_in) && theta_truth_e_in > 0.0f && theta_truth_e_in < M_PI) {
      eta_e_gen_val = -std::log(std::tan(theta_truth_e_in / 2.0f));
    }
    eta_e_gen = eta_e_gen_val;

    bool cutQ2 = (Q2_EM > cuts.Q2_min);
    bool cutY = (y_EM > cuts.y_min) && (y_EM < cuts.y_max);
    bool cutEe = (E_reco_e > cuts.Ee_min);
    bool cutEtaE = (eta_e_val > cuts.etaE_min) && (eta_e_val < cuts.etaE_max);
    bool cutSumEPz = (sumEPz_reco > cuts.sumEPz_min) && (sumEPz_reco < cuts.sumEPz_max);
    bool cutDIS = cutQ2 && cutY && cutEe && cutEtaE && cutSumEPz;

    // Truth fiducial selection (generator-level, detector-independent)
    bool cutTruthQ2 = (Q2_truth > cuts.Q2_min);
    bool cutTruthSumEPz = (sumEPz_truth > cuts.sumEPz_min) && (sumEPz_truth < cuts.sumEPz_max);
    bool cutTruthY = (y_truth > cuts.y_min) && (y_truth < cuts.y_max);
    bool cutTruthEe = (E_truth_e_in > cuts.Ee_min);
    bool cutTruthEtaE = (eta_e_gen_val >= cuts.etaE_min) && (eta_e_gen_val <= cuts.etaE_max);
    bool cutTruthxL = (xL_truth > cuts.xL_min) && (xL_truth < cuts.xL_max);
    bool cutTruthDIS = cutTruthQ2 && cutTruthY && cutTruthEe && cutTruthEtaE && cutTruthSumEPz;

    bool isB0Active = cuts.use_B0 && (cuts.use_t_B0 || cuts.use_xL_B0 || cuts.use_theta_B0);

    // Truth visible tagged selection
    float theta_truth_p_mrad = theta_truth_p_in * 1000.0f;
    float theta_max_tagged = (isB0Active && cuts.use_theta_B0) ? cuts.theta_B0_mrad_max : cuts.theta_RP_mrad_max;
    float t_max_tagged = (isB0Active && cuts.use_t_B0) ? cuts.t_B0_max : cuts.t_RP_max;

    bool cutTruthThetaOuter = (theta_truth_p_mrad > cuts.theta_RP_mrad_min) && (theta_truth_p_mrad < theta_max_tagged);

    float t_truth_abs = std::fabs(t_truth);
    bool cutTruthTOuter = (cuts.t_RP_min >= 0.0f && t_max_tagged >= 0.0f) &&
                          (t_truth_abs >= cuts.t_RP_min) && (t_truth_abs <= t_max_tagged);

    // Detector-specific truth acceptance checks
    bool cutTruthThetaRP = cuts.use_RP && cuts.use_theta_RP &&
                           (theta_truth_p_mrad > cuts.theta_RP_mrad_min) && (theta_truth_p_mrad < cuts.theta_RP_mrad_max);
    bool cutTruthThetaB0 = isB0Active && cuts.use_theta_B0 &&
                           (theta_truth_p_mrad > cuts.theta_B0_mrad_min) && (theta_truth_p_mrad < cuts.theta_B0_mrad_max);

    bool cutTruthTRP = cuts.use_RP && cuts.use_t_RP && (cuts.t_RP_min >= 0.0f && cuts.t_RP_max >= 0.0f) &&
                       (t_truth_abs >= cuts.t_RP_min) && (t_truth_abs <= cuts.t_RP_max);
    bool cutTruthTB0 = isB0Active && cuts.use_t_B0 && (cuts.t_B0_min >= 0.0f && cuts.t_B0_max >= 0.0f) &&
                       (t_truth_abs >= cuts.t_B0_min) && (t_truth_abs <= cuts.t_B0_max);

    bool cutTruthVisibleRP = cuts.use_RP && cutTruthDIS && cutTruthxL && cutTruthThetaRP && cutTruthTRP;
    bool cutTruthVisibleB0 = isB0Active && cutTruthDIS &&
                             (!cuts.use_xL_B0 || cutTruthxL) &&
                             (!cuts.use_theta_B0 || cutTruthThetaB0) &&
                             (!cuts.use_t_B0 || cutTruthTB0);
    bool cutTruthVisibleTagged = isB0Active ? (cutTruthDIS && cutTruthxL && cutTruthThetaOuter && cutTruthTOuter) : cutTruthVisibleRP;

    passTruthQ2 = cutTruthQ2;
    passTruthY = cutTruthY;
    passTruthEe = cutTruthEe;
    passTruthEtaE = cutTruthEtaE;
    passTruthxL = cutTruthxL;
    passTruthFid = cutTruthDIS && cutTruthxL;
    passTruthVisibleRP = cutTruthVisibleRP;
    passTruthVisibleB0 = cutTruthVisibleB0;
    passTruthVisibleTagged = cutTruthVisibleTagged;

    bool cutThetaRP = cuts.use_RP && cuts.use_theta_RP && passRP_in &&
                      (theta_RP_mrad_in > cuts.theta_RP_mrad_min) && (theta_RP_mrad_in < cuts.theta_RP_mrad_max);
    bool cutThetaB0 = isB0Active && cuts.use_theta_B0 && passB0_in &&
                      (theta_B0_mrad_in > cuts.theta_B0_mrad_min) && (theta_B0_mrad_in < cuts.theta_B0_mrad_max);

    bool cutxLRP = cuts.use_RP && cuts.use_xL_RP && (xL_RP_in > cuts.xL_min) && (xL_RP_in < cuts.xL_max);
    bool cutxLB0 = isB0Active && cuts.use_xL_B0 && (xL_B0_in > cuts.xL_min) && (xL_B0_in < cuts.xL_max);

    bool cutTRP = cuts.use_RP && cuts.use_t_RP && passRP_in && (cuts.t_RP_min >= 0.0f && cuts.t_RP_max >= 0.0f) &&
                  (t_RP_in >= cuts.t_RP_min) && (t_RP_in <= cuts.t_RP_max);
    bool cutTB0 = isB0Active && cuts.use_t_B0 && passB0_in && (cuts.t_B0_min >= 0.0f && cuts.t_B0_max >= 0.0f) &&
                  (t_B0_in >= cuts.t_B0_min) && (t_B0_in <= cuts.t_B0_max);

    passQ2 = cutQ2;
    passY = cutY;
    passEe = cutEe;
    passEtaE = cutEtaE;
    passDIS = cutDIS;
    passThetaRP = cutThetaRP;
    passThetaB0 = cutThetaB0;
    passxLRP = cutxLRP;
    passxLB0 = cutxLB0;
    passTRP = cutTRP;
    passTB0 = cutTB0;
    passRP_DIS = passRP_in && cutDIS;
    passB0_DIS = isB0Active ? (passB0_in && cutDIS) : false;

    passCuts_RP = cuts.use_RP && passRP_in && cutDIS && cutxLRP && cutThetaRP && cutTRP;

    bool passB0_allReq = isB0Active && passB0_in && cutDIS;
    if (cuts.use_xL_B0) passB0_allReq = passB0_allReq && cutxLB0;
    if (cuts.use_theta_B0) passB0_allReq = passB0_allReq && cutThetaB0;
    if (cuts.use_t_B0) passB0_allReq = passB0_allReq && cutTB0;
    passCuts_B0 = passB0_allReq;

    passCuts_Station1 = cuts.use_RP && passStation1 && cutDIS && cutxLRP && cutThetaRP && cutTRP;
    passCuts_Station2 = cuts.use_RP && passStation2 && cutDIS && cutxLRP && cutThetaRP && cutTRP;

    bool cutFullRP = passCuts_RP && passStation1 && passStation2;
    bool cutFullB0 = passCuts_B0;

    if (isB0Active && cuts.use_RP) {
      passAllCuts = (cutFullRP && !cutFullB0) || (cutFullB0 && !cutFullRP);
    } else if (cuts.use_RP) {
      passAllCuts = cutFullRP;
    } else if (isB0Active) {
      passAllCuts = cutFullB0;
    } else {
      passAllCuts = cutDIS;
    }

    if (passAllCuts) ++nPassed;

    tOut->Fill();
  }

  fOut->cd();
  tOut->Write("", TObject::kOverwrite);
  fOut->Close();
  delete fOut;

  fIn->Close();
  delete fIn;

  std::cout << "Events passing cuts: " << nPassed << " / " << nEntries << "  ("
            << 100.0 * nPassed / nEntries << " %)\n";
  std::cout << "Output: " << outFileName << "\n";
  return 0;
}