// ==============================================================================
// Diffractive DIS Cutflow and Selection Efficiency Analysis Framework
//
// Description:
//   Evaluates event selection cutflows, detector acceptance, and relative/total
//   efficiencies for Diffractive Deep Inelastic Scattering (DDIS) at the Electron-
//   Ion Collider (EIC). Analyzes all 64 (2^6) combinations of kinematic cuts:
//     - Bit 0 (1) : Q2 cut
//     - Bit 1 (2) : y cut
//     - Bit 2 (4) : Scattered electron energy (Ee) cut
//     - Bit 3 (8) : Electron pseudorapidity (eta_e) and Sum(E - pz) cuts
//     - Bit 4 (16): Proton fractional momentum (xL) and momentum transfer (|t|) cuts
//     - Bit 5 (32): Proton scattering angle (theta) cut
//
// Compilation:
//   g++ src/Cutflow.cpp -Iinclude $(root-config --cflags --glibs) -o Cutflow
//
// Usage:
//   ./Cutflow steered_file.root [config.yaml] [output_directory]
// ==============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "TCanvas.h"
#include "TError.h"
#include "TFile.h"
#include "TGaxis.h"
#include "TH1.h"
#include "TLatex.h"
#include "TLegend.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TTree.h"
#include "TTreeReader.h"
#include "TTreeReaderValue.h"

#include "PlotHeader.hpp"

// Sentinel value indicating missing or invalid measurements
static constexpr float BADVAL = -999.f;

// Validate float quantities
static inline bool good(float v) { return std::isfinite(v) && v != BADVAL; }

// ------------------------------------------------------------------------------
// Plotting Style Configuration
// ------------------------------------------------------------------------------
static void setupStyle() {
  gStyle->SetOptStat(0);
  gStyle->SetTitleFontSize(0.045);
  gStyle->SetPadTopMargin(0.12);
  gStyle->SetPadRightMargin(0.06);
  gStyle->SetPadLeftMargin(0.14);
  gStyle->SetPadBottomMargin(0.13);
  gStyle->SetEndErrorSize(0);
  TGaxis::SetMaxDigits(3);
}

static void applyPadMargins(TCanvas &c) {
  c.SetTopMargin(0.12);
  c.SetRightMargin(0.06);
  c.SetLeftMargin(0.14);
  c.SetBottomMargin(0.13);
}

// Generate logarithmic bin edges
static std::vector<double> getLogBins(double min, double max, int nbins) {
  std::vector<double> bins(nbins + 1);
  double logmin = std::log10(min);
  double logmax = std::log10(max);
  double step = (logmax - logmin) / nbins;
  for (int i = 0; i <= nbins; ++i) {
    bins[i] = std::pow(10.0, logmin + i * step);
  }
  return bins;
}

// ------------------------------------------------------------------------------
// YAML Parser Helpers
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

static std::string trimZeroes(double val) {
  std::ostringstream ss;
  ss << val;
  return ss.str();
}

// ------------------------------------------------------------------------------
// Kinematic Selection Cuts Configuration
// ------------------------------------------------------------------------------
struct CutsConfig {
  bool use_RP = true;
  bool use_B0 = true;
  bool use_t_B0 = true;
  bool use_xL_B0 = false;
  bool use_beta_B0 = false;
  bool use_theta_B0 = true;

  double Q2_min = 5.5;
  double y_min = 0.01;
  double y_max = 0.95;
  double Ee_min = 0.5;
  double etaE_min = -2.4;
  double etaE_max = 2.4;
  double sumEPz_min = 15.0;
  double sumEPz_max = 22.0;
  double xL_min = 0.8;
  double xL_max = 1.0;
  double theta_RP_mrad_min = 0.0;
  double theta_RP_mrad_max = 5.0;
  double theta_B0_mrad_min = 5.5;
  double theta_B0_mrad_max = 20.0;
  double t_RP_min = 0.04;
  double t_RP_max = 0.4;
  double t_B0_min = 0.43;
  double t_B0_max = 1.8;
  double t_min = -1.0;
  double t_max = -1.0;

  void loadFromYaml(const std::string &yamlFileName) {
    if (yamlFileName.empty()) return;
    use_RP = parseYamlBool(yamlFileName, "use_RP", use_RP);
    use_B0 = parseYamlBool(yamlFileName, "use_B0", use_B0);
    if (!use_B0) use_B0 = parseYamlBool(yamlFileName, "enable_B0", false);
    if (use_B0) use_B0 = !parseYamlBool(yamlFileName, "disable_B0", false);

    use_t_B0 = parseYamlBool(yamlFileName, "use_t_B0", use_t_B0);
    use_xL_B0 = parseYamlBool(yamlFileName, "use_xL_B0", use_xL_B0);
    use_beta_B0 = parseYamlBool(yamlFileName, "use_beta_B0", use_beta_B0);
    use_theta_B0 = parseYamlBool(yamlFileName, "use_theta_B0", use_theta_B0);

    Q2_min = parseYamlDouble(yamlFileName, "Q2_min", Q2_min);
    y_min = parseYamlDouble(yamlFileName, "y_min", y_min);
    y_max = parseYamlDouble(yamlFileName, "y_max", y_max);
    Ee_min = parseYamlDouble(yamlFileName, "Ee_min", Ee_min);
    etaE_min = parseYamlDouble(yamlFileName, "etaE_min", etaE_min);
    etaE_max = parseYamlDouble(yamlFileName, "etaE_max", etaE_max);
    sumEPz_min = parseYamlDouble(yamlFileName, "sumEPz_min", sumEPz_min);
    sumEPz_max = parseYamlDouble(yamlFileName, "sumEPz_max", sumEPz_max);
    xL_min = parseYamlDouble(yamlFileName, "xL_min", xL_min);
    xL_max = parseYamlDouble(yamlFileName, "xL_max", xL_max);
    theta_RP_mrad_min = parseYamlDouble(yamlFileName, "theta_RP_mrad_min", theta_RP_mrad_min);
    theta_RP_mrad_max = parseYamlDouble(yamlFileName, "theta_RP_mrad_max", theta_RP_mrad_max);
    theta_B0_mrad_min = parseYamlDouble(yamlFileName, "theta_B0_mrad_min", theta_B0_mrad_min);
    theta_B0_mrad_max = parseYamlDouble(yamlFileName, "theta_B0_mrad_max", theta_B0_mrad_max);
    t_RP_min = parseYamlDouble(yamlFileName, "t_RP_min", t_RP_min);
    t_RP_max = parseYamlDouble(yamlFileName, "t_RP_max", t_RP_max);
    t_B0_min = parseYamlDouble(yamlFileName, "t_B0_min", t_B0_min);
    t_B0_max = parseYamlDouble(yamlFileName, "t_B0_max", t_B0_max);
    t_min = parseYamlDouble(yamlFileName, "t_min", t_min);
    t_max = parseYamlDouble(yamlFileName, "t_max", t_max);
  }

  std::string getTCutString(bool isLatex = false) const {
    std::string s_rp = "";
    if (t_RP_min >= 0 && t_RP_max > t_RP_min) {
      s_rp = trimZeroes(t_RP_min) + " < " + (isLatex ? "t_{RP}" : "t_RP") + " < " + trimZeroes(t_RP_max);
    } else if (t_min >= 0 && t_max > t_min) {
      s_rp = trimZeroes(t_min) + " < " + (isLatex ? "|t|" : "|t|") + " < " + trimZeroes(t_max);
    } else {
      s_rp = (isLatex ? "t_{RP} cut" : "t_RP cut");
    }

    if (!use_B0) return s_rp;

    std::string s_b0 = "";
    if (t_B0_min >= 0 && t_B0_max > t_B0_min) {
      s_b0 = trimZeroes(t_B0_min) + " < " + (isLatex ? "t_{B0}" : "t_B0") + " < " + trimZeroes(t_B0_max);
    } else {
      s_b0 = (isLatex ? "t_{B0} cut" : "t_B0 cut");
    }
    return s_rp + " / " + s_b0;
  }

  std::string getThetaCutString(bool isLatex = false) const {
    std::string s_rp = trimZeroes(theta_RP_mrad_min) + " < " + (isLatex ? "#theta_{RP}" : "theta") + " < " + trimZeroes(theta_RP_mrad_max) + " mrad";
    if (!use_B0) return s_rp;
    std::string s_b0 = trimZeroes(theta_B0_mrad_min) + " < " + (isLatex ? "#theta_{B0}" : "theta") + " < " + trimZeroes(theta_B0_mrad_max) + " mrad";
    return isLatex ? (trimZeroes(theta_RP_mrad_min) + " < #theta_{RP} < " + trimZeroes(theta_RP_mrad_max) + " / " + trimZeroes(theta_B0_mrad_min) + " < #theta_{B0} < " + trimZeroes(theta_B0_mrad_max) + " mrad")
                   : (trimZeroes(theta_RP_mrad_min) + " < theta < " + trimZeroes(theta_RP_mrad_max) + " / " + trimZeroes(theta_B0_mrad_min) + " < theta < " + trimZeroes(theta_B0_mrad_max) + " mrad");
  }

  std::string getXLCutString(bool isLatex = false) const {
    return trimZeroes(xL_min) + " < " + (isLatex ? "x_{L}" : "xL") + " < " + trimZeroes(xL_max);
  }
};

// ------------------------------------------------------------------------------
// Combination Name and Label Generator
// ------------------------------------------------------------------------------
static std::string GetCombinationName(int c, bool use_B0 = true) {
  if (c == 0) return use_B0 ? "trigger_RP_B0" : "trigger_RP";
  std::string name = "";
  if (c & 1) name += "Q2_";
  if (c & 2) name += "y_";
  if (c & 4) name += "Ee_";
  if (c & 8) name += "eta_";
  if (c & 16) name += "xL_";
  if (c & 32) name += "theta_";
  if (!name.empty() && name.back() == '_') name.pop_back();
  return name + "_cut";
}

static std::vector<std::string> GetCombinationCutsList(int c, const CutsConfig &cuts) {
  std::vector<std::string> list;
  if (c == 0) {
    list.push_back(cuts.use_B0 ? "RP / B0 Trigger" : "RP Trigger");
    return list;
  }
  if (c & 1) list.push_back("Q^{2} > " + trimZeroes(cuts.Q2_min) + " GeV^{2}");
  if (c & 2) list.push_back(trimZeroes(cuts.y_min) + " < y < " + trimZeroes(cuts.y_max));
  if (c & 4) list.push_back("E_{e'} > " + trimZeroes(cuts.Ee_min) + " GeV");
  if (c & 8) {
    list.push_back(trimZeroes(cuts.etaE_min) + " < #eta_{e'} < " + trimZeroes(cuts.etaE_max));
    list.push_back(trimZeroes(cuts.sumEPz_min) + " < #sum(E-p_{z}) < " + trimZeroes(cuts.sumEPz_max) + " GeV");
  }
  if (c & 16) {
    list.push_back(cuts.getXLCutString(true));
    list.push_back(cuts.getTCutString(true));
  }
  if (c & 32) {
    list.push_back(cuts.getThetaCutString(true));
  }
  return list;
}

// Evaluate boolean pass decision for a given 6-bit combination
static bool PassCombination(int c, bool passQ2, bool passY, bool passEe, bool passEtaE, bool passxL, bool passTheta) {
  if ((c & 1) && !passQ2) return false;
  if ((c & 2) && !passY) return false;
  if ((c & 4) && !passEe) return false;
  if ((c & 8) && !passEtaE) return false;
  if ((c & 16) && !passxL) return false;
  if ((c & 32) && !passTheta) return false;
  return true;
}

// Histogram allocation helper with optional log-X spacing
static TH1D *MakeH(const std::string &name, const std::string &axis, int nb, double lo, double hi, bool logx) {
  TH1D *h = nullptr;
  if (logx) {
    auto b = getLogBins(lo, hi, nb);
    h = new TH1D(name.c_str(), (";" + axis + ";Events").c_str(), nb, b.data());
  } else {
    h = new TH1D(name.c_str(), (";" + axis + ";Events").c_str(), nb, lo, hi);
  }
  h->SetDirectory(nullptr);
  h->Sumw2();
  return h;
}

// Color and line styling according to variable type
static void styleHistogram(TH1D *h, const std::string &name) {
  h->SetLineWidth(3);
  h->GetXaxis()->SetTitleOffset(1.4);
  h->GetYaxis()->SetTitleOffset(1.4);

  if (name == "Q2") h->SetLineColor(kGreen + 1);
  else if (name == "x") h->SetLineColor(kBlue + 1);
  else if (name == "y") h->SetLineColor(kMagenta + 1);
  else if (name == "Ee") h->SetLineColor(kOrange + 7);
  else if (name == "SumEPz") h->SetLineColor(kTeal + 1);
  else h->SetLineColor(kGray + 1);
}

// ------------------------------------------------------------------------------
// Draw Normalized Cut vs. No-Cut Overlay
// ------------------------------------------------------------------------------
static void drawCutNoCutOverlay(TH1D *hNoCut, TH1D *hCut, const std::string &outdir,
                                const std::string &dirName, const std::string &varName,
                                const std::string &tag, bool logx, const std::string &logoPath,
                                const std::string &inputFile, const std::vector<std::string> &cutsList) {
  if (!hNoCut || !hCut) return;
  if (hNoCut->GetEntries() <= 0 || hCut->GetEntries() <= 0) return;

  TH1D *hN = (TH1D *)hNoCut->Clone((std::string(hNoCut->GetName()) + "_normclone").c_str());
  TH1D *hC = (TH1D *)hCut->Clone((std::string(hCut->GetName()) + "_normclone").c_str());
  hN->SetDirectory(nullptr);
  hC->SetDirectory(nullptr);

  if (hN->Integral() > 0) hN->Scale(1.0 / hN->Integral());
  if (hC->Integral() > 0) hC->Scale(1.0 / hC->Integral());

  hN->SetLineColor(kBlack);
  hN->SetLineStyle(1);
  hN->SetLineWidth(3);

  hC->SetLineColor(kRed + 1);
  hC->SetLineStyle(1);
  hC->SetLineWidth(3);

  hN->GetYaxis()->SetTitle("Normalized events");
  hN->GetXaxis()->SetTitleOffset(1.4);
  hN->GetYaxis()->SetTitleOffset(1.4);

  TCanvas c(("c_overlay_" + dirName + "_" + varName + "_" + tag).c_str(), "", 1100, 1000);
  applyPadMargins(c);
  c.SetLogy(true);
  if (logx) c.SetLogx(true);

  double ymax = std::max(hN->GetMaximum(), hC->GetMaximum());
  hN->SetMaximum(ymax > 0 ? ymax * 15.0 : 1.0);
  hN->SetMinimum(1e-5);

  hN->Draw("HIST");
  hC->Draw("HIST SAME");

  TLegend leg(0.65, 0.78, 0.93, 0.88);
  leg.SetBorderSize(0);
  leg.SetFillStyle(0);
  leg.SetTextSize(0.028);
  std::string suffixLbl = tag.empty() ? "" : (" (" + tag + ")");
  leg.AddEntry(hN, ("No cut" + suffixLbl).c_str(), "l");
  leg.AddEntry(hC, ("With cut" + suffixLbl).c_str(), "l");
  leg.Draw();

  TLatex texCuts;
  texCuts.SetNDC();
  texCuts.SetTextSize(0.028);
  texCuts.SetTextColor(kBlack);

  double ypos = 0.72;
  for (const auto &cutStr : cutsList) {
    texCuts.DrawLatex(0.65, ypos, cutStr.c_str());
    ypos -= 0.038;
  }

  if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
    DrawEPICHeader(&c, logoPath, inputFile);
  }

  std::string suffix = tag.empty() ? "" : ("_" + tag);
  c.SaveAs((outdir + "/" + dirName + "/overlaps/" + varName + "_cut_VS_nocut" + suffix + ".png").c_str());

  delete hN;
  delete hC;
}

// ------------------------------------------------------------------------------
// Main Program
// ------------------------------------------------------------------------------
int main(int argc, char **argv) {
  std::string inputFile = "steered_10x100_DDIS.root";
  if (argc > 1) inputFile = argv[1];

  gErrorIgnoreLevel = kWarning;
  setupStyle();

  const std::string logoPath = "./ePIC_logo.png";

  // Extract energy tag (e.g. 10x100, 9x130, 9x275) from filename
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

  const std::string energyTag = extractEnergyTag(inputFile);
  std::string outdir = energyTag + "/fig_Cutflow";

  // Discover configuration YAML file and output directory arguments
  std::string yamlFileName = "";
  if (argc >= 3) {
    std::string arg2 = argv[2];
    FileStat_t st;
    bool isFile = (gSystem->GetPathInfo(arg2.c_str(), st) == 0 && R_ISREG(st.fMode));
    bool isYaml = (arg2.rfind(".yaml") != std::string::npos || arg2.rfind(".yml") != std::string::npos);

    if (isYaml) yamlFileName = arg2;
    else if (!isFile) outdir = arg2;
  }
  if (argc >= 4) {
    std::string arg3 = argv[3];
    bool isYaml = (arg3.rfind(".yaml") != std::string::npos || arg3.rfind(".yml") != std::string::npos);
    if (isYaml) yamlFileName = arg3;
    else if (outdir == energyTag + "/fig_Cutflow") outdir = arg3;
  }

  if (yamlFileName.empty()) {
    std::string defaultYaml = "bin_" + energyTag + ".yaml";
    if (gSystem->AccessPathName(defaultYaml.c_str()) == 0) yamlFileName = defaultYaml;
    else if (gSystem->AccessPathName("bin1D.yaml") == 0) yamlFileName = "bin1D.yaml";
  }

  CutsConfig cuts;
  if (!yamlFileName.empty()) {
    cuts.loadFromYaml(yamlFileName);
    std::cout << "Loaded configuration from " << yamlFileName << "\n";
  }
  bool use_B0 = cuts.use_B0;
  std::cout << "Cutflow B0 tagger status: " << (use_B0 ? "ENABLED" : "DISABLED") << "\n";

  gSystem->mkdir(outdir.c_str(), kTRUE);

  std::cout << "Reading input file: " << inputFile << std::endl;
  TFile *fin = TFile::Open(inputFile.c_str(), "READ");
  if (!fin || fin->IsZombie()) {
    std::cerr << "Error: Cannot open file " << inputFile << std::endl;
    return 1;
  }

  TTree *events = dynamic_cast<TTree *>(fin->Get("events"));
  if (!events) {
    std::cerr << "Error: TTree 'events' not found in " << inputFile << std::endl;
    fin->Close();
    return 1;
  }

  TTreeReader reader(events);

  // TTreeReader branch accessors for decision flags
  TTreeReaderValue<Bool_t> rPassRP(reader, "passRP");
  TTreeReaderValue<Bool_t> rPassB0(reader, "passB0");
  TTreeReaderValue<Bool_t> rPassStation1(reader, "passStation1");
  TTreeReaderValue<Bool_t> rPassStation2(reader, "passStation2");
  TTreeReaderValue<Bool_t> rPassQ2(reader, "passQ2");
  TTreeReaderValue<Bool_t> rPassY(reader, "passY");
  TTreeReaderValue<Bool_t> rPassEe(reader, "passEe");
  TTreeReaderValue<Bool_t> rPassEtaE(reader, "passEtaE");
  TTreeReaderValue<Bool_t> rPassxLRP(reader, "passxLRP");
  TTreeReaderValue<Bool_t> rPassxLB0(reader, "passxLB0");
  TTreeReaderValue<Bool_t> rPassThetaRP(reader, "passThetaRP");
  TTreeReaderValue<Bool_t> rPassThetaB0(reader, "passThetaB0");
  TTreeReaderValue<Bool_t> rPassTRP(reader, "passTRP");
  TTreeReaderValue<Bool_t> rPassTB0(reader, "passTB0");

  // Kinematic observables
  TTreeReaderValue<Float_t> rQ2(reader, "Q2");
  TTreeReaderValue<Float_t> rX(reader, "xbj");
  TTreeReaderValue<Float_t> rY(reader, "y");
  TTreeReaderValue<Float_t> rEe(reader, "E_scatt_electron");
  TTreeReaderValue<Float_t> rSumEPz(reader, "SumEPz");
  TTreeReaderValue<Float_t> rT_RP(reader, "t_RP");
  TTreeReaderValue<Float_t> rT_B0(reader, "t_B0");
  TTreeReaderValue<Float_t> rXL_RP(reader, "xL_RP");
  TTreeReaderValue<Float_t> rXL_B0(reader, "xL_B0");
  TTreeReaderValue<Float_t> rXp_RP(reader, "xpom_RP");
  TTreeReaderValue<Float_t> rXp_B0(reader, "xpom_B0");
  TTreeReaderValue<Float_t> rBeta_RP(reader, "beta_RP");
  TTreeReaderValue<Float_t> rBeta_B0(reader, "beta_B0");

  TTreeReaderValue<Float_t> rPx_RP(reader, "pprime_rp_px");
  TTreeReaderValue<Float_t> rPy_RP(reader, "pprime_rp_py");
  TTreeReaderValue<Float_t> rPz_RP(reader, "pprime_rp_pz");
  TTreeReaderValue<Float_t> rPx_B0(reader, "pprime_b0_px");
  TTreeReaderValue<Float_t> rPy_B0(reader, "pprime_b0_py");
  TTreeReaderValue<Float_t> rPz_B0(reader, "pprime_b0_pz");

  TTreeReaderValue<Float_t> rTheta_RP(reader, "theta_RP_mrad");
  TTreeReaderValue<Float_t> rTheta_B0(reader, "theta_B0_mrad");
  TTreeReaderValue<Float_t> rPhi_RP(reader, "phi_rp_p");
  TTreeReaderValue<Float_t> rPhi_B0(reader, "phi_b0_p");

  // ----------------------------------------------------------------------------
  // Variable Registry Definition
  // ----------------------------------------------------------------------------
  struct VarSpec {
    std::string name, axis;
    int nb;
    double lo, hi;
    bool logx;
    bool isInclusive;
  };

  const std::vector<VarSpec> VARS = {
      {"Q2", "Q^{2} [GeV^{2}]", 200, 1., 150.0, true, true},
      {"x", "x_{Bj}", 200, 1e-3, 0.20, true, true},
      {"y", "y", 200, 0.0, 1.0, false, true},
      {"Ee", "E_{e'} [GeV]", 200, 0.1, 20.0, false, true},
      {"SumEPz", "#sum (E - p_{z}) [GeV]", 200, 0.1, 80.0, false, true},
      {"t", "|t| [GeV^{2}]", 200, 1e-4, 5.0, true, false},
      {"xL", "x_{L}", 200, 0.60, 1.50, true, false},
      {"xpom", "x_{pom}", 200, 1e-3, 0.40, true, false},
      {"beta", "#beta", 200, 0.0, 1.0, false, false},
      {"pT", "p_{T} [GeV]", 200, 0.0, 1.0, false, false},
      {"eta", "#eta", 200, 4.5, 9.0, false, false},
      {"theta_mrad", "#theta_{p} [mrad]", 200, 0.0, 10.0, false, false},
      {"phi", "#phi_{p} [rad]", 200, -3.15, 3.15, false, false}
  };
  static constexpr int NV = 13;

  // ----------------------------------------------------------------------------
  // Allocate Histograms for 64 Combinations (RP and B0 taggers)
  // ----------------------------------------------------------------------------
  TH1D *h_RP[64][NV];
  TH1D *h_B0[64][NV];

  for (int c = 0; c < 64; ++c) {
    std::string dirName = GetCombinationName(c, use_B0);
    gSystem->mkdir((outdir + "/" + dirName).c_str(), kTRUE);
    if (c != 0) {
      gSystem->mkdir((outdir + "/" + dirName + "/overlaps").c_str(), kTRUE);
    }
    for (int iv = 0; iv < NV; ++iv) {
      const auto &v = VARS[iv];
      h_RP[c][iv] = MakeH("h_RP_" + dirName + "_" + v.name, v.axis, v.nb, v.lo, v.hi, v.logx);
      h_B0[c][iv] = use_B0 ? MakeH("h_B0_" + dirName + "_" + v.name, v.axis, v.nb, v.lo, v.hi, v.logx) : nullptr;
      h_RP[c][iv]->SetDirectory(nullptr);
      if (h_B0[c][iv]) h_B0[c][iv]->SetDirectory(nullptr);
    }
  }

  // Counters for cutflow tracking
  std::array<Long64_t, 64> nEvents_RP = {};
  std::array<Long64_t, 64> nEvents_B0 = {};

  Long64_t nStation1 = 0, nStation2 = 0, nStation12 = 0;
  Long64_t nQ2 = 0, nY = 0, nEe = 0, nEta = 0, nSumEPz = 0, nAllDIS = 0;
  Long64_t nRP_xL = 0, nRP_Theta = 0, nRP_t = 0, nRP_All = 0;
  Long64_t nB0_xL = 0, nB0_Theta = 0, nB0_t = 0, nB0_All = 0;
  Long64_t nFull_DIS_RP = 0, nFull_DIS_B0 = 0, nFull_DDIS = 0;

  Long64_t nSeq_Proton_xL = 0, nSeq_Proton_Theta = 0, nSeq_Proton_t = 0;
  Long64_t nSeq_DIS_Q2 = 0, nSeq_DIS_y = 0, nSeq_DIS_Ee = 0, nSeq_DIS_eta = 0, nSeq_DIS_SumEPz = 0;

  // ----------------------------------------------------------------------------
  // Event Processing Loop
  // ----------------------------------------------------------------------------
  std::cout << "Processing events...\n";
  while (reader.Next()) {
    const bool rpHit = *rPassRP;
    const bool b0Hit = use_B0 && (*rPassB0);
    const bool st1 = *rPassStation1;
    const bool st2 = *rPassStation2;

    const bool q2 = *rPassQ2;
    const bool yc = *rPassY;
    const bool ee = *rPassEe;
    const bool eta_c = *rPassEtaE;
    const bool sumepz_c = (*rSumEPz > cuts.sumEPz_min) && (*rSumEPz < cuts.sumEPz_max);
    const bool allDIS = q2 && yc && ee && eta_c && sumepz_c;

    const bool xl_rp = *rPassxLRP;
    const bool th_rp = *rPassThetaRP;
    const bool t_rp_c = *rPassTRP;
    const bool allRP = rpHit && xl_rp && th_rp && st1 && st2 && t_rp_c;

    const bool xl_b0 = use_B0 && (*rPassxLB0);
    const bool th_b0 = use_B0 && (*rPassThetaB0);
    const bool t_b0_c = use_B0 && (*rPassTB0);
    const bool allB0 = use_B0 && b0Hit && xl_b0 && th_b0 && t_b0_c;

    // Track individual efficiencies
    if (st1) nStation1++;
    if (st2) nStation2++;
    if (st1 && st2) nStation12++;

    if (q2) nQ2++;
    if (yc) nY++;
    if (ee) nEe++;
    if (eta_c) nEta++;
    if (sumepz_c) nSumEPz++;
    if (allDIS) nAllDIS++;

    if (rpHit && xl_rp) nRP_xL++;
    if (rpHit && th_rp) nRP_Theta++;
    if (rpHit && t_rp_c) nRP_t++;
    if (allRP) nRP_All++;

    if (use_B0) {
      if (b0Hit && xl_b0) nB0_xL++;
      if (b0Hit && th_b0) nB0_Theta++;
      if (b0Hit && t_b0_c) nB0_t++;
      if (allB0) nB0_All++;
      if (allDIS && allB0) nFull_DIS_B0++;
    }

    if (allDIS && allRP) nFull_DIS_RP++;
    if (allDIS && (allRP || (use_B0 && allB0))) nFull_DDIS++;

    // Sequential proton cuts
    const bool seq_xl = (rpHit && xl_rp) || (use_B0 && b0Hit && xl_b0);
    const bool seq_theta = (rpHit && xl_rp && th_rp) || (use_B0 && b0Hit && xl_b0 && th_b0);
    const bool seq_t = (rpHit && xl_rp && th_rp && st1 && st2 && t_rp_c) || (use_B0 && b0Hit && xl_b0 && th_b0 && t_b0_c);

    if (seq_xl) nSeq_Proton_xL++;
    if (seq_theta) nSeq_Proton_Theta++;
    if (seq_t) nSeq_Proton_t++;

    // Sequential DIS cuts (applied after all proton cuts)
    if (seq_t && q2) nSeq_DIS_Q2++;
    if (seq_t && q2 && yc) nSeq_DIS_y++;
    if (seq_t && q2 && yc && ee) nSeq_DIS_Ee++;
    if (seq_t && q2 && yc && ee && eta_c) nSeq_DIS_eta++;
    if (seq_t && q2 && yc && ee && eta_c && sumepz_c) nSeq_DIS_SumEPz++;

    // Priori condition: RP or B0 must be triggered
    if (!rpHit && (!use_B0 || !b0Hit)) continue;

    const bool xl = rpHit ? (xl_rp && t_rp_c) : (use_B0 ? (xl_b0 && t_b0_c) : false);
    const bool th = rpHit ? th_rp : (use_B0 ? th_b0 : false);

    float q2_val = *rQ2;
    float x_val = *rX;
    float y_val = *rY;
    float ee_val = *rEe;
    float sumepz_val = *rSumEPz;
    float t_val = rpHit ? (*rT_RP) : (use_B0 ? (*rT_B0) : BADVAL);
    float xl_val = rpHit ? (*rXL_RP) : (use_B0 ? (*rXL_B0) : BADVAL);
    float xp_val = rpHit ? (*rXp_RP) : (use_B0 ? (*rXp_B0) : BADVAL);
    float beta_val = rpHit ? (*rBeta_RP) : (use_B0 ? (*rBeta_B0) : BADVAL);
    float theta_val = rpHit ? (*rTheta_RP) : (use_B0 ? (*rTheta_B0) : BADVAL);
    float phi_val = rpHit ? (*rPhi_RP) : (use_B0 ? (*rPhi_B0) : BADVAL);

    float px = rpHit ? (*rPx_RP) : (use_B0 ? (*rPx_B0) : BADVAL);
    float py = rpHit ? (*rPy_RP) : (use_B0 ? (*rPy_B0) : BADVAL);
    float pz = rpHit ? (*rPz_RP) : (use_B0 ? (*rPz_B0) : BADVAL);
    float pt = 0.f, eta = 0.f;

    if (good(px) && good(py) && good(pz)) {
      pt = std::hypot(px, py);
      float p = std::hypot(pt, pz);
      eta = (p > pz) ? (0.5f * std::log((p + pz) / (p - pz))) : 999.f;
    } else {
      pt = BADVAL;
      eta = BADVAL;
    }

    const std::array<float, NV> vals = {
        q2_val, x_val, y_val, ee_val, sumepz_val, t_val, xl_val,
        xp_val, beta_val, pt, eta, theta_val, phi_val
    };

    // Fill all passing cut combinations
    for (int c = 0; c < 64; ++c) {
      if (PassCombination(c, q2, yc, ee, eta_c, xl, th)) {
        if (rpHit) nEvents_RP[c]++;
        else if (b0Hit && use_B0) nEvents_B0[c]++;

        for (int iv = 0; iv < NV; ++iv) {
          const auto &v = VARS[iv];
          float val = vals[iv];
          if (!good(val)) continue;

          if (v.isInclusive) {
            h_RP[c][iv]->Fill(val);
          } else {
            if (rpHit) h_RP[c][iv]->Fill(val);
            else if (b0Hit && use_B0 && h_B0[c][iv]) h_B0[c][iv]->Fill(val);
          }
        }
      }
    }
  }

  // ----------------------------------------------------------------------------
  // Cutflow Summary Tables Generator
  // ----------------------------------------------------------------------------
  Long64_t nTotalEvents = events->GetEntries();
  Long64_t nTriggerEvents = nEvents_RP[0] + (use_B0 ? nEvents_B0[0] : 0);
  Long64_t nRPEvents = nEvents_RP[0];
  Long64_t nB0Events = use_B0 ? nEvents_B0[0] : 0;

  auto pct = [nTotalEvents](Long64_t val) {
    return (nTotalEvents > 0) ? (100.0 * val / nTotalEvents) : 0.0;
  };

  Long64_t nRP_xL_tot = nRP_xL + (use_B0 ? nB0_xL : 0);
  Long64_t nRP_Theta_tot = nRP_Theta + (use_B0 ? nB0_Theta : 0);
  Long64_t nRP_t_tot = nRP_t + (use_B0 ? nB0_t : 0);
  Long64_t nProton_All = nRP_All + (use_B0 ? nB0_All : 0);

  auto printSummaryTables = [&](std::ostream &os) {
    os << "=====================================================================================================\n";
    os << "                                CATEGORIZED SUMMARY TABLES                                            \n";
    os << "=====================================================================================================\n\n";

    // 1. Acceptance and Trigger
    os << "### 1. Detector Acceptance & Tagger Trigger\n";
    os << std::left << std::setw(32) << "Category / Selection" << std::setw(35) << "Description"
       << std::right << std::setw(20) << "Surviving Events" << std::setw(15) << "Total Eff [%]" << std::setw(15) << "Rel Eff [%]\n";
    os << std::string(117, '-') << "\n";
    os << std::left << std::setw(32) << "Total Generated Events" << std::setw(35) << "Initial simulation sample"
       << std::right << std::setw(20) << nTotalEvents << std::setw(15) << std::fixed << std::setprecision(3) << 100.0 << std::setw(15) << 100.0 << "\n";

    if (use_B0) {
      os << std::left << std::setw(32) << "Tagger Trigger (RP || B0)" << std::setw(35) << "Events tagged in RP or B0"
         << std::right << std::setw(20) << nTriggerEvents << std::setw(15) << pct(nTriggerEvents) << std::setw(15) << pct(nTriggerEvents) << "\n";
      os << std::left << std::setw(32) << "Roman Pots (RP Tag)" << std::setw(35) << "Events with hit in RP"
         << std::right << std::setw(20) << nRPEvents << std::setw(15) << pct(nRPEvents) << std::setw(15) << (nTriggerEvents > 0 ? 100.0 * nRPEvents / nTriggerEvents : 0.0) << "\n";
      os << std::left << std::setw(32) << "B0 Tagger (B0 Tag)" << std::setw(35) << "Events with hit in B0"
         << std::right << std::setw(20) << nB0Events << std::setw(15) << pct(nB0Events) << std::setw(15) << (nTriggerEvents > 0 ? 100.0 * nB0Events / nTriggerEvents : 0.0) << "\n";
    } else {
      os << std::left << std::setw(32) << "Tagger Trigger (RP)" << std::setw(35) << "Events tagged in RP"
         << std::right << std::setw(20) << nRPEvents << std::setw(15) << pct(nRPEvents) << std::setw(15) << pct(nRPEvents) << "\n";
      os << std::left << std::setw(32) << "Roman Pots (RP Tag)" << std::setw(35) << "Events with hit in RP"
         << std::right << std::setw(20) << nRPEvents << std::setw(15) << pct(nRPEvents) << std::setw(15) << 100.0 << "\n";
    }
    os << std::left << std::setw(32) << "Station 1 RP" << std::setw(35) << "Hit in 32000 < z < 32700 mm"
       << std::right << std::setw(20) << nStation1 << std::setw(15) << pct(nStation1) << std::setw(15) << (nRPEvents > 0 ? 100.0 * nStation1 / nRPEvents : 0.0) << "\n";
    os << std::left << std::setw(32) << "Station 2 RP" << std::setw(35) << "Hit in 34200 < z < 34500 mm"
       << std::right << std::setw(20) << nStation2 << std::setw(15) << pct(nStation2) << std::setw(15) << (nRPEvents > 0 ? 100.0 * nStation2 / nRPEvents : 0.0) << "\n";
    os << std::left << std::setw(32) << "Station 1 & 2 Coincidence" << std::setw(35) << "Hits in both RP stations"
       << std::right << std::setw(20) << nStation12 << std::setw(15) << pct(nStation12) << std::setw(15) << (nRPEvents > 0 ? 100.0 * nStation12 / nRPEvents : 0.0) << "\n";

    // 2. Proton Cuts
    os << (use_B0 ? "\n### 2. Proton Tagging Cuts (Roman Pots & B0 Tagger)\n" : "\n### 2. Proton Tagging Cuts (Roman Pots)\n");
    os << std::left << std::setw(32) << "Proton Cut" << std::setw(35) << "Kinematic Condition"
       << std::right << std::setw(20) << "Surviving Events" << std::setw(15) << "Total Eff [%]" << std::setw(15) << "Rel Eff [%]\n";
    os << std::string(117, '-') << "\n";
    os << std::left << std::setw(32) << "xL Cut (single)" << std::setw(35) << cuts.getXLCutString(false)
       << std::right << std::setw(20) << nRP_xL_tot << std::setw(15) << pct(nRP_xL_tot) << std::setw(15) << (nTriggerEvents > 0 ? 100.0 * nRP_xL_tot / nTriggerEvents : 0.0) << "\n";
    os << std::left << std::setw(32) << "theta Cut (single)" << std::setw(35) << cuts.getThetaCutString(false)
       << std::right << std::setw(20) << nRP_Theta_tot << std::setw(15) << pct(nRP_Theta_tot) << std::setw(15) << (nTriggerEvents > 0 ? 100.0 * nRP_Theta_tot / nTriggerEvents : 0.0) << "\n";
    os << std::left << std::setw(32) << "t Cut (single)" << std::setw(35) << cuts.getTCutString(false)
       << std::right << std::setw(20) << nRP_t_tot << std::setw(15) << pct(nRP_t_tot) << std::setw(15) << (nTriggerEvents > 0 ? 100.0 * nRP_t_tot / nTriggerEvents : 0.0) << "\n";
    os << std::left << std::setw(32) << "All Proton Cuts (combined)" << std::setw(35) << "xL && theta && t"
       << std::right << std::setw(20) << nProton_All << std::setw(15) << pct(nProton_All) << std::setw(15) << (nTriggerEvents > 0 ? 100.0 * nProton_All / nTriggerEvents : 0.0) << "\n";
    os << "  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -\n";
    os << std::left << std::setw(32) << "Tagged Events (Base)" << std::setw(35) << (use_B0 ? "passRP || passB0" : "passRP")
       << std::right << std::setw(20) << nTriggerEvents << std::setw(15) << pct(nTriggerEvents) << std::setw(15) << 100.0 << "\n";
    os << std::left << std::setw(32) << "Tag + xL Cut" << std::setw(35) << ("Base && " + cuts.getXLCutString(false))
       << std::right << std::setw(20) << nSeq_Proton_xL << std::setw(15) << pct(nSeq_Proton_xL) << std::setw(15) << (nTriggerEvents > 0 ? 100.0 * nSeq_Proton_xL / nTriggerEvents : 0.0) << "\n";
    os << std::left << std::setw(32) << "Tag + xL + theta Cut" << std::setw(35) << "Base && xL && theta cuts"
       << std::right << std::setw(20) << nSeq_Proton_Theta << std::setw(15) << pct(nSeq_Proton_Theta) << std::setw(15) << (nSeq_Proton_xL > 0 ? 100.0 * nSeq_Proton_Theta / nSeq_Proton_xL : 0.0) << "\n";
    os << std::left << std::setw(32) << "Tag + xL + theta + t Cut" << std::setw(35) << "Base && xL && theta && t cuts"
       << std::right << std::setw(20) << nSeq_Proton_t << std::setw(15) << pct(nSeq_Proton_t) << std::setw(15) << (nSeq_Proton_Theta > 0 ? 100.0 * nSeq_Proton_t / nSeq_Proton_Theta : 0.0) << "\n";

    // 3. DIS Kinematics Cuts
    os << "\n### 3. DIS Kinematics Cuts / Scattered Electron\n";
    os << std::left << std::setw(32) << "DIS Cut" << std::setw(35) << "Condition"
       << std::right << std::setw(20) << "Surviving Events" << std::setw(15) << "Total Eff [%]" << std::setw(15) << "Rel Eff [%]\n";
    os << std::string(117, '-') << "\n";
    os << std::left << std::setw(32) << "Q2 Cut (single)" << std::setw(35) << ("Q2 > " + trimZeroes(cuts.Q2_min) + " GeV^2")
       << std::right << std::setw(20) << nQ2 << std::setw(15) << pct(nQ2) << std::setw(15) << pct(nQ2) << "\n";
    os << std::left << std::setw(32) << "y Cut (single)" << std::setw(35) << (trimZeroes(cuts.y_min) + " < y < " + trimZeroes(cuts.y_max))
       << std::right << std::setw(20) << nY << std::setw(15) << pct(nY) << std::setw(15) << pct(nY) << "\n";
    os << std::left << std::setw(32) << "Ee Cut (single)" << std::setw(35) << ("E_e' > " + trimZeroes(cuts.Ee_min) + " GeV")
       << std::right << std::setw(20) << nEe << std::setw(15) << pct(nEe) << std::setw(15) << pct(nEe) << "\n";
    os << std::left << std::setw(32) << "eta Cut (single)" << std::setw(35) << (trimZeroes(cuts.etaE_min) + " < eta_e' < " + trimZeroes(cuts.etaE_max))
       << std::right << std::setw(20) << nEta << std::setw(15) << pct(nEta) << std::setw(15) << pct(nEta) << "\n";
    os << std::left << std::setw(32) << "SumEPz Cut (single)" << std::setw(35) << (trimZeroes(cuts.sumEPz_min) + " < SumEPz < " + trimZeroes(cuts.sumEPz_max) + " GeV")
       << std::right << std::setw(20) << nSumEPz << std::setw(15) << pct(nSumEPz) << std::setw(15) << pct(nSumEPz) << "\n";
    os << std::left << std::setw(32) << "All DIS Cuts (combined)" << std::setw(35) << "Q2 && y && Ee && eta && SumEPz"
       << std::right << std::setw(20) << nAllDIS << std::setw(15) << pct(nAllDIS) << std::setw(15) << pct(nAllDIS) << "\n";
    os << "  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -\n";
    os << std::left << std::setw(32) << "Tag + Proton Cuts + Q2 Cut" << std::setw(35) << ("Proton Cuts && Q2 > " + trimZeroes(cuts.Q2_min))
       << std::right << std::setw(20) << nSeq_DIS_Q2 << std::setw(15) << pct(nSeq_DIS_Q2) << std::setw(15) << (nSeq_Proton_t > 0 ? 100.0 * nSeq_DIS_Q2 / nSeq_Proton_t : 0.0) << "\n";
    os << std::left << std::setw(32) << "Tag + Proton + Q2 + y Cut" << std::setw(35) << ("Prev && " + trimZeroes(cuts.y_min) + " < y < " + trimZeroes(cuts.y_max))
       << std::right << std::setw(20) << nSeq_DIS_y << std::setw(15) << pct(nSeq_DIS_y) << std::setw(15) << (nSeq_DIS_Q2 > 0 ? 100.0 * nSeq_DIS_y / nSeq_DIS_Q2 : 0.0) << "\n";
    os << std::left << std::setw(32) << "Tag + Proton + Q2+y + Ee Cut" << std::setw(35) << ("Prev && E_e' > " + trimZeroes(cuts.Ee_min) + " GeV")
       << std::right << std::setw(20) << nSeq_DIS_Ee << std::setw(15) << pct(nSeq_DIS_Ee) << std::setw(15) << (nSeq_DIS_y > 0 ? 100.0 * nSeq_DIS_Ee / nSeq_DIS_y : 0.0) << "\n";
    os << std::left << std::setw(32) << "Tag + Proton + Q2+y+Ee + eta Cut" << std::setw(35) << ("Prev && " + trimZeroes(cuts.etaE_min) + " < eta_e' < " + trimZeroes(cuts.etaE_max))
       << std::right << std::setw(20) << nSeq_DIS_eta << std::setw(15) << pct(nSeq_DIS_eta) << std::setw(15) << (nSeq_DIS_Ee > 0 ? 100.0 * nSeq_DIS_eta / nSeq_DIS_Ee : 0.0) << "\n";
    os << std::left << std::setw(32) << "Full DDIS Selection" << std::setw(35) << ("Prev && " + trimZeroes(cuts.sumEPz_min) + " < SumEPz < " + trimZeroes(cuts.sumEPz_max) + " GeV")
       << std::right << std::setw(20) << nSeq_DIS_SumEPz << std::setw(15) << pct(nSeq_DIS_SumEPz) << std::setw(15) << (nSeq_DIS_eta > 0 ? 100.0 * nSeq_DIS_SumEPz / nSeq_DIS_eta : 0.0) << "\n";
    os << "====================================================================================================================\n\n";

    // 4. Full 64 Combinations Matrix
    os << "=====================================================================================================\n";
    os << "                                64 COMBINATIONS MATRIX                                               \n";
    os << "=====================================================================================================\n";
    os << std::left << std::setw(35) << "Cut combination" << std::right
       << std::setw(22) << "Surviving Events" << std::setw(20) << "Efficiency [%]\n";
    os << "-----------------------------------------------------------------------------------------------------\n";
    os << std::left << std::setw(35) << "Total_Events (Generated)" << std::right
       << std::setw(22) << nTotalEvents << std::setw(20) << 100.0 << "\n";

    double effTrigTot = (nTotalEvents > 0) ? (100. * nTriggerEvents / nTotalEvents) : 0.;
    os << std::left << std::setw(35) << (use_B0 ? "trigger_RP_B0 (Taggers)" : "trigger_RP (Tagger)")
       << std::right << std::setw(22) << nTriggerEvents << std::setw(20) << effTrigTot << "\n";

    for (int c = 1; c < 64; ++c) {
      Long64_t total = nEvents_RP[c] + (use_B0 ? nEvents_B0[c] : 0);
      double effTot = (nTotalEvents > 0) ? (100. * total / nTotalEvents) : 0.;
      os << std::left << std::setw(35) << GetCombinationName(c, use_B0)
         << std::right << std::setw(22) << total << std::setw(20) << effTot << "\n";
    }
    os << "=====================================================================================================\n";
  };

  // Print summary to terminal
  printSummaryTables(std::cout);

  // Write summary to output text file
  std::ofstream txtTable(outdir + "/cutflow_summary.txt");
  if (txtTable.is_open()) {
    printSummaryTables(txtTable);
    txtTable.close();
  }

  // ----------------------------------------------------------------------------
  // Plotting: Draw and Save Histograms for all 64 Combinations
  // ----------------------------------------------------------------------------
  std::cout << "Drawing and saving plots...\n";
  TCanvas canvas("canvas", "", 1100, 1000);

  for (int c = 0; c < 64; ++c) {
    std::string dirName = GetCombinationName(c, use_B0);

    for (int iv = 0; iv < NV; ++iv) {
      const auto &v = VARS[iv];
      TH1D *hr = h_RP[c][iv];
      TH1D *hb = h_B0[c][iv];
      if (!hr) continue;

      canvas.Clear();
      applyPadMargins(canvas);
      canvas.SetLogy(true);
      canvas.SetLogx(v.logx);

      int nCuts = 0;
      if (c & 1) nCuts++;
      if (c & 2) nCuts++;
      if (c & 4) nCuts++;
      if (c & 8) nCuts++;
      if (c & 16) nCuts++;
      if (c & 32) nCuts++;

      double ymaxFactor = 15.0;
      if (nCuts == 2) ymaxFactor = 50.0;
      else if (nCuts == 3) ymaxFactor = 100.0;
      else if (nCuts >= 4) ymaxFactor = 200.0;

      if (v.isInclusive) {
        styleHistogram(hr, v.name);
        double maxVal = hr->GetMaximum();
        hr->SetMaximum(maxVal > 0 ? maxVal * ymaxFactor : 10.0);
        hr->SetMinimum(0.5);
        hr->Draw("HIST");
      } else {
        hr->SetLineWidth(3);
        hr->SetLineColor(kBlue + 1);
        hr->GetXaxis()->SetTitleOffset(1.4);
        hr->GetYaxis()->SetTitleOffset(1.4);

        if (use_B0 && hb) {
          hb->SetLineWidth(3);
          hb->SetLineColor(kRed + 1);
          hb->GetXaxis()->SetTitleOffset(1.4);
          hb->GetYaxis()->SetTitleOffset(1.4);

          double maxVal = std::max(hr->GetMaximum(), hb->GetMaximum());
          double limitsMax = maxVal > 0 ? maxVal * ymaxFactor : 10.0;

          if (hr->GetMaximum() >= hb->GetMaximum()) {
            hr->SetMaximum(limitsMax);
            hr->SetMinimum(0.5);
            hr->Draw("HIST");
            hb->Draw("HIST SAME");
          } else {
            hb->SetMaximum(limitsMax);
            hb->SetMinimum(0.5);
            hb->Draw("HIST");
            hr->Draw("HIST SAME");
          }

          TLegend leg(0.18, 0.78, 0.45, 0.88);
          leg.SetBorderSize(0);
          leg.SetFillStyle(0);
          leg.SetTextSize(0.030);
          leg.AddEntry(hr, "RP events", "l");
          leg.AddEntry(hb, "B0 events", "l");
          leg.Draw();
        } else {
          double maxVal = hr->GetMaximum();
          hr->SetMaximum(maxVal > 0 ? maxVal * ymaxFactor : 10.0);
          hr->SetMinimum(0.5);
          hr->Draw("HIST");

          TLegend leg(0.18, 0.82, 0.45, 0.88);
          leg.SetBorderSize(0);
          leg.SetFillStyle(0);
          leg.SetTextSize(0.030);
          leg.AddEntry(hr, "RP events", "l");
          leg.Draw();
        }
      }

      TLatex tex;
      tex.SetNDC();
      tex.SetTextSize(0.026);
      tex.SetTextColor(kBlack);

      double ypos = 0.82;
      tex.DrawLatex(0.68, ypos, Form("Events: %lld", nEvents_RP[c] + (use_B0 ? nEvents_B0[c] : 0)));

      auto cutsList = GetCombinationCutsList(c, cuts);
      for (const auto &cutStr : cutsList) {
        ypos -= 0.032;
        tex.DrawLatex(0.68, ypos, cutStr.c_str());
      }

      if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
        DrawEPICHeader(&canvas, logoPath, inputFile);
      }

      canvas.SaveAs((outdir + "/" + dirName + "/" + v.name + ".png").c_str());
    }

    // Generate normalized cut vs no-cut overlays
    if (c != 0) {
      auto cutsList = GetCombinationCutsList(c, cuts);
      for (int iv = 0; iv < NV; ++iv) {
        const auto &v = VARS[iv];
        if (v.isInclusive) {
          drawCutNoCutOverlay(h_RP[0][iv], h_RP[c][iv], outdir, dirName, v.name, "", v.logx, logoPath, inputFile, cutsList);
        } else {
          drawCutNoCutOverlay(h_RP[0][iv], h_RP[c][iv], outdir, dirName, v.name, "RP", v.logx, logoPath, inputFile, cutsList);
          if (use_B0 && h_B0[0][iv] && h_B0[c][iv]) {
            drawCutNoCutOverlay(h_B0[0][iv], h_B0[c][iv], outdir, dirName, v.name, "B0", v.logx, logoPath, inputFile, cutsList);
          }
        }
      }
    }
  }

  // ----------------------------------------------------------------------------
  // Resource Cleanup
  // ----------------------------------------------------------------------------
  for (int c = 0; c < 64; ++c) {
    for (int iv = 0; iv < NV; ++iv) {
      delete h_RP[c][iv];
      if (h_B0[c][iv]) delete h_B0[c][iv];
    }
  }
  fin->Close();
  delete fin;

  std::cout << "Done! All cutflow combination plots saved in: " << outdir << "/\n";
  return 0;
}

// Interactive ROOT execution wrapper
void Cutflow(const char *inFileName = "steered_10x100_DDIS.root", const char *outdir = "fig_Cutflow") {
  char *argv[3];
  std::string arg0 = "Cutflow";
  std::string arg1 = inFileName;
  std::string arg2 = outdir;
  argv[0] = const_cast<char *>(arg0.c_str());
  argv[1] = const_cast<char *>(arg1.c_str());
  argv[2] = const_cast<char *>(arg2.c_str());
  main(3, argv);
}