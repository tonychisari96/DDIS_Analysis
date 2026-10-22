// ==============================================================================
// Response.cpp
//
// Generates and plots 2D detector response (migration) matrices for kinematic
// observables (Q^2, x_Bj, y, W^2, x_pom, beta, |t|) prior to selection cuts.
// Produces row-normalized percentage matrices as well as luminosity-scaled
// matrices for unfolding and purity/stability studies.
//
// Compilation:
//   g++ -std=c++17 src/Response.cpp -Iinclude -o Response $(root-config --cflags --glibs)
//
// Usage:
//   ./Response skimmed_10x100_DDIS.root bin1D.yaml [output_dir]
// ==============================================================================

#include <TAxis.h>
#include <TCanvas.h>
#include <TColor.h>
#include <TError.h>
#include <TFile.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TROOT.h>
#include <TStyle.h>
#include <TTree.h>
#include <TTreeReader.h>
#include <TTreeReaderValue.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include "PlotHeader.hpp"

namespace fs = std::filesystem;

// ------------------------------------------------------------------------------
// Global Constants
// ------------------------------------------------------------------------------
static constexpr float BADVAL       = -999.f;
static constexpr double LUMI_INV_NB = 1.0e6; // 1 fb^-1 in nb^-1

// ------------------------------------------------------------------------------
// Statistics and Scaling Functions
// ------------------------------------------------------------------------------

[[maybe_unused]] static void PrintBinStats(const TH2D *h, const std::string &label) {
  double total = 0.0;
  double diagSum = 0.0;
  int nBins = std::min(h->GetNbinsX(), h->GetNbinsY());
  for (int ix = 1; ix <= h->GetNbinsX(); ++ix) {
    for (int iy = 1; iy <= h->GetNbinsY(); ++iy) {
      total += h->GetBinContent(ix, iy);
      if (ix == iy && ix <= nBins)
        diagSum += h->GetBinContent(ix, iy);
    }
  }
  std::cout << "  " << label << "  |  Total expected: " << std::fixed
            << std::setprecision(0) << total << "  |  Diagonal: " << diagSum
            << "  |  Diag fraction: " << std::setprecision(1)
            << (total > 0 ? 100.0 * diagSum / total : 0.0) << "%\n";
}

static void ApplyBinByBinScaling(TH2D *h2d, TH1D *h1_truth, double scaleFactor) {
  for (int ix = 1; ix <= h2d->GetNbinsX(); ++ix) {
    double nTruth = h1_truth->GetBinContent(ix);
    double nExpectedTruth = nTruth * scaleFactor;

    double nRecoAndTruth = 0.0;
    for (int iy = 1; iy <= h2d->GetNbinsY(); ++iy)
      nRecoAndTruth += h2d->GetBinContent(ix, iy);

    if (nRecoAndTruth <= 0.0) {
      for (int iy = 1; iy <= h2d->GetNbinsY(); ++iy) {
        h2d->SetBinContent(ix, iy, 0.0);
        h2d->SetBinError(ix, iy, 0.0);
      }
      continue;
    }

    double binWeight = nExpectedTruth / nRecoAndTruth;
    for (int iy = 1; iy <= h2d->GetNbinsY(); ++iy) {
      double currentVal = h2d->GetBinContent(ix, iy);
      double expectedVal = currentVal * binWeight;
      h2d->SetBinContent(ix, iy, expectedVal);
      h2d->SetBinError(ix, iy, std::sqrt(expectedVal));
    }
  }
}

// ------------------------------------------------------------------------------
// YAML and String Utility Functions
// ------------------------------------------------------------------------------

static std::string Trim(const std::string &s) {
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const auto e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

static bool StartsWith(const std::string &s, const std::string &p) {
  return s.rfind(p, 0) == 0;
}

static bool ReadBoolKeyFromYAML(const std::string &yamlPath, const std::string &key, bool defaultVal = true) {
  std::ifstream in(yamlPath);
  if (!in.is_open()) return defaultVal;
  std::string line;
  while (std::getline(in, line)) {
    std::string trimmed = Trim(line);
    if (StartsWith(trimmed, key + ":")) {
      std::string val = Trim(trimmed.substr(key.size() + 1));
      auto hashPos = val.find('#');
      if (hashPos != std::string::npos) val = Trim(val.substr(0, hashPos));
      if (val == "false" || val == "False" || val == "0" || val == "no" || val == "FALSE") return false;
      if (val == "true" || val == "True" || val == "1" || val == "yes" || val == "TRUE") return true;
    }
  }
  return defaultVal;
}

static std::vector<double> ParseInlineArray(const std::string &line) {
  std::vector<double> vals;
  const auto lb = line.find('[');
  const auto rb = line.find(']');
  if (lb == std::string::npos || rb == std::string::npos || rb <= lb) return vals;
  std::string body = line.substr(lb + 1, rb - lb - 1);
  std::stringstream ss(body);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    tok = Trim(tok);
    if (!tok.empty()) vals.push_back(std::stod(tok));
  }
  return vals;
}

static std::vector<double> ReadInlineArrayFromYAML(const std::string &yamlPath, const std::string &key) {
  std::ifstream in(yamlPath);
  if (!in) return {};
  std::string line;
  while (std::getline(in, line)) {
    const std::string t = Trim(line);
    if (StartsWith(t, key + ":")) {
      if (t.find('[') != std::string::npos && t.find(']') != std::string::npos)
        return ParseInlineArray(t);
      std::string combined = t;
      std::string nextLine;
      while (combined.find(']') == std::string::npos && std::getline(in, nextLine))
        combined += " " + Trim(nextLine);
      return ParseInlineArray(combined);
    }
  }
  return {};
}

static double ReadScalarFromYAML(const std::string &yamlPath, const std::string &key, double defaultVal = 4.22) {
  std::ifstream in(yamlPath);
  if (!in) return defaultVal;
  std::string line;
  while (std::getline(in, line)) {
    const std::string t = Trim(line);
    if (StartsWith(t, key + ":")) {
      std::string valStr = Trim(t.substr(key.length() + 1));
      if (!valStr.empty()) {
        try {
          return std::stod(valStr);
        } catch (...) {
        }
      }
    }
  }
  return defaultVal;
}

static bool ValidPositive(float x) { return std::isfinite(x) && x > 0.f; }
static bool is_good(float x) { return std::isfinite(x) && x != BADVAL; }
static bool is_good(double x) { return std::isfinite(x) && x != static_cast<double>(BADVAL); }

static double GetClamped(double val, const std::vector<double> &bins) {
  if (bins.empty()) return val;
  if (val < bins.front()) return bins.front() + 1e-9;
  if (val > bins.back()) return bins.back() - 1e-9;
  return val;
}

static bool InRange(double val, const std::vector<double> &bins) {
  return !bins.empty() && val >= bins.front() && val <= bins.back();
}

static std::vector<double> MergeBins(const std::vector<double> &a, const std::vector<double> &b) {
  std::vector<double> m = a;
  m.insert(m.end(), b.begin(), b.end());
  std::sort(m.begin(), m.end());
  m.erase(std::unique(m.begin(), m.end()), m.end());
  return m;
}

static std::vector<double> PadBins(std::vector<double> bins, double lo, double hi) {
  if (bins.front() > lo) bins.insert(bins.begin(), lo);
  if (bins.back() < hi) bins.push_back(hi);
  return bins;
}

// ------------------------------------------------------------------------------
// Histogram and Matrix Plotting Utilities
// ------------------------------------------------------------------------------

static TH2D *MakeResponse(const std::string &name, const std::string &title,
                          const std::vector<double> &xbins, const std::vector<double> &ybins) {
  auto *h = new TH2D(name.c_str(), title.c_str(), static_cast<int>(xbins.size()) - 1,
                     xbins.data(), static_cast<int>(ybins.size()) - 1, ybins.data());
  h->SetDirectory(nullptr);
  return h;
}

// Clone source matrix and row-normalize each bin to percentage
static TH2D *CloneRowNormPercent(const TH2D *src, const std::string &name) {
  auto *h = dynamic_cast<TH2D *>(src->Clone(name.c_str()));
  h->SetDirectory(nullptr);
  for (int ix = 1; ix <= h->GetNbinsX(); ++ix) {
    double rowSum = 0.0;
    for (int iy = 1; iy <= h->GetNbinsY(); ++iy)
      rowSum += h->GetBinContent(ix, iy);
    if (rowSum <= 0.0) {
      for (int iy = 1; iy <= h->GetNbinsY(); ++iy)
        h->SetBinContent(ix, iy, 0.0);
      continue;
    }
    for (int iy = 1; iy <= h->GetNbinsY(); ++iy)
      h->SetBinContent(ix, iy, 100.0 * h->GetBinContent(ix, iy) / rowSum);
  }
  h->GetZaxis()->SetTitle("Percentage (%)");
  return h;
}

static void SetRedGreenPalette() {
  const Int_t NRGBs = 10, NCont = 999;
  Double_t stops[10] = {0.00, 0.10, 0.20, 0.30, 0.40, 0.60, 0.72, 0.84, 0.92, 1.00};
  Double_t red[10]   = {0.65, 0.35, 0.10, 0.00, 1.00, 1.00, 1.00, 0.92, 0.72, 0.50};
  Double_t green[10] = {1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 0.82, 0.42, 0.12, 0.00};
  Double_t blue[10]  = {0.65, 0.35, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00};

  TColor::CreateGradientColorTable(NRGBs, stops, red, green, blue, NCont);
  gStyle->SetNumberContours(NCont);
}

static std::string GetPrecisionFormat(const std::string &hName) {
  if (hName.find("Q2") != std::string::npos) return "%.2f";
  if (hName.find("x_EM") != std::string::npos) return "%.4f";
  if (hName.find("y_EM") != std::string::npos || hName.find("y response") != std::string::npos) return "%.4f";
  if (hName.find("W2") != std::string::npos) return "%.1f";
  if (hName.find("xpom") != std::string::npos) return "%.3f";
  if (hName.find("beta") != std::string::npos) return "%.3f";
  if (hName.find("Responset") != std::string::npos || hName.find("t_") != std::string::npos) return "%.4f";
  return "%.3f";
}

static bool SaveMatrixPNG(TH2D *h, const std::string &pngPath,
                          const std::string &logoPath, const std::string &rootFile,
                          [[maybe_unused]] bool logx, [[maybe_unused]] bool logy,
                          bool logz) {
  std::error_code ec;
  fs::path outPath(pngPath);
  if (outPath.has_parent_path() && !outPath.parent_path().empty()) {
    fs::create_directories(outPath.parent_path(), ec);
    if (ec) {
      std::cerr << "ERROR: cannot create directory '" << outPath.parent_path()
                << "': " << ec.message() << "\n";
      return false;
    }
  }

  TCanvas c("c", "c", 1300, 1100);
  c.SetLeftMargin(0.18);
  c.SetRightMargin(0.15);
  c.SetBottomMargin(0.18);
  c.SetTopMargin(0.12);
  c.SetTicks(1, 1);

  if (logz) c.SetLogz();

  int nbinsX = h->GetNbinsX();
  int nbinsY = h->GetNbinsY();

  std::string xTitle = h->GetXaxis()->GetTitle();
  std::string yTitle = h->GetYaxis()->GetTitle();
  std::string zTitle = h->GetZaxis()->GetTitle();
  std::string title = std::string(h->GetTitle()) + ";" + xTitle + ";" + yTitle;

  TH2D *hUniform = new TH2D((std::string(h->GetName()) + "_uniform").c_str(), title.c_str(),
                            nbinsX, 0, nbinsX, nbinsY, 0, nbinsY);
  hUniform->SetDirectory(nullptr);

  for (int ix = 1; ix <= nbinsX; ++ix) {
    for (int iy = 1; iy <= nbinsY; ++iy) {
      hUniform->SetBinContent(ix, iy, h->GetBinContent(ix, iy));
      hUniform->SetBinError(ix, iy, h->GetBinError(ix, iy));
    }
  }

  std::string fmt = GetPrecisionFormat(h->GetName());
  std::string formatStr = "[" + fmt + ", " + fmt + "]";

  for (int ix = 1; ix <= nbinsX; ++ix) {
    double low = h->GetXaxis()->GetBinLowEdge(ix);
    double high = h->GetXaxis()->GetBinUpEdge(ix);
    std::string label = Form(formatStr.c_str(), low, high);
    hUniform->GetXaxis()->SetBinLabel(ix, label.c_str());
  }
  for (int iy = 1; iy <= nbinsY; ++iy) {
    double low = h->GetYaxis()->GetBinLowEdge(iy);
    double high = h->GetYaxis()->GetBinUpEdge(iy);
    std::string label = Form(formatStr.c_str(), low, high);
    hUniform->GetYaxis()->SetBinLabel(iy, label.c_str());
  }

  SetRedGreenPalette();
  gStyle->SetPaintTextFormat("4.1f");

  hUniform->SetStats(false);
  hUniform->SetMarkerSize(0.75);
  hUniform->SetMinimum(0.0);
  hUniform->SetMaximum(100.0);
  hUniform->GetXaxis()->CenterTitle();
  hUniform->GetYaxis()->CenterTitle();
  hUniform->GetZaxis()->CenterTitle();
  hUniform->GetXaxis()->SetTitleOffset(2.4);
  hUniform->GetYaxis()->SetTitleOffset(2.5);
  hUniform->GetZaxis()->SetTitleOffset(1.2);
  hUniform->GetZaxis()->SetTitle(zTitle.empty() ? "Percentage (%)" : zTitle.c_str());

  hUniform->GetXaxis()->SetLabelSize(0.022);
  hUniform->GetYaxis()->SetLabelSize(0.022);
  hUniform->GetXaxis()->LabelsOption("v");

  hUniform->Draw("COLZ TEXT");
  DrawEPICHeader(&c, logoPath, rootFile);
  c.Modified();
  c.Update();
  c.SaveAs(pngPath.c_str());

  delete hUniform;

  if (!fs::exists(outPath)) {
    std::cerr << "ERROR: file was not created: " << pngPath << "\n";
    return false;
  }
  return true;
}

// ------------------------------------------------------------------------------
// Main Function
// ------------------------------------------------------------------------------

int main(int argc, char *argv[]) {
  if (argc < 3 || argc > 4) {
    std::cerr << "Usage: " << argv[0] << " skimmed.root bins.yaml [output_dir]\n";
    return 1;
  }

  gROOT->SetBatch(kTRUE);
  gStyle->SetOptStat(0);
  gStyle->SetOptTitle(0);
  gErrorIgnoreLevel = kWarning;

  const std::string inputRoot = argv[1];
  const std::string yamlPath = argv[2];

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
  const std::string energyTag = extractEnergyTag(inputRoot);
  const std::string outDir = (argc == 4) ? argv[3] : (energyTag + "/ResponseMatrices/NoCuts");
  const std::string logoPath = "ePIC_logo.png";

  {
    std::error_code ec;
    fs::create_directories(outDir, ec);
    if (ec) {
      std::cerr << "ERROR: cannot create output directory '" << outDir
                << "': " << ec.message() << "\n";
      return 1;
    }
  }

  // Open input file
  std::unique_ptr<TFile> inFile(TFile::Open(inputRoot.c_str(), "READ"));
  if (!inFile || inFile->IsZombie()) {
    std::cerr << "ERROR: cannot open input file " << inputRoot << "\n";
    return 1;
  }
  auto *events = dynamic_cast<TTree *>(inFile->Get("Events"));
  if (!events) {
    std::cerr << "ERROR: TTree 'Events' not found in " << inputRoot << "\n";
    inFile->Close();
    return 1;
  }
  std::cout << "Entries in tree: " << events->GetEntries() << "\n";

  // Parse detector enablement flags
  bool use_B0 = ReadBoolKeyFromYAML(yamlPath, "use_B0", true) && !ReadBoolKeyFromYAML(yamlPath, "disable_B0", false);
  bool use_RP = ReadBoolKeyFromYAML(yamlPath, "use_RP", true) && !ReadBoolKeyFromYAML(yamlPath, "disable_RP", false);

  bool use_t_B0 = use_B0 && ReadBoolKeyFromYAML(yamlPath, "use_t_B0", true) &&
                  ReadBoolKeyFromYAML(yamlPath, "use_B0_t", true) &&
                  !ReadBoolKeyFromYAML(yamlPath, "disable_t_B0", false);
  bool use_xL_B0 = use_B0 && ReadBoolKeyFromYAML(yamlPath, "use_xL_B0", true) &&
                   ReadBoolKeyFromYAML(yamlPath, "use_B0_xL", true) &&
                   ReadBoolKeyFromYAML(yamlPath, "use_xl_b0", true) &&
                   !ReadBoolKeyFromYAML(yamlPath, "disable_xL_B0", false);
  bool use_beta_B0 = use_B0 && ReadBoolKeyFromYAML(yamlPath, "use_beta_B0", true) &&
                     ReadBoolKeyFromYAML(yamlPath, "use_B0_beta", true) &&
                     ReadBoolKeyFromYAML(yamlPath, "use_beta_b0", true) &&
                     !ReadBoolKeyFromYAML(yamlPath, "disable_beta_B0", false);

  bool branch_t_B0 = events->GetBranch("t_B0") && (events->GetEntries("t_B0 > -900") >= 100);
  bool branch_xL_B0 = events->GetBranch("xL_B0") && (events->GetEntries("xL_B0 > -900") >= 100);
  bool branch_beta_B0 = events->GetBranch("beta_B0") ? (events->GetEntries("beta_B0 > -900") >= 100) : branch_xL_B0;

  bool has_t_B0 = use_t_B0 && branch_t_B0;
  bool has_xpom_B0 = use_xL_B0 && branch_xL_B0;
  bool has_beta_B0 = use_beta_B0 && branch_beta_B0;
  bool has_B0 = has_t_B0 || has_xpom_B0 || has_beta_B0;
  bool has_RP = use_RP && events->GetBranch("t_RP") && (events->GetEntries("t_RP > -900") >= 100);

  std::cout << "has_RP flag: " << (has_RP ? "true" : "false") << "\n";
  std::cout << "has_B0 flag: " << (has_B0 ? "true" : "false")
            << " (t_B0: " << (has_t_B0 ? "true" : "false")
            << ", xpom_B0: " << (has_xpom_B0 ? "true" : "false")
            << ", beta_B0: " << (has_beta_B0 ? "true" : "false") << ")\n";

  // Clean up stale files for missing taggers
  {
    auto removeIfExists = [](const std::string &path) {
      std::error_code ec;
      if (fs::exists(path)) fs::remove(path, ec);
    };

    const std::vector<std::string> subdirs = {outDir, outDir + "/luminosity_scaled", outDir + "/lumiscaled"};

    for (const auto &sd : subdirs) {
      if (!has_RP) {
        removeIfExists(sd + "/Responsexpom_RP_rowNorm.png");
        removeIfExists(sd + "/Responsebeta_RP_rowNorm.png");
        removeIfExists(sd + "/Responset_RP_rowNorm.png");
      }
      if (!has_xpom_B0) {
        removeIfExists(sd + "/Responsexpom_B0_rowNorm.png");
        removeIfExists(sd + "/Responsexpom_best_rowNorm.png");
      }
      if (!has_beta_B0) {
        removeIfExists(sd + "/Responsebeta_B0_rowNorm.png");
        removeIfExists(sd + "/Responsebeta_best_rowNorm.png");
      }
      if (!has_t_B0) {
        removeIfExists(sd + "/Responset_B0_rowNorm.png");
        removeIfExists(sd + "/Responset_best_rowNorm.png");
      }
    }
  }

  // Read bin edges from YAML
  const auto q2Bins = ReadInlineArrayFromYAML(yamlPath, "Q2_bins");
  const auto yBins = ReadInlineArrayFromYAML(yamlPath, "y_bins");
  const auto xBins = ReadInlineArrayFromYAML(yamlPath, "xbj_bins");

  std::vector<double> trpBins;
  if (has_RP) {
    trpBins = ReadInlineArrayFromYAML(yamlPath, "trp_bins");
    if (trpBins.empty()) trpBins = ReadInlineArrayFromYAML(yamlPath, "t_bins");
  }

  std::vector<double> tb0Bins;
  if (has_t_B0) {
    tb0Bins = ReadInlineArrayFromYAML(yamlPath, "tb0_bins");
    if (tb0Bins.empty()) tb0Bins = ReadInlineArrayFromYAML(yamlPath, "t_bins");
  }

  auto xpomBins = ReadInlineArrayFromYAML(yamlPath, "xpom_bins");
  if (xpomBins.empty()) {
    const auto xl = ReadInlineArrayFromYAML(yamlPath, "xL_bins");
    for (auto val : xl) xpomBins.push_back(1.0 - val);
  }
  std::sort(xpomBins.begin(), xpomBins.end());

  auto xpomBins_RP = ReadInlineArrayFromYAML(yamlPath, "xpom_RP_bins");
  if (xpomBins_RP.empty() || !has_xpom_B0) xpomBins_RP = xpomBins;
  std::sort(xpomBins_RP.begin(), xpomBins_RP.end());

  auto xpomBins_B0 = ReadInlineArrayFromYAML(yamlPath, "xpom_B0_bins");
  if (xpomBins_B0.empty()) xpomBins_B0 = xpomBins;
  std::sort(xpomBins_B0.begin(), xpomBins_B0.end());

  auto betaBins = ReadInlineArrayFromYAML(yamlPath, "beta_bins");
  std::sort(betaBins.begin(), betaBins.end());

  auto betaBins_RP = ReadInlineArrayFromYAML(yamlPath, "beta_RP_bins");
  if (betaBins_RP.empty()) betaBins_RP = ReadInlineArrayFromYAML(yamlPath, "betarp_bins");
  if (betaBins_RP.empty() || !has_beta_B0) betaBins_RP = betaBins;
  std::sort(betaBins_RP.begin(), betaBins_RP.end());

  auto betaBins_B0 = ReadInlineArrayFromYAML(yamlPath, "beta_B0_bins");
  if (betaBins_B0.empty()) betaBins_B0 = ReadInlineArrayFromYAML(yamlPath, "betab0_bins");
  if (betaBins_B0.empty()) betaBins_B0 = betaBins;
  std::sort(betaBins_B0.begin(), betaBins_B0.end());

  const auto W2bins = ReadInlineArrayFromYAML(yamlPath, "W2_bins");

  if (q2Bins.size() < 2 || yBins.size() < 2 || xBins.size() < 2 ||
      betaBins_RP.size() < 2 || xpomBins_RP.size() < 2 ||
      (has_RP && trpBins.size() < 2) || (has_t_B0 && tb0Bins.size() < 2) ||
      (has_beta_B0 && betaBins_B0.size() < 2) ||
      (has_xpom_B0 && xpomBins_B0.size() < 2) || W2bins.size() < 2) {
    std::cerr << "ERROR: failed to parse YAML binning from " << yamlPath << "\n";
    inFile->Close();
    return 1;
  }

  const auto tCombinedBins = (has_RP && has_t_B0) ? MergeBins(trpBins, tb0Bins) : std::vector<double>{};
  const auto trpBinsPadded = has_RP ? PadBins(trpBins, 0.002, 1.0) : std::vector<double>{};
  const auto tb0BinsPadded = has_t_B0 ? PadBins(tb0Bins, 0.002, 1.0) : std::vector<double>{};

  // Configure tree reader
  TTreeReader reader(events);

  TTreeReaderValue<float> Q2_truth(reader, "Q2_truth");
  TTreeReaderValue<float> x_truth(reader, "x_truth");
  TTreeReaderValue<float> y_truth(reader, "y_truth");
  TTreeReaderValue<float> xL_truth(reader, "xL_truth");
  TTreeReaderValue<float> t_truth(reader, "t_truth");
  TTreeReaderValue<float> W2_truth(reader, "W2_truth");

  TTreeReaderValue<float> Q2_EM(reader, "Q2_EM");
  TTreeReaderValue<float> x_EM(reader, "x_EM");
  TTreeReaderValue<float> y_EM(reader, "y_EM");
  TTreeReaderValue<float> W2_DA(reader, "W2_DA");

  TTreeReaderValue<float> xL_RP(reader, "xL_RP");
  TTreeReaderValue<float> xL_B0(reader, "xL_B0");
  TTreeReaderValue<float> t_RP(reader, "t_RP");
  TTreeReaderValue<float> t_B0(reader, "t_B0");

  // Create 1D truth histograms for bin-by-bin scaling
  auto *hTruthQ2 = new TH1D("hTruthQ2", "Q2 truth",
                            static_cast<int>(q2Bins.size()) - 1, q2Bins.data());
  auto *hTruthx = new TH1D("hTruthx", "x truth",
                           static_cast<int>(xBins.size()) - 1, xBins.data());
  auto *hTruthy = new TH1D("hTruthy", "y truth",
                           static_cast<int>(yBins.size()) - 1, yBins.data());
  auto *hTruthW2 = new TH1D("hTruthW2", "W2 truth",
                            static_cast<int>(W2bins.size()) - 1, W2bins.data());
  auto *hTruthxpom = new TH1D("hTruthxpom", "xpom truth",
                              static_cast<int>(xpomBins_RP.size()) - 1, xpomBins_RP.data());
  auto *hTruthbeta = new TH1D("hTruthbeta", "beta truth",
                              static_cast<int>(betaBins_RP.size()) - 1, betaBins_RP.data());

  TH1D *hTrutht_RP = nullptr;
  if (has_RP) {
    hTrutht_RP = new TH1D("hTrutht_RP", "t truth RP",
                          static_cast<int>(trpBinsPadded.size()) - 1, trpBinsPadded.data());
    hTrutht_RP->SetDirectory(nullptr);
  }

  TH1D *hTrutht_B0 = nullptr;
  if (has_t_B0) {
    hTrutht_B0 = new TH1D("hTrutht_B0", "t truth B0",
                          static_cast<int>(tb0BinsPadded.size()) - 1, tb0BinsPadded.data());
    hTrutht_B0->SetDirectory(nullptr);
  }

  TH1D *hTrutht_best = nullptr;
  if (has_RP && has_t_B0) {
    hTrutht_best = new TH1D("hTrutht_best", "t truth best",
                            static_cast<int>(tCombinedBins.size()) - 1, tCombinedBins.data());
    hTrutht_best->SetDirectory(nullptr);
  }

  hTruthQ2->SetDirectory(nullptr);
  hTruthx->SetDirectory(nullptr);
  hTruthy->SetDirectory(nullptr);
  hTruthW2->SetDirectory(nullptr);
  hTruthxpom->SetDirectory(nullptr);
  hTruthbeta->SetDirectory(nullptr);

  // Create 2D response matrices
  auto *hResponseQ2_EM = MakeResponse("ResponseQ2_EM", "Q^{2} response EM;Q^{2}_{truth} [GeV^{2}];Q^{2}_{reco} [GeV^{2}]", q2Bins, q2Bins);
  auto *hResponsex_EM  = MakeResponse("Responsex_EM", "x response EM;x^{truth}_{Bj};x^{reco}_{Bj}", xBins, xBins);
  auto *hResponsey_EM  = MakeResponse("Responsey_EM", "y response EM;y^{truth};y^{reco}", yBins, yBins);
  auto *hResponseW2_DA = MakeResponse("ResponseW2_DA", "W2 response DA;W2^{truth};W2^{reco}", W2bins, W2bins);

  TH2D *hResponsexpom_RP = nullptr;
  TH2D *hResponsebeta_RP = nullptr;
  TH2D *hResponset_RP = nullptr;
  if (has_RP) {
    hResponsexpom_RP = MakeResponse("Responsexpom_RP", R"(x_{I\!P} response RP;x_{I\!P}^{truth};x_{I\!P}^{reco})", xpomBins_RP, xpomBins_RP);
    hResponsebeta_RP = MakeResponse("Responsebeta_RP", "#beta response RP;#beta_{truth};#beta_{reco}", betaBins_RP, betaBins_RP);
    hResponset_RP    = MakeResponse("Responset_RP", "t response RP;|t|_{truth} [GeV^{2}];|t|_{reco} [GeV^{2}]", trpBinsPadded, trpBinsPadded);
  }

  TH2D *hResponsexpom_B0 = nullptr;
  TH2D *hResponsebeta_B0 = nullptr;
  TH2D *hResponset_B0 = nullptr;
  if (has_xpom_B0) {
    hResponsexpom_B0 = MakeResponse("Responsexpom_B0", R"(x_{I\!P} response B0;x_{I\!P}^{truth};x_{I\!P}^{reco})", xpomBins_B0, xpomBins_B0);
  }
  if (has_beta_B0) {
    hResponsebeta_B0 = MakeResponse("Responsebeta_B0", "#beta response B0;#beta_{truth};#beta_{reco}", betaBins_B0, betaBins_B0);
  }
  if (has_t_B0) {
    hResponset_B0 = MakeResponse("Responset_B0", "t response B0;|t|_{truth} [GeV^{2}];|t|_{reco} [GeV^{2}]", tb0BinsPadded, tb0BinsPadded);
  }

  // ----------------------------------------------------------------------------
  // Fill Event Loop
  // ----------------------------------------------------------------------------
  while (reader.Next()) {
    const double xpom_truth = is_good(*xL_truth) ? (1.0 - *xL_truth) : BADVAL;
    const double beta_truth = (is_good(*xL_truth) && *xL_truth < 1.0 && ValidPositive(*x_truth))
                                  ? (*x_truth / (1.0 - *xL_truth))
                                  : BADVAL;

    // Fill 1D truth distributions
    if (is_good(*Q2_truth))   hTruthQ2->Fill(GetClamped(*Q2_truth, q2Bins));
    if (is_good(*x_truth))    hTruthx->Fill(GetClamped(*x_truth, xBins));
    if (is_good(*y_truth))    hTruthy->Fill(GetClamped(*y_truth, yBins));
    if (is_good(*W2_truth))   hTruthW2->Fill(GetClamped(*W2_truth, W2bins));
    if (is_good(xpom_truth))  hTruthxpom->Fill(GetClamped(xpom_truth, xpomBins_RP));
    if (is_good(beta_truth))  hTruthbeta->Fill(GetClamped(beta_truth, betaBins_RP));

    if (has_RP && is_good(*t_truth) && InRange(*t_truth, trpBins))
      hTrutht_RP->Fill(*t_truth);
    if (has_t_B0 && is_good(*t_truth) && InRange(*t_truth, tb0Bins))
      hTrutht_B0->Fill(*t_truth);
    if (has_RP && has_t_B0 && is_good(*t_truth) && InRange(*t_truth, tCombinedBins))
      hTrutht_best->Fill(*t_truth);

    // DIS response matrices
    if (is_good(*Q2_truth) && is_good(*Q2_EM))
      hResponseQ2_EM->Fill(GetClamped(*Q2_truth, q2Bins), GetClamped(*Q2_EM, q2Bins));
    if (is_good(*x_truth) && is_good(*x_EM))
      hResponsex_EM->Fill(GetClamped(*x_truth, xBins), GetClamped(*x_EM, xBins));
    if (is_good(*y_truth) && is_good(*y_EM))
      hResponsey_EM->Fill(GetClamped(*y_truth, yBins), GetClamped(*y_EM, yBins));
    if (is_good(*W2_truth) && is_good(*W2_DA))
      hResponseW2_DA->Fill(GetClamped(*W2_truth, W2bins), GetClamped(*W2_DA, W2bins));

    // RP detector response
    if (has_RP) {
      const double xpom_rp = is_good(*xL_RP) ? (1.0 - *xL_RP) : BADVAL;
      if (is_good(xpom_truth) && is_good(xpom_rp))
        hResponsexpom_RP->Fill(GetClamped(xpom_truth, xpomBins_RP), GetClamped(xpom_rp, xpomBins_RP));

      const double beta_rp = (is_good(*xL_RP) && *xL_RP < 1.0 && ValidPositive(*x_EM))
                                 ? (*x_EM / (1.0 - *xL_RP))
                                 : BADVAL;
      if (is_good(beta_truth) && is_good(beta_rp))
        hResponsebeta_RP->Fill(GetClamped(beta_truth, betaBins_RP), GetClamped(beta_rp, betaBins_RP));

      if (is_good(*t_truth) && is_good(*t_RP) && InRange(*t_truth, trpBins) && InRange(*t_RP, trpBins))
        hResponset_RP->Fill(*t_truth, *t_RP);
    }

    // B0 detector response
    if (has_B0) {
      if (has_xpom_B0) {
        const double xpom_b0 = is_good(*xL_B0) ? (1.0 - *xL_B0) : BADVAL;
        if (is_good(xpom_truth) && is_good(xpom_b0))
          hResponsexpom_B0->Fill(GetClamped(xpom_truth, xpomBins_B0), GetClamped(xpom_b0, xpomBins_B0));
      }

      if (has_beta_B0) {
        const double beta_b0 = (is_good(*xL_B0) && *xL_B0 < 1.0 && ValidPositive(*x_EM))
                                   ? (*x_EM / (1.0 - *xL_B0))
                                   : BADVAL;
        if (is_good(beta_truth) && is_good(beta_b0))
          hResponsebeta_B0->Fill(GetClamped(beta_truth, betaBins_B0), GetClamped(beta_b0, betaBins_B0));
      }

      if (has_t_B0) {
        if (is_good(*t_truth) && is_good(*t_B0) && InRange(*t_truth, tb0Bins) && InRange(*t_B0, tb0Bins))
          hResponset_B0->Fill(*t_truth, *t_B0);
      }
    }
  }

  // Build combined "best" matrices (RP + B0)
  TH2D *hResponsexpom_best = nullptr;
  if (has_RP && has_xpom_B0) {
    hResponsexpom_best = dynamic_cast<TH2D *>(hResponsexpom_RP->Clone("Responsexpom_best"));
    hResponsexpom_best->SetTitle(R"(x_{I\!P} response best;x_{I\!P}^{truth};x_{I\!P}^{reco})");
    hResponsexpom_best->SetDirectory(nullptr);
    hResponsexpom_best->Add(hResponsexpom_B0);
  }

  TH2D *hResponsebeta_best = nullptr;
  if (has_RP && has_beta_B0) {
    hResponsebeta_best = dynamic_cast<TH2D *>(hResponsebeta_RP->Clone("Responsebeta_best"));
    hResponsebeta_best->SetTitle("#beta response best;#beta_{truth};#beta_{reco}");
    hResponsebeta_best->SetDirectory(nullptr);
    hResponsebeta_best->Add(hResponsebeta_B0);
  }

  TH2D *hResponset_best = nullptr;
  if (has_RP && has_t_B0) {
    hResponset_best = new TH2D("Responset_best", "t response best;|t|_{truth} [GeV^{2}];|t|_{reco} [GeV^{2}]",
                               static_cast<int>(tCombinedBins.size()) - 1, tCombinedBins.data(),
                               static_cast<int>(tCombinedBins.size()) - 1, tCombinedBins.data());
    hResponset_best->SetDirectory(nullptr);

    for (int ix = 1; ix <= hResponset_RP->GetNbinsX(); ++ix) {
      for (int iy = 1; iy <= hResponset_RP->GetNbinsY(); ++iy) {
        const double w = hResponset_RP->GetBinContent(ix, iy);
        if (w > 0.0)
          hResponset_best->Fill(hResponset_RP->GetXaxis()->GetBinCenter(ix),
                                hResponset_RP->GetYaxis()->GetBinCenter(iy), w);
      }
    }
    for (int ix = 1; ix <= hResponset_B0->GetNbinsX(); ++ix) {
      for (int iy = 1; iy <= hResponset_B0->GetNbinsY(); ++iy) {
        const double w = hResponset_B0->GetBinContent(ix, iy);
        if (w > 0.0)
          hResponset_best->Fill(hResponset_B0->GetXaxis()->GetBinCenter(ix),
                                hResponset_B0->GetYaxis()->GetBinCenter(iy), w);
      }
    }
  }

  // Collect matrices for plotting
  std::vector<TH2D *> toSave = {hResponseQ2_EM, hResponsex_EM, hResponsey_EM, hResponseW2_DA};
  if (has_RP) {
    toSave.push_back(hResponsexpom_RP);
    toSave.push_back(hResponsebeta_RP);
    toSave.push_back(hResponset_RP);
  }
  if (has_xpom_B0) toSave.push_back(hResponsexpom_B0);
  if (has_RP && has_xpom_B0) toSave.push_back(hResponsexpom_best);
  if (has_beta_B0) toSave.push_back(hResponsebeta_B0);
  if (has_RP && has_beta_B0) toSave.push_back(hResponsebeta_best);
  if (has_t_B0) toSave.push_back(hResponset_B0);
  if (has_RP && has_t_B0) toSave.push_back(hResponset_best);

  int nSaved = 0;
  for (auto *h : toSave) {
    const std::string name = h->GetName();
    const bool logx = name.find("Q2") != std::string::npos ||
                      name.find("x_EM") != std::string::npos ||
                      name.find("Responset") != std::string::npos ||
                      name.find("beta") != std::string::npos ||
                      name.find("W2_DA") != std::string::npos;
    const bool logy = logx;

    std::unique_ptr<TH2D> rowPct(CloneRowNormPercent(h, name + "_rowNorm"));
    if (SaveMatrixPNG(rowPct.get(), outDir + "/" + name + "_rowNorm.png",
                      logoPath, inputRoot, logx, logy, false))
      ++nSaved;
  }

  if (nSaved == 0) {
    std::cerr << "ERROR: no PNG files written in: " << outDir << "\n";
    return 2;
  }
  std::cout << "Saved " << nSaved << " row-normalized PNG response matrices in: " << outDir << "\n";

  // Load total cross section from YAML
  double sigma_nb = ReadScalarFromYAML(yamlPath, "sigma_total", 4.22);
  if (sigma_nb == 4.22) {
    sigma_nb = ReadScalarFromYAML(yamlPath, "sigma_tot", 4.22);
  }
  std::cout << "Loaded sigma_total = " << sigma_nb << " nb from " << yamlPath << "\n";
  const double n_expected = sigma_nb * LUMI_INV_NB;

  // Apply bin-by-bin scaling
  const double scaleFactor = n_expected / static_cast<double>(events->GetEntries());

  ApplyBinByBinScaling(hResponseQ2_EM, hTruthQ2, scaleFactor);
  ApplyBinByBinScaling(hResponsex_EM, hTruthx, scaleFactor);
  ApplyBinByBinScaling(hResponsey_EM, hTruthy, scaleFactor);
  ApplyBinByBinScaling(hResponseW2_DA, hTruthW2, scaleFactor);

  if (has_RP) {
    ApplyBinByBinScaling(hResponsexpom_RP, hTruthxpom, scaleFactor);
    ApplyBinByBinScaling(hResponsebeta_RP, hTruthbeta, scaleFactor);
    ApplyBinByBinScaling(hResponset_RP, hTrutht_RP, scaleFactor);
  }

  if (has_xpom_B0) {
    ApplyBinByBinScaling(hResponsexpom_B0, hTruthxpom, scaleFactor);
    if (has_RP) ApplyBinByBinScaling(hResponsexpom_best, hTruthxpom, scaleFactor);
  }

  if (has_beta_B0) {
    ApplyBinByBinScaling(hResponsebeta_B0, hTruthbeta, scaleFactor);
    if (has_RP) ApplyBinByBinScaling(hResponsebeta_best, hTruthbeta, scaleFactor);
  }

  if (has_t_B0) {
    ApplyBinByBinScaling(hResponset_B0, hTrutht_B0, scaleFactor);
    if (has_RP) ApplyBinByBinScaling(hResponset_best, hTrutht_best, scaleFactor);
  }

  // Save scaled PNGs in 'luminosity_scaled' subdirectory
  const std::string outDirScaled = outDir + "/luminosity_scaled";
  int nSavedScaled = 0;
  for (auto *h : toSave) {
    const std::string name = h->GetName();
    const bool logx = name.find("Q2") != std::string::npos ||
                      name.find("x_EM") != std::string::npos ||
                      name.find("Responset") != std::string::npos ||
                      name.find("beta") != std::string::npos ||
                      name.find("W2_DA") != std::string::npos;
    const bool logy = logx;

    std::unique_ptr<TH2D> rowPct(CloneRowNormPercent(h, name + "_rowNorm"));
    if (SaveMatrixPNG(rowPct.get(), outDirScaled + "/" + name + "_rowNorm.png",
                      logoPath, inputRoot, logx, logy, false))
      ++nSavedScaled;
  }
  std::cout << "Saved " << nSavedScaled
            << " scaled row-normalized PNG response matrices in: " << outDirScaled << "\n";

  // Cleanup
  for (auto *h : toSave) delete h;

  delete hTruthQ2;
  delete hTruthx;
  delete hTruthy;
  delete hTruthW2;
  delete hTruthxpom;
  delete hTruthbeta;
  if (hTrutht_RP) delete hTrutht_RP;
  if (hTrutht_B0) delete hTrutht_B0;
  if (hTrutht_best) delete hTrutht_best;

  inFile->Close();

  return 0;
}