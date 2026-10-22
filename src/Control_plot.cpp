// ==============================================================================
// Diffractive DIS Control Plots: Data vs. MC Comparison Framework
//
// Description:
//   Generates 1D kinematic control distributions comparing detector reconstructed
//   pseudo-data with pure Monte Carlo simulation. Includes inclusive DIS variables
//   (Q2, x_bj, y, W2, electron kinematics) and forward proton tagger observables
//   (t, x_L, x_pom, beta, proton momentum and angles) for Roman Pots (RP) and
//   the B0 spectrometer at the Electron-Ion Collider (EIC).
//
// Compilation:
//   g++ src/Control_plot.cpp -Iinclude -I$HOME/miniconda/include -L$HOME/miniconda/lib -lyaml-cpp -o Control_plot $(root-config --cflags --glibs)
//
// Usage:
//   ./Control_plot steered_file.root [config.yaml]
// ==============================================================================

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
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
#include "TLine.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TTree.h"

#include <yaml-cpp/yaml.h>
#include "PlotHeader.hpp"

// Sentinel value indicating unmeasured or invalid quantities
static constexpr float BADVAL = -999.f;

// Check if a float value is valid and finite
static inline bool good(float v) { return std::isfinite(v) && v > -900.f; }

// ------------------------------------------------------------------------------
// Style Configuration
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

// Generate logarithmically spaced bin edges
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
// YAML Parser Helpers (Fallback text-based parsing)
// ------------------------------------------------------------------------------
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
    if (!found) {
      if (line.find(key + ":") != std::string::npos) {
        found = true;
        accumulated += line.substr(line.find(key + ":") + key.length() + 1);
      }
    } else {
      accumulated += " " + line;
    }
    if (found && accumulated.find(']') != std::string::npos) break;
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
  }
  return bins;
}

// ------------------------------------------------------------------------------
// Control Variable Descriptor
// ------------------------------------------------------------------------------
struct ControlVar {
  std::string name;     // Variable name identifier
  std::string xLabel;   // ROOT LaTeX formatted axis label
  int nBins;            // Number of histogram bins
  double minVal;        // Minimum range
  double maxVal;        // Maximum range
  bool logX;            // Whether X-axis uses logarithmic scale
  bool logY;            // Whether Y-axis uses logarithmic scale
  std::string category; // "inclusive" or "forward"
};

// Calculate maximum histogram content under the legend box to prevent overlap
static double getMaxUnderLegend(TH1 *hMC, TH1 *hData, double legX1_ndc, double legX2_ndc, bool logX) {
  if (!hMC) return 0.0;
  const double leftMargin = 0.14;
  const double rightMargin = 0.06;
  double u1 = std::max(0.0, (legX1_ndc - leftMargin) / (1.0 - leftMargin - rightMargin));
  double u2 = std::min(1.0, (legX2_ndc - leftMargin) / (1.0 - leftMargin - rightMargin));

  double xmin = hMC->GetXaxis()->GetXmin();
  double xmax = hMC->GetXaxis()->GetXmax();
  double x_data1, x_data2;
  if (logX && xmin > 0.0 && xmax > 0.0) {
    x_data1 = std::pow(10.0, std::log10(xmin) + u1 * (std::log10(xmax) - std::log10(xmin)));
    x_data2 = std::pow(10.0, std::log10(xmin) + u2 * (std::log10(xmax) - std::log10(xmin)));
  } else {
    x_data1 = xmin + u1 * (xmax - xmin);
    x_data2 = xmin + u2 * (xmax - xmin);
  }

  int b1 = hMC->GetXaxis()->FindBin(x_data1);
  int b2 = hMC->GetXaxis()->FindBin(x_data2);
  b1 = std::max(1, b1 - 1);
  b2 = std::min(hMC->GetNbinsX(), b2 + 1);

  double maxU = 0.0;
  for (int b = b1; b <= b2; ++b) {
    double v = hMC->GetBinContent(b);
    if (hData) v = std::max(v, hData->GetBinContent(b));
    if (v > maxU) maxU = v;
  }
  return maxU;
}

// ------------------------------------------------------------------------------
// Standard Data vs. MC Overlay Plotter
// ------------------------------------------------------------------------------
static void drawControlPlot(TH1D *hMC, TH1D *hData, const ControlVar &var,
                            const std::string &outdir, const std::string &logoPath,
                            const std::string &rootFileName, double lumi_fb = 2.5) {
  if (!hMC || !hData) return;
  if (hMC->GetEntries() <= 0 && hData->GetEntries() <= 0) return;

  std::string saveName = outdir + "/" + var.name + "_mc_vs_data.png";

  TH1D *hMC_draw = (TH1D *)hMC->Clone((std::string(hMC->GetName()) + "_draw").c_str());
  TH1D *hData_draw = (TH1D *)hData->Clone((std::string(hData->GetName()) + "_draw").c_str());
  hMC_draw->SetDirectory(nullptr);
  hData_draw->SetDirectory(nullptr);

  TCanvas *c = new TCanvas(Form("c_%s", var.name.c_str()), "", 1200, 1100);
  c->SetTopMargin(0.12);
  c->SetRightMargin(0.06);
  c->SetLeftMargin(0.14);
  c->SetBottomMargin(0.13);

  if (var.logX) c->SetLogx(true);
  if (var.logY) c->SetLogy(true);

  // Formatting MC histogram (filled yellow area with black border)
  hMC_draw->SetStats(false);
  hMC_draw->SetTitle("");
  hMC_draw->GetXaxis()->SetTitle(var.xLabel.c_str());
  hMC_draw->GetYaxis()->SetTitle("Number of events");
  hMC_draw->GetXaxis()->SetTitleOffset(1.1);
  hMC_draw->GetYaxis()->SetTitleOffset(1.2);
  hMC_draw->GetXaxis()->SetTitleSize(0.045);
  hMC_draw->GetYaxis()->SetTitleSize(0.045);
  hMC_draw->GetXaxis()->SetLabelSize(0.038);
  hMC_draw->GetYaxis()->SetLabelSize(0.038);

  hMC_draw->SetLineWidth(2);
  hMC_draw->SetLineColor(kBlack);
  hMC_draw->SetFillColor(kYellow - 9);
  hMC_draw->SetFillStyle(1001);

  // Formatting Pseudo-data (red points with error bars)
  hData_draw->SetMarkerStyle(20);
  hData_draw->SetMarkerSize(1.4);
  hData_draw->SetMarkerColor(kRed + 1);
  hData_draw->SetLineColor(kRed + 1);
  hData_draw->SetLineWidth(2);

  // Determine peaks and dynamic range
  int nBins = hMC_draw->GetNbinsX();
  double max_val = 0.0;
  double min_pos = std::numeric_limits<double>::max();
  double maxLeft = 0.0;
  double maxRight = 0.0;

  for (int i = 1; i <= nBins; ++i) {
    double v = std::max(hMC_draw->GetBinContent(i), hData_draw->GetBinContent(i));
    if (v > max_val) max_val = v;
    if (v > 0 && v < min_pos) min_pos = v;
    if (i <= nBins * 0.45) {
      if (v > maxLeft) maxLeft = v;
    } else if (i >= nBins * 0.55) {
      if (v > maxRight) maxRight = v;
    }
  }

  // Position legend on side with lowest content
  double legX1 = 0.65, legX2 = 0.92;
  if (maxLeft < maxRight && var.name != "t") {
    legX1 = 0.18;
    legX2 = 0.45;
  }

  double maxUnder = getMaxUnderLegend(hMC_draw, hData_draw, legX1, legX2, var.logX);

  if (var.logY) {
    hMC_draw->SetMinimum(1.0);
    if (min_pos < std::numeric_limits<double>::max() && max_val > 0.0) {
      double log_peak = std::log10(std::max(max_val, 1.0));
      double log_under = (maxUnder > 1.0) ? std::log10(maxUnder) : 0.0;
      double req1 = log_peak / 0.85;
      double req2 = (log_under > 0.0) ? (log_under / 0.52) : 0.0;
      double req3 = log_peak + 1.5;
      double log_ymax = std::max({req1, req2, req3});
      hMC_draw->SetMaximum(std::pow(10.0, log_ymax));
    }
  } else {
    hMC_draw->SetMinimum(0.0);
    if (max_val > 0.0) {
      double req1 = max_val * 1.25;
      double req2 = maxUnder * 1.85;
      hMC_draw->SetMaximum(std::max(req1, req2));
    }
  }

  hMC_draw->Draw("hist");
  hData_draw->Draw("pe same");

  TLegend *leg = new TLegend(legX1, 0.70, legX2, 0.84);
  leg->SetBorderSize(1);
  leg->SetFillColor(kWhite);
  leg->SetFillStyle(1001);
  leg->SetTextSize(0.035);
  leg->AddEntry(hMC_draw, "MC Simulation", "f");
  leg->AddEntry(hData_draw, "Pseudo-data", "pe");
  leg->Draw();

  TLatex latex;
  latex.SetNDC();
  latex.SetTextSize(0.035);
  latex.SetTextAlign(11);
  latex.DrawLatex(legX1, 0.64, Form("#int L dt = %g fb^{-1}", lumi_fb));

  if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
    DrawEPICHeader(c, logoPath, rootFileName);
  }

  c->SaveAs(saveName.c_str());

  delete leg;
  delete c;
  delete hMC_draw;
  delete hData_draw;
}

// ------------------------------------------------------------------------------
// Combined Binned |t| Distribution Plotter (RP + B0 Subdetectors)
// ------------------------------------------------------------------------------
static void drawBinnedTControlPlot(TH1D *hMC_RP, TH1D *hData_RP, TH1D *hMC_B0, TH1D *hData_B0,
                                   const ControlVar &var, const std::string &outdir,
                                   const std::string &logoPath, const std::string &rootFileName,
                                   double lumi_fb = 2.5) {
  if (!hMC_RP || !hData_RP || !hMC_B0 || !hData_B0) return;

  std::string saveName = outdir + "/" + var.name + "_mc_vs_data.png";

  TH1D *hMC_RP_draw = (TH1D *)hMC_RP->Clone("hMC_RP_draw");
  TH1D *hData_RP_draw = (TH1D *)hData_RP->Clone("hData_RP_draw");
  TH1D *hMC_B0_draw = (TH1D *)hMC_B0->Clone("hMC_B0_draw");
  TH1D *hData_B0_draw = (TH1D *)hData_B0->Clone("hData_B0_draw");

  hMC_RP_draw->SetDirectory(nullptr);
  hData_RP_draw->SetDirectory(nullptr);
  hMC_B0_draw->SetDirectory(nullptr);
  hData_B0_draw->SetDirectory(nullptr);

  // Clear underflow and overflow bins to force ROOT to draw clean boundary lines
  hMC_RP_draw->SetBinContent(0, 0);
  hMC_RP_draw->SetBinError(0, 0);
  hMC_RP_draw->SetBinContent(hMC_RP_draw->GetNbinsX() + 1, 0);
  hMC_RP_draw->SetBinError(hMC_RP_draw->GetNbinsX() + 1, 0);

  hMC_B0_draw->SetBinContent(0, 0);
  hMC_B0_draw->SetBinError(0, 0);
  hMC_B0_draw->SetBinContent(hMC_B0_draw->GetNbinsX() + 1, 0);
  hMC_B0_draw->SetBinError(hMC_B0_draw->GetNbinsX() + 1, 0);

  TCanvas *c = new TCanvas("c_binned_t", "", 1200, 1100);
  c->SetTopMargin(0.12);
  c->SetRightMargin(0.06);
  c->SetLeftMargin(0.14);
  c->SetBottomMargin(0.13);

  if (var.logX) c->SetLogx(true);
  if (var.logY) c->SetLogy(true);

  // Style Roman Pots histograms
  hMC_RP_draw->SetStats(false);
  hMC_RP_draw->SetTitle("");
  hMC_RP_draw->GetXaxis()->SetTitle(var.xLabel.c_str());
  hMC_RP_draw->GetYaxis()->SetTitle("Number of events");
  hMC_RP_draw->GetXaxis()->SetTitleOffset(1.1);
  hMC_RP_draw->GetYaxis()->SetTitleOffset(1.2);
  hMC_RP_draw->GetXaxis()->SetTitleSize(0.045);
  hMC_RP_draw->GetYaxis()->SetTitleSize(0.045);
  hMC_RP_draw->GetXaxis()->SetLabelSize(0.038);
  hMC_RP_draw->GetYaxis()->SetLabelSize(0.038);

  hMC_RP_draw->SetLineWidth(2);
  hMC_RP_draw->SetLineColor(kBlack);
  hMC_RP_draw->SetFillColor(kYellow - 9);
  hMC_RP_draw->SetFillStyle(1001);

  hData_RP_draw->SetMarkerStyle(20);
  hData_RP_draw->SetMarkerSize(1.4);
  hData_RP_draw->SetMarkerColor(kRed + 1);
  hData_RP_draw->SetLineColor(kRed + 1);
  hData_RP_draw->SetLineWidth(2);

  // Style B0 Spectrometer histograms
  hMC_B0_draw->SetLineWidth(2);
  hMC_B0_draw->SetLineColor(kBlack);
  hMC_B0_draw->SetFillColor(kYellow - 9);
  hMC_B0_draw->SetFillStyle(1001);

  hData_B0_draw->SetMarkerStyle(20);
  hData_B0_draw->SetMarkerSize(1.4);
  hData_B0_draw->SetMarkerColor(kRed + 1);
  hData_B0_draw->SetLineColor(kRed + 1);
  hData_B0_draw->SetLineWidth(2);

  // Set ranges and limits based on both RP and B0
  double max_val = 0.0;
  for (int i = 1; i <= hMC_RP_draw->GetNbinsX(); ++i) {
    max_val = std::max({max_val, hMC_RP_draw->GetBinContent(i), hData_RP_draw->GetBinContent(i)});
  }
  for (int i = 1; i <= hMC_B0_draw->GetNbinsX(); ++i) {
    max_val = std::max({max_val, hMC_B0_draw->GetBinContent(i), hData_B0_draw->GetBinContent(i)});
  }

  double xmin = hMC_RP_draw->GetXaxis()->GetXmin();
  double xmax = hMC_B0_draw->GetXaxis()->GetXmax();

  double legX1 = 0.65, legX2 = 0.92;
  const double leftMargin = 0.14, rightMargin = 0.06;
  double u1 = std::max(0.0, (legX1 - leftMargin) / (1.0 - leftMargin - rightMargin));
  double u2 = std::min(1.0, (legX2 - leftMargin) / (1.0 - leftMargin - rightMargin));
  double x_data1 = std::pow(10.0, std::log10(xmin) + u1 * (std::log10(xmax) - std::log10(xmin)));
  double x_data2 = std::pow(10.0, std::log10(xmin) + u2 * (std::log10(xmax) - std::log10(xmin)));

  double maxUnder = 0.0;
  for (int i = 1; i <= hMC_RP_draw->GetNbinsX(); ++i) {
    double bc = hMC_RP_draw->GetXaxis()->GetBinCenter(i);
    if (bc >= x_data1 && bc <= x_data2) {
      maxUnder = std::max({maxUnder, hMC_RP_draw->GetBinContent(i), hData_RP_draw->GetBinContent(i)});
    }
  }
  for (int i = 1; i <= hMC_B0_draw->GetNbinsX(); ++i) {
    double bc = hMC_B0_draw->GetXaxis()->GetBinCenter(i);
    if (bc >= x_data1 && bc <= x_data2) {
      maxUnder = std::max({maxUnder, hMC_B0_draw->GetBinContent(i), hData_B0_draw->GetBinContent(i)});
    }
  }

  double ymax = 100.0;
  if (var.logY && max_val > 0.0) {
    double log_peak = std::log10(std::max(max_val, 1.0));
    double log_under = (maxUnder > 1.0) ? std::log10(maxUnder) : 0.0;
    double req1 = log_peak / 0.85;
    double req2 = (log_under > 0.0) ? (log_under / 0.52) : 0.0;
    double req3 = log_peak + 1.5;
    ymax = std::pow(10.0, std::max({req1, req2, req3}));
  } else if (max_val > 0.0) {
    ymax = std::max(max_val * 1.25, maxUnder * 1.85);
  }

  TH1 *frame = c->DrawFrame(xmin, 1.0, xmax, ymax);
  frame->GetXaxis()->SetTitle(var.xLabel.c_str());
  frame->GetYaxis()->SetTitle("Number of events");
  frame->GetXaxis()->SetTitleOffset(1.1);
  frame->GetYaxis()->SetTitleOffset(1.2);
  frame->GetXaxis()->SetTitleSize(0.045);
  frame->GetYaxis()->SetTitleSize(0.045);
  frame->GetXaxis()->SetLabelSize(0.038);
  frame->GetYaxis()->SetLabelSize(0.038);

  hMC_RP_draw->Draw("hist same");
  hData_RP_draw->Draw("pe same");
  hMC_B0_draw->Draw("hist same");
  hData_B0_draw->Draw("pe same");

  // Draw vertical boundary lines manually to work around ROOT log-scale painting bug
  double rp_xmax = hMC_RP_draw->GetXaxis()->GetXmax();
  double rp_y = hMC_RP_draw->GetBinContent(hMC_RP_draw->GetNbinsX());
  TLine *rp_right_line = new TLine(rp_xmax, 1.0, rp_xmax, rp_y);
  rp_right_line->SetLineColor(kBlack);
  rp_right_line->SetLineWidth(2);
  rp_right_line->Draw();

  double b0_xmax = hMC_B0_draw->GetXaxis()->GetXmax();
  double b0_y = hMC_B0_draw->GetBinContent(hMC_B0_draw->GetNbinsX());
  TLine *b0_right_line = new TLine(b0_xmax, 1.0, b0_xmax, b0_y);
  b0_right_line->SetLineColor(kBlack);
  b0_right_line->SetLineWidth(2);
  b0_right_line->Draw();

  TLegend *leg = new TLegend(legX1, 0.70, legX2, 0.84);
  leg->SetBorderSize(1);
  leg->SetFillColor(kWhite);
  leg->SetFillStyle(1001);
  leg->SetTextSize(0.035);
  leg->AddEntry(hMC_RP_draw, "MC Simulation", "f");
  leg->AddEntry(hData_RP_draw, "Pseudo-data", "pe");
  leg->Draw();

  TLatex latex;
  latex.SetNDC();
  latex.SetTextSize(0.035);
  latex.SetTextAlign(11);
  latex.DrawLatex(legX1, 0.64, Form("#int L dt = %g fb^{-1}", lumi_fb));

  if (gSystem->AccessPathName(logoPath.c_str()) == 0) {
    DrawEPICHeader(c, logoPath, rootFileName);
  }

  c->SaveAs(saveName.c_str());

  delete leg;
  delete rp_right_line;
  delete b0_right_line;
  delete c;
  delete hMC_RP_draw;
  delete hData_RP_draw;
  delete hMC_B0_draw;
  delete hData_B0_draw;
}

// ------------------------------------------------------------------------------
// Main Program
// ------------------------------------------------------------------------------
int main(int argc, char **argv) {
  std::string rootFileName = "steered_10x100_DDIS.root";
  if (argc > 1) rootFileName = argv[1];

  // Extract beam energy tag (NNxNNN) from filename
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
  const std::string energyTag = extractEnergyTag(rootFileName);

  // Discover configuration YAML file
  std::string yamlFileName = "bin1D.yaml";
  if (argc > 2) {
    yamlFileName = argv[2];
  } else {
    std::string baseEnergy = energyTag;
    size_t u = baseEnergy.find('_');
    if (u != std::string::npos) baseEnergy = baseEnergy.substr(0, u);
    std::vector<std::string> candidates = {
        "bin_" + energyTag + ".yaml",
        "bin_" + baseEnergy + ".yaml",
        "bin1D.yaml",
        "cuts.yaml"
    };
    for (const auto &c : candidates) {
      if (gSystem->AccessPathName(c.c_str()) == 0) {
        yamlFileName = c;
        break;
      }
    }
  }

  double Ee = 10.0, Ep = 100.0;
  if (!ExtractBeamEnergiesFromFilename(rootFileName, Ee, Ep)) {
    Ee = 10.0;
    Ep = 100.0;
  }

  // Kinematic cut defaults and luminosity configuration
  double sigma_total = 4.22;
  double L_target = 2.5e6; // in nb^-1 (default 2.5 fb^-1)
  bool use_B0 = true;

  double cut_Q2_min = 5.0, cut_Q2_max = 150.0;
  double cut_xbj_min = 1e-3, cut_xbj_max = 0.10;
  double cut_y_min = 0.01, cut_y_max = 0.95;
  double cut_W2_min = 40.0, cut_W2_max = std::max(4000.0, 1.1 * 4.0 * Ee * Ep);
  double cut_Ee_min = 0.5, cut_Ee_max = 15.0;
  double cut_etaE_min = -2.4, cut_etaE_max = 2.4;
  double cut_sumEPz_min = 15.0, cut_sumEPz_max = 22.0;
  double cut_xL_min = 0.8, cut_xL_max = 1.0;
  double cut_t_min = (energyTag.find("275") != std::string::npos) ? 0.002 : 0.04;
  double cut_t_max = (energyTag.find("275") != std::string::npos) ? 1.5 : 1.8;
  double cut_xpom_min = 0.001, cut_xpom_max = 0.20;
  double cut_beta_min = 0.008, cut_beta_max = 1.0;

  // Parse YAML settings
  try {
    YAML::Node root = YAML::LoadFile(yamlFileName);
    if (root["sigma_total"]) sigma_total = root["sigma_total"].as<double>();
    else if (root["sigma_tot"]) sigma_total = root["sigma_tot"].as<double>();
    else if (root["sigma"]) sigma_total = root["sigma"].as<double>();

    if (root["lumi"]) {
      double val = root["lumi"].as<double>();
      L_target = (val < 1e4) ? (val * 1e6) : val;
    } else if (root["L_target"]) {
      double val = root["L_target"].as<double>();
      L_target = (val < 1e4) ? (val * 1e6) : val;
    } else if (root["luminosity"]) {
      double val = root["luminosity"].as<double>();
      L_target = (val < 1e4) ? (val * 1e6) : val;
    }

    YAML::Node cNode = root["cuts"] ? root["cuts"] : root;
    if (cNode["use_B0"]) use_B0 = cNode["use_B0"].as<bool>();
    else if (cNode["enable_B0"]) use_B0 = cNode["enable_B0"].as<bool>();
    else if (cNode["disable_B0"]) use_B0 = !cNode["disable_B0"].as<bool>();
    else if (root["use_B0"]) use_B0 = root["use_B0"].as<bool>();
    else if (root["enable_B0"]) use_B0 = root["enable_B0"].as<bool>();
    else if (root["disable_B0"]) use_B0 = !root["disable_B0"].as<bool>();

    if (cNode["Q2_min"]) cut_Q2_min = cNode["Q2_min"].as<double>();
    if (cNode["y_min"]) cut_y_min = cNode["y_min"].as<double>();
    if (cNode["y_max"]) cut_y_max = cNode["y_max"].as<double>();
    if (cNode["Ee_min"]) cut_Ee_min = cNode["Ee_min"].as<double>();
    if (cNode["Ee_max"]) cut_Ee_max = cNode["Ee_max"].as<double>();
    if (cNode["etaE_min"]) cut_etaE_min = cNode["etaE_min"].as<double>();
    if (cNode["etaE_max"]) cut_etaE_max = cNode["etaE_max"].as<double>();
    if (cNode["sumEPz_min"]) cut_sumEPz_min = cNode["sumEPz_min"].as<double>();
    if (cNode["sumEPz_max"]) cut_sumEPz_max = cNode["sumEPz_max"].as<double>();
    if (cNode["xL_min"]) cut_xL_min = cNode["xL_min"].as<double>();
    if (cNode["xL_max"]) cut_xL_max = cNode["xL_max"].as<double>();

    if (cNode["t_RP_min"]) cut_t_min = cNode["t_RP_min"].as<double>();
    else if (cNode["t_min"]) cut_t_min = cNode["t_min"].as<double>();

    if (use_B0 && cNode["t_B0_max"]) cut_t_max = cNode["t_B0_max"].as<double>();
    else if (cNode["t_RP_max"]) cut_t_max = cNode["t_RP_max"].as<double>();
    else if (cNode["t_max"]) cut_t_max = cNode["t_max"].as<double>();

    if (root["t_plot_range"] && root["t_plot_range"].size() >= 2) {
      if (root["t_plot_range"][0].as<double>() > 0) cut_t_min = root["t_plot_range"][0].as<double>();
      if (root["t_plot_range"][1].as<double>() > 0) cut_t_max = root["t_plot_range"][1].as<double>();
    }

    if (cut_t_min <= 0.0) {
      cut_t_min = (energyTag.find("275") != std::string::npos) ? 0.002 : 0.04;
    }

    if (root["Q2_bins"] && root["Q2_bins"].size() > 0) {
      cut_Q2_max = root["Q2_bins"][root["Q2_bins"].size() - 1].as<double>();
    }
    if (root["xbj_bins"] && root["xbj_bins"].size() > 0) {
      cut_xbj_max = root["xbj_bins"][root["xbj_bins"].size() - 1].as<double>();
    }
    if (root["W2_bins"] && root["W2_bins"].size() > 0) {
      cut_W2_min = root["W2_bins"][0].as<double>();
      cut_W2_max = root["W2_bins"][root["W2_bins"].size() - 1].as<double>();
    }
    if (root["xpom_bins"] && root["xpom_bins"].size() > 0) {
      cut_xpom_max = root["xpom_bins"][root["xpom_bins"].size() - 1].as<double>();
    }
    if (root["beta_bins"] && root["beta_bins"].size() > 0) {
      cut_beta_min = root["beta_bins"][0].as<double>();
      cut_beta_max = root["beta_bins"][root["beta_bins"].size() - 1].as<double>();
    }
  } catch (...) {
    double s_val = parseYamlDouble(yamlFileName, "sigma_total", -1.0);
    if (s_val < 0.0) s_val = parseYamlDouble(yamlFileName, "sigma_tot", -1.0);
    if (s_val > 0.0) sigma_total = s_val;

    double l_val = parseYamlDouble(yamlFileName, "lumi", -1.0);
    if (l_val < 0.0) l_val = parseYamlDouble(yamlFileName, "L_target", -1.0);
    if (l_val < 0.0) l_val = parseYamlDouble(yamlFileName, "luminosity", -1.0);
    if (l_val > 0.0) L_target = (l_val < 1e4) ? (l_val * 1e6) : l_val;
  }

  const double lumi_fb = L_target / 1.0e6;
  std::cout << "Loaded sigma_total = " << sigma_total << " nb from " << yamlFileName << "\n";
  std::cout << "Loaded L_target = " << L_target << " nb^-1 (" << lumi_fb << " fb^-1) from " << yamlFileName << "\n";
  std::cout << "Control_plot B0 tagger status: " << (use_B0 ? "ENABLED" : "DISABLED") << "\n";

  gErrorIgnoreLevel = kError;
  const std::string logoPath = "ePIC_logo.png";
  const std::string outdir = energyTag + "/ControlPlot";

  setupStyle();
  gSystem->mkdir(outdir.c_str(), kTRUE);

  // Open input ROOT file
  TFile *fIn = TFile::Open(rootFileName.c_str(), "READ");
  if (!fIn || fIn->IsZombie()) {
    std::cerr << "ERROR: cannot open " << rootFileName << "\n";
    return 1;
  }

  TTree *tr = (TTree *)fIn->Get("events");
  if (!tr) tr = (TTree *)fIn->Get("Events");
  if (!tr) {
    std::cerr << "ERROR: TTree 'events' or 'Events' not found in " << rootFileName << "\n";
    fIn->Close();
    return 1;
  }
  std::cout << "Successfully opened " << rootFileName << " containing tree '" << tr->GetName()
            << "' with " << tr->GetEntries() << " entries.\n";

  // ----------------------------------------------------------------------------
  // TTree Branch Declarations and Binding
  // ----------------------------------------------------------------------------
  Float_t Q2, xbj, y, E_scatt_electron, SumEPz, eta_e;
  Float_t Q2_MC, xbj_MC, y_MC, SumEPz_MC, E_scatt_electron_MC;
  Float_t SumEPz_data;
  Float_t theta_reco_e_MC, px_reco_e_MC, py_reco_e_MC, pz_reco_e_MC, phi_reco_e_MC;
  Float_t theta_reco_e_data, px_reco_e_data, py_reco_e_data, pz_reco_e_data, phi_reco_e_data;
  Float_t t_RP_MC, t_B0_MC, xL_RP_MC, xL_B0_MC, xpom_RP_MC, xpom_B0_MC, beta_RP_MC, beta_B0_MC;
  Float_t t_RP_data, t_B0_data, xL_RP_data, xL_B0_data, xpom_RP_data, xpom_B0_data, beta_RP_data, beta_B0_data;
  Float_t pprime_rp_px_MC, pprime_rp_py_MC, pprime_rp_pz_MC, E_scatt_prot_rp_MC;
  Float_t pprime_rp_px_data, pprime_rp_py_data, pprime_rp_pz_data, E_scatt_prot_rp_data;
  Float_t pprime_b0_px_MC, pprime_b0_py_MC, pprime_b0_pz_MC, E_scatt_prot_b0_MC;
  Float_t pprime_b0_px_data, pprime_b0_py_data, pprime_b0_pz_data, E_scatt_prot_b0_data;
  Float_t theta_B0_mrad_MC, theta_RP_mrad_MC, theta_rp_p_MC, phi_rp_p_MC, theta_b0_p_MC, phi_b0_p_MC;
  Float_t theta_B0_mrad_data, theta_RP_mrad_data, theta_rp_p_data, phi_rp_p_data, theta_b0_p_data, phi_b0_p_data;
  Bool_t passRP = false, passB0 = false, passStation1 = false, passStation2 = false;
  Bool_t passCuts_RP = false, passCuts_B0 = false, passCuts_Station1 = false;
  Bool_t passCuts_Station2 = false, passDIS = false, passAllCuts = false;

  tr->SetBranchStatus("*", 0);

  auto Attach = [&](const char *name, void *addr) {
    if (tr->GetBranch(name)) {
      tr->SetBranchStatus(name, 1);
      tr->SetBranchAddress(name, addr);
    } else {
      std::cerr << "WARNING: branch '" << name << "' not found in tree\n";
    }
  };

  // Inclusive electron/DIS branches
  Attach("Q2", &Q2);
  Attach("xbj", &xbj);
  Attach("y", &y);
  Attach("E_scatt_electron", &E_scatt_electron);
  Attach("SumEPz", &SumEPz);
  Attach("eta_e", &eta_e);

  Attach("Q2_MC", &Q2_MC);
  Attach("xbj_MC", &xbj_MC);
  Attach("y_MC", &y_MC);
  Attach("SumEPz_MC", &SumEPz_MC);
  Attach("E_scatt_electron_MC", &E_scatt_electron_MC);

  Attach("SumEPz_data", &SumEPz_data);

  Attach("theta_reco_e_MC", &theta_reco_e_MC);
  Attach("px_reco_e_MC", &px_reco_e_MC);
  Attach("py_reco_e_MC", &py_reco_e_MC);
  Attach("pz_reco_e_MC", &pz_reco_e_MC);
  Attach("phi_reco_e_MC", &phi_reco_e_MC);

  Attach("theta_reco_e_data", &theta_reco_e_data);
  Attach("px_reco_e_data", &px_reco_e_data);
  Attach("py_reco_e_data", &py_reco_e_data);
  Attach("pz_reco_e_data", &pz_reco_e_data);
  Attach("phi_reco_e_data", &phi_reco_e_data);

  // Forward proton tagging branches
  Attach("t_RP_MC", &t_RP_MC);
  Attach("t_B0_MC", &t_B0_MC);
  Attach("xL_RP_MC", &xL_RP_MC);
  Attach("xL_B0_MC", &xL_B0_MC);
  Attach("xpom_RP_MC", &xpom_RP_MC);
  Attach("xpom_B0_MC", &xpom_B0_MC);
  Attach("beta_RP_MC", &beta_RP_MC);
  Attach("beta_B0_MC", &beta_B0_MC);

  Attach("t_RP_data", &t_RP_data);
  Attach("t_B0_data", &t_B0_data);
  Attach("xL_RP_data", &xL_RP_data);
  Attach("xL_B0_data", &xL_B0_data);
  Attach("xpom_RP_data", &xpom_RP_data);
  Attach("xpom_B0_data", &xpom_B0_data);
  Attach("beta_RP_data", &beta_RP_data);
  Attach("beta_B0_data", &beta_B0_data);

  Attach("pprime_rp_px_MC", &pprime_rp_px_MC);
  Attach("pprime_rp_py_MC", &pprime_rp_py_MC);
  Attach("pprime_rp_pz_MC", &pprime_rp_pz_MC);
  Attach("E_scatt_prot_rp_MC", &E_scatt_prot_rp_MC);

  Attach("pprime_rp_px_data", &pprime_rp_px_data);
  Attach("pprime_rp_py_data", &pprime_rp_py_data);
  Attach("pprime_rp_pz_data", &pprime_rp_pz_data);
  Attach("E_scatt_prot_rp_data", &E_scatt_prot_rp_data);

  Attach("pprime_b0_px_MC", &pprime_b0_px_MC);
  Attach("pprime_b0_py_MC", &pprime_b0_py_MC);
  Attach("pprime_b0_pz_MC", &pprime_b0_pz_MC);
  Attach("E_scatt_prot_b0_MC", &E_scatt_prot_b0_MC);

  Attach("pprime_b0_px_data", &pprime_b0_px_data);
  Attach("pprime_b0_py_data", &pprime_b0_py_data);
  Attach("pprime_b0_pz_data", &pprime_b0_pz_data);
  Attach("E_scatt_prot_b0_data", &E_scatt_prot_b0_data);

  Attach("theta_B0_mrad_MC", &theta_B0_mrad_MC);
  Attach("theta_RP_mrad_MC", &theta_RP_mrad_MC);
  Attach("theta_rp_p_MC", &theta_rp_p_MC);
  Attach("phi_rp_p_MC", &phi_rp_p_MC);
  Attach("theta_b0_p_MC", &theta_b0_p_MC);
  Attach("phi_b0_p_MC", &phi_b0_p_MC);

  Attach("theta_B0_mrad_data", &theta_B0_mrad_data);
  Attach("theta_RP_mrad_data", &theta_RP_mrad_data);
  Attach("theta_rp_p_data", &theta_rp_p_data);
  Attach("phi_rp_p_data", &phi_rp_p_data);
  Attach("theta_b0_p_data", &theta_b0_p_data);
  Attach("phi_b0_p_data", &phi_b0_p_data);

  // Selection decision flags
  Attach("passRP", &passRP);
  Attach("passB0", &passB0);
  Attach("passStation1", &passStation1);
  Attach("passStation2", &passStation2);
  Attach("passCuts_RP", &passCuts_RP);
  Attach("passCuts_B0", &passCuts_B0);
  Attach("passCuts_Station1", &passCuts_Station1);
  Attach("passCuts_Station2", &passCuts_Station2);
  Attach("passDIS", &passDIS);
  Attach("passAllCuts", &passAllCuts);

  const double pz_min = cut_xL_min * Ep;
  const double pz_max = cut_xL_max * Ep;
  const double cut_theta_p_max = use_B0 ? 20.0 : 5.0;

  // ----------------------------------------------------------------------------
  // Variable Registry Definition
  // ----------------------------------------------------------------------------
  std::vector<ControlVar> variables = {
      // Inclusive variables
      {"Q2", "Q^{2} [GeV^{2}]", 20, cut_Q2_min, cut_Q2_max, true, true, "inclusive"},
      {"xbj", "x_{Bj}", 20, cut_xbj_min, cut_xbj_max, true, true, "inclusive"},
      {"y", "y", 20, cut_y_min, cut_y_max, false, true, "inclusive"},
      {"W2", "W^{2} [GeV^{2}]", 20, cut_W2_min, cut_W2_max, true, true, "inclusive"},
      {"E_scatt_electron", "E'_{e} [GeV]", 20, cut_Ee_min, cut_Ee_max, false, false, "inclusive"},
      {"pt_reco_e", "p_{T, e} [GeV]", 20, 0.0, 2.5, false, true, "inclusive"},
      {"SumEPz", "#sum(E - p_{z}) [GeV]", 20, cut_sumEPz_min, cut_sumEPz_max, false, true, "inclusive"},
      {"eta_e", "#eta_{e}", 20, cut_etaE_min, cut_etaE_max, false, true, "inclusive"},
      {"theta_reco_e", "#theta_{e} [rad]", 20, 0.0, 3.15, false, true, "inclusive"},
      {"px_reco_e", "p_{x, e} [GeV]", 20, -2.5, 2.5, false, true, "inclusive"},
      {"py_reco_e", "p_{y, e} [GeV]", 20, -2.5, 2.5, false, true, "inclusive"},
      {"pz_reco_e", "p_{z, e} [GeV]", 20, -cut_Ee_max, 0.0, false, true, "inclusive"},
      {"phi_reco_e", "#phi_{e} [rad]", 20, -3.15, 3.15, false, false, "inclusive"},

      // Forward proton variables (RP and B0 combined)
      {"t", "|t| [GeV^{2}]", 20, cut_t_min, cut_t_max, true, true, "forward"},
      {"xL", "x_{L}", 20, cut_xL_min, cut_xL_max, false, true, "forward"},
      {"xpom", "x_{pom}", 20, cut_xpom_min, cut_xpom_max, false, true, "forward"},
      {"beta", "#beta", 20, cut_beta_min, cut_beta_max, true, true, "forward"},
      {"theta_mrad", "#theta [mrad]", 20, 0.0, cut_theta_p_max, false, true, "forward"},
      {"pprime_px", "p'_{x} [GeV]", 20, -1.0, 1.0, false, true, "forward"},
      {"pprime_py", "p'_{y} [GeV]", 20, -1.0, 1.0, false, true, "forward"},
      {"pprime_pz", "p'_{z} [GeV]", 20, pz_min, pz_max, false, true, "forward"},
      {"pprime_pt", "p'_{T} [GeV]", 20, 0.0, 1.0, false, true, "forward"},
      {"E_scatt_prot", "E'_{p} [GeV]", 20, pz_min, pz_max, false, true, "forward"},
      {"theta_p", "#theta_{p} [mrad]", 20, 0.0, cut_theta_p_max, false, true, "forward"},
      {"eta_p", "#eta_{p}", 20, 4.5, 9.0, false, true, "forward"},
      {"phi_p", "#phi_{p} [rad]", 20, -3.15, 3.15, false, false, "forward"}
  };

  // ----------------------------------------------------------------------------
  // Allocate Standard Histograms
  // ----------------------------------------------------------------------------
  std::map<std::string, TH1D *> histsMC;
  std::map<std::string, TH1D *> histsData;

  for (const auto &var : variables) {
    std::string hNameMC = "hMC_" + var.name;
    std::string hNameData = "hData_" + var.name;
    TH1D *hMC = nullptr, *hData = nullptr;

    if (var.logX) {
      auto bins = getLogBins(var.minVal, var.maxVal, var.nBins);
      hMC = new TH1D(hNameMC.c_str(), (";" + var.xLabel + ";Events").c_str(), var.nBins, bins.data());
      hData = new TH1D(hNameData.c_str(), (";" + var.xLabel + ";Events").c_str(), var.nBins, bins.data());
    } else {
      hMC = new TH1D(hNameMC.c_str(), (";" + var.xLabel + ";Events").c_str(), var.nBins, var.minVal, var.maxVal);
      hData = new TH1D(hNameData.c_str(), (";" + var.xLabel + ";Events").c_str(), var.nBins, var.minVal, var.maxVal);
    }
    hMC->SetDirectory(nullptr);
    hData->SetDirectory(nullptr);
    hMC->Sumw2();
    hData->Sumw2();

    histsMC[var.name] = hMC;
    histsData[var.name] = hData;
  }

  // ----------------------------------------------------------------------------
  // Allocate YAML-Binned Histograms
  // ----------------------------------------------------------------------------
  const std::string yamlFile = yamlFileName;
  std::map<std::string, TH1D *> binnedHistsMC;
  std::map<std::string, TH1D *> binnedHistsData;
  std::vector<ControlVar> binnedVariables;

  for (const auto &var : variables) {
    if (var.name == "t") {
      std::vector<double> edges_rp = parseYamlBins(yamlFile, "trp_bins");
      if (edges_rp.empty()) edges_rp = parseYamlBins(yamlFile, "t_bins");
      std::vector<double> edges_b0 = use_B0 ? parseYamlBins(yamlFile, "tb0_bins") : std::vector<double>{};

      if (!edges_rp.empty()) {
        std::cout << "Loaded " << edges_rp.size() - 1 << " RP bins for t from " << yamlFile << "\n";
        binnedHistsMC["t_RP"] = new TH1D("hMC_binned_t_RP", (";" + var.xLabel + ";Events").c_str(), edges_rp.size() - 1, edges_rp.data());
        binnedHistsData["t_RP"] = new TH1D("hData_binned_t_RP", (";" + var.xLabel + ";Events").c_str(), edges_rp.size() - 1, edges_rp.data());
        binnedHistsMC["t_RP"]->SetDirectory(nullptr);
        binnedHistsData["t_RP"]->SetDirectory(nullptr);
        binnedHistsMC["t_RP"]->Sumw2();
        binnedHistsData["t_RP"]->Sumw2();
      }
      if (!edges_b0.empty()) {
        std::cout << "Loaded " << edges_b0.size() - 1 << " B0 bins for t from " << yamlFile << "\n";
        binnedHistsMC["t_B0"] = new TH1D("hMC_binned_t_B0", (";" + var.xLabel + ";Events").c_str(), edges_b0.size() - 1, edges_b0.data());
        binnedHistsData["t_B0"] = new TH1D("hData_binned_t_B0", (";" + var.xLabel + ";Events").c_str(), edges_b0.size() - 1, edges_b0.data());
        binnedHistsMC["t_B0"]->SetDirectory(nullptr);
        binnedHistsData["t_B0"]->SetDirectory(nullptr);
        binnedHistsMC["t_B0"]->Sumw2();
        binnedHistsData["t_B0"]->Sumw2();
      }
      binnedVariables.push_back(var);
    } else {
      std::string key = var.name + "_bins";
      std::vector<double> edges = parseYamlBins(yamlFile, key);
      if (!edges.empty()) {
        std::cout << "Loaded " << edges.size() - 1 << " bins for " << var.name << " from " << yamlFile << "\n";
        binnedVariables.push_back(var);

        std::string hNameMC = "hMC_binned_" + var.name;
        std::string hNameData = "hData_binned_" + var.name;

        TH1D *hMC = new TH1D(hNameMC.c_str(), (";" + var.xLabel + ";Events").c_str(), edges.size() - 1, edges.data());
        TH1D *hData = new TH1D(hNameData.c_str(), (";" + var.xLabel + ";Events").c_str(), edges.size() - 1, edges.data());

        hMC->SetDirectory(nullptr);
        hData->SetDirectory(nullptr);
        hMC->Sumw2();
        hData->Sumw2();

        binnedHistsMC[var.name] = hMC;
        binnedHistsData[var.name] = hData;
      }
    }
  }

  // ----------------------------------------------------------------------------
  // Event Processing Loop
  // ----------------------------------------------------------------------------
  const Long64_t nEntries = tr->GetEntries();
  std::cout << "Looping over " << nEntries << " entries to fill control plots...\n";

  Long64_t nMC_total = 0;
  Long64_t nData_total = 0;

  for (Long64_t i = 0; i < nEntries; ++i) {
    tr->GetEntry(i);

    const bool passCuts_RP_coinc = passCuts_RP && passStation1 && passStation2;
    const bool isMC = (SumEPz_MC > -900.f);
    const bool isData = (SumEPz_data > -900.f);

    if (isMC) {
      ++nMC_total;

      // Fill inclusive DIS variables (full DDIS selection)
      if (passAllCuts) {
        if (good(Q2_MC)) {
          histsMC["Q2"]->Fill(Q2_MC);
          if (binnedHistsMC.count("Q2")) binnedHistsMC["Q2"]->Fill(Q2_MC);
        }
        if (good(xbj_MC)) {
          histsMC["xbj"]->Fill(xbj_MC);
          if (binnedHistsMC.count("xbj")) binnedHistsMC["xbj"]->Fill(xbj_MC);
        }
        if (good(y_MC)) {
          histsMC["y"]->Fill(y_MC);
          if (binnedHistsMC.count("y")) binnedHistsMC["y"]->Fill(y_MC);
        }
        if (good(Q2_MC) && xbj_MC > 0.0f) {
          double w2_mc = Q2_MC * (1.0f - xbj_MC) / xbj_MC;
          histsMC["W2"]->Fill(w2_mc);
          if (binnedHistsMC.count("W2")) binnedHistsMC["W2"]->Fill(w2_mc);
        }
        if (good(E_scatt_electron_MC)) histsMC["E_scatt_electron"]->Fill(E_scatt_electron_MC);
        if (good(SumEPz_MC)) histsMC["SumEPz"]->Fill(SumEPz_MC);

        if (good(theta_reco_e_MC) && theta_reco_e_MC > 0.0f) {
          float eta_val = -std::log(std::tan(theta_reco_e_MC / 2.0f));
          histsMC["eta_e"]->Fill(eta_val);
          histsMC["theta_reco_e"]->Fill(theta_reco_e_MC);
        } else if (good(eta_e)) {
          histsMC["eta_e"]->Fill(eta_e);
        }

        if (good(px_reco_e_MC)) histsMC["px_reco_e"]->Fill(px_reco_e_MC);
        if (good(py_reco_e_MC)) histsMC["py_reco_e"]->Fill(py_reco_e_MC);
        if (good(px_reco_e_MC) && good(py_reco_e_MC)) {
          histsMC["pt_reco_e"]->Fill(std::hypot(px_reco_e_MC, py_reco_e_MC));
        }
        if (good(pz_reco_e_MC)) histsMC["pz_reco_e"]->Fill(pz_reco_e_MC);
        if (good(phi_reco_e_MC)) histsMC["phi_reco_e"]->Fill(phi_reco_e_MC);
      }

      // Fill forward proton variables for Roman Pots (RP)
      if (passCuts_RP_coinc && !passCuts_B0) {
        if (good(t_RP_MC)) {
          histsMC["t"]->Fill(t_RP_MC);
          if (binnedHistsMC.count("t_RP") && t_RP_MC >= binnedHistsMC["t_RP"]->GetXaxis()->GetXmin() && t_RP_MC <= binnedHistsMC["t_RP"]->GetXaxis()->GetXmax()) {
            binnedHistsMC["t_RP"]->Fill(t_RP_MC);
          }
        }
        if (good(xL_RP_MC)) {
          histsMC["xL"]->Fill(xL_RP_MC);
          if (binnedHistsMC.count("xL")) binnedHistsMC["xL"]->Fill(xL_RP_MC);
        }
        if (good(xpom_RP_MC)) {
          histsMC["xpom"]->Fill(xpom_RP_MC);
          if (binnedHistsMC.count("xpom")) binnedHistsMC["xpom"]->Fill(xpom_RP_MC);
        }
        if (good(beta_RP_MC)) {
          histsMC["beta"]->Fill(beta_RP_MC);
          if (binnedHistsMC.count("beta")) binnedHistsMC["beta"]->Fill(beta_RP_MC);
        }
        if (good(theta_RP_mrad_MC)) histsMC["theta_mrad"]->Fill(theta_RP_mrad_MC);
        if (good(pprime_rp_px_MC)) histsMC["pprime_px"]->Fill(pprime_rp_px_MC);
        if (good(pprime_rp_py_MC)) histsMC["pprime_py"]->Fill(pprime_rp_py_MC);
        if (good(pprime_rp_px_MC) && good(pprime_rp_py_MC)) {
          float pt_p_val = std::hypot(pprime_rp_px_MC, pprime_rp_py_MC);
          histsMC["pprime_pt"]->Fill(pt_p_val);
          if (pt_p_val > 0.0f && good(pprime_rp_pz_MC) && pprime_rp_pz_MC > 0.0f) {
            histsMC["eta_p"]->Fill(std::asinh(pprime_rp_pz_MC / pt_p_val));
          }
        }
        if (good(pprime_rp_pz_MC)) histsMC["pprime_pz"]->Fill(pprime_rp_pz_MC);
        if (good(E_scatt_prot_rp_MC)) histsMC["E_scatt_prot"]->Fill(E_scatt_prot_rp_MC);
        if (good(theta_rp_p_MC)) histsMC["theta_p"]->Fill(theta_rp_p_MC * 1000.f);
        if (good(phi_rp_p_MC)) histsMC["phi_p"]->Fill(phi_rp_p_MC);

      // Fill forward proton variables for B0 spectrometer
      } else if (passCuts_B0 && !passCuts_RP_coinc) {
        if (good(t_B0_MC)) {
          histsMC["t"]->Fill(t_B0_MC);
          if (binnedHistsMC.count("t_B0") && t_B0_MC >= binnedHistsMC["t_B0"]->GetXaxis()->GetXmin() && t_B0_MC <= binnedHistsMC["t_B0"]->GetXaxis()->GetXmax()) {
            binnedHistsMC["t_B0"]->Fill(t_B0_MC);
          }
        }
        if (good(xL_B0_MC)) {
          histsMC["xL"]->Fill(xL_B0_MC);
          if (binnedHistsMC.count("xL")) binnedHistsMC["xL"]->Fill(xL_B0_MC);
        }
        if (good(xpom_B0_MC)) {
          histsMC["xpom"]->Fill(xpom_B0_MC);
          if (binnedHistsMC.count("xpom")) binnedHistsMC["xpom"]->Fill(xpom_B0_MC);
        }
        if (good(beta_B0_MC)) {
          histsMC["beta"]->Fill(beta_B0_MC);
          if (binnedHistsMC.count("beta")) binnedHistsMC["beta"]->Fill(beta_B0_MC);
        }
        if (good(theta_B0_mrad_MC)) histsMC["theta_mrad"]->Fill(theta_B0_mrad_MC);
        if (good(pprime_b0_px_MC)) histsMC["pprime_px"]->Fill(pprime_b0_px_MC);
        if (good(pprime_b0_py_MC)) histsMC["pprime_py"]->Fill(pprime_b0_py_MC);
        if (good(pprime_b0_px_MC) && good(pprime_b0_py_MC)) {
          float pt_p_val = std::hypot(pprime_b0_px_MC, pprime_b0_py_MC);
          histsMC["pprime_pt"]->Fill(pt_p_val);
          if (pt_p_val > 0.0f && good(pprime_b0_pz_MC) && pprime_b0_pz_MC > 0.0f) {
            histsMC["eta_p"]->Fill(std::asinh(pprime_b0_pz_MC / pt_p_val));
          }
        }
        if (good(pprime_b0_pz_MC)) histsMC["pprime_pz"]->Fill(pprime_b0_pz_MC);
        if (good(E_scatt_prot_b0_MC)) histsMC["E_scatt_prot"]->Fill(E_scatt_prot_b0_MC);
        if (good(theta_b0_p_MC)) histsMC["theta_p"]->Fill(theta_b0_p_MC * 1000.f);
        if (good(phi_b0_p_MC)) histsMC["phi_p"]->Fill(phi_b0_p_MC);
      }

    } else if (isData) {
      ++nData_total;

      // Fill inclusive DIS variables (full DDIS selection)
      if (passAllCuts) {
        if (good(Q2)) {
          histsData["Q2"]->Fill(Q2);
          if (binnedHistsData.count("Q2")) binnedHistsData["Q2"]->Fill(Q2);
        }
        if (good(xbj)) {
          histsData["xbj"]->Fill(xbj);
          if (binnedHistsData.count("xbj")) binnedHistsData["xbj"]->Fill(xbj);
        }
        if (good(y)) {
          histsData["y"]->Fill(y);
          if (binnedHistsData.count("y")) binnedHistsData["y"]->Fill(y);
        }
        if (good(Q2) && xbj > 0.0f) {
          double w2_data = Q2 * (1.0f - xbj) / xbj;
          histsData["W2"]->Fill(w2_data);
          if (binnedHistsData.count("W2")) binnedHistsData["W2"]->Fill(w2_data);
        }
        if (good(E_scatt_electron)) histsData["E_scatt_electron"]->Fill(E_scatt_electron);
        if (good(SumEPz_data)) histsData["SumEPz"]->Fill(SumEPz_data);

        if (good(theta_reco_e_data) && theta_reco_e_data > 0.0f) {
          float eta_val = -std::log(std::tan(theta_reco_e_data / 2.0f));
          histsData["eta_e"]->Fill(eta_val);
          histsData["theta_reco_e"]->Fill(theta_reco_e_data);
        } else if (good(eta_e)) {
          histsData["eta_e"]->Fill(eta_e);
        }

        if (good(px_reco_e_data)) histsData["px_reco_e"]->Fill(px_reco_e_data);
        if (good(py_reco_e_data)) histsData["py_reco_e"]->Fill(py_reco_e_data);
        if (good(px_reco_e_data) && good(py_reco_e_data)) {
          histsData["pt_reco_e"]->Fill(std::hypot(px_reco_e_data, py_reco_e_data));
        }
        if (good(pz_reco_e_data)) histsData["pz_reco_e"]->Fill(pz_reco_e_data);
        if (good(phi_reco_e_data)) histsData["phi_reco_e"]->Fill(phi_reco_e_data);
      }

      // Fill forward proton variables for Roman Pots (RP)
      if (passCuts_RP_coinc && !passCuts_B0) {
        if (good(t_RP_data)) {
          histsData["t"]->Fill(t_RP_data);
          if (binnedHistsData.count("t_RP") && t_RP_data >= binnedHistsData["t_RP"]->GetXaxis()->GetXmin() && t_RP_data <= binnedHistsData["t_RP"]->GetXaxis()->GetXmax()) {
            binnedHistsData["t_RP"]->Fill(t_RP_data);
          }
        }
        if (good(xL_RP_data)) {
          histsData["xL"]->Fill(xL_RP_data);
          if (binnedHistsData.count("xL")) binnedHistsData["xL"]->Fill(xL_RP_data);
        }
        if (good(xpom_RP_data)) {
          histsData["xpom"]->Fill(xpom_RP_data);
          if (binnedHistsData.count("xpom")) binnedHistsData["xpom"]->Fill(xpom_RP_data);
        }
        if (good(beta_RP_data)) {
          histsData["beta"]->Fill(beta_RP_data);
          if (binnedHistsData.count("beta")) binnedHistsData["beta"]->Fill(beta_RP_data);
        }
        if (good(theta_RP_mrad_data)) histsData["theta_mrad"]->Fill(theta_RP_mrad_data);
        if (good(pprime_rp_px_data)) histsData["pprime_px"]->Fill(pprime_rp_px_data);
        if (good(pprime_rp_py_data)) histsData["pprime_py"]->Fill(pprime_rp_py_data);
        if (good(pprime_rp_px_data) && good(pprime_rp_py_data)) {
          float pt_p_val = std::hypot(pprime_rp_px_data, pprime_rp_py_data);
          histsData["pprime_pt"]->Fill(pt_p_val);
          if (pt_p_val > 0.0f && good(pprime_rp_pz_data) && pprime_rp_pz_data > 0.0f) {
            histsData["eta_p"]->Fill(std::asinh(pprime_rp_pz_data / pt_p_val));
          }
        }
        if (good(pprime_rp_pz_data)) histsData["pprime_pz"]->Fill(pprime_rp_pz_data);
        if (good(E_scatt_prot_rp_data)) histsData["E_scatt_prot"]->Fill(E_scatt_prot_rp_data);
        if (good(theta_rp_p_data)) histsData["theta_p"]->Fill(theta_rp_p_data * 1000.f);
        if (good(phi_rp_p_data)) histsData["phi_p"]->Fill(phi_rp_p_data);

      // Fill forward proton variables for B0 spectrometer
      } else if (passCuts_B0 && !passCuts_RP_coinc) {
        if (good(t_B0_data)) {
          histsData["t"]->Fill(t_B0_data);
          if (binnedHistsData.count("t_B0") && t_B0_data >= binnedHistsData["t_B0"]->GetXaxis()->GetXmin() && t_B0_data <= binnedHistsData["t_B0"]->GetXaxis()->GetXmax()) {
            binnedHistsData["t_B0"]->Fill(t_B0_data);
          }
        }
        if (good(xL_B0_data)) {
          histsData["xL"]->Fill(xL_B0_data);
          if (binnedHistsData.count("xL")) binnedHistsData["xL"]->Fill(xL_B0_data);
        }
        if (good(xpom_B0_data)) {
          histsData["xpom"]->Fill(xpom_B0_data);
          if (binnedHistsData.count("xpom")) binnedHistsData["xpom"]->Fill(xpom_B0_data);
        }
        if (good(beta_B0_data)) {
          histsData["beta"]->Fill(beta_B0_data);
          if (binnedHistsData.count("beta")) binnedHistsData["beta"]->Fill(beta_B0_data);
        }
        if (good(theta_B0_mrad_data)) histsData["theta_mrad"]->Fill(theta_B0_mrad_data);
        if (good(pprime_b0_px_data)) histsData["pprime_px"]->Fill(pprime_b0_px_data);
        if (good(pprime_b0_py_data)) histsData["pprime_py"]->Fill(pprime_b0_py_data);
        if (good(pprime_b0_px_data) && good(pprime_b0_py_data)) {
          float pt_p_val = std::hypot(pprime_b0_px_data, pprime_b0_py_data);
          histsData["pprime_pt"]->Fill(pt_p_val);
          if (pt_p_val > 0.0f && good(pprime_b0_pz_data) && pprime_b0_pz_data > 0.0f) {
            histsData["eta_p"]->Fill(std::asinh(pprime_b0_pz_data / pt_p_val));
          }
        }
        if (good(pprime_b0_pz_data)) histsData["pprime_pz"]->Fill(pprime_b0_pz_data);
        if (good(E_scatt_prot_b0_data)) histsData["E_scatt_prot"]->Fill(E_scatt_prot_b0_data);
        if (good(theta_b0_p_data)) histsData["theta_p"]->Fill(theta_b0_p_data * 1000.f);
        if (good(phi_b0_p_data)) histsData["phi_p"]->Fill(phi_b0_p_data);
      }
    }
  }

  // ----------------------------------------------------------------------------
  // Luminosity Normalization
  // ----------------------------------------------------------------------------
  std::cout << "Done filling histograms. Scaling to " << lumi_fb << " fb^-1...\n";

  const double N_EXPECTED = sigma_total * L_target;
  const double scaleMC = N_EXPECTED / (nMC_total > 0 ? nMC_total : 1.0);
  const double scaleData = N_EXPECTED / (nData_total > 0 ? nData_total : 1.0);

  std::cout << "Scaling MC by " << scaleMC << " and Data by " << scaleData
            << " to match luminosity of " << lumi_fb << " fb^-1...\n";

  for (const auto &var : variables) {
    histsMC[var.name]->Scale(scaleMC);
    histsData[var.name]->Scale(scaleData);
  }

  for (const auto &var : binnedVariables) {
    if (var.name == "t") {
      if (binnedHistsMC.count("t_RP")) {
        binnedHistsMC["t_RP"]->Scale(scaleMC);
        binnedHistsData["t_RP"]->Scale(scaleData);
      }
      if (binnedHistsMC.count("t_B0")) {
        binnedHistsMC["t_B0"]->Scale(scaleMC);
        binnedHistsData["t_B0"]->Scale(scaleData);
      }
    } else {
      binnedHistsMC[var.name]->Scale(scaleMC);
      binnedHistsData[var.name]->Scale(scaleData);
    }
  }

  // ----------------------------------------------------------------------------
  // Generate Standard Overlay Plots
  // ----------------------------------------------------------------------------
  for (const auto &var : variables) {
    TH1D *hMC = histsMC[var.name];
    TH1D *hData = histsData[var.name];

    std::cout << "Plotting " << var.name
              << " (MC entries: " << hMC->GetEntries()
              << ", Data entries: " << hData->GetEntries() << ")\n";

    drawControlPlot(hMC, hData, var, outdir, logoPath, rootFileName, lumi_fb);
  }

  // ----------------------------------------------------------------------------
  // Generate Binned Overlay Plots
  // ----------------------------------------------------------------------------
  std::string binnedOutdir = outdir + "/binned";
  gSystem->mkdir(binnedOutdir.c_str(), kTRUE);

  for (const auto &var : binnedVariables) {
    if (var.name == "t") {
      TH1D *hMC_RP = binnedHistsMC.count("t_RP") ? binnedHistsMC["t_RP"] : nullptr;
      TH1D *hData_RP = binnedHistsData.count("t_RP") ? binnedHistsData["t_RP"] : nullptr;
      TH1D *hMC_B0 = binnedHistsMC.count("t_B0") ? binnedHistsMC["t_B0"] : nullptr;
      TH1D *hData_B0 = binnedHistsData.count("t_B0") ? binnedHistsData["t_B0"] : nullptr;

      if (hMC_RP && hData_RP && hMC_B0 && hData_B0 && use_B0) {
        std::cout << "Plotting binned t (RP MC entries: " << hMC_RP->GetEntries()
                  << ", B0 MC entries: " << hMC_B0->GetEntries() << ")\n";
        drawBinnedTControlPlot(hMC_RP, hData_RP, hMC_B0, hData_B0, var, binnedOutdir, logoPath, rootFileName, lumi_fb);
      } else if (hMC_RP && hData_RP) {
        std::cout << "Plotting binned t (RP MC entries: " << hMC_RP->GetEntries() << ")\n";
        drawControlPlot(hMC_RP, hData_RP, var, binnedOutdir, logoPath, rootFileName, lumi_fb);
      }
    } else {
      TH1D *hMC = binnedHistsMC.count(var.name) ? binnedHistsMC[var.name] : nullptr;
      TH1D *hData = binnedHistsData.count(var.name) ? binnedHistsData[var.name] : nullptr;

      if (hMC && hData) {
        std::cout << "Plotting binned " << var.name
                  << " (MC entries: " << hMC->GetEntries()
                  << ", Data entries: " << hData->GetEntries() << ")\n";
        drawControlPlot(hMC, hData, var, binnedOutdir, logoPath, rootFileName, lumi_fb);
      }
    }
  }

  // ----------------------------------------------------------------------------
  // Resource Cleanup
  // ----------------------------------------------------------------------------
  for (const auto &var : variables) {
    if (histsMC.count(var.name)) delete histsMC[var.name];
    if (histsData.count(var.name)) delete histsData[var.name];
  }

  for (const auto &var : binnedVariables) {
    if (var.name == "t") {
      if (binnedHistsMC.count("t_RP")) delete binnedHistsMC["t_RP"];
      if (binnedHistsData.count("t_RP")) delete binnedHistsData["t_RP"];
      if (binnedHistsMC.count("t_B0")) delete binnedHistsMC["t_B0"];
      if (binnedHistsData.count("t_B0")) delete binnedHistsData["t_B0"];
    } else {
      if (binnedHistsMC.count(var.name)) delete binnedHistsMC[var.name];
      if (binnedHistsData.count(var.name)) delete binnedHistsData[var.name];
    }
  }

  fIn->Close();
  std::cout << "All control plots generated successfully in " << outdir << "/\n";

  return 0;
}
