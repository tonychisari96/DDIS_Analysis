// ==============================================================================
// ScatProtPz.cpp
//
// Analysis of the scattered diffractive proton longitudinal momentum (p_z)
// reconstruction performance in the Far-Forward Roman Pots (RP). Includes
// sliced and global relative resolution measurements, empirical bias/resolution,
// and 2D spatial hit correlations (x vs p_z, y vs p_z, y vs x) across Roman Pots
// Station 1 and Station 2.
//
// Compilation:
//   g++ -std=c++17 src/ScatProtPz.cpp -Iinclude -I/opt/local/include \
//       -L/opt/local/lib -lyaml-cpp -o ScatProtPz $(root-config --cflags --glibs)
//
// Usage:
//   ./ScatProtPz skimmed.root config.yaml
// ==============================================================================

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "TCanvas.h"
#include "TFile.h"
#include "TH1.h"
#include "TH2.h"
#include "TLatex.h"
#include "TLegend.h"
#include "TLine.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TTree.h"
#include "TVirtualPad.h"

#include <yaml-cpp/yaml.h>

#include "PlotHeader.hpp"
#include "TaggedRes.hpp"

using namespace Tagged;

// ------------------------------------------------------------------------------
// Kinematic and Fit Constants
// ------------------------------------------------------------------------------
static constexpr int RELRES_FINEBINS                     = 600;
static constexpr int RELRES_SLICE_NBINS                  = 20;
static constexpr std::array<int, NTAGGERS> GLOBAL_REBIN_MINBINS = {450, 450};
static constexpr double REBIN_THRESHOLD_FRAC             = 0.01;
static constexpr double GLOBAL_REBIN_THRESHOLD_FRAC      = 0.05;
static constexpr bool PZ_LOG_SCALE                       = false;

// Fit limits: RP=[-0.02, 0.02] (relative resolution values)
static constexpr std::array<double, NTAGGERS> FIT_RANGE_LO        = {-0.02, -0.2};
static constexpr std::array<double, NTAGGERS> FIT_RANGE_HI        = {0.02, 0.2};
static constexpr std::array<double, NTAGGERS> GLOBAL_FIT_RANGE_LO = {-0.02, -0.2};
static constexpr std::array<double, NTAGGERS> GLOBAL_FIT_RANGE_HI = {0.02, 0.2};

// ------------------------------------------------------------------------------
// Configuration Loader
// ------------------------------------------------------------------------------

// Helper function to dynamically scale bin edges from x_L to p_z
static TagBinningConfig LoadConfigAndScale(const std::string &yamlFile, double pBeamGeV) {
  TagBinningConfig cfg;
  YAML::Node root = YAML::LoadFile(yamlFile);

  const std::string key = "xL_RP_bins";
  if (!root[key] || !root[key].IsSequence()) {
    throw std::runtime_error("Missing " + key + " in YAML");
  }
  for (auto n : root[key]) {
    double xl_val = n.as<double>();
    // Scale xL edge to pz edge: pz = xL * pBeamGeV
    cfg.edges[RP].push_back(xl_val * pBeamGeV);
  }
  if (cfg.edges[RP].size() < 2) {
    throw std::runtime_error(key + " must have at least 2 entries");
  }
  cfg.edges[B0] = cfg.edges[RP];

  // Default resolution ranges for pz
  cfg.res.min = -1.0;
  cfg.res.max = 1.0;
  cfg.res.nbins = 600;

  if (root["resolution_ranges"] && root["resolution_ranges"]["pz"]) {
    auto rr = root["resolution_ranges"]["pz"];
    if (rr["min"]) cfg.res.min = rr["min"].as<double>();
    if (rr["max"]) cfg.res.max = rr["max"].as<double>();
    if (rr["nbins"]) cfg.res.nbins = rr["nbins"].as<int>();
  }
  return cfg;
}

// ------------------------------------------------------------------------------
// Histogram Styling and Plotting Functions
// ------------------------------------------------------------------------------

static void StyleDensityHist(TH2 *h) {
  if (!h) return;
  h->SetStats(0);
  h->SetContour(120);
  if (std::string(h->GetZaxis()->GetTitle()).empty()) {
    h->GetZaxis()->SetTitle("Number of events");
  }
  if (h->InheritsFrom("TH2D")) {
    h->SetMinimum(1.0);
  }
  h->GetXaxis()->SetTitleSize(0.05);
  h->GetXaxis()->SetLabelSize(0.042);
  h->GetXaxis()->SetTitleOffset(1.10);
  h->GetYaxis()->SetTitleSize(0.05);
  h->GetYaxis()->SetLabelSize(0.042);
  h->GetYaxis()->SetTitleOffset(1.45);
  h->GetZaxis()->SetTitleSize(0.045);
  h->GetZaxis()->SetLabelSize(0.038);
  h->GetZaxis()->SetTitleOffset(1.15);
}

// Draw 2D correlation histogram
static void draw2DCorr(TH2 *h2, const std::string &outdir, const std::string &name,
                       const std::string &logo, const std::string &infile,
                       const std::string &hdrLabel, bool logz = true,
                       const std::string &cutLabel = "") {
  TCanvas c(("c_" + name).c_str(), "", 1100, 1000);
  gPad->SetRightMargin(0.18);
  gPad->SetLeftMargin(0.14);
  gPad->SetBottomMargin(0.12);
  gPad->SetTopMargin(0.12);
  gPad->SetLogz(logz);

  StyleDensityHist(h2);
  h2->Draw("COLZ");

  if (!cutLabel.empty()) {
    TLatex lat;
    lat.SetNDC();
    lat.SetTextFont(42);
    lat.SetTextSize(0.040);
    lat.SetTextAlign(11);

    size_t commaPos = cutLabel.find(", ");
    if (commaPos != std::string::npos) {
      std::string part1 = cutLabel.substr(0, commaPos);
      std::string part2 = cutLabel.substr(commaPos + 2);
      lat.DrawLatex(0.18, 0.82, part1.c_str());
      lat.DrawLatex(0.18, 0.76, part2.c_str());
    } else {
      lat.DrawLatex(0.18, 0.82, cutLabel.c_str());
    }
  }

  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + name + ".png").c_str());
}

// Draw 1D projection distribution
static void draw1DHist(TH1 *h1, const std::string &outdir, const std::string &name,
                       const std::string &logo, const std::string &infile,
                       const std::string &hdrLabel, bool logy = true) {
  TCanvas c(("c_" + name).c_str(), "", 1100, 1000);
  gPad->SetLeftMargin(0.14);
  gPad->SetRightMargin(0.06);
  gPad->SetBottomMargin(0.12);
  gPad->SetTopMargin(0.12);
  gPad->SetLogy(logy);

  h1->SetStats(0);
  h1->SetLineWidth(3);
  h1->SetMinimum(1.0);
  h1->SetLineColor(kAzure + 2);
  h1->GetXaxis()->SetTitleSize(0.05);
  h1->GetXaxis()->SetLabelSize(0.03);
  h1->GetXaxis()->SetLabelOffset(0.015);
  h1->GetXaxis()->SetTitleOffset(1.10);
  h1->GetYaxis()->SetTitleSize(0.05);
  h1->GetYaxis()->SetLabelSize(0.042);
  h1->GetYaxis()->SetTitleOffset(1.25);
  h1->GetYaxis()->SetTitle("Number of events");
  h1->Draw("HIST");

  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + name + ".png").c_str());
}

static void drawRecoRP(const TagPlots &p, const std::string &varName,
                       const std::string &axisLabel, double plotMin, double plotMax,
                       bool logScaleX, const std::string &outdir,
                       const std::string &logo = "", const std::string &infile = "",
                       const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_reco2").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();

  styleReco(p.hReco_fine[RP], RP);
  p.hReco_fine[RP]->GetXaxis()->SetTitle(axisLabel.c_str());
  p.hReco_fine[RP]->GetYaxis()->SetTitle("Number of events");
  p.hReco_fine[RP]->GetXaxis()->SetRangeUser(plotMin, plotMax);
  p.hReco_fine[RP]->GetXaxis()->SetTitleOffset(1.4);

  std::vector<TH1D *> hlist = {p.hReco_fine[RP]};
  clearOverflowBins(hlist);
  fixYmax(c, hlist);

  TLegend leg(0.60, 0.78, 0.93, 0.88);
  leg.SetTextSize(0.025);
  leg.AddEntry(p.hReco_fine[RP], "Reconstructed (RP)", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_reco.png").c_str());
}

static void drawTruthAndRecoRP(const TagPlots &p, const std::string &varName,
                              const std::string &axisLabel, double plotMin,
                              double plotMax, bool logScaleX, const std::string &outdir,
                              const std::string &logo = "", const std::string &infile = "",
                              const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_all").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();

  styleTruth(p.hTruth_fine);
  p.hTruth_fine->GetXaxis()->SetRangeUser(plotMin, plotMax);
  p.hTruth_fine->GetXaxis()->SetTitle(axisLabel.c_str());
  p.hTruth_fine->GetXaxis()->SetTitleOffset(1.4);

  styleReco(p.hReco_fine[RP], RP);
  p.hReco_fine[RP]->GetXaxis()->SetRangeUser(plotMin, plotMax);

  std::vector<TH1D *> hlist = {p.hTruth_fine, p.hReco_fine[RP]};
  clearOverflowBins(hlist);
  fixYmax(c, hlist);

  TLegend leg(0.60, 0.78, 0.93, 0.88);
  leg.SetTextSize(0.025);
  leg.AddEntry(p.hTruth_fine, "Truth", "l");
  leg.AddEntry(p.hReco_fine[RP], "Reconstructed (RP)", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_truth_and_reco.png").c_str());
}

static void drawRecoBinnedRP(const TagPlots &p, const std::string &varName,
                             const std::string &axisLabel, bool logScaleX,
                             double rangeMin, double rangeMax, const std::string &outdir,
                             const std::string &logo = "", const std::string &infile = "",
                             const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_reco2_yaml").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();

  TH1D frame(("frame_" + varName + "_reco_binned").c_str(),
             (";" + axisLabel + ";Number of events").c_str(), p.N_FINE,
             p.edges_fine.data());
  frame.GetXaxis()->SetRangeUser(rangeMin, rangeMax);
  frame.GetXaxis()->SetTitleOffset(1.4);

  styleReco(p.hReco_yaml[RP], RP);
  double ymax = p.hReco_yaml[RP]->GetMaximum();

  frame.SetMaximum(ymax * 10.0);
  frame.SetMinimum(1.0);
  frame.Draw("axis");

  int nb = p.hReco_yaml[RP]->GetNbinsX();
  double content = p.hReco_yaml[RP]->GetBinContent(nb);
  if (content > 1.0) {
    double edge = p.hReco_yaml[RP]->GetXaxis()->GetBinUpEdge(nb);
    TLine lastBinLine(edge, 1.0, edge, content);
    lastBinLine.SetLineColor(TCOLOR[RP]);
    lastBinLine.SetLineWidth(2);
    lastBinLine.DrawClone();
  }
  p.hReco_yaml[RP]->Draw("hist same");

  TLegend leg(0.60, 0.78, 0.93, 0.88);
  leg.SetTextSize(0.025);
  leg.AddEntry(p.hReco_yaml[RP], "Reconstructed (RP)", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_reco_binned.png").c_str());
}

static void drawTruthAndRecoBinnedRP(const TagPlots &p, const std::string &varName,
                                    const std::string &axisLabel, bool logScaleX,
                                    double rangeMin, double rangeMax,
                                    const std::string &outdir, const std::string &logo = "",
                                    const std::string &infile = "",
                                    const std::string &hdrLabel = "") {
  TCanvas c(("c" + varName + "_all_yaml").c_str(), "", 1100, 1000);
  applyPadMargins(c);
  if (logScaleX) c.SetLogx();
  c.SetLogy();

  TH1D frame(("frame_" + varName + "_all_binned").c_str(),
             (";" + axisLabel + ";Number of events").c_str(), p.N_FINE,
             p.edges_fine.data());
  frame.GetXaxis()->SetRangeUser(rangeMin, rangeMax);
  frame.GetXaxis()->SetTitleOffset(1.4);

  styleTruth(p.hTruth_yaml);
  double ymax = p.hTruth_yaml->GetMaximum();
  styleReco(p.hReco_yaml[RP], RP);
  if (p.hReco_yaml[RP]->GetMaximum() > ymax)
    ymax = p.hReco_yaml[RP]->GetMaximum();

  frame.SetMaximum(ymax * 15.0);
  frame.SetMinimum(1.0);
  frame.Draw("axis");

  int nb_truth = p.hTruth_yaml->GetNbinsX();
  double content_truth = p.hTruth_yaml->GetBinContent(nb_truth);
  if (content_truth > 1.0) {
    double edge = p.hTruth_yaml->GetXaxis()->GetBinUpEdge(nb_truth);
    TLine lastBinLine_truth(edge, 1.0, edge, content_truth);
    lastBinLine_truth.SetLineColor(kBlack);
    lastBinLine_truth.SetLineWidth(3);
    lastBinLine_truth.DrawClone();
  }
  p.hTruth_yaml->Draw("hist same");

  int nb = p.hReco_yaml[RP]->GetNbinsX();
  double content = p.hReco_yaml[RP]->GetBinContent(nb);
  if (content > 1.0) {
    double edge = p.hReco_yaml[RP]->GetXaxis()->GetBinUpEdge(nb);
    TLine lastBinLine_reco(edge, 1.0, edge, content);
    lastBinLine_reco.SetLineColor(TCOLOR[RP]);
    lastBinLine_reco.SetLineWidth(2);
    lastBinLine_reco.DrawClone();
  }
  p.hReco_yaml[RP]->Draw("hist same");

  TLegend leg(0.60, 0.78, 0.93, 0.88);
  leg.SetTextSize(0.023);
  leg.AddEntry(p.hTruth_yaml, "Truth", "l");
  leg.AddEntry(p.hReco_yaml[RP], "Reconstructed (RP)", "l");
  leg.Draw();
  DrawHeader(&c, logo, infile, hdrLabel);
  c.SaveAs((outdir + "/" + varName + "_truth_and_reco_binned.png").c_str());
}

// ------------------------------------------------------------------------------
// Station Hit Plot Data Structure
// ------------------------------------------------------------------------------

struct StationHitPlots {
  std::string name_suffix;
  std::string label;

  TH2D *h2_x_vs_pz_reco        = nullptr;
  TH2D *h2_y_vs_pz_reco        = nullptr;
  TH2D *h2_x_vs_pz_truth       = nullptr;
  TH2D *h2_y_vs_pz_truth       = nullptr;
  TH2D *h2_x_vs_pz_reco_pz_cut = nullptr;
  TH2D *h2_y_vs_pz_reco_pz_cut = nullptr;
  TH2D *h2_y_vs_x_reco         = nullptr;
  TH2D *h2_y_vs_x_truth        = nullptr;
  TH2D *h2_y_vs_x_reco_pz_cut  = nullptr;
  TH2D *h2_y_vs_x_truth_pz_cut = nullptr;
  TH1D *h1_hit_x               = nullptr;
  TH1D *h1_hit_y               = nullptr;
  TH1D *h1_hit_z               = nullptr;

  void DeleteHistograms() {
    delete h2_x_vs_pz_reco;
    delete h2_y_vs_pz_reco;
    delete h2_x_vs_pz_truth;
    delete h2_y_vs_pz_truth;
    delete h2_x_vs_pz_reco_pz_cut;
    delete h2_y_vs_pz_reco_pz_cut;
    delete h2_y_vs_x_reco;
    delete h2_y_vs_x_truth;
    delete h2_y_vs_x_reco_pz_cut;
    delete h2_y_vs_x_truth_pz_cut;
    delete h1_hit_x;
    delete h1_hit_y;
    delete h1_hit_z;
  }
};

// ------------------------------------------------------------------------------
// Main Function
// ------------------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " skimmed.root config.yaml\n";
    return 1;
  }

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
  const std::string outdir = energyTag + "/ScatProtPz";

  gSystem->mkdir(outdir.c_str(), kTRUE);
  setupStyle();

  // Set PhaseSpace style contours and palette
  gStyle->SetNumberContours(120);
  gStyle->SetPalette(kBlueRedYellow);

  // Get beam energies to scale bin edges and define ranges
  double eBeamGeV = 0.0, pBeamGeV = 0.0;
  if (!ExtractBeamEnergiesFromFilename(infile, eBeamGeV, pBeamGeV)) {
    eBeamGeV = 10.0;
    pBeamGeV = 100.0;
  }

  TagBinningConfig cfg;
  try {
    cfg = LoadConfigAndScale(yaml, pBeamGeV);
  } catch (const std::exception &e) {
    std::cerr << "YAML error: " << e.what() << "\n";
    return 1;
  }

  std::cout << "Tagger " << TNAME[RP]
            << " pz bins: " << static_cast<int>(cfg.edges[RP].size()) - 1 << " bins  ["
            << cfg.edges[RP].front() << ", " << cfg.edges[RP].back() << "] GeV\n";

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

  double pz_plot_min = 0.6 * pBeamGeV;
  double pz_plot_max = 1.2 * pBeamGeV;

  TagPlots p = MakeTagPlots(cfg, "pz", "p_{z}", pz_plot_min, pz_plot_max,
                            PZ_LOG_SCALE, RELRES_FINEBINS, false);

  // 2D correlation histograms (pz range is scaled with beam energy)
  double pz_corr_min = 0.6 * pBeamGeV;
  double pz_corr_max = 1.1 * pBeamGeV;

  auto initStationPlots = [&](const std::string &suf, const std::string &lbl,
                              double xMin, double xMax, double zMin, double zMax) {
    StationHitPlots sp;
    sp.name_suffix = suf;
    sp.label = lbl;

    sp.h2_x_vs_pz_reco = new TH2D(("h2_x_vs_pz_reco_" + suf).c_str(),
                                   ";p_{z, Reco} [GeV];RP Hit x [mm]",
                                   150, pz_corr_min, pz_corr_max, 150, xMin, xMax);
    sp.h2_y_vs_pz_reco = new TH2D(("h2_y_vs_pz_reco_" + suf).c_str(),
                                   ";p_{z, Reco} [GeV];RP Hit y [mm]",
                                   150, pz_corr_min, pz_corr_max, 150, -70.0, 70.0);
    sp.h2_x_vs_pz_truth = new TH2D(("h2_x_vs_pz_truth_" + suf).c_str(),
                                    ";p_{z, Truth} [GeV];RP Hit x [mm]",
                                    150, pz_corr_min, pz_corr_max, 150, xMin, xMax);
    sp.h2_y_vs_pz_truth = new TH2D(("h2_y_vs_pz_truth_" + suf).c_str(),
                                    ";p_{z, Truth} [GeV];RP Hit y [mm]",
                                    150, pz_corr_min, pz_corr_max, 150, -70.0, 70.0);

    sp.h2_x_vs_pz_reco_pz_cut = new TH2D(("h2_x_vs_pz_reco_pz_cut_" + suf).c_str(),
                                          ";p_{z, Reco} [GeV];RP Hit x [mm]",
                                          150, pz_corr_min, 104.0, 150, xMin, xMax);
    sp.h2_y_vs_pz_reco_pz_cut = new TH2D(("h2_y_vs_pz_reco_pz_cut_" + suf).c_str(),
                                          ";p_{z, Reco} [GeV];RP Hit y [mm]",
                                          150, pz_corr_min, 104.0, 150, -70.0, 70.0);

    sp.h2_y_vs_x_reco = new TH2D(("h2_y_vs_x_reco_" + suf).c_str(),
                                 ";RP Hit x [mm] (Reco);RP Hit y [mm] (Reco)",
                                 150, xMin, xMax, 150, -70.0, 70.0);
    sp.h2_y_vs_x_truth = new TH2D(("h2_y_vs_x_truth_" + suf).c_str(),
                                  ";RP Hit x [mm] (Truth);RP Hit y [mm] (Truth)",
                                  150, xMin, xMax, 150, -70.0, 70.0);
    sp.h2_y_vs_x_reco_pz_cut = new TH2D(("h2_y_vs_x_reco_pz_cut_" + suf).c_str(),
                                        ";RP Hit x [mm] (Reco);RP Hit y [mm] (Reco)",
                                        150, xMin, xMax, 150, -70.0, 70.0);
    sp.h2_y_vs_x_truth_pz_cut = new TH2D(("h2_y_vs_x_truth_pz_cut_" + suf).c_str(),
                                         ";RP Hit x [mm] (Truth);RP Hit y [mm] (Truth)",
                                         150, xMin, xMax, 150, -70.0, 70.0);

    sp.h1_hit_x = new TH1D(("h1_hit_x_" + suf).c_str(), ";RP Hit x [mm];Number of events", 150, xMin, xMax);
    sp.h1_hit_y = new TH1D(("h1_hit_y_" + suf).c_str(), ";RP Hit y [mm];Number of events", 150, -70.0, 70.0);
    sp.h1_hit_z = new TH1D(("h1_hit_z_" + suf).c_str(), ";RP Hit z [mm];Number of events", 150, zMin, zMax);

    return sp;
  };

  StationHitPlots st1 = initStationPlots("station1", "Station 1", -1300.0, -980.0, 32520.0, 32590.0);
  StationHitPlots st2 = initStationPlots("station2", "Station 2", -1400.0, -1050.0, 34210.0, 34290.0);

  TH1D *h1_hit_z_tot = new TH1D("h1_hit_z_tot", ";RP Hit z [mm];Number of events", 150, 32000.0, 34500.0);

  float pprime_truth_pz = BADVAL;
  float pprime_rp_pz = BADVAL;
  std::vector<float> *rp_hit_x_reco  = nullptr;
  std::vector<float> *rp_hit_y_reco  = nullptr;
  std::vector<float> *rp_hit_z_reco  = nullptr;
  std::vector<float> *rp_hit_x_truth = nullptr;
  std::vector<float> *rp_hit_y_truth = nullptr;
  std::vector<float> *rp_hit_z_truth = nullptr;

  tr->SetBranchAddress("pprime_truth_pz", &pprime_truth_pz);
  tr->SetBranchAddress("pprime_rp_pz", &pprime_rp_pz);
  if (tr->GetBranch("rp_hit_x_reco"))  tr->SetBranchAddress("rp_hit_x_reco", &rp_hit_x_reco);
  if (tr->GetBranch("rp_hit_y_reco"))  tr->SetBranchAddress("rp_hit_y_reco", &rp_hit_y_reco);
  if (tr->GetBranch("rp_hit_z_reco"))  tr->SetBranchAddress("rp_hit_z_reco", &rp_hit_z_reco);
  if (tr->GetBranch("rp_hit_x_truth")) tr->SetBranchAddress("rp_hit_x_truth", &rp_hit_x_truth);
  if (tr->GetBranch("rp_hit_y_truth")) tr->SetBranchAddress("rp_hit_y_truth", &rp_hit_y_truth);
  if (tr->GetBranch("rp_hit_z_truth")) tr->SetBranchAddress("rp_hit_z_truth", &rp_hit_z_truth);

  const Long64_t nEntries = tr->GetEntries();
  std::cout << "Processing " << nEntries << " events...\n";

  for (Long64_t ie = 0; ie < nEntries; ++ie) {
    tr->GetEntry(ie);

    const float pz_abs = good(pprime_truth_pz) ? pprime_truth_pz : BADVAL;

    if (good(pz_abs)) {
      p.hTruth_fine->Fill(pz_abs);
      p.hTruth_yaml->Fill(pz_abs);
    }

    if (good(pprime_rp_pz)) {
      p.hReco_fine[RP]->Fill(pprime_rp_pz);
      p.hReco_yaml[RP]->Fill(pprime_rp_pz);
      const float rr = relres(pprime_rp_pz, pz_abs);
      if (good(rr)) {
        p.hRelDist[RP]->Fill(rr);
        const int ib = FindEdgeBin(p.edges_yaml[RP], pz_abs);
        if (ib >= 0) p.hSlices[RP][ib]->Fill(rr);
      }
    }

    // Fill RP Reco Hit correlation histograms
    if (rp_hit_x_reco && rp_hit_y_reco && rp_hit_z_reco) {
      size_t nHits = rp_hit_x_reco->size();
      for (size_t ih = 0; ih < nHits; ++ih) {
        float hx = (*rp_hit_x_reco)[ih];
        float hy = (*rp_hit_y_reco)[ih];
        float hz = (*rp_hit_z_reco)[ih];
        if (!good(hx) || !good(hy) || !good(hz)) continue;

        h1_hit_z_tot->Fill(hz);

        bool isSt1 = (hz >= 32000.0f && hz <= 32700.0f) || (hz >= 3200.0f && hz <= 3270.0f);
        bool isSt2 = (hz >= 34200.0f && hz <= 34500.0f) || (hz >= 3420.0f && hz <= 3450.0f);

        auto fillStationReco = [&](StationHitPlots &sp) {
          if (good(pprime_rp_pz)) {
            sp.h2_x_vs_pz_reco->Fill(pprime_rp_pz, hx);
            if (pprime_rp_pz < 104.0) sp.h2_x_vs_pz_reco_pz_cut->Fill(pprime_rp_pz, hx);

            sp.h2_y_vs_pz_reco->Fill(pprime_rp_pz, hy);
            if (pprime_rp_pz < 104.0) sp.h2_y_vs_pz_reco_pz_cut->Fill(pprime_rp_pz, hy);
          }

          sp.h2_y_vs_x_reco->Fill(hx, hy);
          if (good(pprime_rp_pz) && pprime_rp_pz < 104.0)
            sp.h2_y_vs_x_reco_pz_cut->Fill(hx, hy);

          sp.h1_hit_x->Fill(hx);
          sp.h1_hit_y->Fill(hy);
          sp.h1_hit_z->Fill(hz);
        };

        if (isSt1) fillStationReco(st1);
        if (isSt2) fillStationReco(st2);
      }
    }

    // Fill RP Truth Hit correlation histograms
    if (rp_hit_x_truth && rp_hit_y_truth && rp_hit_z_truth) {
      size_t nHits = rp_hit_x_truth->size();
      for (size_t ih = 0; ih < nHits; ++ih) {
        float hx = (*rp_hit_x_truth)[ih];
        float hy = (*rp_hit_y_truth)[ih];
        float hz = (*rp_hit_z_truth)[ih];
        if (!good(hx) || !good(hy) || !good(hz)) continue;

        bool isSt1 = (hz >= 32000.0f && hz <= 32700.0f) || (hz >= 3200.0f && hz <= 3270.0f);
        bool isSt2 = (hz >= 34200.0f && hz <= 34500.0f) || (hz >= 3420.0f && hz <= 3450.0f);

        auto fillStationTruth = [&](StationHitPlots &sp) {
          if (good(pz_abs)) {
            sp.h2_x_vs_pz_truth->Fill(pz_abs, hx);
            sp.h2_y_vs_pz_truth->Fill(pz_abs, hy);
          }
          sp.h2_y_vs_x_truth->Fill(hx, hy);
          if (good(pz_abs) && pz_abs < 104.0)
            sp.h2_y_vs_x_truth_pz_cut->Fill(hx, hy);
        };

        if (isSt1) fillStationTruth(st1);
        if (isSt2) fillStationTruth(st2);
      }
    }
  }

  std::cout << "Loop done, building graphs...\n";
  BuildGraphs(p);
  BuildGraphsFit(p, REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS, FIT_RANGE_LO, FIT_RANGE_HI);

  const std::string U = "[GeV]";

  p.hTruth_fine->GetXaxis()->SetTitle("p_{z, truth} [GeV]");
  p.hTruth_yaml->GetXaxis()->SetTitle("p_{z, truth} [GeV]");
  p.hTruth_yaml->SetTitle(";p_{z, truth} [GeV];Number of events");

  drawTruth(p, "pz", pz_plot_min, pz_plot_max, PZ_LOG_SCALE, outdir, logoPath, infile, hdrLabel);
  drawRecoRP(p, "pz", "p_{z, Reco} [GeV]", pz_plot_min, pz_plot_max, PZ_LOG_SCALE,
             outdir, logoPath, infile, hdrLabel);
  drawTruthAndRecoRP(p, "pz", "p_{z} [GeV]", pz_plot_min, pz_plot_max, PZ_LOG_SCALE,
                     outdir, logoPath, infile, hdrLabel);
  drawRelResSlices(p, "pz", "p_{z}", REBIN_THRESHOLD_FRAC, RELRES_SLICE_NBINS,
                   FIT_RANGE_LO, FIT_RANGE_HI, U, outdir, logoPath, infile, hdrLabel);
  drawGlobalRelRes(p, "pz", "p_{z}", GLOBAL_REBIN_THRESHOLD_FRAC, GLOBAL_REBIN_MINBINS,
                   FIT_RANGE_LO, FIT_RANGE_HI, U, outdir, logoPath, infile, hdrLabel,
                   GLOBAL_FIT_RANGE_LO, GLOBAL_FIT_RANGE_HI);

  drawMeanRmsVsTruth(p, "pz", "p_{z}", PZ_LOG_SCALE, pz_plot_min + 15,
                     pz_plot_max - 20, outdir, logoPath, infile, hdrLabel, U);
  drawFitVsTruth(p, "pz", "p_{z}", PZ_LOG_SCALE, pz_plot_min + 15,
                 pz_plot_max - 20, outdir, logoPath, infile, hdrLabel, U);

  drawTruthBinned(p, "pz", pz_plot_min + 15, pz_plot_max - 20, PZ_LOG_SCALE,
                  outdir, logoPath, infile, hdrLabel);
  drawRecoBinnedRP(p, "pz", "p_{z, Reco} [GeV]", PZ_LOG_SCALE, pz_plot_min + 15,
                   pz_plot_max - 20, outdir, logoPath, infile, hdrLabel);
  drawTruthAndRecoBinnedRP(p, "pz", "p_{z} [GeV]", PZ_LOG_SCALE, pz_plot_min + 15,
                           pz_plot_max - 20, outdir, logoPath, infile, hdrLabel);

  drawBinWidthVsResolutionBins(p, "pz", "p_{z} [GeV]", outdir, logoPath, infile,
                               hdrLabel, false);

  // Draw and save 2D Hit correlation plots for Station 1 & Station 2
  std::cout << "Drawing 2D hit correlation plots...\n";
  auto drawStationPlots = [&](StationHitPlots &sp) {
    std::string s = sp.name_suffix;
    std::string l = sp.label;
    draw2DCorr(sp.h2_x_vs_pz_reco, outdir, "rp_hit_x_vs_pz_reco_" + s, logoPath,
               infile, hdrLabel, true, l);
    draw2DCorr(sp.h2_y_vs_pz_reco, outdir, "rp_hit_y_vs_pz_reco_" + s, logoPath,
               infile, hdrLabel, true, l);
    draw2DCorr(sp.h2_x_vs_pz_truth, outdir, "rp_hit_x_vs_pz_truth_" + s,
               logoPath, infile, hdrLabel, true, l);
    draw2DCorr(sp.h2_y_vs_pz_truth, outdir, "rp_hit_y_vs_pz_truth_" + s,
               logoPath, infile, hdrLabel, true, l);

    // Reco and Truth y vs x
    draw2DCorr(sp.h2_y_vs_x_reco, outdir, "rp_hit_y_vs_x_reco_" + s, logoPath, infile,
               hdrLabel, true, l + " (Reco)");
    draw2DCorr(sp.h2_y_vs_x_truth, outdir, "rp_hit_y_vs_x_truth_" + s, logoPath, infile,
               hdrLabel, true, l + " (Truth)");
    draw2DCorr(sp.h2_y_vs_x_reco, outdir, "rp_hit_y_vs_x_" + s, logoPath, infile,
               hdrLabel, true, l);

    draw2DCorr(sp.h2_y_vs_x_reco_pz_cut, outdir, "rp_hit_y_vs_x_reco_" + s + "_pz_cut",
               logoPath, infile, hdrLabel, true, l + " (Reco), p_{z} < 104 GeV");
    draw2DCorr(sp.h2_y_vs_x_truth_pz_cut, outdir, "rp_hit_y_vs_x_truth_" + s + "_pz_cut",
               logoPath, infile, hdrLabel, true, l + " (Truth), p_{z} < 104 GeV");
    draw2DCorr(sp.h2_y_vs_x_reco_pz_cut, outdir, "rp_hit_y_vs_x_" + s + "_pz_cut",
               logoPath, infile, hdrLabel, true, l + ", p_{z} < 104 GeV");

    draw2DCorr(sp.h2_x_vs_pz_reco_pz_cut, outdir, "rp_hit_x_vs_pz_reco_pz_cut_" + s,
               logoPath, infile, hdrLabel, true, l + ", p_{z} < 104 GeV");
    draw2DCorr(sp.h2_y_vs_pz_reco_pz_cut, outdir, "rp_hit_y_vs_pz_reco_pz_cut_" + s,
               logoPath, infile, hdrLabel, true, l + ", p_{z} < 104 GeV");

    draw1DHist(sp.h1_hit_x, outdir, "rp_hit_x_" + s, logoPath, infile, hdrLabel);
    draw1DHist(sp.h1_hit_y, outdir, "rp_hit_y_" + s, logoPath, infile, hdrLabel);
    draw1DHist(sp.h1_hit_z, outdir, "rp_hit_z_" + s, logoPath, infile, hdrLabel);
  };

  drawStationPlots(st1);
  drawStationPlots(st2);
  draw1DHist(h1_hit_z_tot, outdir, "rp_hit_z", logoPath, infile, hdrLabel);

  // Clean up heap histograms and branch buffers
  st1.DeleteHistograms();
  st2.DeleteHistograms();
  delete h1_hit_z_tot;

  delete rp_hit_x_reco;
  delete rp_hit_y_reco;
  delete rp_hit_z_reco;
  delete rp_hit_x_truth;
  delete rp_hit_y_truth;
  delete rp_hit_z_truth;

  fin->Close();
  delete fin;

  std::cout << "Plots saved in: " << outdir << "/\n";
  return 0;
}
