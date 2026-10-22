// ==============================================================================
// CutVal.cpp
//
// Validates selection cuts by plotting 1D kinematic distributions before and
// after applying event selection criteria in Diffractive DIS (DDIS) analysis.
//
// Compilation:
//   g++ src/CutVal.cpp -Iinclude -o RunCutVal $(root-config --cflags --glibs)
//
// Usage:
//   ./RunCutVal <skimmed_file.root>
// ==============================================================================

#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "TAxis.h"
#include "TBox.h"
#include "TCanvas.h"
#include "TError.h"
#include "TFile.h"
#include "TGaxis.h"
#include "TH1.h"
#include "TStyle.h"
#include "TTree.h"
#include "TTreeReader.h"
#include "TTreeReaderValue.h"

#include "PlotHeader.hpp"

namespace fs = std::filesystem;

// ------------------------------------------------------------------------------
// Style and Geometry Configuration
// ------------------------------------------------------------------------------

// Sets standardized ROOT global style parameters for 1D validation plots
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

// Configures pad margins on a specific canvas
static inline void applyPadMargins(TCanvas& c) {
    c.SetTopMargin(0.12);
    c.SetRightMargin(0.06);
    c.SetLeftMargin(0.14);
    c.SetBottomMargin(0.13);
}

// Generates logarithmically spaced bin edges between min and max
static std::vector<double> getLogBins(double min, double max, int nbins) {
    std::vector<double> bins(nbins + 1);
    const double logmin = std::log10(min);
    const double logmax = std::log10(max);
    const double step = (logmax - logmin) / nbins;
    for (int i = 0; i <= nbins; ++i) bins[i] = std::pow(10.0, logmin + i * step);
    return bins;
}

// ------------------------------------------------------------------------------
// Plot Rendering Helpers
// ------------------------------------------------------------------------------

// Defines a shaded exclusion region on the histogram
struct CutBand { double xmin; double xmax; };

// Plots a 1D histogram with optional shaded rejection bands and ePIC header
static void plotAndSave(TH1D* h, const std::string& outPath, bool logx, bool logy, const std::vector<CutBand>& bands, const std::string& inputFile, const std::string& logoPath) {
    if (!h) return;
    TCanvas c("c", "", 1100, 1000);
    applyPadMargins(c);
    c.SetLogx(logx);
    c.SetLogy(logy);

    h->Draw("HIST");
    c.Update();

    if (!bands.empty()) {
        const double ymin = c.GetLogy() ? std::pow(10.0, c.GetUymin()) : c.GetUymin();
        const double ymax = c.GetLogy() ? std::pow(10.0, c.GetUymax()) : c.GetUymax();

        for (const auto& band : bands) {
            TBox* box = new TBox(band.xmin, ymin, band.xmax, ymax);
            box->SetFillColorAlpha(kRed - 9, 0.35);
            box->SetLineColor(kRed - 9);
            box->SetLineStyle(0);
            box->Draw("same");
        }
        h->Draw("HIST SAME");
        gPad->RedrawAxis();
    }

    if (fs::exists(logoPath)) DrawEPICHeader(&c, logoPath, inputFile);
    c.SaveAs(outPath.c_str());
}

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char** argv) {
    std::string inputFile = "skimmed_10x100_DDIS.root";
    if (argc > 1) inputFile = argv[1];

    gErrorIgnoreLevel = kWarning;
    setupStyle();

    const std::string logoPath = "./ePIC_logo.png";

    // Extract beam energy configuration tag (e.g., "10x100") from filename
    auto extractEnergyTag = [](const std::string& path) -> std::string {
        size_t slash = path.rfind('/');
        std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
        size_t s = fname.find('_');
        size_t e = fname.rfind('_');
        if (s != std::string::npos && e != std::string::npos && s != e) return fname.substr(s + 1, e - s - 1);
        return "unknown";
    };

    const std::string energyTag = extractEnergyTag(inputFile);
    const std::string outDir = energyTag + "/CutVal";
    fs::create_directories(outDir);

    std::cout << "Reading input file: " << inputFile << std::endl;
    TFile* fin = TFile::Open(inputFile.c_str(), "READ");
    if (!fin || fin->IsZombie()) {
        std::cerr << "Error: Cannot open file " << inputFile << std::endl;
        return 1;
    }

    TTree* events = dynamic_cast<TTree*>(fin->Get("events"));
    if (!events) {
        std::cerr << "Error: TTree 'events' not found in " << inputFile << std::endl;
        fin->Close();
        return 1;
    }

    TTreeReader reader(events);

    // Kinematic quantities
    TTreeReaderValue<Float_t> E_reco_e(reader, "E_scatt_electron");
    TTreeReaderValue<Float_t> sumEPz(reader, "SumEPz");
    TTreeReaderValue<Float_t> Q2(reader, "Q2");
    TTreeReaderValue<Float_t> y(reader, "y");
    TTreeReaderValue<Float_t> xL_B0(reader, "xL_B0");
    TTreeReaderValue<Float_t> xL_RP(reader, "xL_RP");

    // Selection criteria flags
    TTreeReaderValue<Bool_t> passCuts_RP(reader, "passCuts_RP");
    TTreeReaderValue<Bool_t> passCuts_B0(reader, "passCuts_B0");
    TTreeReaderValue<Bool_t> passDIS(reader, "passDIS");
    TTreeReaderValue<Bool_t> passRP(reader, "passRP");
    TTreeReaderValue<Bool_t> passB0(reader, "passB0");
    TTreeReaderValue<Bool_t> passxLRP(reader, "passxLRP");
    TTreeReaderValue<Bool_t> passxLB0(reader, "passxLB0");

    // Variable binning
    const auto bins_E_reco_e = getLogBins(0.1, 15.0, 200);
    const auto bins_sumEPz   = getLogBins(0.1, 100.0, 200);
    const auto bins_Q2       = getLogBins(1.0, 150.0, 200);
    const auto bins_xL       = getLogBins(0.6, 1.5, 200);

    // Inclusive (pre-cut) histograms
    TH1D* h_E_reco_e = new TH1D("h_E_reco_e", ";E_{reco, e} [GeV];Number of events", bins_E_reco_e.size() - 1, bins_E_reco_e.data());
    TH1D* h_sumEPz   = new TH1D("h_sumEPz", ";#sum (E - p_{z}) [GeV];Number of events", bins_sumEPz.size() - 1, bins_sumEPz.data());
    TH1D* h_Q2       = new TH1D("h_Q2", ";Q^{2} [GeV^{2}];Number of events", bins_Q2.size() - 1, bins_Q2.data());
    TH1D* h_y        = new TH1D("h_y", ";y;Number of events", 100, 0, 1);
    TH1D* h_xL_B0    = new TH1D("h_xL_B0", ";x_{L}^{B0};Number of events", bins_xL.size() - 1, bins_xL.data());
    TH1D* h_xL_RP    = new TH1D("h_xL_RP", ";x_{L}^{RP};Number of events", bins_xL.size() - 1, bins_xL.data());
    TH1D* h_xL       = new TH1D("h_xL", ";x_{L};Number of events", bins_xL.size() - 1, bins_xL.data());

    // Selected (post-cut) histograms
    TH1D* h_E_reco_e_cut = new TH1D("h_E_reco_e_cut", ";E_{reco, e} [GeV];Number of events", bins_E_reco_e.size() - 1, bins_E_reco_e.data());
    TH1D* h_sumEPz_cut   = new TH1D("h_sumEPz_cut", ";#sum (E - p_{z}) [GeV];Number of events", bins_sumEPz.size() - 1, bins_sumEPz.data());
    TH1D* h_Q2_cut       = new TH1D("h_Q2_cut", ";Q^{2} [GeV^{2}];Number of events", bins_Q2.size() - 1, bins_Q2.data());
    TH1D* h_y_cut        = new TH1D("h_y_cut", ";y;Number of events", 100, 0, 1);
    TH1D* h_xL_B0_cut    = new TH1D("h_xL_B0_cut", ";x_{L}^{B0};Number of events", bins_xL.size() - 1, bins_xL.data());
    TH1D* h_xL_RP_cut    = new TH1D("h_xL_RP_cut", ";x_{L}^{RP};Number of events", bins_xL.size() - 1, bins_xL.data());
    TH1D* h_xL_cut       = new TH1D("h_xL_cut", ";x_{L};Number of events", bins_xL.size() - 1, bins_xL.data());

    // Detach histograms from ROOT file directory
    for (auto* h : {h_E_reco_e, h_sumEPz, h_Q2, h_y, h_xL_B0, h_xL_RP, h_xL,
                    h_E_reco_e_cut, h_sumEPz_cut, h_Q2_cut, h_y_cut, h_xL_B0_cut, h_xL_RP_cut, h_xL_cut}) {
        h->SetDirectory(nullptr);
    }

    // Event loop
    int count = 0;
    while (reader.Next()) {
        const float e    = *E_reco_e;
        const float se   = *sumEPz;
        const float q2   = *Q2;
        const float yy   = *y;
        const float xlb0 = *xL_B0;
        const float xlrp = *xL_RP;

        // Fill inclusive distributions
        if (std::isfinite(e) && e > -900.0f) h_E_reco_e->Fill(e);
        if (std::isfinite(se) && se > -900.0f) h_sumEPz->Fill(se);
        if (std::isfinite(q2) && q2 > -900.0f) h_Q2->Fill(q2);
        if (std::isfinite(yy) && yy > -900.0f) h_y->Fill(yy);
        if (std::isfinite(xlb0) && xlb0 > 0.0f) { h_xL_B0->Fill(xlb0); h_xL->Fill(xlb0); }
        if (std::isfinite(xlrp) && xlrp > 0.0f) { h_xL_RP->Fill(xlrp); h_xL->Fill(xlrp); }

        // Require tagging by either Roman Pots or B0 spectrometer
        if (!(*passCuts_RP) && !(*passCuts_B0)) continue;

        if (std::isfinite(e) && e > -900.0f) h_E_reco_e_cut->Fill(e);
        if (std::isfinite(se) && se > -900.0f) h_sumEPz_cut->Fill(se);
        if (std::isfinite(q2) && q2 > -900.0f) h_Q2_cut->Fill(q2);
        if (std::isfinite(yy) && yy > -900.0f) h_y_cut->Fill(yy);
        if (std::isfinite(xlb0) && xlb0 > 0.0f && *passCuts_B0 && !(*passCuts_RP)) { h_xL_B0_cut->Fill(xlb0); h_xL_cut->Fill(xlb0); }
        if (std::isfinite(xlrp) && xlrp > 0.0f && *passCuts_RP && !(*passCuts_B0)) { h_xL_RP_cut->Fill(xlrp); h_xL_cut->Fill(xlrp); }
        count++;
    }

    std::cout << "Processed " << count << " tagged events." << std::endl;

    // Apply histogram styling
    auto styleHist = [](TH1D* h, Color_t color) {
        h->SetLineColor(color);
        h->SetLineWidth(3);
        h->GetXaxis()->SetTitleOffset(1.4);
        h->GetYaxis()->SetTitleOffset(1.4);
    };

    styleHist(h_E_reco_e, kBlue + 1);
    styleHist(h_sumEPz,   kRed + 1);
    styleHist(h_Q2,       kGreen + 1);
    styleHist(h_y,        kMagenta + 1);
    styleHist(h_xL_B0,    kYellow + 1);
    styleHist(h_xL_RP,    kBlack + 1);
    styleHist(h_xL,       kGray + 1);

    styleHist(h_E_reco_e_cut, kBlue + 1);
    styleHist(h_sumEPz_cut,   kRed + 1);
    styleHist(h_Q2_cut,       kGreen + 1);
    styleHist(h_y_cut,        kMagenta + 1);
    styleHist(h_xL_B0_cut,    kYellow + 1);
    styleHist(h_xL_RP_cut,    kBlack + 1);
    styleHist(h_xL_cut,       kGray + 1);

    // Render inclusive plots with exclusion bands
    plotAndSave(h_E_reco_e, outDir + "/E_reco_e.jpg", true, true, {{h_E_reco_e->GetXaxis()->GetXmin(), 0.5}}, inputFile, logoPath);
    plotAndSave(h_sumEPz,   outDir + "/sumEPz.jpg",   true, true, {}, inputFile, logoPath);
    plotAndSave(h_Q2,       outDir + "/Q2.jpg",       true, true, {{h_Q2->GetXaxis()->GetXmin(), 5.5}}, inputFile, logoPath);
    plotAndSave(h_y,        outDir + "/y.jpg",        false, true, {{0.0, 0.01}, {0.95, 1.0}}, inputFile, logoPath);
    plotAndSave(h_xL_B0,    outDir + "/xL_B0.jpg",    true, true, {{h_xL_B0->GetXaxis()->GetXmin(), 0.8}, {1.0, h_xL_B0->GetXaxis()->GetXmax()}}, inputFile, logoPath);
    plotAndSave(h_xL_RP,    outDir + "/xL_RP.jpg",    true, true, {{h_xL_RP->GetXaxis()->GetXmin(), 0.8}, {1.0, h_xL_RP->GetXaxis()->GetXmax()}}, inputFile, logoPath);
    plotAndSave(h_xL,       outDir + "/xL.jpg",       true, true, {{h_xL->GetXaxis()->GetXmin(), 0.8}, {1.0, h_xL->GetXaxis()->GetXmax()}}, inputFile, logoPath);

    // Render post-cut plots
    plotAndSave(h_E_reco_e_cut, outDir + "/E_reco_e_cut.jpg", true, true, {}, inputFile, logoPath);
    plotAndSave(h_sumEPz_cut,   outDir + "/sumEPz_cut.jpg",   true, true, {}, inputFile, logoPath);
    plotAndSave(h_Q2_cut,       outDir + "/Q2_cut.jpg",       true, true, {}, inputFile, logoPath);
    plotAndSave(h_y_cut,        outDir + "/y_cut.jpg",        false, true, {}, inputFile, logoPath);
    plotAndSave(h_xL_B0_cut,    outDir + "/xL_B0_cut.jpg",    true, true, {}, inputFile, logoPath);
    plotAndSave(h_xL_RP_cut,    outDir + "/xL_RP_cut.jpg",    true, true, {}, inputFile, logoPath);
    plotAndSave(h_xL_cut,       outDir + "/xL_cut.jpg",       true, true, {}, inputFile, logoPath);

    // Resource deallocation
    for (auto* h : {h_E_reco_e, h_sumEPz, h_Q2, h_y, h_xL_B0, h_xL_RP, h_xL,
                    h_E_reco_e_cut, h_sumEPz_cut, h_Q2_cut, h_y_cut, h_xL_B0_cut, h_xL_RP_cut, h_xL_cut}) {
        delete h;
    }

    fin->Close();
    delete fin;

    std::cout << "Validation plots successfully saved to " << outDir << "/" << std::endl;
    return 0;
}
