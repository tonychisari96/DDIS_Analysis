// ==============================================================================
// EPIC Simulation Plot Header and Watermark Banner Utility
//
// Description:
//   This header provides helper functions to extract metadata (beam energies,
//   center-of-mass energy sqrt(s), and simulation campaign tags) from ROOT file
//   paths, and renders the standard EPIC Collaboration header banner (logo,
//   simulation campaign tag, and collision energy sqrt(s)) across ROOT canvases.
// ==============================================================================

#pragma once

#include <cmath>
#include <iomanip>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>

#include "TCanvas.h"
#include "TImage.h"
#include "TLatex.h"
#include "TPad.h"

// ------------------------------------------------------------------------------
// Beam Energy and Metadata Extraction Helpers
// ------------------------------------------------------------------------------

// Extract electron (Ee) and proton (Ep) beam energies in GeV from filename patterns ("e9_p275", "09x275")
inline bool ExtractBeamEnergiesFromFilename(const std::string& path, double& Ee, double& Ep) {
    std::smatch m;
    std::regex pat1(R"([eE]([0-9]+(?:\.[0-9]+)?)_[pP]([0-9]+(?:\.[0-9]+)?))", std::regex::icase);
    if (std::regex_search(path, m, pat1)) { Ee = std::stod(m[1].str()); Ep = std::stod(m[2].str()); return true; }
    std::regex pat2(R"(([0-9]+(?:\.[0-9]+)?)[xX]([0-9]+(?:\.[0-9]+)?))");
    if (std::regex_search(path, m, pat2)) { Ee = std::stod(m[1].str()); Ep = std::stod(m[2].str()); return true; }
    Ee = -1.0; Ep = -1.0; return false;
}

// Extract simulation campaign or software release identifier from path
inline std::string ExtractSimulationCampaignFromFilename(const std::string& path) {
    std::smatch m;
    std::regex pat_reco(R"(/(?:RECO|reco)/([^/]+)/)");
    if (std::regex_search(path, m, pat_reco)) return m[1].str();
    std::regex pat_skimmed(R"((?:skimmed|steered)_[0-9]+x[0-9]+_([A-Za-z0-9\._-]+)_DDIS)", std::regex::icase);
    if (std::regex_search(path, m, pat_skimmed)) return m[1].str();
    std::regex pat_ver(R"(([0-9]{2}\.[0-9]{2}(?:\.[0-9]+)?))");
    if (std::regex_search(path, m, pat_ver)) return m[1].str();
    return "";
}

// Compute center-of-mass collision energy sqrt(s) in GeV: sqrt(s) = 2 * sqrt(Ee * Ep)
inline double ComputeSqrtS(double Ee, double Ep) {
    if (Ee <= 0.0 || Ep <= 0.0) return -1.0;
    return 2.0 * std::sqrt(Ee * Ep);
}

// Format center-of-mass energy into a TLatex string: "#sqrt{s} = <val> GeV"
inline std::string FormatSqrtSLabel(double Ee, double Ep, int precision = 0) {
    double sqrts = ComputeSqrtS(Ee, Ep);
    if (sqrts < 0.0) return "";
    std::ostringstream os;
    os << "#sqrt{s} = " << std::fixed << std::setprecision(precision) << sqrts << " GeV";
    return os.str();
}

// ------------------------------------------------------------------------------
// Canvas Header and Watermark Banner
// ------------------------------------------------------------------------------

// Draw standard EPIC publication header on a canvas (logo, campaign label, sqrt(s))
inline void DrawEPICHeader(TCanvas* c, const std::string& logoPath, const std::string& rootFile, const std::string& label = "", int precision = 0) {
    if (!c) return;

    std::string headerLabel = label, camp = ExtractSimulationCampaignFromFilename(rootFile);
    if (!camp.empty()) headerLabel = "Simulation " + camp;
    else if (headerLabel.empty()) headerLabel = "Simulation";

    static int padCounter = 0;
    ++padCounter;
    c->cd();

    double leftMargin = c->GetLeftMargin(), rightMargin = c->GetRightMargin(), topMargin = c->GetTopMargin();
    if (topMargin < 0.08) topMargin = 0.10;

    double yCenter = 1.0 - 0.46 * topMargin, logoHalfH = 0.26 * topMargin;
    const double logoY1 = yCenter - logoHalfH, logoY2 = yCenter + logoHalfH, yText = yCenter - 0.02 * topMargin;

    double W = c->GetWw() > 0 ? (double)c->GetWw() : 1000.0, H = c->GetWh() > 0 ? (double)c->GetWh() : 1000.0, aspect_ratio = 1.389;
    const double logoX1 = leftMargin, logoX2 = logoX1 + aspect_ratio * (H / W) * (logoY2 - logoY1);

    TImage* logo = TImage::Open(logoPath.c_str());
    if (logo) {
        std::string padName = "padLogo_" + std::to_string(padCounter);
        TPad* padLogo = new TPad(padName.c_str(), padName.c_str(), logoX1, logoY1, logoX2, logoY2);
        padLogo->SetFillStyle(4000); padLogo->SetFillColor(0);
        padLogo->SetFrameFillStyle(4000); padLogo->SetFrameLineColor(0);
        padLogo->SetMargin(0, 0, 0, 0);
        padLogo->Draw(); padLogo->cd();
        logo->Draw("XZ");
        padLogo->Modified(); padLogo->Update();
        c->cd();
    }

    TLatex latex;
    latex.SetNDC(); latex.SetTextFont(62); latex.SetTextAlign(12);
    latex.SetTextSize(std::min(0.045, 0.32 * topMargin));
    latex.DrawLatex(logoX2 + 0.012, yText, headerLabel.c_str());

    double Ee = -1.0, Ep = -1.0;
    if (ExtractBeamEnergiesFromFilename(rootFile, Ee, Ep)) {
        std::string sqrts = FormatSqrtSLabel(Ee, Ep, precision);
        if (!sqrts.empty()) {
            latex.SetTextAlign(32);
            latex.SetTextSize(std::min(0.040, 0.30 * topMargin));
            latex.DrawLatex(1.0 - rightMargin, yText, sqrts.c_str());
        }
    }
}