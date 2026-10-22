// ==============================================================================
// InclusiveReducedCrossSection.cpp
//
// Computes and visualizes the inclusive neutral-current deep inelastic scattering
// (DIS) reduced cross section sigma_r(x_Bj, Q^2) across 2D (Q^2 x x_Bj) kinematic
// phase space bins using Monte Carlo acceptance corrections and systematic
// uncertainty evaluations based on the ePIC Early Science Report.
//
// Compilation:
//   g++ src/InclusiveReducedCrossSection.cpp -Iinclude -lyaml-cpp -o InclusiveReducedCrossSection $(root-config --cflags --glibs)
//
// Usage:
//   ./InclusiveReducedCrossSection <steered_file.root> [bin_config.yaml]
// ==============================================================================

#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "TCanvas.h"
#include "TError.h"
#include "TFile.h"
#include "TGaxis.h"
#include "TGraphErrors.h"
#include "TH2.h"
#include "TLatex.h"
#include "TLegend.h"
#include "TPad.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TTree.h"

#include "InclusiveSystematics.hpp"
#include "PlotHeader.hpp"

// ------------------------------------------------------------------------------
// Constants & Configuration
// ------------------------------------------------------------------------------

static constexpr float BADVAL = -999.0f;
static inline bool good(float v) { return std::isfinite(v) && v > -900.0f; }

// Fine-structure constant
static constexpr double ALPHA = 1.0 / 137.035999;

// 2D Phase space bin definition in (Q2, x_Bj)
struct Bin2D {
    int bin_id;
    double Q2_min, Q2_max;
    double xbj_min, xbj_max;
};

// Configures global ROOT styling for cross-section and acceptance canvases
static void setupStyle() {
    gStyle->SetOptStat(0);
    gStyle->SetTitleFontSize(0.055);
    gStyle->SetPadTopMargin(0.12);
    gStyle->SetPadRightMargin(0.06);
    gStyle->SetPadLeftMargin(0.16);
    gStyle->SetPadBottomMargin(0.14);
    gStyle->SetEndErrorSize(0);
    gStyle->SetErrorX(0);
    TGaxis::SetMaxDigits(3);
}

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char** argv) {
    std::string rootFileName = "steered_10x100_DDIS.root";
    if (argc > 1) rootFileName = argv[1];

    gErrorIgnoreLevel = kError;
    const std::string logoPath = "ePIC_logo.png";

    // Extract energy tag (e.g. "10x100") from filename
    auto extractEnergyTag = [](const std::string& path) -> std::string {
        size_t slash = path.rfind('/');
        std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
        size_t s = fname.find('_');
        size_t e = fname.rfind('_');
        if (s != std::string::npos && e != std::string::npos && s != e) return fname.substr(s + 1, e - s - 1);
        return "unknown";
    };

    const std::string energyTag = extractEnergyTag(rootFileName);
    const std::string outdir = energyTag + "/InclusiveReducedCrossSection";

    // Determine default YAML file path
    std::string defaultYaml = "bin_" + energyTag + ".yaml";
    if (gSystem->AccessPathName(defaultYaml.c_str()) != 0) defaultYaml = "bin_10x100.yaml";
    std::string yamlFileName = defaultYaml;
    if (argc > 2) yamlFileName = argv[2];

    setupStyle();
    gSystem->mkdir(outdir.c_str(), kTRUE);

    // Extract beam energies and compute center-of-mass energy s = 4 * Ee * Ep
    double Ee = 10.0, Ep = 100.0;
    ExtractBeamEnergiesFromFilename(rootFileName, Ee, Ep);
    const double sqrtS = ComputeSqrtS(Ee, Ep);
    const double s     = sqrtS * sqrtS;
    std::cout << "Collision energy: sqrt(s) = " << sqrtS << " GeV, s = " << s << " GeV^2\n";

    // Load 2D (Q2 x x_Bj) phase space binning from YAML configuration
    std::cout << "Loading 2D bins from " << yamlFileName << " ...\n";
    YAML::Node root;
    try {
        root = YAML::LoadFile(yamlFileName);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: Failed to open YAML file " << yamlFileName << ": " << e.what() << "\n";
        return 1;
    }

    if (!root["Q2_xbj_2D_bins"] || !root["Q2_xbj_2D_bins"].IsSequence()) {
        std::cerr << "ERROR: Key 'Q2_xbj_2D_bins' not found or not a sequence in " << yamlFileName << "\n";
        return 1;
    }

    double sigma_total = 4.22;
    if (root["sigma_total"]) {
        sigma_total = root["sigma_total"].as<double>();
        std::cout << "Loaded sigma_total = " << sigma_total << " nb from " << yamlFileName << "\n";
    } else if (root["sigma_tot"]) {
        sigma_total = root["sigma_tot"].as<double>();
        std::cout << "Loaded sigma_total = " << sigma_total << " nb from " << yamlFileName << "\n";
    }

    // Load systematic uncertainty parameters from YAML (ePIC Early Science Report benchmark)
    InclusiveSystematics syst;
    auto parseYamlSyst = [&](const std::string& key, double& target) {
        if (root[key]) {
            double v = root[key].as<double>();
            target = (v >= 1.0) ? v / 100.0 : v;
        }
    };
    parseYamlSyst("syst_lumi_norm", syst.lumi_norm);
    parseYamlSyst("syst_elec_purity_norm", syst.elec_purity_norm);
    parseYamlSyst("syst_bin_centering_norm", syst.bin_centering_norm);
    parseYamlSyst("syst_acc_eff_bkg_norm", syst.acc_eff_bkg_norm);
    parseYamlSyst("syst_elec_purity_p2p", syst.elec_purity_p2p);
    parseYamlSyst("syst_rad_corr_p2p", syst.rad_corr_p2p);
    parseYamlSyst("syst_acc_eff_bkg_p2p", syst.acc_eff_bkg_p2p);
    parseYamlSyst("syst_low_y_p2p", syst.low_y_p2p);
    syst.print();

    std::vector<Bin2D> bins2d;
    std::set<double> q2_edges_set, xbj_edges_set;

    for (auto b : root["Q2_xbj_2D_bins"]) {
        Bin2D bin;
        bin.bin_id  = b["bin_id"].as<int>();
        bin.Q2_min  = b["Q2_min"].as<double>();
        bin.Q2_max  = b["Q2_max"].as<double>();
        bin.xbj_min = b["xbj_min"].as<double>();
        bin.xbj_max = b["xbj_max"].as<double>();
        bins2d.push_back(bin);
        q2_edges_set.insert(bin.Q2_min);
        q2_edges_set.insert(bin.Q2_max);
        xbj_edges_set.insert(bin.xbj_min);
        xbj_edges_set.insert(bin.xbj_max);
    }

    std::vector<double> q2_edges(q2_edges_set.begin(), q2_edges_set.end());
    std::vector<double> xbj_edges(xbj_edges_set.begin(), xbj_edges_set.end());

    const int nQ2  = static_cast<int>(q2_edges.size()) - 1;
    const int nXbj = static_cast<int>(xbj_edges.size()) - 1;

    // Fine Q2 bins for continuous Monte Carlo truth prediction curve
    const int nQ2_fine = 100;
    std::vector<double> q2_edges_fine(nQ2_fine + 1);
    const double log_q2_min = std::log10(q2_edges.front());
    const double log_q2_max = std::log10(q2_edges.back());
    const double dlog_q2    = (log_q2_max - log_q2_min) / nQ2_fine;
    for (int i = 0; i <= nQ2_fine; ++i) {
        q2_edges_fine[i] = std::pow(10.0, log_q2_min + i * dlog_q2);
    }

    std::cout << "Parsed " << bins2d.size() << " active 2D bins (" << nQ2 << " Q2 bins x " << nXbj << " xbj bins).\n";

    // Active bin map (ix, iy) -> bool
    std::vector<std::vector<bool>> active_2d(nQ2, std::vector<bool>(nXbj, false));
    auto findBinIndex = [](const std::vector<double>& edges, double val) -> int {
        if (val < edges.front() || val >= edges.back()) return -1;
        auto it = std::upper_bound(edges.begin(), edges.end(), val);
        return static_cast<int>(std::distance(edges.begin(), it)) - 1;
    };

    for (const auto& bin : bins2d) {
        const double Q2_mid  = 0.5 * (bin.Q2_min  + bin.Q2_max);
        const double xbj_mid = 0.5 * (bin.xbj_min + bin.xbj_max);
        const int ix = findBinIndex(q2_edges, Q2_mid);
        const int iy = findBinIndex(xbj_edges, xbj_mid);
        if (ix >= 0 && iy >= 0) active_2d[ix][iy] = true;
    }

    // Open ROOT dataset
    TFile* fIn = TFile::Open(rootFileName.c_str(), "READ");
    if (!fIn || fIn->IsZombie()) {
        std::cerr << "ERROR: Cannot open " << rootFileName << "\n";
        return 1;
    }
    TTree* tr = dynamic_cast<TTree*>(fIn->Get("events"));
    if (!tr) tr = dynamic_cast<TTree*>(fIn->Get("Events"));
    if (!tr) {
        std::cerr << "ERROR: TTree 'events'/'Events' not found in " << rootFileName << "\n";
        fIn->Close();
        delete fIn;
        return 1;
    }
    std::cout << "Processing " << tr->GetEntries() << " entries from " << rootFileName << " ...\n";

    // Tree branches
    Float_t SumEPz_MC   = BADVAL;
    Float_t SumEPz_data = BADVAL;
    Float_t Q2_MC = BADVAL, xbj_MC = BADVAL, y_MC = BADVAL;
    Float_t Q2_data = BADVAL, y_data = BADVAL;
    Float_t xbj_reco = BADVAL;
    Float_t Q2_gen = BADVAL, x_gen = BADVAL, y_gen = BADVAL;
    Float_t eta_e_gen = BADVAL, E_truth_e = BADVAL, SumEPz_gen = BADVAL;
    Bool_t passDIS = false;

    tr->SetBranchStatus("*", 0);
    auto attachBranch = [&](const char* name, void* addr) {
        if (tr->GetBranch(name)) {
            tr->SetBranchStatus(name, 1);
            tr->SetBranchAddress(name, addr);
        } else {
            std::cerr << "WARNING: Branch '" << name << "' not found in tree\n";
        }
    };

    attachBranch("SumEPz_MC",   &SumEPz_MC);
    attachBranch("SumEPz_data", &SumEPz_data);
    attachBranch("Q2_MC",       &Q2_MC);
    attachBranch("xbj_MC",      &xbj_MC);
    attachBranch("y_MC",        &y_MC);
    attachBranch("Q2_data",     &Q2_data);
    attachBranch("y_data",      &y_data);
    attachBranch("xbj",         &xbj_reco);
    attachBranch("Q2_gen",      &Q2_gen);
    attachBranch("x_gen",       &x_gen);
    attachBranch("y_gen",       &y_gen);
    attachBranch("eta_e_gen",   &eta_e_gen);
    attachBranch("E_truth_e",   &E_truth_e);
    attachBranch("SumEPz_gen",  &SumEPz_gen);
    attachBranch("passDIS",     &passDIS);

    // Book 2D histograms (X: Q2, Y: x_Bj)
    auto makeH2 = [&](const char* name) -> TH2D* {
        TH2D* h = new TH2D(name, "", nQ2, q2_edges.data(), nXbj, xbj_edges.data());
        h->Sumw2();
        return h;
    };

    TH2D* h_truth       = makeH2("h_truth");
    TH2D* h_reco_MC     = makeH2("h_reco_MC");
    TH2D* h_reco_data   = makeH2("h_reco_data");
    TH2D* h_sum_y_truth = makeH2("h_sum_y_truth");
    TH2D* h_sum_y_data  = makeH2("h_sum_y_data");

    TH2D* h_truth_fine = new TH2D("h_truth_fine", "", nQ2_fine, q2_edges_fine.data(), nXbj, xbj_edges.data());
    h_truth_fine->Sumw2();

    TH2D* h_sum_y_truth_fine = new TH2D("h_sum_y_truth_fine", "", nQ2_fine, q2_edges_fine.data(), nXbj, xbj_edges.data());
    h_sum_y_truth_fine->Sumw2();

    // Event loop
    Long64_t nMC_total = 0, nData_total = 0;
    const Long64_t nEntries = tr->GetEntries();

    for (Long64_t i = 0; i < nEntries; ++i) {
        tr->GetEntry(i);

        const bool isMC   = (SumEPz_MC > -900.0f);
        const bool isData = (SumEPz_data > -900.0f);

        if (isMC) {
            ++nMC_total;

            // Fiducial DIS selection at generator level
            const bool cutTruthQ2     = good(Q2_gen)     && (Q2_gen > 5.5f);
            const bool cutTruthY      = good(y_gen)      && (y_gen > 0.01f && y_gen < 0.95f);
            const bool cutTruthEtaE   = good(eta_e_gen)  && (eta_e_gen >= -2.4f && eta_e_gen <= 2.4f);
            const bool cutTruthEe     = good(E_truth_e)  && (E_truth_e > 0.5f);
            const bool cutTruthSumEPz = good(SumEPz_gen) && (SumEPz_gen > 15.0f && SumEPz_gen < 22.0f);

            const bool isTruthFid = cutTruthQ2 && cutTruthY && cutTruthEtaE && cutTruthEe && cutTruthSumEPz;

            if (isTruthFid && good(Q2_gen) && good(x_gen) && good(y_gen)) {
                h_truth->Fill(Q2_gen, x_gen);
                h_sum_y_truth->Fill(Q2_gen, x_gen, y_gen);
                h_truth_fine->Fill(Q2_gen, x_gen);
                h_sum_y_truth_fine->Fill(Q2_gen, x_gen, y_gen);
            }

            // MC reconstructed level: require passDIS
            if (passDIS && good(Q2_MC) && good(xbj_MC) && good(y_MC)) {
                h_reco_MC->Fill(Q2_MC, xbj_MC);
            }
        } else if (isData) {
            ++nData_total;

            // Reconstructed pseudo-data: require passDIS
            if (passDIS && good(Q2_data) && good(xbj_reco) && good(y_data)) {
                h_reco_data->Fill(Q2_data, xbj_reco);
                h_sum_y_data->Fill(Q2_data, xbj_reco, y_data);
            }
        }
    }

    std::cout << "MC events: " << nMC_total << " | Data events: " << nData_total << "\n";

    const double L_target = 1.0e6; // 1 fb^-1 in nb^-1
    const double L_MC     = (nMC_total > 0) ? static_cast<double>(nMC_total) / sigma_total : 1.0;
    const double L_data   = (nData_total > 0) ? static_cast<double>(nData_total) / sigma_total : 1.0;

    std::cout << "MC luminosity:   " << L_MC   << " nb^-1\n"
              << "Data luminosity: " << L_data << " nb^-1\n";

    // Output histograms
    TH2D* h_sigma_Final = dynamic_cast<TH2D*>(h_reco_data->Clone("h_sigma_Final"));
    h_sigma_Final->SetDirectory(nullptr); h_sigma_Final->Reset();

    TH2D* h_sigma_MC = dynamic_cast<TH2D*>(h_reco_data->Clone("h_sigma_MC"));
    h_sigma_MC->SetDirectory(nullptr); h_sigma_MC->Reset();

    TH2D* h_Acceptance = dynamic_cast<TH2D*>(h_reco_data->Clone("h_Acceptance"));
    h_Acceptance->SetDirectory(nullptr); h_Acceptance->Reset();

    TH2D* h_Yield_Data = dynamic_cast<TH2D*>(h_reco_data->Clone("h_Yield_Data"));
    h_Yield_Data->SetDirectory(nullptr); h_Yield_Data->Reset();

    // Bin-by-bin cross section extraction
    int warn_count = 0;
    for (int ix = 1; ix <= nQ2; ++ix) {
        const double dQ2    = h_sigma_Final->GetXaxis()->GetBinWidth(ix);
        const double Q2_val = h_sigma_Final->GetXaxis()->GetBinCenter(ix);

        for (int iy = 1; iy <= nXbj; ++iy) {
            const double dxbj    = h_sigma_Final->GetYaxis()->GetBinWidth(iy);
            const double xbj_val = h_sigma_Final->GetYaxis()->GetBinCenter(iy);
            const double dV      = dQ2 * dxbj;

            auto zeroOut = [&]() {
                h_sigma_Final->SetBinContent(ix, iy, 0.0); h_sigma_Final->SetBinError(ix, iy, 0.0);
                h_sigma_MC->SetBinContent(ix, iy, 0.0);    h_sigma_MC->SetBinError(ix, iy, 0.0);
                h_Acceptance->SetBinContent(ix, iy, 0.0);  h_Acceptance->SetBinError(ix, iy, 0.0);
                h_Yield_Data->SetBinContent(ix, iy, 0.0);  h_Yield_Data->SetBinError(ix, iy, 0.0);
            };

            if (!active_2d[ix - 1][iy - 1]) { zeroOut(); continue; }

            const double nTruth = h_truth->GetBinContent(ix, iy);
            const double nReco  = h_reco_MC->GetBinContent(ix, iy);
            const double N_data = h_reco_data->GetBinContent(ix, iy);

            if (nTruth <= 0.0 || nReco <= 0.0) { zeroOut(); continue; }

            // Acceptance correction factor
            const double corr     = nTruth / nReco;
            const double sig_corr = corr * std::sqrt(1.0 / nTruth + 1.0 / nReco);

            // Inelasticity y from bin centers: y = Q2 / (s * x_Bj)
            double y_ij = Q2_val / (s * xbj_val);
            if (!std::isfinite(y_ij) || y_ij <= 0.0 || y_ij >= 1.0) {
                const double avg_y_d = (N_data > 0.0) ? h_sum_y_data->GetBinContent(ix, iy) / N_data : 0.0;
                const double avg_y_t = (nTruth > 0.0) ? h_sum_y_truth->GetBinContent(ix, iy) / nTruth : 0.0;
                y_ij = (avg_y_d > 0.0 && avg_y_d < 1.0) ? avg_y_d :
                       (avg_y_t > 0.0 && avg_y_t < 1.0) ? avg_y_t : -1.0;
            }

            if (!std::isfinite(y_ij) || y_ij <= 0.0 || y_ij >= 1.0) {
                if (warn_count < 10) {
                    std::cout << "WARNING: Unphysical y_ij = " << y_ij << " at (Q2=" << Q2_val << ", xbj=" << xbj_val << "). Skipping bin.\n";
                    ++warn_count;
                }
                zeroOut();
                continue;
            }

            // Reduced cross section conversion factor:
            // sigma_r = [Q^4 * x_Bj / (2 * pi * alpha^2 * (1 + (1-y)^2))] * (d^2 sigma / dQ2 dx_Bj)
            const double Q4     = Q2_val * Q2_val;
            const double factor = Q4 * xbj_val / (2.0 * M_PI * ALPHA * ALPHA * (1.0 + std::pow(1.0 - y_ij, 2)));

            // Measured differential cross section and statistical / systematic uncertainty
            const double N_proj    = N_data * (L_target / L_data);
            const double cs        = (N_data * corr) / (L_data * dV);
            const double term_data = N_proj * corr * corr;
            const double term_corr = N_proj * N_proj * sig_corr * sig_corr;
            const double err_stat  = std::sqrt(term_data + term_corr) / (L_target * dV);
            const double err_syst  = cs * syst.getTotSystFrac(y_ij);
            const double err_tot   = std::hypot(err_stat, err_syst);

            h_sigma_Final->SetBinContent(ix, iy, cs * factor);
            h_sigma_Final->SetBinError(ix, iy, err_tot * factor);

            // Monte Carlo Truth prediction using average event inelasticity
            double avg_y_MC = (nTruth > 0.0) ? h_sum_y_truth->GetBinContent(ix, iy) / nTruth : y_ij;
            if (!std::isfinite(avg_y_MC) || avg_y_MC <= 0.0 || avg_y_MC >= 1.0) avg_y_MC = y_ij;

            const double factor_MC = Q4 * xbj_val / (2.0 * M_PI * ALPHA * ALPHA * (1.0 + std::pow(1.0 - avg_y_MC, 2)));
            const double cs_MC     = (nTruth / L_MC) / dV;
            const double err_MC    = (std::sqrt(nTruth) / L_MC) / dV;

            h_sigma_MC->SetBinContent(ix, iy, cs_MC * factor_MC);
            h_sigma_MC->SetBinError(ix, iy, err_MC * factor_MC);

            // Acceptance ratio
            const double acc     = nReco / nTruth;
            const double acc_err = acc * std::sqrt(1.0 / nTruth + 1.0 / nReco);
            h_Acceptance->SetBinContent(ix, iy, acc);
            h_Acceptance->SetBinError(ix, iy, acc_err);

            // Data yield scaled to 1 fb^-1
            const double yield     = N_proj / dV;
            const double yield_err = (std::sqrt(N_data) * (L_target / L_data)) / dV;
            h_Yield_Data->SetBinContent(ix, iy, yield);
            h_Yield_Data->SetBinError(ix, iy, yield_err);
        }
    }

    // Fine Q2 binned 2D histogram for smooth MC Truth curves
    TH2D* h_sigma_MC_fine = new TH2D("h_sigma_MC_fine", "", nQ2_fine, q2_edges_fine.data(), nXbj, xbj_edges.data());
    h_sigma_MC_fine->SetDirectory(nullptr);
    h_sigma_MC_fine->Sumw2();

    for (int ix = 1; ix <= h_sigma_MC_fine->GetNbinsX(); ++ix) {
        const double dQ2    = h_sigma_MC_fine->GetXaxis()->GetBinWidth(ix);
        const double Q2_val = h_sigma_MC_fine->GetXaxis()->GetBinCenter(ix);
        const int ix_coarse = findBinIndex(q2_edges, Q2_val);

        for (int iy = 1; iy <= h_sigma_MC_fine->GetNbinsY(); ++iy) {
            const double dxbj    = h_sigma_MC_fine->GetYaxis()->GetBinWidth(iy);
            const double xbj_val = h_sigma_MC_fine->GetYaxis()->GetBinCenter(iy);
            const double dV      = dQ2 * dxbj;

            if (ix_coarse < 0 || !active_2d[ix_coarse][iy - 1]) {
                h_sigma_MC_fine->SetBinContent(ix, iy, 0.0);
                h_sigma_MC_fine->SetBinError(ix, iy, 0.0);
                continue;
            }

            const double nTruth = h_truth_fine->GetBinContent(ix, iy);
            if (nTruth <= 0.0) {
                h_sigma_MC_fine->SetBinContent(ix, iy, 0.0);
                h_sigma_MC_fine->SetBinError(ix, iy, 0.0);
                continue;
            }

            const double sum_y_MC = h_sum_y_truth_fine->GetBinContent(ix, iy);
            const double avg_y_MC = sum_y_MC / nTruth;
            if (!std::isfinite(avg_y_MC) || avg_y_MC <= 0.0 || avg_y_MC >= 1.0) {
                h_sigma_MC_fine->SetBinContent(ix, iy, 0.0);
                h_sigma_MC_fine->SetBinError(ix, iy, 0.0);
                continue;
            }

            const double Q4        = Q2_val * Q2_val;
            const double factor_MC = Q4 * xbj_val / (2.0 * M_PI * ALPHA * ALPHA * (1.0 + std::pow(1.0 - avg_y_MC, 2)));
            const double cs_MC     = (nTruth / L_MC) / dV;
            const double reduced_cs_MC = cs_MC * factor_MC;

            double rel_err_coarse = 0.05;
            const double c_val = h_sigma_MC->GetBinContent(ix_coarse + 1, iy);
            const double c_err = h_sigma_MC->GetBinError(ix_coarse + 1, iy);
            if (c_val > 0.0 && c_err > 0.0) {
                rel_err_coarse = std::max(c_err / c_val, 0.05);
            }

            h_sigma_MC_fine->SetBinContent(ix, iy, reduced_cs_MC);
            h_sigma_MC_fine->SetBinError(ix, iy, reduced_cs_MC * rel_err_coarse);
        }
    }

    // --------------------------------------------------------------------------
    // PLOT 1: Inclusive Reduced Cross Section vs. Q2 (scaled by 2^i across x_Bj)
    // --------------------------------------------------------------------------
    {
        TCanvas c("c_incl_rcs", "", 800, 1000);
        c.SetLogx();
        c.SetLogy();
        c.SetLeftMargin(0.15);
        c.SetBottomMargin(0.14);
        c.SetTopMargin(0.12);

        bool first_drawn = false;
        TH1D* pData_for_leg = nullptr;
        TGraphErrors* gr_MC_for_leg = nullptr;

        struct LabelInfo { double data_x, data_y; std::string text; };
        std::vector<LabelInfo> labels;
        std::vector<TH1D*> hists_data_proj;
        std::vector<TH1D*> hists_mc_proj;
        std::vector<TGraphErrors*> graphs_mc;
        std::vector<TLatex*> latex_labels;

        for (int iXbj = 1; iXbj <= nXbj; ++iXbj) {
            const double xbjMin = h_sigma_Final->GetYaxis()->GetBinLowEdge(iXbj);
            const double xbjMax = h_sigma_Final->GetYaxis()->GetBinUpEdge(iXbj);

            TH1D* pData = h_sigma_Final->ProjectionX(Form("proj_data_xbj_%d", iXbj), iXbj, iXbj);
            pData->SetDirectory(nullptr);

            double sumData = 0.0;
            for (int b = 1; b <= pData->GetNbinsX(); ++b) sumData += pData->GetBinContent(b);
            if (sumData == 0.0) { delete pData; continue; }
            hists_data_proj.push_back(pData);

            const int i = iXbj - 1;
            const double scale = std::pow(2.0, nXbj - i);
            pData->Scale(scale);

            TH1D* pMC = h_sigma_MC_fine->ProjectionX(Form("proj_mc_fine_xbj_%d", iXbj), iXbj, iXbj);
            pMC->SetDirectory(nullptr);
            pMC->SetTitle("");
            pMC->Smooth(100);
            pMC->Scale(scale);
            hists_mc_proj.push_back(pMC);

            int first_data_bin = -1, last_data_bin = -1;
            for (int b = 1; b <= pData->GetNbinsX(); ++b) {
                if (pData->GetBinContent(b) > 0.0) {
                    if (first_data_bin == -1) first_data_bin = b;
                    last_data_bin = b;
                }
            }

            TGraphErrors* gr_MC = new TGraphErrors();
            graphs_mc.push_back(gr_MC);
            int np = 0;
            if (first_data_bin != -1 && last_data_bin != -1) {
                const double q2_active_min = pData->GetXaxis()->GetBinCenter(first_data_bin);
                const double q2_active_max = pData->GetXaxis()->GetBinCenter(last_data_bin);
                const double cut_threshold = 0.03 * pMC->GetMaximum();

                for (int b = 1; b <= pMC->GetNbinsX(); ++b) {
                    const double q2_c = pMC->GetXaxis()->GetBinCenter(b);
                    if (q2_c >= q2_active_min - 1e-4 && q2_c <= q2_active_max + 1e-4) {
                        const double val = pMC->GetBinContent(b);
                        if (val > cut_threshold) {
                            gr_MC->SetPoint(np, q2_c, val);
                            gr_MC->SetPointError(np, 0.0, pMC->GetBinError(b));
                            ++np;
                        }
                    }
                }
            }

            gr_MC->SetFillColor(kBlue - 9);
            gr_MC->SetFillStyle(1001);
            gr_MC->SetLineColor(kBlue - 9);
            gr_MC->SetLineWidth(0);

            pData->SetMarkerStyle(20);
            pData->SetMarkerSize(1.2);
            pData->SetMarkerColor(kBlack);
            pData->SetLineColor(kBlack);
            pData->SetLineWidth(2);
            pData->SetStats(false);
            pData->SetTitle("");

            pData_for_leg = pData;
            gr_MC_for_leg = gr_MC;

            if (!first_drawn) {
                TH1* frame = c.DrawFrame(4.0, 3e3, 800.0, 1e8);
                frame->GetXaxis()->SetTitle("Q^{2} [GeV^{2}]");
                frame->GetYaxis()->SetTitle("2^{i} #sigma_{r}(x_{Bj}, Q^{2})");
                frame->GetXaxis()->SetLabelSize(0.04);
                frame->GetYaxis()->SetLabelSize(0.04);
                frame->GetXaxis()->SetTitleSize(0.05);
                frame->GetYaxis()->SetTitleSize(0.05);
                frame->GetXaxis()->SetTitleOffset(1.1);
                frame->GetYaxis()->SetTitleOffset(1.3);
                first_drawn = true;
            }
            gr_MC->Draw("C3 same");
            pData->Draw("pe same");

            // Locate position of last populated bin for slice annotation
            int last_bin = -1;
            for (int b = pData->GetNbinsX(); b >= 1; --b) {
                if (pData->GetBinContent(b) > 0.0) { last_bin = b; break; }
            }
            if (last_bin != -1) {
                const double x_val = pData->GetXaxis()->GetBinUpEdge(last_bin);
                const double y_val = pData->GetBinContent(last_bin);
                const int exp_i    = nXbj - i;
                labels.push_back({x_val, y_val, Form("x_{Bj} #in [%.4f, %.4f]  (i=%d)", xbjMin, xbjMax, exp_i)});
            }
        }

        // Draw slice annotations in data coordinates
        for (const auto& lbl : labels) {
            TLatex* tex = new TLatex(lbl.data_x * 1.05, lbl.data_y, lbl.text.c_str());
            tex->SetTextSize(0.016);
            tex->SetTextColor(kBlack);
            tex->SetTextFont(62);
            tex->SetTextAlign(12);
            tex->Draw();
            latex_labels.push_back(tex);
        }

        TLegend* leg = nullptr;
        if (first_drawn && pData_for_leg && gr_MC_for_leg) {
            leg = new TLegend(0.48, 0.72, 0.94, 0.88);
            leg->SetBorderSize(1);
            leg->SetFillStyle(1);
            leg->SetTextFont(42);
            leg->SetTextSize(0.020);
            leg->SetHeader("#int L dt = 1 fb^{-1}");
            leg->AddEntry(pData_for_leg, Form("Data (stat. #oplus syst. [%.1f%%])", syst.getTotSystFrac() * 100.0), "pe");
            leg->AddEntry(gr_MC_for_leg, "Rapgap 3.310", "f");
            leg->Draw();
        }

        if (gSystem->AccessPathName(logoPath.c_str()) == 0) DrawEPICHeader(&c, logoPath, rootFileName);
        c.SaveAs((outdir + "/inclusive_reduced_cross_section_vs_Q2.png").c_str());

        if (leg) delete leg;
        for (auto* g : graphs_mc) delete g;
        for (auto* h : hists_data_proj) delete h;
        for (auto* h : hists_mc_proj) delete h;
        for (auto* t : latex_labels) delete t;
    }

    // --------------------------------------------------------------------------
    // PLOT 2: Detector Acceptance vs. Q2 across x_Bj Slices (4 x 3 Grid)
    // --------------------------------------------------------------------------
    {
        constexpr int nPadsX = 4, nPadsY = 3, nPadsTotal = nPadsX * nPadsY;

        TCanvas cAcc("c_acc", "", 1600, 1200);
        TPad* pPlots = new TPad("pPlotsAcc", "", 0.0, 0.0, 1.0, 0.88);
        pPlots->SetFillStyle(4000);
        pPlots->Draw();
        pPlots->Divide(nPadsX, nPadsY);

        bool has_drawn = false;
        std::vector<TH1D*> hists_acc;
        int pad_idx = 0;

        for (int iXbj = 1; iXbj <= nXbj && pad_idx < nPadsTotal; ++iXbj) {
            const double xbjMin = h_Acceptance->GetYaxis()->GetBinLowEdge(iXbj);
            const double xbjMax = h_Acceptance->GetYaxis()->GetBinUpEdge(iXbj);

            TH1D* pAcc = h_Acceptance->ProjectionX(Form("proj_acc_xbj_%d", iXbj), iXbj, iXbj);
            pAcc->SetDirectory(nullptr);

            double sumAcc = 0.0;
            for (int b = 1; b <= pAcc->GetNbinsX(); ++b) sumAcc += pAcc->GetBinContent(b);
            if (sumAcc == 0.0) { delete pAcc; continue; }

            hists_acc.push_back(pAcc);
            pPlots->cd(++pad_idx);
            gPad->SetLogx();
            gPad->SetLeftMargin(0.15);
            gPad->SetRightMargin(0.06);
            gPad->SetBottomMargin(0.14);
            gPad->SetTopMargin(0.12);

            pAcc->SetMarkerColor(kRed + 1);
            pAcc->SetLineColor(kRed + 1);
            pAcc->SetMarkerStyle(20);
            pAcc->SetMarkerSize(1.0);
            pAcc->SetLineWidth(2);
            pAcc->SetStats(false);
            pAcc->SetTitle("");
            pAcc->SetMinimum(0.0);
            pAcc->SetMaximum(1.2);
            pAcc->GetYaxis()->SetTitle("Acceptance");
            pAcc->GetXaxis()->SetTitle("Q^{2} [GeV^{2}]");
            pAcc->GetXaxis()->SetLabelSize(0.04);
            pAcc->GetYaxis()->SetLabelSize(0.04);
            pAcc->GetXaxis()->SetTitleSize(0.05);
            pAcc->GetYaxis()->SetTitleSize(0.05);
            pAcc->GetXaxis()->SetTitleOffset(1.1);
            pAcc->GetYaxis()->SetTitleOffset(1.3);
            pAcc->Draw("pe");

            TLatex lat;
            lat.SetNDC();
            lat.SetTextFont(62);
            lat.SetTextSize(0.025);
            lat.DrawLatex(0.18, 0.83, Form("x_{Bj} #in [%.4f, %.4f]", xbjMin, xbjMax));
            has_drawn = true;
        }

        if (has_drawn) {
            cAcc.cd(0);
            if (gSystem->AccessPathName(logoPath.c_str()) == 0) DrawEPICHeader(&cAcc, logoPath, rootFileName);
            cAcc.SaveAs((outdir + "/acceptance_vs_Q2.png").c_str());
        }
        for (auto* h : hists_acc) delete h;
        delete pPlots;
    }

    // --------------------------------------------------------------------------
    // PLOT 3: Measured Event Yield Scaled to 1 fb^-1 vs. Q2 (4 x 3 Grid)
    // --------------------------------------------------------------------------
    {
        constexpr int nPadsX = 4, nPadsY = 3, nPadsTotal = nPadsX * nPadsY;

        TCanvas cYield("c_yield", "", 1600, 1200);
        TPad* pPlotsY = new TPad("pPlotsYield", "", 0.0, 0.0, 1.0, 0.88);
        pPlotsY->SetFillStyle(4000);
        pPlotsY->Draw();
        pPlotsY->Divide(nPadsX, nPadsY);

        bool has_drawn = false;
        std::vector<TH1D*> hists_yield;
        int pad_idx = 0;

        for (int iXbj = 1; iXbj <= nXbj && pad_idx < nPadsTotal; ++iXbj) {
            const double xbjMin = h_Yield_Data->GetYaxis()->GetBinLowEdge(iXbj);
            const double xbjMax = h_Yield_Data->GetYaxis()->GetBinUpEdge(iXbj);

            TH1D* pYield = h_Yield_Data->ProjectionX(Form("proj_yield_xbj_%d", iXbj), iXbj, iXbj);
            pYield->SetDirectory(nullptr);

            double sumY = 0.0;
            for (int b = 1; b <= pYield->GetNbinsX(); ++b) sumY += pYield->GetBinContent(b);
            if (sumY == 0.0) { delete pYield; continue; }

            hists_yield.push_back(pYield);
            pPlotsY->cd(++pad_idx);
            gPad->SetLogx();
            gPad->SetLogy();
            gPad->SetLeftMargin(0.15);
            gPad->SetRightMargin(0.06);
            gPad->SetBottomMargin(0.14);
            gPad->SetTopMargin(0.12);

            const double maxVal = pYield->GetMaximum();
            pYield->SetMaximum(maxVal * 5.0);

            double minVal = 1e99;
            for (int b = 1; b <= pYield->GetNbinsX(); ++b) {
                if (pYield->GetBinContent(b) > 0.0 && pYield->GetBinContent(b) < minVal) {
                    minVal = pYield->GetBinContent(b);
                }
            }
            if (minVal == 1e99) minVal = 0.1;
            pYield->SetMinimum(minVal * 0.2);

            pYield->SetMarkerColor(kBlack);
            pYield->SetLineColor(kBlack);
            pYield->SetMarkerStyle(20);
            pYield->SetMarkerSize(1.0);
            pYield->SetLineWidth(2);
            pYield->SetStats(false);
            pYield->SetTitle("");
            pYield->GetYaxis()->SetTitle("d^{2}N / (dQ^{2} dx_{Bj}) [GeV^{-2}]");
            pYield->GetXaxis()->SetTitle("Q^{2} [GeV^{2}]");
            pYield->GetXaxis()->SetLabelSize(0.04);
            pYield->GetYaxis()->SetLabelSize(0.04);
            pYield->GetXaxis()->SetTitleSize(0.05);
            pYield->GetYaxis()->SetTitleSize(0.05);
            pYield->GetXaxis()->SetTitleOffset(1.1);
            pYield->GetYaxis()->SetTitleOffset(1.3);
            pYield->Draw("pe");

            TLatex lat;
            lat.SetNDC();
            lat.SetTextFont(42);
            lat.SetTextSize(0.043);
            lat.DrawLatex(0.18, 0.83, Form("x_{Bj} #in [%.4f, %.4f]", xbjMin, xbjMax));
            has_drawn = true;
        }

        if (has_drawn) {
            cYield.cd(0);
            if (gSystem->AccessPathName(logoPath.c_str()) == 0) DrawEPICHeader(&cYield, logoPath, rootFileName);
            cYield.SaveAs((outdir + "/yield_vs_Q2.png").c_str());
        }
        for (auto* h : hists_yield) delete h;
        delete pPlotsY;
    }

    std::cout << "All cross section and acceptance results successfully saved to " << outdir << "/\n";

    delete h_truth;
    delete h_reco_MC;
    delete h_reco_data;
    delete h_sum_y_truth;
    delete h_sum_y_data;
    delete h_truth_fine;
    delete h_sum_y_truth_fine;
    delete h_sigma_Final;
    delete h_sigma_MC;
    delete h_sigma_MC_fine;
    delete h_Acceptance;
    delete h_Yield_Data;

    fIn->Close();
    delete fIn;

    return 0;
}
