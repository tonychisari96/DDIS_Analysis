// ==============================================================================
// MultidimentionalRes.cpp
//
// Generates multidimensional 2D and 3D phase-space resolution summary grids
// for diffractive DIS kinematic variables (Q^2, beta, x_pom) across active bins.
// Evaluates relative resolution distributions (RMS, bin width / RMS ratio, and
// visual crossbars) for forward proton tagging reconstructions against MC truth.
//
// Compilation:
//   g++ src/MultidimentionalRes.cpp -Iinclude -lyaml-cpp -o MultidimentionalRes $(root-config --cflags --glibs)
//
// Usage:
//   ./MultidimentionalRes <skimmed_file.root> <config.yaml>
// ==============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "TCanvas.h"
#include "TError.h"
#include "TFile.h"
#include "TH1.h"
#include "TH2.h"
#include "TLatex.h"
#include "TLine.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TTree.h"

#include "PlotHeader.hpp"

// ------------------------------------------------------------------------------
// Constants & Utility Functions
// ------------------------------------------------------------------------------

static constexpr float BADVAL = -999.0f;
static inline bool good(float x) { return std::isfinite(x) && x != BADVAL; }

// Calculates relative resolution (reco - truth) / truth
static inline float relres(float reco, float truth) {
    if (!good(reco) || !good(truth) || std::abs(truth) < 1e-12f) return BADVAL;
    return (reco - truth) / truth;
}

// Finds the 0-based bin index for val inside an ordered vector of edges
static inline int FindBinIndex(const std::vector<double>& edges, double val) {
    if (val < edges.front() || val >= edges.back()) return -1;
    auto it = std::upper_bound(edges.begin(), edges.end(), val);
    return static_cast<int>(std::distance(edges.begin(), it)) - 1;
}

// 3D Phase space bin definition
struct Bin3D {
    int bin_id;
    double Q2_min, Q2_max;
    double xpom_min, xpom_max;
    double beta_min, beta_max;
};

static constexpr int NTAGGERS = 1;
static const std::array<std::string, NTAGGERS> TNAME = {"Both"};

// ------------------------------------------------------------------------------
// Grid Visualization Engine
// ------------------------------------------------------------------------------

// Renders an entire 2D resolution table grid with RMS metrics, ratios, and visual crossbars
static void DrawResolutionPlot(
    const std::string& canvas_name,
    const std::string& x_title,
    const std::string& y_title,
    int n_x, int n_y,
    const std::vector<double>& bins_x,
    const std::vector<double>& bins_y,
    const std::string& var_x_name,
    const std::string& var_y_name,
    const std::function<int(int, int)>& get_bin_id,
    const std::function<TH1*(int, int)>& get_h_x,
    const std::function<TH1*(int, int)>& get_h_y,
    const std::string& tagger_str,
    const std::string& slice_title,
    const std::string& out_filepath,
    const std::string& infile) {

    const int CELL_W        = 320;
    const int CELL_H        = 220;
    const int MARGIN_LEFT   = 160;
    const int MARGIN_RIGHT  = 80;
    const int MARGIN_TOP    = 180;
    const int MARGIN_BOTTOM = 140;

    const int c_w = n_x * CELL_W + MARGIN_LEFT + MARGIN_RIGHT;
    const int c_h = n_y * CELL_H + MARGIN_TOP + MARGIN_BOTTOM;

    TCanvas c(canvas_name.c_str(), "", c_w, c_h);
    c.SetLeftMargin(static_cast<double>(MARGIN_LEFT) / c_w);
    c.SetRightMargin(static_cast<double>(MARGIN_RIGHT) / c_w);
    c.SetTopMargin(static_cast<double>(MARGIN_TOP) / c_h);
    c.SetBottomMargin(static_cast<double>(MARGIN_BOTTOM) / c_h);

    TH2D frame(Form("frame_%s", canvas_name.c_str()),
               Form(";%s;%s", x_title.c_str(), y_title.c_str()),
               n_x, 0.0, static_cast<double>(n_x), n_y, 0.0, static_cast<double>(n_y));
    frame.SetMinimum(0.0);
    frame.SetMaximum(1.0);

    for (int i = 0; i < n_x; ++i) frame.GetXaxis()->SetBinLabel(i + 1, Form("%d", i));
    for (int j = 0; j < n_y; ++j) frame.GetYaxis()->SetBinLabel(j + 1, Form("%d", j));

    frame.GetXaxis()->SetLabelFont(63);
    frame.GetXaxis()->SetLabelSize(26);
    frame.GetXaxis()->SetTitleFont(63);
    frame.GetXaxis()->SetTitleSize(34);
    frame.GetXaxis()->SetTitleOffset(1.3);

    frame.GetYaxis()->SetLabelFont(63);
    frame.GetYaxis()->SetLabelSize(26);
    frame.GetYaxis()->SetTitleFont(63);
    frame.GetYaxis()->SetTitleSize(34);
    frame.GetYaxis()->SetTitleOffset(1.2);
    frame.Draw("axis");

    std::vector<TLine*> lines_to_clean;

    // Draw grid divider lines
    for (int i = 0; i <= n_x; ++i) {
        TLine* l = new TLine(static_cast<double>(i), 0.0, static_cast<double>(i), static_cast<double>(n_y));
        l->SetLineStyle(3);
        l->SetLineColor(kGray + 1);
        l->Draw();
        lines_to_clean.push_back(l);
    }
    for (int j = 0; j <= n_y; ++j) {
        TLine* l = new TLine(0.0, static_cast<double>(j), static_cast<double>(n_x), static_cast<double>(j));
        l->SetLineStyle(3);
        l->SetLineColor(kGray + 1);
        l->Draw();
        lines_to_clean.push_back(l);
    }

    // Render resolution metrics and visual bars for each active cell
    for (int i = 0; i < n_x; ++i) {
        const double xcen_phys = 0.5 * (bins_x[i] + bins_x[i + 1]);
        const double width_x   = bins_x[i + 1] - bins_x[i];

        for (int j = 0; j < n_y; ++j) {
            const int bid = get_bin_id(i, j);
            if (bid < 0) continue;

            const double ycen_phys = 0.5 * (bins_y[j] + bins_y[j + 1]);
            const double width_y   = bins_y[j + 1] - bins_y[j];

            TH1* hx = get_h_x(i, j);
            TH1* hy = get_h_y(i, j);
            const double entries = hx ? hx->GetEntries() : 0.0;

            // 1. Bin ID and event count
            TLatex t_id;
            t_id.SetTextAlign(12);
            t_id.SetTextFont(63);
            t_id.SetTextSize(22);
            t_id.SetTextColor(kBlack);
            t_id.DrawLatex(static_cast<double>(i) + 0.04, static_cast<double>(j) + 0.88, Form("ID: %d", bid));

            if (entries > 0.0) {
                TLatex t_n;
                t_n.SetTextAlign(32);
                t_n.SetTextFont(43);
                t_n.SetTextSize(20);
                t_n.SetTextColor(kGray + 3);
                t_n.DrawLatex(static_cast<double>(i) + 0.96, static_cast<double>(j) + 0.88, Form("N: %.0f", entries));

                const double rms_x = hx->GetRMS();
                const double rms_y = hy ? hy->GetRMS() : 0.0;

                const double rms_abs_x = rms_x * xcen_phys;
                const double ratio_x   = (rms_abs_x > 0.0) ? (width_x / rms_abs_x) : 0.0;

                const double rms_abs_y = rms_y * ycen_phys;
                const double ratio_y   = (rms_abs_y > 0.0) ? (width_y / rms_abs_y) : 0.0;

                // 2. Variable X RMS (Blue)
                TLatex t_x_rms;
                t_x_rms.SetTextAlign(12);
                t_x_rms.SetTextFont(63);
                t_x_rms.SetTextSize(22);
                t_x_rms.SetTextColor(kBlue + 2);
                std::string rms_x_str = (rms_x < 0.001) ? Form("RMS = %.4g", rms_x) : Form("RMS = %.3f", rms_x);
                t_x_rms.DrawLatex(static_cast<double>(i) + 0.04, static_cast<double>(j) + 0.72, rms_x_str.c_str());

                TLatex t_x_rat;
                t_x_rat.SetTextAlign(32);
                t_x_rat.SetTextFont(63);
                t_x_rat.SetTextSize(22);
                t_x_rat.SetTextColor(kBlue + 2);
                t_x_rat.DrawLatex(static_cast<double>(i) + 0.96, static_cast<double>(j) + 0.72, Form("%.0f RMS", ratio_x));

                // 3. Variable Y RMS (Red)
                TLatex t_y_rms;
                t_y_rms.SetTextAlign(12);
                t_y_rms.SetTextFont(63);
                t_y_rms.SetTextSize(22);
                t_y_rms.SetTextColor(kRed + 2);
                std::string rms_y_str = (rms_y < 0.001) ? Form("RMS = %.4g", rms_y) : Form("RMS = %.3f", rms_y);
                t_y_rms.DrawLatex(static_cast<double>(i) + 0.04, static_cast<double>(j) + 0.58, rms_y_str.c_str());

                TLatex t_y_rat;
                t_y_rat.SetTextAlign(32);
                t_y_rat.SetTextFont(63);
                t_y_rat.SetTextSize(22);
                t_y_rat.SetTextColor(kRed + 2);
                t_y_rat.DrawLatex(static_cast<double>(i) + 0.96, static_cast<double>(j) + 0.58, Form("%.0f RMS", ratio_y));

                // 4. Center Crossbars
                const double x_pos = static_cast<double>(i) + 0.5;
                const double y_pos = static_cast<double>(j) + 0.38;

                const double len_x = std::min(0.85, rms_abs_x / width_x);
                if (len_x > 0.0) {
                    const double xlo = x_pos - 0.5 * len_x;
                    const double xhi = x_pos + 0.5 * len_x;

                    TLine* lx = new TLine(xlo, y_pos, xhi, y_pos);
                    lx->SetLineColor(kBlue + 1); lx->SetLineWidth(3); lx->Draw();
                    lines_to_clean.push_back(lx);

                    TLine* lxt1 = new TLine(xlo, y_pos - 0.05, xlo, y_pos + 0.05);
                    lxt1->SetLineColor(kBlue + 1); lxt1->SetLineWidth(3); lxt1->Draw();
                    lines_to_clean.push_back(lxt1);

                    TLine* lxt2 = new TLine(xhi, y_pos - 0.05, xhi, y_pos + 0.05);
                    lxt2->SetLineColor(kBlue + 1); lxt2->SetLineWidth(3); lxt2->Draw();
                    lines_to_clean.push_back(lxt2);
                }

                const double len_y = std::min(0.85, rms_abs_y / width_y);
                if (len_y > 0.0) {
                    const double ylo = y_pos - 0.5 * len_y * (220.0 / 320.0);
                    const double yhi = y_pos + 0.5 * len_y * (220.0 / 320.0);

                    TLine* ly = new TLine(x_pos, ylo, x_pos, yhi);
                    ly->SetLineColor(kRed + 1); ly->SetLineWidth(3); ly->Draw();
                    lines_to_clean.push_back(ly);

                    TLine* lyt1 = new TLine(x_pos - 0.035, ylo, x_pos + 0.035, ylo);
                    lyt1->SetLineColor(kRed + 1); lyt1->SetLineWidth(3); lyt1->Draw();
                    lines_to_clean.push_back(lyt1);

                    TLine* lyt2 = new TLine(x_pos - 0.035, yhi, x_pos + 0.035, yhi);
                    lyt2->SetLineColor(kRed + 1); lyt2->SetLineWidth(3); lyt2->Draw();
                    lines_to_clean.push_back(lyt2);
                }

                // 5. Physical Range Labels
                const std::string range_x_str = Form("%s: [%.3g, %.3g]", var_x_name.c_str(), bins_x[i], bins_x[i + 1]);
                const std::string range_y_str = Form("%s: [%.3g, %.3g]", var_y_name.c_str(), bins_y[j], bins_y[j + 1]);

                TLatex t_rx;
                t_rx.SetTextAlign(12);
                t_rx.SetTextFont(43);
                t_rx.SetTextSize(18);
                t_rx.SetTextColor(kGray + 3);
                t_rx.DrawLatex(static_cast<double>(i) + 0.04, static_cast<double>(j) + 0.12, range_x_str.c_str());

                TLatex t_ry;
                t_ry.SetTextAlign(32);
                t_ry.SetTextFont(43);
                t_ry.SetTextSize(18);
                t_ry.SetTextColor(kGray + 3);
                t_ry.DrawLatex(static_cast<double>(i) + 0.96, static_cast<double>(j) + 0.12, range_y_str.c_str());
            }
        }
    }

    const std::string simCamp = ExtractSimulationCampaignFromFilename(infile);
    const std::string campTag = simCamp.empty() ? "26.07.1" : simCamp;
    const std::string taggerDesc = (tagger_str == "RP") ? "Roman Pots" : ((tagger_str == "B0") ? "B0 Tracker" : "Both (RP & B0)");

    DrawEPICHeader(&c, "ePIC_logo.png", infile, Form("Simulation %s (%s)", campTag.c_str(), taggerDesc.c_str()));

    if (!slice_title.empty()) {
        TLatex tSlice;
        tSlice.SetNDC();
        tSlice.SetTextAlign(22);
        tSlice.SetTextFont(63);
        tSlice.SetTextSize(34);
        tSlice.DrawLatex(0.68, 1.0 - 0.5 * (static_cast<double>(MARGIN_TOP) / c_h), slice_title.c_str());
    }

    c.SaveAs(out_filepath.c_str());
    for (auto* l : lines_to_clean) delete l;
}

// ------------------------------------------------------------------------------
// Main Execution
// ------------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./MultidimentionalRes <skimmed.root> <config.yaml>\n";
        return 1;
    }

    gErrorIgnoreLevel = kWarning;
    const std::string infile   = argv[1];
    const std::string yamlFile = argv[2];

    // Load active phase-space bins from YAML
    YAML::Node root;
    try {
        root = YAML::LoadFile(yamlFile);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: Failed to load YAML: " << e.what() << "\n";
        return 1;
    }

    bool use_B0 = true;
    YAML::Node cNode = root["cuts"] ? root["cuts"] : root;
    if (cNode["use_B0"])          use_B0 = cNode["use_B0"].as<bool>();
    else if (cNode["enable_B0"])  use_B0 = cNode["enable_B0"].as<bool>();
    else if (cNode["disable_B0"]) use_B0 = !cNode["disable_B0"].as<bool>();
    else if (root["use_B0"])      use_B0 = root["use_B0"].as<bool>();
    else if (root["enable_B0"])   use_B0 = root["enable_B0"].as<bool>();
    else if (root["disable_B0"])  use_B0 = !root["disable_B0"].as<bool>();
    std::cout << "MultidimentionalRes B0 tagger status: " << (use_B0 ? "ENABLED" : "DISABLED") << "\n";

    const bool is_3d = root["3D_bins"] && root["3D_bins"].IsSequence();
    const bool has_2d = root["Q2_beta_2D_bins"]   && root["Q2_beta_2D_bins"].IsSequence() &&
                        root["Q2_xpom_2D_bins"]   && root["Q2_xpom_2D_bins"].IsSequence() &&
                        root["xpom_beta_2D_bins"] && root["xpom_beta_2D_bins"].IsSequence();

    if (!is_3d && !has_2d) {
        std::cerr << "Error: No valid 2D or 3D bins found in YAML: " << yamlFile << "\n";
        return 1;
    }

    // Extract energy tag (e.g. "10x100") from filename
    auto extractEnergyTag = [](const std::string& path) -> std::string {
        size_t slash = path.rfind('/');
        std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
        size_t s = fname.find('_');
        size_t e = fname.rfind('_');
        if (s != std::string::npos && e != std::string::npos && s != e) return fname.substr(s + 1, e - s - 1);
        return "unknown";
    };

    const std::string energyTag = extractEnergyTag(infile);
    const std::string outdir_3d = energyTag + "/MultiRes/3D";
    const std::string outdir_2d = energyTag + "/MultiRes/2D";
    if (is_3d)  gSystem->mkdir(outdir_3d.c_str(), kTRUE);
    if (has_2d) gSystem->mkdir(outdir_2d.c_str(), kTRUE);

    // Extract 3D bin boundaries
    std::set<double> q2_edges_3d, beta_edges_3d, xpom_edges_3d;
    if (is_3d) {
        for (auto b : root["3D_bins"]) {
            q2_edges_3d.insert(b["Q2_min"].as<double>());
            q2_edges_3d.insert(b["Q2_max"].as<double>());
            beta_edges_3d.insert(b["beta_min"].as<double>());
            beta_edges_3d.insert(b["beta_max"].as<double>());
            xpom_edges_3d.insert(b["xpom_min"].as<double>());
            xpom_edges_3d.insert(b["xpom_max"].as<double>());
        }
    }

    std::vector<double> q2_bins_3d(q2_edges_3d.begin(), q2_edges_3d.end());
    std::vector<double> beta_bins_3d(beta_edges_3d.begin(), beta_edges_3d.end());
    std::vector<double> xpom_bins_3d(xpom_edges_3d.begin(), xpom_edges_3d.end());

    // Extract 2D bin boundaries
    std::set<double> q2_edges_2d, beta_edges_2d, xpom_edges_2d;
    if (has_2d) {
        for (auto b : root["Q2_beta_2D_bins"]) {
            q2_edges_2d.insert(b["Q2_min"].as<double>());
            q2_edges_2d.insert(b["Q2_max"].as<double>());
            beta_edges_2d.insert(b["beta_min"].as<double>());
            beta_edges_2d.insert(b["beta_max"].as<double>());
        }
        for (auto b : root["Q2_xpom_2D_bins"]) {
            q2_edges_2d.insert(b["Q2_min"].as<double>());
            q2_edges_2d.insert(b["Q2_max"].as<double>());
            xpom_edges_2d.insert(b["xpom_min"].as<double>());
            xpom_edges_2d.insert(b["xpom_max"].as<double>());
        }
        for (auto b : root["xpom_beta_2D_bins"]) {
            xpom_edges_2d.insert(b["xpom_min"].as<double>());
            xpom_edges_2d.insert(b["xpom_max"].as<double>());
            beta_edges_2d.insert(b["beta_min"].as<double>());
            beta_edges_2d.insert(b["beta_max"].as<double>());
        }
    }

    const int n_q2_3d   = q2_bins_3d.empty()   ? 0 : static_cast<int>(q2_bins_3d.size()) - 1;
    const int n_beta_3d = beta_bins_3d.empty() ? 0 : static_cast<int>(beta_bins_3d.size()) - 1;
    const int n_xpom_3d = xpom_bins_3d.empty() ? 0 : static_cast<int>(xpom_bins_3d.size()) - 1;

    std::vector<double> q2_bins_2d(q2_edges_2d.begin(), q2_edges_2d.end());
    std::vector<double> beta_bins_2d(beta_edges_2d.begin(), beta_edges_2d.end());
    std::vector<double> xpom_bins_2d(xpom_edges_2d.begin(), xpom_edges_2d.end());

    const int n_q2_2d   = q2_bins_2d.empty()   ? 0 : static_cast<int>(q2_bins_2d.size()) - 1;
    const int n_beta_2d = beta_bins_2d.empty() ? 0 : static_cast<int>(beta_bins_2d.size()) - 1;
    const int n_xpom_2d = xpom_bins_2d.empty() ? 0 : static_cast<int>(xpom_bins_2d.size()) - 1;

    // Map active bin indices
    std::vector<std::vector<int>> active_2d_q2_beta;
    std::vector<std::vector<int>> active_2d_q2_xpom;
    std::vector<std::vector<int>> active_2d_xpom_beta;
    std::vector<std::vector<std::vector<int>>> active_3d;

    if (is_3d) {
        active_3d.assign(n_q2_3d, std::vector<std::vector<int>>(n_beta_3d, std::vector<int>(n_xpom_3d, -1)));
        for (auto b : root["3D_bins"]) {
            const double Q2_mid   = 0.5 * (b["Q2_min"].as<double>() + b["Q2_max"].as<double>());
            const double beta_mid = 0.5 * (b["beta_min"].as<double>() + b["beta_max"].as<double>());
            const double xpom_mid = 0.5 * (b["xpom_min"].as<double>() + b["xpom_max"].as<double>());
            const int iq2   = FindBinIndex(q2_bins_3d, Q2_mid);
            const int ibeta = FindBinIndex(beta_bins_3d, beta_mid);
            const int ixpom = FindBinIndex(xpom_bins_3d, xpom_mid);
            if (iq2 >= 0 && ibeta >= 0 && ixpom >= 0) {
                active_3d[iq2][ibeta][ixpom] = b["bin_id"].as<int>();
            }
        }
        std::cout << "Loaded active 3D bins from YAML\n";
    }

    if (has_2d) {
        active_2d_q2_beta.assign(n_q2_2d, std::vector<int>(n_beta_2d, -1));
        for (auto b : root["Q2_beta_2D_bins"]) {
            const double Q2_mid   = 0.5 * (b["Q2_min"].as<double>() + b["Q2_max"].as<double>());
            const double beta_mid = 0.5 * (b["beta_min"].as<double>() + b["beta_max"].as<double>());
            const int iq2   = FindBinIndex(q2_bins_2d, Q2_mid);
            const int ibeta = FindBinIndex(beta_bins_2d, beta_mid);
            if (iq2 >= 0 && ibeta >= 0) active_2d_q2_beta[iq2][ibeta] = b["bin_id"].as<int>();
        }

        active_2d_q2_xpom.assign(n_q2_2d, std::vector<int>(n_xpom_2d, -1));
        for (auto b : root["Q2_xpom_2D_bins"]) {
            const double Q2_mid   = 0.5 * (b["Q2_min"].as<double>() + b["Q2_max"].as<double>());
            const double xpom_mid = 0.5 * (b["xpom_min"].as<double>() + b["xpom_max"].as<double>());
            const int iq2   = FindBinIndex(q2_bins_2d, Q2_mid);
            const int ixpom = FindBinIndex(xpom_bins_2d, xpom_mid);
            if (iq2 >= 0 && ixpom >= 0) active_2d_q2_xpom[iq2][ixpom] = b["bin_id"].as<int>();
        }

        active_2d_xpom_beta.assign(n_xpom_2d, std::vector<int>(n_beta_2d, -1));
        for (auto b : root["xpom_beta_2D_bins"]) {
            const double xpom_mid = 0.5 * (b["xpom_min"].as<double>() + b["xpom_max"].as<double>());
            const double beta_mid = 0.5 * (b["beta_min"].as<double>() + b["beta_max"].as<double>());
            const int ixpom = FindBinIndex(xpom_bins_2d, xpom_mid);
            const int ibeta = FindBinIndex(beta_bins_2d, beta_mid);
            if (ixpom >= 0 && ibeta >= 0) active_2d_xpom_beta[ixpom][ibeta] = b["bin_id"].as<int>();
        }
        std::cout << "Loaded active 2D bins from YAML\n";
    }

    TFile* fin = TFile::Open(infile.c_str(), "READ");
    if (!fin || fin->IsZombie()) {
        std::cerr << "Error opening file: " << infile << "\n";
        return 1;
    }

    TTree* tr = dynamic_cast<TTree*>(fin->Get("Events"));
    if (!tr) tr = dynamic_cast<TTree*>(fin->Get("events"));
    if (!tr) {
        std::cerr << "Error: TTree 'Events'/'events' not found\n";
        fin->Close();
        delete fin;
        return 1;
    }

    float Q2_truth  = BADVAL, Q2_EM   = BADVAL;
    float xL_truth  = BADVAL, xL_RP   = BADVAL, xL_B0 = BADVAL;
    float xbj_EM    = BADVAL, xbj_truth = BADVAL;
    Bool_t passAllCuts = false;

    const bool isSteered = (tr->GetBranch("Q2_gen") != nullptr);
    tr->SetBranchStatus("*", 0);

    auto attachBranch = [&](const char* name, void* addr) {
        if (tr->GetBranch(name)) {
            tr->SetBranchStatus(name, 1);
            tr->SetBranchAddress(name, addr);
        }
    };

    if (isSteered) {
        std::cout << "Input dataset: Steered format (Q2_gen, Q2, xL_gen, xL_RP, xL_B0, xbj, x_gen)\n";
        attachBranch("Q2_gen",      &Q2_truth);
        attachBranch("Q2",          &Q2_EM);
        attachBranch("xL_gen",      &xL_truth);
        attachBranch("xL_RP",       &xL_RP);
        attachBranch("xL_B0",       &xL_B0);
        attachBranch("xbj",         &xbj_EM);
        attachBranch("x_gen",       &xbj_truth);
        attachBranch("passAllCuts", &passAllCuts);
    } else {
        std::cout << "Input dataset: Skimmed format (Q2_truth, Q2_EM, xL_truth, xL_RP, xL_B0, x_EM, x_truth)\n";
        attachBranch("Q2_truth", &Q2_truth);
        attachBranch("Q2_EM",    &Q2_EM);
        attachBranch("xL_truth", &xL_truth);
        attachBranch("xL_RP",    &xL_RP);
        attachBranch("xL_B0",    &xL_B0);
        attachBranch("x_EM",     &xbj_EM);
        attachBranch("x_truth",  &xbj_truth);
    }

    // Book resolution histograms
    std::vector<std::vector<std::vector<TH1D*>>> h_q2_beta_q2;
    std::vector<std::vector<std::vector<TH1D*>>> h_q2_beta_beta;
    std::vector<std::vector<std::vector<TH1D*>>> h_q2_xpom_q2;
    std::vector<std::vector<std::vector<TH1D*>>> h_q2_xpom_xpom;
    std::vector<std::vector<std::vector<TH1D*>>> h_xpom_beta_xpom;
    std::vector<std::vector<std::vector<TH1D*>>> h_xpom_beta_beta;

    if (has_2d) {
        h_q2_beta_q2.assign(NTAGGERS, std::vector<std::vector<TH1D*>>(n_q2_2d, std::vector<TH1D*>(n_beta_2d, nullptr)));
        h_q2_beta_beta.assign(NTAGGERS, std::vector<std::vector<TH1D*>>(n_q2_2d, std::vector<TH1D*>(n_beta_2d, nullptr)));
        h_q2_xpom_q2.assign(NTAGGERS, std::vector<std::vector<TH1D*>>(n_q2_2d, std::vector<TH1D*>(n_xpom_2d, nullptr)));
        h_q2_xpom_xpom.assign(NTAGGERS, std::vector<std::vector<TH1D*>>(n_q2_2d, std::vector<TH1D*>(n_xpom_2d, nullptr)));
        h_xpom_beta_xpom.assign(NTAGGERS, std::vector<std::vector<TH1D*>>(n_xpom_2d, std::vector<TH1D*>(n_beta_2d, nullptr)));
        h_xpom_beta_beta.assign(NTAGGERS, std::vector<std::vector<TH1D*>>(n_xpom_2d, std::vector<TH1D*>(n_beta_2d, nullptr)));
    }

    std::vector<std::vector<std::vector<std::vector<TH1D*>>>> h_3d_q2;
    std::vector<std::vector<std::vector<std::vector<TH1D*>>>> h_3d_beta;
    std::vector<std::vector<std::vector<std::vector<TH1D*>>>> h_3d_xpom;

    if (is_3d) {
        h_3d_q2.assign(NTAGGERS, std::vector<std::vector<std::vector<TH1D*>>>(n_q2_3d, std::vector<std::vector<TH1D*>>(n_beta_3d, std::vector<TH1D*>(n_xpom_3d, nullptr))));
        h_3d_beta.assign(NTAGGERS, std::vector<std::vector<std::vector<TH1D*>>>(n_q2_3d, std::vector<std::vector<TH1D*>>(n_beta_3d, std::vector<TH1D*>(n_xpom_3d, nullptr))));
        h_3d_xpom.assign(NTAGGERS, std::vector<std::vector<std::vector<TH1D*>>>(n_q2_3d, std::vector<std::vector<TH1D*>>(n_beta_3d, std::vector<TH1D*>(n_xpom_3d, nullptr))));
    }

    for (int it = 0; it < NTAGGERS; ++it) {
        if (is_3d) {
            for (int i = 0; i < n_q2_3d; ++i) {
                for (int j = 0; j < n_beta_3d; ++j) {
                    for (int k = 0; k < n_xpom_3d; ++k) {
                        if (active_3d[i][j][k] >= 0) {
                            h_3d_q2[it][i][j][k]   = new TH1D(Form("h_3d_q2_%d_%d_%d_%d", it, i, j, k),   "", 200, -1.0, 1.0);
                            h_3d_beta[it][i][j][k] = new TH1D(Form("h_3d_beta_%d_%d_%d_%d", it, i, j, k), "", 200, -1.0, 1.0);
                            h_3d_xpom[it][i][j][k] = new TH1D(Form("h_3d_xpom_%d_%d_%d_%d", it, i, j, k), "", 200, -1.0, 1.0);
                        }
                    }
                }
            }
        }
        if (has_2d) {
            for (int i = 0; i < n_q2_2d; ++i) {
                for (int j = 0; j < n_beta_2d; ++j) {
                    h_q2_beta_q2[it][i][j]   = new TH1D(Form("h_q2_beta_q2_%d_%d_%d", it, i, j),   "", 200, -1.0, 1.0);
                    h_q2_beta_beta[it][i][j] = new TH1D(Form("h_q2_beta_beta_%d_%d_%d", it, i, j), "", 200, -1.0, 1.0);
                }
                for (int j = 0; j < n_xpom_2d; ++j) {
                    h_q2_xpom_q2[it][i][j]   = new TH1D(Form("h_q2_xpom_q2_%d_%d_%d", it, i, j),   "", 200, -1.0, 1.0);
                    h_q2_xpom_xpom[it][i][j] = new TH1D(Form("h_q2_xpom_xpom_%d_%d_%d", it, i, j), "", 200, -1.0, 1.0);
                }
            }
            for (int i = 0; i < n_xpom_2d; ++i) {
                for (int j = 0; j < n_beta_2d; ++j) {
                    h_xpom_beta_xpom[it][i][j] = new TH1D(Form("h_xpom_beta_xpom_%d_%d_%d", it, i, j), "", 200, -1.0, 1.0);
                    h_xpom_beta_beta[it][i][j] = new TH1D(Form("h_xpom_beta_beta_%d_%d_%d", it, i, j), "", 200, -1.0, 1.0);
                }
            }
        }
    }

    const Long64_t nEntries = tr->GetEntries();
    std::cout << "Processing " << nEntries << " events...\n";

    for (Long64_t ie = 0; ie < nEntries; ++ie) {
        tr->GetEntry(ie);

        if (!good(Q2_truth) || !good(xL_truth) || !good(xbj_EM)) continue;
        if (isSteered && !passAllCuts) continue;

        const float beta_truth = xbj_truth / (1.0f - xL_truth);
        const float xpom_truth = 1.0f - xL_truth;

        const int iq2_3d   = is_3d  ? FindBinIndex(q2_bins_3d, Q2_truth)     : -1;
        const int ibeta_3d = is_3d  ? FindBinIndex(beta_bins_3d, beta_truth) : -1;
        const int ixpom_3d = is_3d  ? FindBinIndex(xpom_bins_3d, xpom_truth) : -1;

        const int iq2_2d   = has_2d ? FindBinIndex(q2_bins_2d, Q2_truth)     : -1;
        const int ibeta_2d = has_2d ? FindBinIndex(beta_bins_2d, beta_truth) : -1;
        const int ixpom_2d = has_2d ? FindBinIndex(xpom_bins_2d, xpom_truth) : -1;

        const float Q2_rec = Q2_EM;
        const float rr_q2  = relres(Q2_rec, Q2_truth);

        for (int it = 0; it < NTAGGERS; ++it) {
            float xL_rec = BADVAL;
            if (good(xL_RP)) {
                xL_rec = xL_RP;
            } else if (use_B0 && good(xL_B0)) {
                xL_rec = xL_B0;
            }
            if (!good(xL_rec)) continue;

            const float beta_rec = xbj_EM / (1.0f - xL_rec);
            const float xpom_rec = 1.0f - xL_rec;

            const float rr_beta = relres(beta_rec, beta_truth);
            const float rr_xpom = relres(xpom_rec, xpom_truth);

            if (is_3d && iq2_3d >= 0 && ibeta_3d >= 0 && ixpom_3d >= 0) {
                if (active_3d[iq2_3d][ibeta_3d][ixpom_3d] >= 0) {
                    if (good(rr_q2))   h_3d_q2[it][iq2_3d][ibeta_3d][ixpom_3d]->Fill(rr_q2);
                    if (good(rr_beta)) h_3d_beta[it][iq2_3d][ibeta_3d][ixpom_3d]->Fill(rr_beta);
                    if (good(rr_xpom)) h_3d_xpom[it][iq2_3d][ibeta_3d][ixpom_3d]->Fill(rr_xpom);
                }
            }

            if (has_2d) {
                if (iq2_2d >= 0 && ibeta_2d >= 0 && active_2d_q2_beta[iq2_2d][ibeta_2d] >= 0) {
                    if (good(rr_q2))   h_q2_beta_q2[it][iq2_2d][ibeta_2d]->Fill(rr_q2);
                    if (good(rr_beta)) h_q2_beta_beta[it][iq2_2d][ibeta_2d]->Fill(rr_beta);
                }
                if (iq2_2d >= 0 && ixpom_2d >= 0 && active_2d_q2_xpom[iq2_2d][ixpom_2d] >= 0) {
                    if (good(rr_q2))   h_q2_xpom_q2[it][iq2_2d][ixpom_2d]->Fill(rr_q2);
                    if (good(rr_xpom)) h_q2_xpom_xpom[it][iq2_2d][ixpom_2d]->Fill(rr_xpom);
                }
                if (ixpom_2d >= 0 && ibeta_2d >= 0 && active_2d_xpom_beta[ixpom_2d][ibeta_2d] >= 0) {
                    if (good(rr_xpom)) h_xpom_beta_xpom[it][ixpom_2d][ibeta_2d]->Fill(rr_xpom);
                    if (good(rr_beta)) h_xpom_beta_beta[it][ixpom_2d][ibeta_2d]->Fill(rr_beta);
                }
            }
        }
    }

    gStyle->SetOptStat(0);

    // Render 3D Slices
    if (is_3d) {
        const int n_q2   = n_q2_3d;
        const int n_beta = n_beta_3d;
        const int n_xpom = n_xpom_3d;
        const std::vector<double>& q2_bins   = q2_bins_3d;
        const std::vector<double>& beta_bins = beta_bins_3d;
        const std::vector<double>& xpom_bins = xpom_bins_3d;

        // 3D Plane 1: Q2 vs beta for each slice of xpom
        for (int k = 0; k < n_xpom; ++k) {
            for (int it = 0; it < (use_B0 ? NTAGGERS : 1); ++it) {
                const std::string tagger = TNAME[it];
                DrawResolutionPlot(
                    Form("c_q2_beta_%s_xpom_%d", tagger.c_str(), k),
                    "Q^{2} [GeV^{2}]", "#beta",
                    n_q2, n_beta, q2_bins, beta_bins,
                    "Q^{2}", "#beta",
                    [&](int i, int j) { return active_3d[i][j][k]; },
                    [&](int i, int j) { return h_3d_q2[it][i][j][k]; },
                    [&](int i, int j) { return h_3d_beta[it][i][j][k]; },
                    tagger,
                    Form("x_{pom} #in [%.3g, %.3g]", xpom_bins[k], xpom_bins[k + 1]),
                    Form("%s/Q2_beta_Res_3D_slice_xpom_%d_%s.png", outdir_3d.c_str(), k, tagger.c_str()),
                    infile
                );
            }
        }

        // 3D Plane 2: Q2 vs xpom for each slice of beta
        for (int j = 0; j < n_beta; ++j) {
            for (int it = 0; it < (use_B0 ? NTAGGERS : 1); ++it) {
                const std::string tagger = TNAME[it];
                DrawResolutionPlot(
                    Form("c_q2_xpom_%s_beta_%d", tagger.c_str(), j),
                    "Q^{2} [GeV^{2}]", "x_{pom}",
                    n_q2, n_xpom, q2_bins, xpom_bins,
                    "Q^{2}", "x_{pom}",
                    [&](int i, int k) { return active_3d[i][j][k]; },
                    [&](int i, int k) { return h_3d_q2[it][i][j][k]; },
                    [&](int i, int k) { return h_3d_xpom[it][i][j][k]; },
                    tagger,
                    Form("#beta #in [%.3g, %.3g]", beta_bins[j], beta_bins[j + 1]),
                    Form("%s/Q2_xpom_Res_3D_slice_beta_%d_%s.png", outdir_3d.c_str(), j, tagger.c_str()),
                    infile
                );
            }
        }

        // 3D Plane 3: xpom vs beta for each slice of Q2
        for (int i = 0; i < n_q2; ++i) {
            for (int it = 0; it < (use_B0 ? NTAGGERS : 1); ++it) {
                const std::string tagger = TNAME[it];
                DrawResolutionPlot(
                    Form("c_xpom_beta_%s_Q2_%d", tagger.c_str(), i),
                    "x_{pom}", "#beta",
                    n_xpom, n_beta, xpom_bins, beta_bins,
                    "x_{pom}", "#beta",
                    [&](int k, int j) { return active_3d[i][j][k]; },
                    [&](int k, int j) { return h_3d_xpom[it][i][j][k]; },
                    [&](int k, int j) { return h_3d_beta[it][i][j][k]; },
                    tagger,
                    Form("Q^{2} #in [%.1f, %.1f] GeV^{2}", q2_bins[i], q2_bins[i + 1]),
                    Form("%s/xpom_beta_Res_3D_slice_Q2_%d_%s.png", outdir_3d.c_str(), i, tagger.c_str()),
                    infile
                );
            }
        }
    }

    // Render 2D Planes
    if (has_2d) {
        const int n_q2   = n_q2_2d;
        const int n_beta = n_beta_2d;
        const int n_xpom = n_xpom_2d;
        const std::vector<double>& q2_bins   = q2_bins_2d;
        const std::vector<double>& beta_bins = beta_bins_2d;
        const std::vector<double>& xpom_bins = xpom_bins_2d;

        // 2D Plane 1: Q2 vs beta
        for (int it = 0; it < (use_B0 ? NTAGGERS : 1); ++it) {
            const std::string tagger = TNAME[it];
            DrawResolutionPlot(
                Form("c_q2_beta_%s", tagger.c_str()),
                "Q^{2} [GeV^{2}]", "#beta",
                n_q2, n_beta, q2_bins, beta_bins,
                "Q^{2}", "#beta",
                [&](int i, int j) { return active_2d_q2_beta[i][j]; },
                [&](int i, int j) { return h_q2_beta_q2[it][i][j]; },
                [&](int i, int j) { return h_q2_beta_beta[it][i][j]; },
                tagger,
                "",
                Form("%s/Q2_beta_Res_2D_%s.png", outdir_2d.c_str(), tagger.c_str()),
                infile
            );
        }

        // 2D Plane 2: Q2 vs xpom
        for (int it = 0; it < (use_B0 ? NTAGGERS : 1); ++it) {
            const std::string tagger = TNAME[it];
            DrawResolutionPlot(
                Form("c_q2_xpom_%s", tagger.c_str()),
                "Q^{2} [GeV^{2}]", "x_{pom}",
                n_q2, n_xpom, q2_bins, xpom_bins,
                "Q^{2}", "x_{pom}",
                [&](int i, int j) { return active_2d_q2_xpom[i][j]; },
                [&](int i, int j) { return h_q2_xpom_q2[it][i][j]; },
                [&](int i, int j) { return h_q2_xpom_xpom[it][i][j]; },
                tagger,
                "",
                Form("%s/Q2_xpom_Res_2D_%s.png", outdir_2d.c_str(), tagger.c_str()),
                infile
            );
        }

        // 2D Plane 3: xpom vs beta
        for (int it = 0; it < (use_B0 ? NTAGGERS : 1); ++it) {
            const std::string tagger = TNAME[it];
            DrawResolutionPlot(
                Form("c_xpom_beta_%s", tagger.c_str()),
                "x_{pom}", "#beta",
                n_xpom, n_beta, xpom_bins, beta_bins,
                "x_{pom}", "#beta",
                [&](int i, int j) { return active_2d_xpom_beta[i][j]; },
                [&](int i, int j) { return h_xpom_beta_xpom[it][i][j]; },
                [&](int i, int j) { return h_xpom_beta_beta[it][i][j]; },
                tagger,
                "",
                Form("%s/xpom_beta_Res_2D_%s.png", outdir_2d.c_str(), tagger.c_str()),
                infile
            );
        }
    }

    // Release allocated memory
    if (is_3d) {
        for (int it = 0; it < NTAGGERS; ++it) {
            for (int i = 0; i < n_q2_3d; ++i) {
                for (int j = 0; j < n_beta_3d; ++j) {
                    for (int k = 0; k < n_xpom_3d; ++k) {
                        delete h_3d_q2[it][i][j][k];
                        delete h_3d_beta[it][i][j][k];
                        delete h_3d_xpom[it][i][j][k];
                    }
                }
            }
        }
    }

    if (has_2d) {
        for (int it = 0; it < NTAGGERS; ++it) {
            for (int i = 0; i < n_q2_2d; ++i) {
                for (int j = 0; j < n_beta_2d; ++j) {
                    delete h_q2_beta_q2[it][i][j];
                    delete h_q2_beta_beta[it][i][j];
                }
                for (int j = 0; j < n_xpom_2d; ++j) {
                    delete h_q2_xpom_q2[it][i][j];
                    delete h_q2_xpom_xpom[it][i][j];
                }
            }
            for (int i = 0; i < n_xpom_2d; ++i) {
                for (int j = 0; j < n_beta_2d; ++j) {
                    delete h_xpom_beta_xpom[it][i][j];
                    delete h_xpom_beta_beta[it][i][j];
                }
            }
        }
    }

    fin->Close();
    delete fin;

    std::cout << "Done! All plots saved under MultiRes/\n";
    return 0;
}
