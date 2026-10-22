// ==============================================================================
// Diffractive Deep Inelastic Scattering (DDIS) Event Skimmer for EIC
//
// Description:
//   This program reads EDM4hep / EDM4eic ROOT simulation files produced for
//   the Electron-Ion Collider (EIC) and extracts event-level observables for
//   Diffractive DIS (DDIS) physics analysis.
//
// Key Operations:
//   1. Parses input file list and infers electron and proton beam energies.
//   2. Calculates the crossing-angle boost and rotations ("undo afterburn")
//      to transform particle kinematics from the lab frame to the head-on frame.
//   3. Extracts inclusive DIS kinematics (Q^2, x, y, W^2) from multiple
//      reconstruction methods: Truth, Electron Method (EM), Double Angle (DA),
//      Sigma, and eSigma.
//   4. Identifies the scattered electron and diffractive proton at MC truth level.
//   5. Computes diffractive variables: Mandelstam t, longitudinal momentum
//      fraction x_L, Pomeron momentum fraction x_pom (xi), beta, and invariant
//      mass squared of the hadronic final state M_X^2.
//   6. Reconstructs forward diffractive protons in far-forward detectors:
//      - Roman Pots (RP) for very small scattering angles (theta < 5 mrad)
//      - B0 spectrometer for intermediate forward angles (5.5 < theta < 20 mrad)
//   7. Maps truth and reconstructed detector hits in the Roman Pots.
//   8. Writes a compact, flat ROOT TTree ("Events") for downstream analysis.
//
// Compilation:
//   g++ Skimmer.cpp -Iinclude -I/opt/local/include -L/opt/local/lib -L/usr/local/lib \
//       -o Skim $(root-config --cflags --glibs) -lpodio -lpodioRootIO -ledm4eic -ledm4hep
// Usage:
//   ./Skim [filelist].txt [optional_output.root]
// ==============================================================================

#include "Skimmer.hpp"
#include "TChain.h"
#include "TFile.h"
#include "TTreeReader.h"
#include "TTreeReaderArray.h"
#include "podio/ObjectID.h"
#include <iostream>
#include <unordered_set>

int main(int argc, char **argv) {
  // --------------------------------------------------------------------------
  // 1. Command-line argument parsing and input validation
  // --------------------------------------------------------------------------
  if (argc < 2) {
    std::cerr << "Use: ./Skim filelist.txt [output.root]\n";
    return 1;
  }

  std::cout << "==========================================================\n";
  std::cout << "Starting Skim...\n";
  std::cout << "==========================================================\n";
  std::cout << "File list: " << argv[1] << "\n";

  TString fileList = argv[1];
  std::vector<std::string> files = ReadFileListSimple(fileList.Data());
  if (files.empty()) {
    std::cerr << "File list empty.\n";
    return 1;
  }

  // Determine output ROOT file name: either supplied by user or deduced from metadata
  TString outputName;
  if (argc > 2) {
    outputName = argv[2];
  } else {
    std::string beamTag = ExtractBeamTagFromString(files.front());
    std::string simCampaign = ExtractSimulationCampaignFromString(files.front());
    if (!simCampaign.empty() && simCampaign != "unknown") {
      outputName = TString::Format("skimmed_%s_%s_DDIS.root", beamTag.c_str(),
                                   simCampaign.c_str());
    } else {
      outputName = TString::Format("skimmed_%s_DDIS.root", beamTag.c_str());
    }
  }

  // Chain all input ROOT trees containing EDM4eic/podio events
  TChain *events = new TChain("events");
  for (const auto &f : files)
    events->Add(f.c_str());

  // --------------------------------------------------------------------------
  // 2. Beam energy inference and Crossing Angle / Afterburner setup
  // --------------------------------------------------------------------------
  // Infer electron and proton beam energies (e.g. 18x275, 10x100, 5x41 GeV) from filenames
  BeamInfo beams;
  double eBeamGeV = 0.0, pBeamGeV = 0.0;
  if (!InferBeamEnergiesFromFileList(files, eBeamGeV, pBeamGeV) ||
      eBeamGeV <= 0.0 || pBeamGeV <= 0.0) {
    std::cerr << "Impossible to infer beam energies.\n";
    return 1;
  }

  // Construct nominal beam 4-vectors along the z-axis (e- in -z, p in +z)
  beams.e_beam.SetCoordinates(
      0.0, 0.0, -std::sqrt(eBeamGeV * eBeamGeV - MASS_E * MASS_E), MASS_E);
  beams.p_beam.SetCoordinates(
      0.0, 0.0, +std::sqrt(pBeamGeV * pBeamGeV - MASS_P * MASS_P), MASS_P);

  // Compute the boost and rotations to transform from the crossing-angle lab frame
  // into the collinear head-on frame (HoF)
  undoAfterburnAndCalc(beams.p_beam, beams.e_beam);

  std::cout << "Beam energies inferred: E = " << eBeamGeV << " GeV, p = " << pBeamGeV << " GeV\n";
  std::cout << "==========================================================\n";

  // --------------------------------------------------------------------------
  // 3. Setup TTreeReader and branch readers for input EDM4hep/EDM4eic collections
  // --------------------------------------------------------------------------
  std::cout << "Reading the branches\n";
  std::cout << "==========================================================\n";
  TTreeReader reader(events);

  // MC Truth Generated Particles
  TTreeReaderArray<double> mc_px(reader,         "MCParticles.momentum.x");
  TTreeReaderArray<double> mc_py(reader,         "MCParticles.momentum.y");
  TTreeReaderArray<double> mc_pz(reader,         "MCParticles.momentum.z");
  TTreeReaderArray<double> mc_mass(reader,       "MCParticles.mass");
  TTreeReaderArray<int>    mc_genStatus(reader,  "MCParticles.generatorStatus");
  TTreeReaderArray<int>    mc_pdg(reader,        "MCParticles.PDG");

  // Reconstructed Central Detector Particles
  TTreeReaderArray<float> re_px(reader,         "ReconstructedParticles.momentum.x");
  TTreeReaderArray<float> re_py(reader,         "ReconstructedParticles.momentum.y");
  TTreeReaderArray<float> re_pz(reader,         "ReconstructedParticles.momentum.z");
  TTreeReaderArray<float> re_E(reader,          "ReconstructedParticles.energy");
  TTreeReaderArray<int>   re_pdg(reader,        "ReconstructedParticles.PDG");

  // Inclusive DIS Kinematics: Truth
  TTreeReaderArray<float> kin_Q2_truth(reader,  "InclusiveKinematicsTruth.Q2");
  TTreeReaderArray<float> kin_x_truth(reader,   "InclusiveKinematicsTruth.x");
  TTreeReaderArray<float> kin_y_truth(reader,   "InclusiveKinematicsTruth.y");
  TTreeReaderArray<float> kin_W_truth(reader,   "InclusiveKinematicsTruth.W");

  // Inclusive DIS Kinematics: Electron Method (EM)
  TTreeReaderArray<float> kin_Q2_EM(reader,     "InclusiveKinematicsElectron.Q2");
  TTreeReaderArray<float> kin_x_EM(reader,      "InclusiveKinematicsElectron.x");
  TTreeReaderArray<float> kin_y_EM(reader,      "InclusiveKinematicsElectron.y");
  TTreeReaderArray<float> kin_W_EM(reader,      "InclusiveKinematicsElectron.W");

  // Inclusive DIS Kinematics: Double Angle (DA)
  TTreeReaderArray<float> kin_Q2_DA(reader,     "InclusiveKinematicsDA.Q2");
  TTreeReaderArray<float> kin_x_DA(reader,      "InclusiveKinematicsDA.x");
  TTreeReaderArray<float> kin_y_DA(reader,      "InclusiveKinematicsDA.y");
  TTreeReaderArray<float> kin_W_DA(reader,      "InclusiveKinematicsDA.W");

  // Inclusive DIS Kinematics: Sigma Method
  TTreeReaderArray<float> kin_Q2_Sigma(reader,  "InclusiveKinematicsSigma.Q2");
  TTreeReaderArray<float> kin_x_Sigma(reader,   "InclusiveKinematicsSigma.x");
  TTreeReaderArray<float> kin_y_Sigma(reader,   "InclusiveKinematicsSigma.y");
  TTreeReaderArray<float> kin_W_Sigma(reader,   "InclusiveKinematicsSigma.W");

  // Inclusive DIS Kinematics: eSigma Method
  TTreeReaderArray<float> kin_Q2_ESigma(reader, "InclusiveKinematicsESigma.Q2");
  TTreeReaderArray<float> kin_x_ESigma(reader,  "InclusiveKinematicsESigma.x");
  TTreeReaderArray<float> kin_y_ESigma(reader,  "InclusiveKinematicsESigma.y");
  TTreeReaderArray<float> kin_W_ESigma(reader,  "InclusiveKinematicsESigma.W");

  // Forward Detectors: Reconstructed Particles in Roman Pots
  TTreeReaderArray<float> rp_px(reader,         "ForwardRomanPotRecParticles.momentum.x");
  TTreeReaderArray<float> rp_py(reader,         "ForwardRomanPotRecParticles.momentum.y");
  TTreeReaderArray<float> rp_pz(reader,         "ForwardRomanPotRecParticles.momentum.z");
  TTreeReaderArray<int>   rp_pdg(reader,        "ForwardRomanPotRecParticles.PDG");

  // Forward Detectors: Truth SimHits in Roman Pots
  TTreeReaderArray<double>          rpHit_x_truth(reader,   "ForwardRomanPotHits.position.x");
  TTreeReaderArray<double>          rpHit_y_truth(reader,   "ForwardRomanPotHits.position.y");
  TTreeReaderArray<double>          rpHit_z_truth(reader,   "ForwardRomanPotHits.position.z");
  TTreeReaderArray<podio::ObjectID> rp_hit_particle(reader, "_ForwardRomanPotHits_particle");

  // Forward Detectors: Reconstructed Hits in Roman Pots
  TTreeReaderArray<float>           rpRecHit_x(reader,      "ForwardRomanPotRecHits.position.x");
  TTreeReaderArray<float>           rpRecHit_y(reader,      "ForwardRomanPotRecHits.position.y");
  TTreeReaderArray<float>           rpRecHit_z(reader,      "ForwardRomanPotRecHits.position.z");
  TTreeReaderArray<podio::ObjectID> rpRecHit_rawHit(reader, "_ForwardRomanPotRecHits_rawHit");

  // Forward Detectors: Roman Pot Raw-to-Sim Hit Associations
  TTreeReaderArray<podio::ObjectID> rpRawAssoc_rawHit(reader, "_ForwardRomanPotRawHitAssociations_rawHit");
  TTreeReaderArray<podio::ObjectID> rpRawAssoc_simHit(reader, "_ForwardRomanPotRawHitAssociations_simHit");

  // Forward Detectors: B0 Spectrometer Truth-Seeded Charged Particles & Associations
  TTreeReaderArray<float>           b0_px(reader,           "ReconstructedTruthSeededChargedParticles.momentum.x");
  TTreeReaderArray<float>           b0_py(reader,           "ReconstructedTruthSeededChargedParticles.momentum.y");
  TTreeReaderArray<float>           b0_pz(reader,           "ReconstructedTruthSeededChargedParticles.momentum.z");
  TTreeReaderArray<podio::ObjectID> b0_assoc_rec_id(reader, "_ReconstructedTruthSeededChargedParticleAssociations_rec");
  TTreeReaderArray<podio::ObjectID> b0_assoc_sim_id(reader, "_ReconstructedTruthSeededChargedParticleAssociations_sim");

  // Central Detector: Scattered electron index association
  TTreeReaderArray<podio::ObjectID> rec_electrons(reader, "ReconstructedElectrons_objIdx");

  // --------------------------------------------------------------------------
  // 4. Output Flat TTree and Branch Definitions
  // --------------------------------------------------------------------------
  TFile *fout = TFile::Open(outputName, "RECREATE");
  TTree *out_tree = new TTree("Events", "Flat Tree");

  // DIS Kinematics variables (Q^2, Bjorken x, inelasticity y, invariant mass W^2)
  float Q2_truth,  x_truth,  y_truth,  W2_truth;
  float Q2_EM,     x_EM,     y_EM,     W2_EM;
  float Q2_DA,     x_DA,     y_DA,     W2_DA;
  float Q2_Sigma,  x_Sigma,  y_Sigma,  W2_Sigma;
  float Q2_ESigma, x_ESigma, y_ESigma, W2_ESigma;

  // Scattered proton momenta and energies (Truth, Roman Pots, B0)
  float pprime_truth_px, pprime_truth_py, pprime_truth_pz, E_scatt_prot;
  float pprime_rp_px,    pprime_rp_py,    pprime_rp_pz,    E_scatt_prot_rp;
  float pprime_b0_px,    pprime_b0_py,    pprime_b0_pz,    E_scatt_prot_b0;

  // Diffractive variables: Mandelstam t, Pomeron momentum fraction x_pom, beta = x/x_pom
  float t_truth,     xpom_truth,    beta_truth;
  float xL_truth,    xL_RP,         xL_B0;

  // Scattered electron kinematics (Truth and Reconstructed)
  float E_truth_e,     E_reco_e;
  float theta_truth_e, theta_reco_e;
  float px_truth_e,    px_reco_e;
  float py_truth_e,    py_reco_e;
  float phi_truth_e,   phi_reco_e;

  // Hadronic system observables: longitudinal momentum balance sum(E - pz) and M_X^2
  float sumEPz_truth,  sumEPz_reco;
  float MX2_truth,     MX2_reco;

  // Forward detector angular variables & acceptance flags
  float theta_B0_mrad, theta_RP_mrad;
  bool  passB0,        passRP;
  float t_RP,          t_B0;
  float xpom_RP,       beta_RP;
  float xpom_B0,       beta_B0;

  float theta_truth_b0_mrad;
  int nB0AssocForTruthProton;

  // Proton spherical angles
  float theta_truth_p, phi_truth_p;
  float theta_rp_p,    phi_rp_p;
  float theta_b0_p,    phi_b0_p;

  // Hit position vectors for Roman Pots (selected for the diffractive proton)
  std::vector<float> rp_hit_x_truth_sel;
  std::vector<float> rp_hit_y_truth_sel;
  std::vector<float> rp_hit_z_truth_sel;

  std::vector<float> rp_hit_x_reco_sel;
  std::vector<float> rp_hit_y_reco_sel;
  std::vector<float> rp_hit_z_reco_sel;
  std::vector<int>   rp_hit_raw_index_reco_sel;

  // --- Attach output branches ---

  // Roman Pots hit branches
  out_tree->Branch("rp_hit_x_truth",        &rp_hit_x_truth_sel);
  out_tree->Branch("rp_hit_y_truth",        &rp_hit_y_truth_sel);
  out_tree->Branch("rp_hit_z_truth",        &rp_hit_z_truth_sel);

  out_tree->Branch("rp_hit_x_reco",         &rp_hit_x_reco_sel);
  out_tree->Branch("rp_hit_y_reco",         &rp_hit_y_reco_sel);
  out_tree->Branch("rp_hit_z_reco",         &rp_hit_z_reco_sel);
  out_tree->Branch("rp_hit_raw_index_reco", &rp_hit_raw_index_reco_sel);

  // Inclusive DIS kinematics branches
  out_tree->Branch("Q2_truth",  &Q2_truth);
  out_tree->Branch("x_truth",   &x_truth);
  out_tree->Branch("y_truth",   &y_truth);
  out_tree->Branch("W2_truth",  &W2_truth);
  out_tree->Branch("Q2_EM",     &Q2_EM);
  out_tree->Branch("x_EM",      &x_EM);
  out_tree->Branch("y_EM",      &y_EM);
  out_tree->Branch("W2_EM",     &W2_EM);
  out_tree->Branch("Q2_DA",     &Q2_DA);
  out_tree->Branch("x_DA",      &x_DA);
  out_tree->Branch("y_DA",      &y_DA);
  out_tree->Branch("W2_DA",     &W2_DA);
  out_tree->Branch("Q2_Sigma",  &Q2_Sigma);
  out_tree->Branch("x_Sigma",   &x_Sigma);
  out_tree->Branch("y_Sigma",   &y_Sigma);
  out_tree->Branch("W2_Sigma",  &W2_Sigma);
  out_tree->Branch("Q2_ESigma", &Q2_ESigma);
  out_tree->Branch("x_ESigma",  &x_ESigma);
  out_tree->Branch("y_ESigma",  &y_ESigma);
  out_tree->Branch("W2_ESigma", &W2_ESigma);

  // Scattered electron branches
  out_tree->Branch("E_truth_e",       &E_truth_e);
  out_tree->Branch("E_reco_e",        &E_reco_e);
  out_tree->Branch("theta_truth_e",   &theta_truth_e);
  out_tree->Branch("theta_reco_e",    &theta_reco_e);
  out_tree->Branch("px_truth_e",      &px_truth_e);
  out_tree->Branch("px_reco_e",       &px_reco_e);
  out_tree->Branch("py_truth_e",      &py_truth_e);
  out_tree->Branch("py_reco_e",       &py_reco_e);
  out_tree->Branch("phi_truth_e",     &phi_truth_e);
  out_tree->Branch("phi_reco_e",      &phi_reco_e);

  // Hadronic system X branches
  out_tree->Branch("sumEPz_truth", &sumEPz_truth);
  out_tree->Branch("sumEPz_reco",  &sumEPz_reco);
  out_tree->Branch("MX2_truth",    &MX2_truth);
  out_tree->Branch("MX2_reco",     &MX2_reco);

  // Diffractive proton (Truth) branches
  out_tree->Branch("t_truth",         &t_truth);
  out_tree->Branch("xL_truth",        &xL_truth);
  out_tree->Branch("theta_truth_p",   &theta_truth_p);
  out_tree->Branch("phi_truth_p",     &phi_truth_p);
  out_tree->Branch("pprime_truth_px", &pprime_truth_px);
  out_tree->Branch("pprime_truth_py", &pprime_truth_py);
  out_tree->Branch("pprime_truth_pz", &pprime_truth_pz);
  out_tree->Branch("E_scatt_prot",    &E_scatt_prot);

  // Roman Pots reconstructed proton branches
  out_tree->Branch("theta_RP_mrad",   &theta_RP_mrad);
  out_tree->Branch("t_RP",            &t_RP);
  out_tree->Branch("xL_RP",           &xL_RP);
  out_tree->Branch("theta_rp_p",      &theta_rp_p);
  out_tree->Branch("phi_rp_p",        &phi_rp_p);
  out_tree->Branch("pprime_rp_px",    &pprime_rp_px);
  out_tree->Branch("pprime_rp_py",    &pprime_rp_py);
  out_tree->Branch("pprime_rp_pz",    &pprime_rp_pz);
  out_tree->Branch("E_scatt_prot_rp", &E_scatt_prot_rp);

  // B0 spectrometer reconstructed proton branches
  out_tree->Branch("theta_B0_mrad",   &theta_B0_mrad);
  out_tree->Branch("t_B0",            &t_B0);
  out_tree->Branch("xL_B0",           &xL_B0);
  out_tree->Branch("theta_b0_p",      &theta_b0_p);
  out_tree->Branch("phi_b0_p",        &phi_b0_p);
  out_tree->Branch("pprime_b0_px",    &pprime_b0_px);
  out_tree->Branch("pprime_b0_py",    &pprime_b0_py);
  out_tree->Branch("pprime_b0_pz",    &pprime_b0_pz);
  out_tree->Branch("E_scatt_prot_b0", &E_scatt_prot_b0);

  // Acceptance & tracking flags
  out_tree->Branch("passB0",                 &passB0);
  out_tree->Branch("passRP",                 &passRP);
  out_tree->Branch("theta_truth_b0_mrad",    &theta_truth_b0_mrad);
  out_tree->Branch("nB0AssocForTruthProton", &nB0AssocForTruthProton);

  // Pomeron momentum fraction (x_pom) and diffractive parton fraction (beta)
  out_tree->Branch("xpom_truth", &xpom_truth);
  out_tree->Branch("beta_truth", &beta_truth);
  out_tree->Branch("xpom_RP",    &xpom_RP);
  out_tree->Branch("beta_RP",    &beta_RP);
  out_tree->Branch("xpom_B0",    &xpom_B0);
  out_tree->Branch("beta_B0",    &beta_B0);

  // Progress monitoring book-keeping variables
  Long64_t fileEntry = 0;
  Long64_t totalTreeEvents = 0;
  Long64_t step = 100;
  int currentTreeNum = -1;
  std::string currentFilename = "";

  // --------------------------------------------------------------------------
  // 5. Main Event Processing Loop
  // --------------------------------------------------------------------------
  while (reader.Next()) {
    // Detect when moving to a new file in the TChain to update console progress
    int treeNum = events->GetTreeNumber();
    if (treeNum != currentTreeNum) {
      currentTreeNum = treeNum;
      TFile *curFile = events->GetFile();
      std::string filename = curFile ? curFile->GetName() : "";
      size_t slashPos = filename.find_last_of("/\\");
      if (slashPos != std::string::npos)
        filename = filename.substr(slashPos + 1);
      if (filename.length() > 31)
        filename = "..." + filename.substr(filename.length() - 28);
      currentFilename = filename;

      TTree *curTree = events->GetTree();
      totalTreeEvents = curTree ? curTree->GetEntries() : 0;
      fileEntry = 0;
      step = std::max(1LL, totalTreeEvents / 100);
    }

    // Reset event-level variables to default sentinel value (BADVAL = -999)
    Q2_truth    = x_truth   = y_truth   = W2_truth  = BADVAL;
    Q2_EM       = x_EM      = y_EM      = W2_EM     = BADVAL;
    Q2_DA       = x_DA      = y_DA      = W2_DA     = BADVAL;
    Q2_Sigma    = x_Sigma   = y_Sigma   = W2_Sigma  = BADVAL;
    Q2_ESigma   = x_ESigma  = y_ESigma  = W2_ESigma = BADVAL;

    E_truth_e   = E_reco_e   = theta_truth_e = theta_reco_e = BADVAL;
    px_truth_e  = px_reco_e  = py_truth_e    = py_reco_e     =  BADVAL;
    phi_truth_e = phi_reco_e = BADVAL;

    t_truth      = xpom_truth  = beta_truth = BADVAL;
    sumEPz_truth = sumEPz_reco = BADVAL;
    MX2_truth    = MX2_reco    = BADVAL;

    theta_B0_mrad = theta_RP_mrad = BADVAL;
    theta_truth_b0_mrad = BADVAL;
    nB0AssocForTruthProton = 0;

    passB0 = passRP = false;

    t_RP     = t_B0  = BADVAL;
    xL_truth = xL_RP = xL_B0 = BADVAL;

    pprime_truth_px = pprime_truth_py = pprime_truth_pz = E_scatt_prot = BADVAL;
    pprime_rp_px = pprime_rp_py = pprime_rp_pz = E_scatt_prot_rp = BADVAL;
    pprime_b0_px = pprime_b0_py = pprime_b0_pz = E_scatt_prot_b0 = BADVAL;

    theta_truth_p = phi_truth_p = BADVAL;
    theta_rp_p    = phi_rp_p    = BADVAL;
    theta_b0_p    = phi_b0_p    = BADVAL;

    xpom_RP = beta_RP = BADVAL;
    xpom_B0 = beta_B0 = BADVAL;

    // Clear dynamic Roman Pots hit vectors
    rp_hit_x_truth_sel.clear();
    rp_hit_y_truth_sel.clear();
    rp_hit_z_truth_sel.clear();

    rp_hit_x_reco_sel.clear();
    rp_hit_y_reco_sel.clear();
    rp_hit_z_reco_sel.clear();
    rp_hit_raw_index_reco_sel.clear();

    // ------------------------------------------------------------------------
    // 5.1 Extract Inclusive DIS Kinematics from precomputed branches
    // ------------------------------------------------------------------------
    // MC Truth DIS kinematics
    Q2_truth = safe_first(kin_Q2_truth);
    x_truth  = safe_first(kin_x_truth);
    y_truth  = safe_first(kin_y_truth);
    W2_truth = compute_W2_from_W(safe_first(kin_W_truth));

    // Electron Method (EM) reconstruction
    Q2_EM = safe_first(kin_Q2_EM);
    x_EM  = safe_first(kin_x_EM);
    y_EM  = safe_first(kin_y_EM);
    W2_EM = compute_W2_from_W(safe_first(kin_W_EM));

    // Double Angle (DA) reconstruction
    Q2_DA = safe_first(kin_Q2_DA);
    x_DA  = safe_first(kin_x_DA);
    y_DA  = safe_first(kin_y_DA);
    W2_DA = compute_W2_from_W(safe_first(kin_W_DA));

    // Sigma method reconstruction
    Q2_Sigma = safe_first(kin_Q2_Sigma);
    x_Sigma  = safe_first(kin_x_Sigma);
    y_Sigma  = safe_first(kin_y_Sigma);
    W2_Sigma = compute_W2_from_W(safe_first(kin_W_Sigma));

    // eSigma method reconstruction
    Q2_ESigma = safe_first(kin_Q2_ESigma);
    x_ESigma  = safe_first(kin_x_ESigma);
    y_ESigma  = safe_first(kin_y_ESigma);
    W2_ESigma = compute_W2_from_W(safe_first(kin_W_ESigma));

    // ------------------------------------------------------------------------
    // 5.2 Analyze MC Truth Particles (generatorStatus == 1)
    //     - Find scattered electron candidate (highest energy e-)
    //     - Find leading diffractive proton (highest pz proton)
    //     - Accumulate total sum(E - pz)
    // ------------------------------------------------------------------------
    int scat_mc_idx = -1;
    double best_mc_e = -1.0;
    int truth_proton_idx = -1;
    double best_truth_pz = -1.0;
    double sum_epz_truth = 0.0;
    P3MVector X_truth(0., 0., 0., 0.);
    bool hasX_truth = false;

    for (int j = 0; j < mc_pdg.GetSize(); ++j) {
      if (mc_genStatus[j] != 1) continue; // select stable generator particles

      const double px = mc_px[j];
      const double py = mc_py[j];
      const double pz = mc_pz[j];
      const double m  = mc_mass[j];
      const double E  = std::sqrt(px * px + py * py + pz * pz + m * m);

      sum_epz_truth += (E - pz);

      // Select scattered electron as the highest energy electron (|pdg| == 11)
      if (std::abs(mc_pdg[j]) == 11 && E > best_mc_e) {
        best_mc_e     = E;
        scat_mc_idx   = j;
        E_truth_e     = static_cast<float>(E);
        theta_truth_e = static_cast<float>(std::atan2(std::sqrt(px * px + py * py), pz));
        phi_truth_e   = static_cast<float>(std::atan2(py, px));
        px_truth_e    = static_cast<float>(px);
        py_truth_e    = static_cast<float>(py);
      }

      // Identify leading forward diffractive proton (highest pz among protons, pdg == 2212)
      if (mc_pdg[j] == 2212 && pz > best_truth_pz) {
        best_truth_pz    = pz;
        truth_proton_idx = j;
      }
    }

    std::unordered_set<int> truth_simhit_indices_of_proton;
    std::unordered_set<int> rawhit_indices_of_proton;

    // ------------------------------------------------------------------------
    // 5.3 Truth Diffractive Proton & Hadronic Final State (X) Kinematics
    // ------------------------------------------------------------------------
    if (truth_proton_idx >= 0) {
      const double px = mc_px[truth_proton_idx];
      const double py = mc_py[truth_proton_idx];
      const double pz = mc_pz[truth_proton_idx];
      const double m  = mc_mass[truth_proton_idx];
      const double E  = std::sqrt(px * px + py * py + pz * pz + m * m);

      // Subtract the forward proton contribution from sum(E - pz) for the central state
      sum_epz_truth -= (E - pz);

      // Transform truth proton into the head-on reference frame
      P3MVector pprime_truth = make_p3m(px, py, pz, m);
      undoAfterburn(pprime_truth);

      // Mandelstam t: squared 4-momentum transfer at the proton vertex, t = (p_beam - p')^2
      t_truth = compute_t_abs(beams.p_beam, pprime_truth);

      // Longitudinal momentum fraction of the scattered proton x_L = pz' / pz_beam
      if (beams.p_beam.Pz() > 0)
        xL_truth = static_cast<float>(pprime_truth.Pz() / beams.p_beam.Pz());

      pprime_truth_px = static_cast<float>(pprime_truth.Px());
      pprime_truth_py = static_cast<float>(pprime_truth.Py());
      pprime_truth_pz = static_cast<float>(pprime_truth.Pz());
      E_scatt_prot    = static_cast<float>(pprime_truth.E());
      theta_truth_p   = static_cast<float>(std::atan2(std::sqrt(pprime_truth.Px() * pprime_truth.Px() + pprime_truth.Py() * pprime_truth.Py()), pprime_truth.Pz()));
      phi_truth_p     = static_cast<float>(std::atan2(pprime_truth.Py(), pprime_truth.Px()));

      // Build the hadronic system X 4-vector by summing all stable generator particles,
      // excluding the scattered electron and the diffractive proton
      for (int j = 0; j < mc_pdg.GetSize(); ++j) {
        if (mc_genStatus[j] != 1) continue;
        if (j == scat_mc_idx || j == truth_proton_idx) continue;
        X_truth += make_p3m(mc_px[j], mc_py[j], mc_pz[j], mc_mass[j]);
        hasX_truth = true;
      }

      // Compute invariant mass squared of system X: M_X^2 = (p_X)^2
      if (hasX_truth) {
        undoAfterburn(X_truth);
        const double mx2 = CalcMX2(X_truth);
        if (std::isfinite(mx2) && mx2 >= 0.0) MX2_truth = static_cast<float>(mx2);
      }

      // Compute Pomeron momentum fraction x_pom = 1 - x_L and beta = x / x_pom
      if (is_good(xL_truth)) {
        xpom_truth = 1.0f - xL_truth;
        if (is_good(x_truth) && xpom_truth != 0.0f) beta_truth = x_truth / xpom_truth;
      }

      // Associate Roman Pot SimHits with the truth diffractive proton
      for (int i = 0; i < rpHit_x_truth.GetSize() && i < rp_hit_particle.GetSize(); ++i) {
        if (rp_hit_particle[i].index != truth_proton_idx) continue;
        rp_hit_x_truth_sel.push_back(static_cast<float>(rpHit_x_truth[i]));
        rp_hit_y_truth_sel.push_back(static_cast<float>(rpHit_y_truth[i]));
        rp_hit_z_truth_sel.push_back(static_cast<float>(rpHit_z_truth[i]));
        truth_simhit_indices_of_proton.insert(i);
      }

      // Map truth SimHits to RawHits via association tables
      for (int i = 0; i < rpRawAssoc_rawHit.GetSize() && i < rpRawAssoc_simHit.GetSize(); ++i) {
        const int raw_idx = rpRawAssoc_rawHit[i].index;
        const int sim_idx = rpRawAssoc_simHit[i].index;
        if (raw_idx < 0 || sim_idx < 0) continue;
        if (!truth_simhit_indices_of_proton.count(sim_idx)) continue;
        rawhit_indices_of_proton.insert(raw_idx);
      }

      // Map RawHits to Reconstructed Hits in Roman Pots
      for (int i = 0; i < rpRecHit_rawHit.GetSize(); ++i) {
        const int raw_idx = rpRecHit_rawHit[i].index;
        if (raw_idx < 0) continue;
        if (!rawhit_indices_of_proton.count(raw_idx)) continue;
        if (i >= rpRecHit_x.GetSize() || i >= rpRecHit_y.GetSize() || i >= rpRecHit_z.GetSize()) continue;

        rp_hit_x_reco_sel.push_back(static_cast<float>(rpRecHit_x[i]));
        rp_hit_y_reco_sel.push_back(static_cast<float>(rpRecHit_y[i]));
        rp_hit_z_reco_sel.push_back(static_cast<float>(rpRecHit_z[i]));
        rp_hit_raw_index_reco_sel.push_back(raw_idx);
      }
    }

    sumEPz_truth = static_cast<float>(sum_epz_truth);

    // ------------------------------------------------------------------------
    // 5.4 Reconstructed Central Detector Particles: Scattered Electron & System X
    // ------------------------------------------------------------------------
    int scat_reco_idx = -1;
    if (rec_electrons.GetSize() > 0) scat_reco_idx = rec_electrons[0].index;
    if (scat_reco_idx >= 0 && scat_reco_idx < re_E.GetSize()) {
      double px = re_px[scat_reco_idx];
      double py = re_py[scat_reco_idx];
      double pz = re_pz[scat_reco_idx];
      E_reco_e = std::sqrt(px * px + py * py + pz * pz + MASS_E * MASS_E);
      theta_reco_e = static_cast<float>(std::atan2(std::sqrt(px * px + py * py), pz));
      phi_reco_e = static_cast<float>(std::atan2(py, px));
      px_reco_e = static_cast<float>(px);
      py_reco_e = static_cast<float>(py);
    }

    // Reconstruct system X from all central reconstructed particles excluding the scattered electron
    P3MVector X_reco(0., 0., 0., 0.);
    bool hasX_reco = false;
    double sum_epz_reco = 0.0;
    for (int i = 0; i < re_E.GetSize(); ++i) {
      P3MVector p = build_reco_p4(re_px[i], re_py[i], re_pz[i], re_E[i], re_pdg[i]);
      sum_epz_reco += (p.E() - p.Pz());
      if (i != scat_reco_idx) {
        X_reco += p;
        hasX_reco = true;
      }
    }
    sumEPz_reco = static_cast<float>(sum_epz_reco);

    if (hasX_reco) {
      const double mx2 = CalcMX2(X_reco);
      if (std::isfinite(mx2) && mx2 >= 0.0) MX2_reco = static_cast<float>(mx2);
    }

    // ------------------------------------------------------------------------
    // 5.5 Roman Pots (RP) Reconstructed Proton Tagging
    //     - Acceptance: theta < THETA_RP_MAX_MRAD (5 mrad)
    //     - Select highest pz proton candidate in Roman Pots
    // ------------------------------------------------------------------------
    int best_rp_idx = -1;
    double best_rp_pz = -1.0e30;
    for (int i = 0; i < rp_px.GetSize(); ++i) {
      if (std::abs(rp_pdg[i]) != 2212) continue; // proton selection
      const float theta = CalculateThetaMrad(rp_px[i], rp_py[i], rp_pz[i]);
      if (!is_good(theta) || theta > THETA_RP_MAX_MRAD) continue;
      passRP = true;
      if (rp_pz[i] > best_rp_pz) {
        best_rp_pz  = rp_pz[i];
        best_rp_idx = i;
      }
    }

    // Reconstruct diffractive observables using Roman Pots proton measurement
    if (best_rp_idx >= 0) {
      theta_RP_mrad = CalculateThetaMrad(rp_px[best_rp_idx], rp_py[best_rp_idx], rp_pz[best_rp_idx]);
      P3MVector pprime_rp = make_p3m(rp_px[best_rp_idx], rp_py[best_rp_idx], rp_pz[best_rp_idx], MASS_P);
      t_RP            = compute_t_abs(beams.p_beam, pprime_rp);
      xL_RP           = static_cast<float>(pprime_rp.Pz() / pBeamGeV);
      pprime_rp_px    = static_cast<float>(pprime_rp.Px());
      pprime_rp_py    = static_cast<float>(pprime_rp.Py());
      pprime_rp_pz    = static_cast<float>(pprime_rp.Pz());
      E_scatt_prot_rp = static_cast<float>(pprime_rp.E());
      theta_rp_p      = static_cast<float>(std::atan2(std::sqrt(pprime_rp.Px() * pprime_rp.Px() + pprime_rp.Py() * pprime_rp.Py()), pprime_rp.Pz()));
      phi_rp_p        = static_cast<float>(std::atan2(pprime_rp.Py(), pprime_rp.Px()));
    }

    // ------------------------------------------------------------------------
    // 5.6 B0 Spectrometer Reconstructed Proton Tagging
    //     - Acceptance window: 5.5 mrad <= theta <= 20.0 mrad
    //     - Association of truth proton with truth-seeded track in B0
    // ------------------------------------------------------------------------
    if (truth_proton_idx >= 0) {
      P3MVector ptruth_b0check = make_p3m(mc_px[truth_proton_idx], mc_py[truth_proton_idx], mc_pz[truth_proton_idx], mc_mass[truth_proton_idx]);
      undoAfterburn(ptruth_b0check);
      theta_truth_b0_mrad = CalculateThetaMrad(ptruth_b0check.Px(), ptruth_b0check.Py(), ptruth_b0check.Pz());

      const bool truth_in_b0_window = is_good(theta_truth_b0_mrad) &&
                                      theta_truth_b0_mrad >= THETA_B0_MIN_MRAD &&
                                      theta_truth_b0_mrad <= THETA_B0_MAX_MRAD;

      if (truth_in_b0_window) {
        passB0 = true;
        int best_b0_idx = -1;
        // Check associations between reconstructed charged track and truth proton index
        for (int j = 0; j < b0_assoc_rec_id.GetSize() && j < b0_assoc_sim_id.GetSize(); ++j) {
          const int sim_idx = b0_assoc_sim_id[j].index;
          const int rec_idx = b0_assoc_rec_id[j].index;
          if (sim_idx != truth_proton_idx) continue;
          if (rec_idx < 0 || rec_idx >= b0_px.GetSize()) continue;
          ++nB0AssocForTruthProton;
          if (best_b0_idx < 0) best_b0_idx = rec_idx;
        }

        // Reconstruct diffractive observables using B0 spectrometer measurement
        if (best_b0_idx >= 0) {
          P3MVector pprime_b0 = make_p3m(b0_px[best_b0_idx], b0_py[best_b0_idx], b0_pz[best_b0_idx], MASS_P);
          undoAfterburn(pprime_b0);
          theta_B0_mrad   = CalculateThetaMrad(pprime_b0.Px(), pprime_b0.Py(), pprime_b0.Pz());
          t_B0            = compute_t_abs(beams.p_beam, pprime_b0);
          pprime_b0_px    = static_cast<float>(pprime_b0.Px());
          pprime_b0_py    = static_cast<float>(pprime_b0.Py());
          pprime_b0_pz    = static_cast<float>(pprime_b0.Pz());
          E_scatt_prot_b0 = static_cast<float>(pprime_b0.E());
          theta_b0_p      = static_cast<float>(std::atan2(std::sqrt(pprime_b0.Px() * pprime_b0.Px() + pprime_b0.Py() * pprime_b0.Py()), pprime_b0.Pz()));
          phi_b0_p        = static_cast<float>(std::atan2(pprime_b0.Py(), pprime_b0.Px()));
          if (beams.p_beam.Pz() > 0) xL_B0 = static_cast<float>(pprime_b0.Pz() / beams.p_beam.Pz());
        }
      }
    }

    // ------------------------------------------------------------------------
    // 5.7 Compute Diffractive x_pom and beta for RP and B0
    //     Using Electron Method (x_EM) for reconstructed DIS kinematics:
    //     x_pom = 1 - x_L,   beta = x_EM / x_pom
    // ------------------------------------------------------------------------
    if (is_good(xL_RP)) {
      xpom_RP = 1.0f - xL_RP;
      if (is_good(x_EM) && xpom_RP != 0.0f) {
        beta_RP = x_EM / xpom_RP;
      }
    }

    if (is_good(xL_B0)) {
      xpom_B0 = 1.0f - xL_B0;
      if (is_good(x_EM) && xpom_B0 != 0.0f) {
        beta_B0 = x_EM / xpom_B0;
      }
    }

    // Fill current event into output TTree
    out_tree->Fill();

    // ------------------------------------------------------------------------
    // 5.8 Console Progress Bar
    // ------------------------------------------------------------------------
    fileEntry++;
    if (fileEntry % step == 0 || fileEntry == totalTreeEvents) {
      double progress = totalTreeEvents > 0 ? static_cast<double>(fileEntry) / totalTreeEvents : 0.0;
      int barWidth = 10;
      std::string bar = "[";
      int pos = barWidth * progress;
      for (int i = 0; i < barWidth; ++i) {
        if (i < pos)
          bar += "=";
        else if (i == pos)
          bar += ">";
        else
          bar += " ";
      }
      bar += "]";
      std::cout << "[File " << (currentTreeNum + 1) << "/" << files.size()
                << "] " << currentFilename << " | " << bar << " "
                << int(progress * 100.0) << "% (" << fileEntry << "/"
                << totalTreeEvents << ")   \r";
      std::cout.flush();
    }
  }

  // --------------------------------------------------------------------------
  // 6. Write Output File and Clean Up
  // --------------------------------------------------------------------------
  std::cout << std::endl;
  fout->cd();
  out_tree->Write();
  fout->Close();

  std::cout << "Output written in " << outputName << "\n";
  return 0;
}