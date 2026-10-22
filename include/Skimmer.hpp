// ==============================================================================
// Diffractive Deep Inelastic Scattering (DDIS) Analysis - Helper Functions & Definitions
//
// Description:
//   This header file provides physical constants, detector geometry limits,
//   kinematic calculation routines, Lorentz boost/crossing-angle corrections
//   ("afterburner" removal), and file/path parsing utilities used by the DDIS
//   skimmer (Skimmer.cpp) for EIC simulation data.
// ==============================================================================

#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <regex>
#include <string>

#include "Math/GenVector/PxPyPzE4D.h"
#include "Math/GenVector/PxPyPzM4D.h"
#include "Math/GenVector/RotationX.h"
#include "Math/GenVector/RotationY.h"
#include "Math/VectorUtil.h" // IWYU pragma: keep
#include "TMath.h"
#include "TTreeReader.h"     // IWYU pragma: keep
#include "TTreeReaderArray.h"

// ------------------------------------------------------------------------------
// Type Aliases for ROOT GenVector 3D and 4D Vector Math
// ------------------------------------------------------------------------------
using ROOT::Math::RotationX;
using ROOT::Math::RotationY;
using ROOT::Math::VectorUtil::boost;
using P3MVector = ROOT::Math::LorentzVector<ROOT::Math::PxPyPzM4D<double>>; // (px, py, pz, mass)
using P3EVector = ROOT::Math::LorentzVector<ROOT::Math::PxPyPzE4D<double>>; // (px, py, pz, energy)
using MomVector = ROOT::Math::DisplacementVector3D<ROOT::Math::Cartesian3D<Double_t>, ROOT::Math::DefaultCoordinateSystemTag>;

// ------------------------------------------------------------------------------
// Far-Forward Detector Angular Acceptance Limits (in milliradians)
// ------------------------------------------------------------------------------
// Roman Pots (RP): far-forward proton spectrometer for very small angles
static constexpr double THETA_RP_MAX_MRAD = 5.0;

// B0 Spectrometer: forward silicon tracking detector for intermediate polar angles
static constexpr double THETA_B0_MIN_MRAD = 5.5;
static constexpr double THETA_B0_MAX_MRAD = 20.0;

// ------------------------------------------------------------------------------
// Physical Constants (in GeV / GeV/c^2)
// ------------------------------------------------------------------------------
static constexpr double MASS_E = 0.000511; // Electron mass in GeV
static constexpr double MASS_P = 0.938272; // Proton mass in GeV

// Sentinel value used to represent missing, unmeasured, or invalid quantities
static constexpr float BADVAL = -999.f;

// ------------------------------------------------------------------------------
// EIC Beam Crossing Angle & Afterburner Frame Transformation Parameters
// ------------------------------------------------------------------------------
// Nominal EIC crossing angle: -25 mrad in the horizontal (xz) plane
static Float_t fXAngle{-0.025};

// Cached rotation and boost operators to transform vectors to the Head-on Frame
static RotationX rotAboutX;
static RotationY rotAboutY;
static MomVector vBoostToCoM;
static MomVector vBoostToHoF;

// ------------------------------------------------------------------------------
// Validation Helper Functions
// ------------------------------------------------------------------------------
// Check whether a floating-point value is finite and not equal to the sentinel BADVAL
static bool is_good(float x) { return std::isfinite(x) && x != BADVAL; }

// Return the default invalid sentinel value
static float badval() { return BADVAL; }

// Safely extract the first element of a TTreeReaderArray, or BADVAL if empty
template <typename T> static float safe_first(const TTreeReaderArray<T> &arr) {
  return (arr.GetSize() > 0) ? static_cast<float>(arr[0]) : badval();
}

// ------------------------------------------------------------------------------
// Crossing Angle / Afterburner Transformations
// ------------------------------------------------------------------------------
// Compute afterburner correction parameters from nominal beam 4-vectors and apply them.
// Transforms from the EIC crossing-angle laboratory frame to the collinear Head-on Frame (HoF):
//   1. Boosts to the e-p Center-of-Mass (CoM) frame.
//   2. Rotates around Y and X axes to align beams along the z-axis.
//   3. Boosts along z back to the Head-on collinear reference frame.
// Caches the transformation matrices/vectors for subsequent particle transformations.
static void undoAfterburnAndCalc(P3MVector &p, P3MVector &k) {
  P3MVector p_beam(fXAngle * p.E(), 0., p.E(), p.M());
  P3MVector e_beam(0., 0., -k.E(), k.M());

  // Boost to Center-of-Mass frame
  P3MVector CoM_boost = p_beam + e_beam;
  vBoostToCoM.SetXYZ(-CoM_boost.X() / CoM_boost.E(), -CoM_boost.Y() / CoM_boost.E(), -CoM_boost.Z() / CoM_boost.E());

  p_beam = boost(p_beam, vBoostToCoM);
  e_beam = boost(e_beam, vBoostToCoM);

  // Rotations to align beams collinearly along z
  Float_t fRotY = -1.0 * TMath::ATan2(p_beam.X(), p_beam.Z());
  Float_t fRotX =  1.0 * TMath::ATan2(p_beam.Y(), p_beam.Z());

  rotAboutY = RotationY(fRotY);
  rotAboutX = RotationX(fRotX);

  p_beam = rotAboutY(p_beam);
  p_beam = rotAboutX(p_beam);
  e_beam = rotAboutY(e_beam);
  e_beam = rotAboutX(e_beam);

  // Longitudinal boost to Head-on Frame (HoF)
  P3EVector HoF_boost(0., 0., CoM_boost.Z(), CoM_boost.E());
  vBoostToHoF.SetXYZ(HoF_boost.X() / HoF_boost.E(), HoF_boost.Y() / HoF_boost.E(), HoF_boost.Z() / HoF_boost.E());

  p_beam = boost(p_beam, vBoostToHoF);
  e_beam = boost(e_beam, vBoostToHoF);

  // Update input beam 4-vectors with their HoF coordinates
  p.SetPxPyPzE(p_beam.X(), p_beam.Y(), p_beam.Z(), p_beam.E());
  k.SetPxPyPzE(e_beam.X(), e_beam.Y(), e_beam.Z(), e_beam.E());
}

// Apply the cached afterburner correction (CoM boost -> rotY -> rotX -> HoF boost)
// to transform any 4-momentum vector into the collinear Head-on Frame
static void undoAfterburn(P3MVector &a) {
  a = boost(a, vBoostToCoM);
  a = rotAboutY(a);
  a = rotAboutX(a);
  a = boost(a, vBoostToHoF);
}

// ------------------------------------------------------------------------------
// Beam Kinematics Container
// ------------------------------------------------------------------------------
struct BeamInfo {
  P3MVector e_beam;                  // Electron beam 4-momentum in HoF
  P3MVector p_beam;                  // Proton beam 4-momentum in HoF
  double    fMass_electron = MASS_E; // Electron mass (GeV)
  double    fMass_proton   = MASS_P; // Proton mass (GeV)
};

// ------------------------------------------------------------------------------
// Kinematic Calculations & Physics Helpers
// ------------------------------------------------------------------------------

// Construct a P3MVector from components (px, py, pz, mass)
static P3MVector make_p3m(double px, double py, double pz, double m) {
  return P3MVector(px, py, pz, m);
}

// Build a 4-momentum for a reconstructed particle:
// assigns physical mass for known species (e-, p) or calculates invariant mass from (E, p)
static P3MVector build_reco_p4(float px, float py, float pz, float E, int pdg) {
  double mass = 0.0;
  if (std::abs(pdg) == 11) {
    mass = MASS_E;
  } else if (std::abs(pdg) == 2212) {
    mass = MASS_P;
  } else {
    const double p2 = px * px + py * py + pz * pz;
    const double m2 = std::max(0.0, static_cast<double>(E) * E - p2);
    mass = std::sqrt(m2);
  }
  return make_p3m(px, py, pz, mass);
}

// Invariant mass squared of the hadronic final state X: M_X^2 = (p_X)^2
static double CalcMX2(const P3MVector &X_system) { return X_system.M2(); }

// Compute squared center-of-mass energy of the photon-proton system: W^2 = W * W
static float compute_W2_from_W(float W) {
  return (W > 0.f && std::isfinite(W)) ? W * W : badval();
}

// Calculate the absolute Mandelstam t variable: |t| = |(p_beam - p_scattered)^2|
static float compute_t_abs(const P3MVector &p_in, const P3MVector &p_out) {
  const double tabs = TMath::Abs((p_in - p_out).M2());
  return std::isfinite(tabs) ? static_cast<float>(tabs) : badval();
}

// Calculate Pomeron momentum fraction: x_pom = x_Bjorken / beta
static float compute_xpom(float beta, float x) {
  if (!(beta > 0.f) || !(x > 0.f))
    return badval();
  const float xpom = x / beta;
  return std::isfinite(xpom) ? xpom : badval();
}

// Calculate diffractive parton momentum fraction:
// beta = Q^2 / (Q^2 + M_X^2 - t)
static float compute_beta(float Q2, float MX2, float t_abs) {
  if (!(Q2 > 0.f) || !(MX2 >= 0.f) || !(t_abs >= 0.f))
    return badval();
  const double denom = static_cast<double>(Q2) + static_cast<double>(MX2) - t_abs;
  if (denom <= 0.0)
    return badval();
  const double beta = static_cast<double>(Q2) / denom;
  return std::isfinite(beta) ? static_cast<float>(beta) : badval();
}

// Calculate polar angle theta in milliradians (mrad):
// theta = atan2(p_T, |pz|) * 1000
static float CalculateThetaMrad(float px, float py, float pz) {
  if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz))
    return badval();
  const float pt    = std::sqrt(px * px + py * py);
  const float theta = std::atan2(pt, std::fabs(pz));
  return std::isfinite(theta) ? theta * 1000.f : badval();
}

// ------------------------------------------------------------------------------
// File Name & Path Parsing Helpers
// ------------------------------------------------------------------------------

// Parse electron and proton beam energies from a file name pattern (e.g. "18x275", "10x100", "5x41")
static bool ParseBeamEnergiesFromFilename(const std::string &filePath,
                                          double &eBeamGeV, double &pBeamGeV) {
  auto isDelim = [](char c) { return c == '_' || c == '-' || c == '.'; };
  const size_t slashPos = filePath.find_last_of("/\\");
  const std::string fileName = (slashPos == std::string::npos)
                                   ? filePath
                                   : filePath.substr(slashPos + 1);
  if (fileName.empty())
    return false;

  for (size_t start = 0; start < fileName.size(); ++start) {
    const unsigned char c0 = static_cast<unsigned char>(fileName[start]);
    if (!std::isdigit(c0)) continue;
    size_t mid = start;
    bool dotSeen = false;
    while (mid < fileName.size()) {
      const char c = fileName[mid];
      if (std::isdigit(static_cast<unsigned char>(c))) {
        ++mid;
        continue;
      }
      if (c == '.' && !dotSeen) {
        dotSeen = true;
        ++mid;
        continue;
      }
      break;
    }
    if (mid <= start || mid >= fileName.size())
      continue;
    if (fileName[mid] != 'x' && fileName[mid] != 'X')
      continue;
    const size_t rightStart = mid + 1;
    if (rightStart >= fileName.size())
      continue;
    if (!std::isdigit(static_cast<unsigned char>(fileName[rightStart])))
      continue;
    size_t end = rightStart;
    dotSeen = false;
    while (end < fileName.size()) {
      const char c = fileName[end];
      if (std::isdigit(static_cast<unsigned char>(c))) {
        ++end;
        continue;
      }
      if (c == '.' && !dotSeen) {
        dotSeen = true;
        ++end;
        continue;
      }
      break;
    }
    if (end <= rightStart)
      continue;
    if (start > 0 && !isDelim(fileName[start - 1]))
      continue;
    if (end < fileName.size() && !isDelim(fileName[end]))
      continue;
    try {
      const std::string eStr = fileName.substr(start, mid - start);
      const std::string pStr = fileName.substr(rightStart, end - rightStart);
      const double eCandidate = std::stod(eStr);
      const double pCandidate = std::stod(pStr);
      if (eCandidate > 0.0 && pCandidate > 0.0) {
        eBeamGeV = eCandidate;
        pBeamGeV = pCandidate;
        return true;
      }
    } catch (...) {
      // Continue scanning other potential tokens.
    }
  }
  return false;
}

// Validate and infer beam energies across all files in the input list.
// Ensures that all files correspond to the same beam energy configuration.
static bool InferBeamEnergiesFromFileList(const std::vector<std::string> &files, double &eBeamGeV, double &pBeamGeV, std::string *firstMatchedFile = nullptr, std::string *mismatchFile = nullptr) {
  bool   found = false;
  double eRef  = 0.0;
  double pRef  = 0.0;
  for (const auto &file : files) {
    double eCand = 0.0;
    double pCand = 0.0;
    if (!ParseBeamEnergiesFromFilename(file, eCand, pCand))
      continue;
    if (!found) {
      eRef  = eCand;
      pRef  = pCand;
      found = true;
      if (firstMatchedFile)
        *firstMatchedFile = file;
      continue;
    }
    const bool sameE = std::fabs(eCand - eRef) < 1e-9;
    const bool sameP = std::fabs(pCand - pRef) < 1e-9;
    if (!sameE || !sameP) {
      if (mismatchFile)
        *mismatchFile = file;
      return false;
    }
  }
  if (!found)
    return false;
  eBeamGeV = eRef;
  pBeamGeV = pRef;
  return true;
}

// Read lines from an input file list, ignoring empty lines and comments (#)
static std::vector<std::string> ReadFileListSimple(const std::string &path) {
  std::vector<std::string> files;
  std::ifstream fin(path);
  if (!fin.is_open())
    return files;
  std::string line;
  while (std::getline(fin, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    files.push_back(line);
  }
  return files;
}

// Extract beam configuration tag (e.g., "18x275", "10x100") from a path or file string
static std::string ExtractBeamTagFromString(const std::string &s) {
  std::smatch m;
  std::regex pat_ep(R"(e(\d+(?:\.\d+)?)_p(\d+(?:\.\d+)?))", std::regex::icase);
  if (std::regex_search(s, m, pat_ep))
    return m[1].str() + "x" + m[2].str();
  std::regex pat_x(R"((\d+(?:\.\d+)?)x(\d+(?:\.\d+)?))", std::regex::icase);
  if (std::regex_search(s, m, pat_x))
    return m[1].str() + "x" + m[2].str();
  return "unknown";
}

// Extract simulation campaign identifier (e.g. "24.08.0", "epic_craterlake") from directory path
static std::string ExtractSimulationCampaignFromString(const std::string &s) {
  std::smatch m;
  std::regex pat_reco(R"(/(?:RECO|reco)/([^/]+)/)");
  if (std::regex_search(s, m, pat_reco))
    return m[1].str();
  std::regex pat_ver(R"(\b(\d{2}\.\d{2}(?:\.\d+)?)\b)");
  if (std::regex_search(s, m, pat_ver))
    return m[1].str();
  return "";
}
