#ifndef INCLUSIVE_SYSTEMATICS_HPP
#define INCLUSIVE_SYSTEMATICS_HPP

// ==============================================================================
// InclusiveSystematics.hpp
//
// Systematic uncertainty model for inclusive DIS cross sections derived from
// the ePIC Early Science Report and EIC Yellow Report benchmarks.
// ==============================================================================

#include <cmath>
#include <iomanip>
#include <iostream>

struct InclusiveSystematics {
    // Normalization systematic uncertainties (correlated across bins)
    double lumi_norm           = 0.01;  // Luminosity measurement (1%)
    double elec_purity_norm    = 0.01;  // Electron PID / purity normalization (1%)
    double bin_centering_norm  = 0.01;  // Bin centering correction normalization (1%)
    double acc_eff_bkg_norm    = 0.02;  // Acceptance / efficiency / background normalization (2%)

    // Point-to-point (uncorrelated) systematic uncertainties
    double elec_purity_p2p     = 0.01;  // Electron identification purity per bin (1%)
    double rad_corr_p2p        = 0.01;  // QED radiative corrections per bin (1%)
    double acc_eff_bkg_p2p     = 0.02;  // Acceptance / background point-to-point (2%)
    double low_y_p2p           = 0.02;  // Low inelasticity y uncertainty (2%)

    // Computes total normalization uncertainty (relative fraction)
    double getNormFrac() const {
        return std::sqrt(lumi_norm * lumi_norm +
                         elec_purity_norm * elec_purity_norm +
                         bin_centering_norm * bin_centering_norm +
                         acc_eff_bkg_norm * acc_eff_bkg_norm);
    }

    // Computes point-to-point uncertainty (relative fraction)
    double getP2PFrac(double y = -1.0) const {
        double sumSq = elec_purity_p2p * elec_purity_p2p +
                       rad_corr_p2p * rad_corr_p2p +
                       acc_eff_bkg_p2p * acc_eff_bkg_p2p;
        if (y < 0.0 || y < 0.05) {
            sumSq += low_y_p2p * low_y_p2p;
        }
        return std::sqrt(sumSq);
    }

    // Computes total systematic uncertainty (relative fraction)
    double getTotSystFrac(double y = -1.0) const {
        const double norm = getNormFrac();
        const double p2p  = getP2PFrac(y);
        return std::sqrt(norm * norm + p2p * p2p);
    }

    // Prints systematic uncertainty budget to console
    void print() const {
        std::cout << "--- Systematic Uncertainty Configuration ---\n"
                  << "  Luminosity norm:       " << std::setw(5) << (lumi_norm * 100.0) << " %\n"
                  << "  Electron purity norm:  " << std::setw(5) << (elec_purity_norm * 100.0) << " %\n"
                  << "  Bin centering norm:    " << std::setw(5) << (bin_centering_norm * 100.0) << " %\n"
                  << "  Acc/Eff/Bkg norm:      " << std::setw(5) << (acc_eff_bkg_norm * 100.0) << " %\n"
                  << "  Electron purity p2p:   " << std::setw(5) << (elec_purity_p2p * 100.0) << " %\n"
                  << "  Rad correction p2p:    " << std::setw(5) << (rad_corr_p2p * 100.0) << " %\n"
                  << "  Acc/Eff/Bkg p2p:       " << std::setw(5) << (acc_eff_bkg_p2p * 100.0) << " %\n"
                  << "  Low-y p2p:             " << std::setw(5) << (low_y_p2p * 100.0) << " %\n"
                  << "  => Total Norm:         " << std::setw(5) << (getNormFrac() * 100.0) << " %\n"
                  << "  => Total Point-to-Point: " << std::setw(5) << (getP2PFrac() * 100.0) << " %\n"
                  << "  => Total Systematics:  " << std::setw(5) << (getTotSystFrac() * 100.0) << " %\n"
                  << "--------------------------------------------\n";
    }
};

#endif // INCLUSIVE_SYSTEMATICS_HPP
