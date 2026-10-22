# ==============================================================================
# Makefile - DDIS Analysis Suite (ePIC Collaboration)
#
# Builds all analysis executables for Diffractive Deep Inelastic Scattering (DDIS)
# physics analyses at the Electron-Ion Collider into the bin/ directory.
#
# Usage:
#   make -j$(nproc)         # Build all analysis programs and Skimmer into bin/
#   make <target>           # Build a specific target (e.g., make Steering)
#   make install            # Install binaries to ../local/bin (already in PATH)
#   make clean              # Remove compiled binaries and dependency files
#   make help               # Display available targets
# ==============================================================================

CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -MMD -MP
SRCDIR   := src
INCDIR   := include
BINDIR   := bin

# ROOT Configuration
ROOT_CFLAGS := $(shell root-config --cflags)
ROOT_LIBS   := $(shell root-config --glibs)

# Miniconda / system paths for yaml-cpp and ePIC libraries
CONDA_DIR ?= $(HOME)/miniconda

# Include and library search paths (supports host and eic-shell container)
INCLUDES := -I$(INCDIR) -I$(CONDA_DIR)/include -I/opt/local/include -I/usr/local/include $(ROOT_CFLAGS)
LIBS     := -L$(CONDA_DIR)/lib -L/opt/local/lib -L/usr/local/lib $(ROOT_LIBS) -lyaml-cpp -Wl,-rpath,$(CONDA_DIR)/lib

# EDM4hep / Podio configuration for Skimmer
SKIM_LIBS := $(LIBS) -lpodio -lpodioRootIO -ledm4eic -ledm4hep

# All analysis executables
TARGETS := \
    Control_plot \
    CutVal \
    Cutflow \
    CuttedPhaseSpace \
    DensityPairs \
    DiffractiveReducedCrossSection \
    Distributions \
    ElectronERes \
    InclusiveReducedCrossSection \
    MomentumRes \
    MultidimentionalRes \
    PhaseSpace \
    Q2Res \
    Resolution_Cuts \
    Response \
    Response_Cut \
    ScatProtPz \
    Skim \
    Steering \
    W2Res \
    betaRes \
    mX2Res \
    tRes \
    t_CrossSection \
    xLRes \
    xbjRes \
    yRes

# Binary paths inside bin/
TARGET_BINS := $(addprefix $(BINDIR)/, $(TARGETS))

.PHONY: all clean help install uninstall skim Skimmer mx2Res $(TARGETS)

# Default target: build all analysis executables and Skim into bin/
all: $(TARGET_BINS)

# Allow building individual targets by name (e.g. 'make Steering' builds 'bin/Steering')
$(TARGETS): %: $(BINDIR)/%

# Ensure output directory exists
$(BINDIR):
	@mkdir -p $(BINDIR)

# Rule for mX2Res (source is mx2Res.cpp)
$(BINDIR)/mX2Res: $(SRCDIR)/mx2Res.cpp | $(BINDIR)
	@echo "  CXX  $@"
	@$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@ $(LIBS)

# Alias for mx2Res -> bin/mX2Res
mx2Res: $(BINDIR)/mX2Res
$(BINDIR)/mx2Res: $(BINDIR)/mX2Res

# Rule for Skim (source is Skimmer.cpp)
$(BINDIR)/Skim: $(SRCDIR)/Skimmer.cpp | $(BINDIR)
	@echo "  CXX  $@"
	@$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@ $(SKIM_LIBS)

# Alias for Skimmer / skim -> bin/Skim
Skimmer: $(BINDIR)/Skim
skim: $(BINDIR)/Skim
$(BINDIR)/Skimmer: $(BINDIR)/Skim

# Generic pattern rule for all other standard analysis targets in bin/
$(BINDIR)/%: $(SRCDIR)/%.cpp | $(BINDIR)
	@echo "  CXX  $@"
	@$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@ $(LIBS)

# Include generated header dependency files (.d) located in bin/
-include $(TARGET_BINS:=.d)

PREFIX ?= ../local

# Install binaries into $(PREFIX)/bin (which is in PATH inside eic-shell)
install: all
	@echo "Installing binaries into $(PREFIX)/bin..."
	@mkdir -p $(PREFIX)/bin
	@cp -f $(TARGET_BINS) $(PREFIX)/bin/
	@echo "Done! You can now run all executables directly (e.g. 'Steering', 'Q2Res', 'Skim') without './'."

uninstall:
	@echo "Uninstalling binaries from $(PREFIX)/bin..."
	@rm -f $(addprefix $(PREFIX)/bin/, $(TARGETS))

clean:
	@echo "Cleaning compiled executables and dependency files..."
	@rm -rf $(BINDIR) $(TARGETS) mx2Res Skimmer *.d

help:
	@echo "======================================================================"
	@echo "DDIS Analysis Suite - Build System"
	@echo "======================================================================"
	@echo "Available commands:"
	@echo "  make -j\$$(nproc)       Build all executables into $(BINDIR)/"
	@echo "  make <target>         Build a specific executable (e.g. make Steering)"
	@echo "  make install          Install executables to $(PREFIX)/bin (already in PATH)"
	@echo "  make clean            Remove $(BINDIR)/ and all legacy .d / binaries"
	@echo "  make help             Display this message"
	@echo ""
	@echo "Targets (27 executables in $(BINDIR)/):"
	@echo "  $(TARGETS)"
	@echo "======================================================================"
