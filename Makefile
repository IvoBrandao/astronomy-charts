# Astronomy Charts — setup + image pipeline
#
#   make setup      install uv + git-lfs, create the venv, fetch the catalogs
#   make images     render every chart into output_images/
#   make help       list all targets
#
# Supported hosts: macOS (Homebrew or the official installer), Ubuntu/Debian,
# CachyOS/Arch (pacman).

SHELL := /bin/bash
.DEFAULT_GOAL := help

OS     := $(shell uname -s)
DISTRO := $(shell [ -r /etc/os-release ] && . /etc/os-release && echo $${ID:-unknown})
LIKE   := $(shell [ -r /etc/os-release ] && . /etc/os-release && echo $${ID_LIKE:-})

# uv may live on PATH or in ~/.local/bin right after the curl installer runs.
UV  ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
RUN := $(UV) run --frozen astrocharts

OUT     ?= output_images
FORMAT  ?= png        # png | svg | pdf | jpg
DPI     ?= 200        # raster resolution of static charts
FRAMES  ?= 72         # frames per rotating GIF
ARGS    := --out $(OUT) --format $(strip $(FORMAT)) --dpi $(strip $(DPI)) --frames $(strip $(FRAMES))

HYG_DIR := data/hyg
LFS_FILES := data/hyg/CURRENT/*.csv.gz,data/misc/dso.csv.gz

IS_ARCH   := $(filter arch cachyos endeavouros manjaro garuda,$(DISTRO) $(LIKE))
IS_DEBIAN := $(filter ubuntu debian pop linuxmint,$(DISTRO) $(LIKE))

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
.PHONY: help setup sysdeps uv sync data doctor

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage: make \033[36m<target>\033[0m [FORMAT=png|svg|pdf] [DPI=200] [FRAMES=72]\n"} \
	  /^[a-zA-Z0-9_-]+:.*##/ { printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2 } \
	  /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) }' $(MAKEFILE_LIST)

##@ Setup

setup: sysdeps uv sync data ## One-shot: system deps, uv, Python env, catalogs
	@echo -e "\n\033[32m✔ Ready.\033[0m Try: make images"

sysdeps: ## Install git + git-lfs + curl via the OS package manager
ifeq ($(OS),Darwin)
	@command -v brew >/dev/null || { echo "Homebrew not found; install git-lfs manually (https://git-lfs.com)"; exit 1; }
	@command -v git-lfs >/dev/null || brew install git-lfs
else ifneq ($(IS_ARCH),)
	@command -v git-lfs >/dev/null && command -v curl >/dev/null || sudo pacman -S --needed --noconfirm git git-lfs curl
else ifneq ($(IS_DEBIAN),)
	@command -v git-lfs >/dev/null && command -v curl >/dev/null || { sudo apt-get update && sudo apt-get install -y git git-lfs curl ca-certificates; }
else
	@echo "Unknown distro '$(DISTRO)'. Install git, git-lfs and curl yourself, then run 'make uv sync data'."
endif

uv: ## Install uv (brew on macOS, pacman on CachyOS/Arch, official installer elsewhere)
	@if command -v uv >/dev/null 2>&1 || [ -x "$(HOME)/.local/bin/uv" ]; then \
	  echo "uv already installed: $$($(UV) --version)"; \
	elif [ "$(OS)" = "Darwin" ] && command -v brew >/dev/null; then \
	  brew install uv; \
	elif [ -n "$(IS_ARCH)" ]; then \
	  sudo pacman -S --needed --noconfirm uv; \
	else \
	  curl -LsSf https://astral.sh/uv/install.sh | sh; \
	fi

sync: ## Create .venv and install the locked dependencies
	$(UV) sync --frozen

data: ## Fetch the HYG submodule and pull its LFS catalogs (stars + deep-sky objects)
	GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1 $(HYG_DIR)
	cd $(HYG_DIR) && git lfs install --local >/dev/null && git lfs pull --include "$(LFS_FILES)"
	@ls -lh $(HYG_DIR)/data/hyg/CURRENT/*.csv.gz $(HYG_DIR)/data/misc/dso.csv.gz

doctor: ## Print detected platform and tool versions
	@echo "OS=$(OS) DISTRO=$(DISTRO) LIKE=$(LIKE)"
	@echo "uv: $$($(UV) --version 2>/dev/null || echo missing)"
	@echo "git-lfs: $$(git lfs version 2>/dev/null || echo missing)"
	@ls $(HYG_DIR)/data/hyg/CURRENT/*.csv.gz >/dev/null 2>&1 && echo "HYG catalog: ok" || echo "HYG catalog: missing (run make data)"

# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
CHARTS_2D := polar allsky galactic hr galaxies messier time-machine constellations
CHARTS_3D := polar-3d neighborhood

.PHONY: images images-2d images-3d $(CHARTS_2D) $(CHARTS_3D) html clean

##@ Images

images: ## Render every chart (2D + 3D)
	$(RUN) all $(ARGS)

images-2d: $(CHARTS_2D) ## Render only the flat charts

images-3d: $(CHARTS_3D) ## Render only the 3D renders, GIFs and interactive HTML

polar: ## North + south polar star charts
	$(RUN) polar $(ARGS)

polar-3d: ## Celestial sphere globes, rotating GIF and interactive HTML
	$(RUN) polar --3d $(ARGS)

allsky: ## Full-sky equatorial Mollweide map with constellations
	$(RUN) allsky $(ARGS)

galactic: ## Full-sky map in galactic coordinates (Milky Way along the equator)
	$(RUN) galactic $(ARGS)

hr: ## Hertzsprung–Russell diagram of ~100k stars
	$(RUN) hr $(ARGS)

galaxies: ## 220k galaxies: the zone of avoidance and the Virgo supercluster
	$(RUN) galaxies $(ARGS)

messier: ## Poster of 109 Messier objects, one card each
	$(RUN) messier $(ARGS)

time-machine: ## Constellations deforming over ±100,000 years of stellar motion
	$(RUN) time-machine $(ARGS)

constellations: ## Poster of all 88 constellations
	$(RUN) constellations $(ARGS)

neighborhood: ## 3D map of every star within 20 parsecs (PNG + GIF + HTML)
	$(RUN) neighborhood $(ARGS)

clean: ## Delete generated images
	rm -rf $(OUT)/*.png $(OUT)/*.svg $(OUT)/*.pdf $(OUT)/*.jpg $(OUT)/*.gif $(OUT)/*.html
