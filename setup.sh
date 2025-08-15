#!/bin/bash

# Exit immediately if a command fails
set -e
INITIALDIR="$(pwd)"
# 1. Create and activate Python virtual environment
echo "Creating Python virtual environment..."
python3 -m venv .venv

echo "Activating virtual environment..."
source .venv/bin/activate

# 2. Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# 3. Install required Python packages
echo "Installing required packages..."
pip install matplotlib cartopy pandas numpy tqdm networkx

# 4. Clone the latest HYG dataset from Codeberg
HYG_DIR="data/hyg"
if [ -d "$HYG_DIR" ]; then
    echo "Directory '$HYG_DIR' already exists. Pulling latest changes..."
    cd "$HYG_DIR"
    brew install git-lfs
    git lfs install
    git lfs pull
    cd "$INITIALDIR"
fi


mkdir -p data/stellarium_data/modern_iau
wget -O data/stellarium_data/modern_iau/index.json \
"https://raw.githubusercontent.com/Stellarium/stellarium-skycultures/master/modern_iau/index.json"

mkdir -p data/stellarium_data/modern_st
wget -O data/stellarium_data/modern_st/index.json \
"https://github.com/Stellarium/stellarium/blob/master/skycultures/modern_st/index.json"

# 5. Freeze installed packages into requirements.txt
echo "Freezing installed packages to requirements.txt..."
pip freeze > requirements.txt

echo "Setup complete!"
echo ""
echo " - To activate the environment later: source venv/bin/activate"
echo " - The HYG catalog is cloned into the './$HYG_DIR' directory."
