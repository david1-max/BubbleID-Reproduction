# PowerShell setup script for BubbleID environment setup
# Run this in an Administrator PowerShell window or Anaconda Prompt

Write-Host "Starting BubbleID Environment Setup..." -ForegroundColor Cyan

# 1. Create Conda Environment
Write-Host "Creating conda environment 'bubbleid' with Python 3.10..." -ForegroundColor Yellow
conda create -n bubbleid python=3.10 -y

# 2. Activate environment and install packages
Write-Host "To install dependencies, please run the following commands in your activated 'bubbleid' environment:" -ForegroundColor Yellow
Write-Host "  conda activate bubbleid" -ForegroundColor Green
Write-Host "  conda install anaconda::git -y" -ForegroundColor Green
Write-Host "  pip install --upgrade pip setuptools wheel" -ForegroundColor Green
Write-Host "  pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124" -ForegroundColor Green
Write-Host "  pip install git+https://github.com/facebookresearch/detectron2.git" -ForegroundColor Green
Write-Host "  pip install numpy==1.23 opencv-python filterpy super-gradients" -ForegroundColor Green
Write-Host "  pip install bubbleid" -ForegroundColor Green
