# BubbleID Deep Learning Reproduction Framework

This repository contains a complete reproduction of the **BubbleID** deep learning framework—an AI-driven computer vision tool designed to automate pool boiling heat transfer analysis. 

It segments bubble boundaries, tracks bubble lifecycles, and extracts physical properties (like bubble counts, vapor fraction, and local interface velocities) from high-speed camera footage.

----

## 🚀 Key Features

*   **Instance Segmentation**: Automates contour extraction of bubbles and vapor bases using **Detectron2 (Mask R-CNN)**.
*   **Object Tracking**: Links bubbles across frames using **OC-SORT** to analyze individual bubble growth and departure.
*   **Physical Quantity Analysis**: Computes real-time bubble counts and vapor fractions.
*   **Velocity Vector Mapping**: Tracks local interface growth velocity vectors (using cKDTree nearest-neighbor boundary mapping) and draws arrow vectors.
*   **Visualizer Video Output**: Custom video compiler that draws the green boundaries and red velocity vectors onto the rising bubble.

-----

## 📂 Project Structure

*   **`run_bubble_analysis.py`**: The primary runner. Automatically downloads experimental data, runs segmentation & tracking, and outputs plots and tracking videos.
*   **`train_bubble_segmentation.py`**: Fine-tuning template to train Mask R-CNN on custom annotated bubble datasets.
*   **`convert_labelme_to_coco.py`**: Helper script to convert standard LabelMe annotations (`.json` polygons) into the COCO format required for training.
*   **`requirements.txt`**: Complete list of pinned dependencies.

---

## 🛠️ Installation & Setup (Windows)

To set up this project, open your **Anaconda Prompt** or **Miniconda Prompt** and follow these commands:

### 1. Install Prerequisites
*   Install [Anaconda / Miniconda](https://www.anaconda.com/download).
*   Install [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (required to compile Detectron2 on Windows).

### 2. Clone and Setup Environment
Navigate to your project directory and run:
```bash
# Activate Git in Conda
conda install anaconda::git -y

# Create and activate Python 3.10 environment
conda create -n bubbleid python=3.10 -y
conda activate bubbleid

# Upgrade core pip packages
pip install --upgrade pip setuptools wheel

# Install PyTorch (CUDA 12.4 compatible)
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install Detectron2 (compiles from source)
pip install --no-build-isolation git+https://github.com/facebookresearch/detectron2.git

# Install scientific libraries and BubbleID
pip install numpy==1.23 opencv-python filterpy super-gradients bubbleid setuptools<=80.10.2
```

----

## 🏃 How to Run the Analysis

### 1. Download Datasets
*   **Experimental Data**: Download the steady-state boiling tutorial dataset from [OSF (osf.io/2gwj5)](https://osf.io/2gwj5/). Unzip it inside your project folder as `data/SteadyStateTest/`.
*   **Pre-trained Model**: Download the pre-trained weights from [OSF (osf.io/uy2ad)](https://osf.io/uy2ad/) and save the `.pth` file as `models/bubbleid_segmentation_weights.pth` in your project folder.

### 2. Run the Analysis Pipeline
```bash
python run_bubble_analysis.py
```

---

## 📊 Outputs & Results

After running the script, the following visual charts and tracking results are generated and stored in the **`output_results/`** directory:

### 1. Bubble Count Chart
![Bubble Count Chart](output_results/bcfig_120W.png)
*   **`bcfig_120W.png`**: Time-series chart showing the rolling average of active bubble populations.

### 2. Vapor Fraction Chart
![Vapor Fraction Chart](output_results/vaporfig_120W.png)
*   **`vaporfig_120W.png`**: Time-series chart tracking the total vapor volume fraction over time.

### 3. Tracked Bounding Boxes & Videos
*   **`bb-Boiling-output-120W.txt`**: Raw tracking coordinate log database (Frame ID, Track ID, Box Coordinates).
*   **`vel_bubble_8.mp4`**: A compiled high-speed video tracking the largest rising bubble (Bubble ID 8) outlined in green with red arrows showing its local boundary velocity vectors.

---

## 🔧 Technical Workarounds Applied
To run this framework successfully, the following compatibility fixes were implemented:
1.  **Setuptools Deprecation Pin (`setuptools<=80.10.2`)**: Solved `ModuleNotFoundError: No module named 'pkg_resources'` caused by newer setuptools versions deprecating legacy imports used by Detectron2.
2.  **BubbleID Library Namespace Injection**: Appended the nested package folders to Python's `sys.path` to fix internal imports (`from ocsort import ocsort`).
3.  **Checkpoint Class Count Patch (`NUM_CLASSES = 2`)**: Resolved model shape mismatch errors that completely skipped loading segmentation weights by setting classes to 2 (bubble & vapor base).
4.  **Path Trailing Slashes**: Normalized directories to ensure the library's path concatenation didn't drop slashes when saving `.npy` and `.png` files.
