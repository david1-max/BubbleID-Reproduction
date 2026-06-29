import numpy as np
import os

output_dir = "output_results"
npy_files = [
    "vapor_120W.npy",
    "vaporBase_bt-120W.npy",
    "bubble_size_bt-120W.npy",
    "bubind_120W.npy",
    "frames_120W.npy",
    "class_120W.npy",
    "bubclass_120W.npy"
]

print("=== BubbleID .npy File Inspector ===\n")
for f_name in npy_files:
    file_path = os.path.join(output_dir, f_name)
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        continue
        
    try:
        # Load numpy array
        data = np.load(file_path, allow_pickle=True)
        print(f"📄 File: {f_name}")
        print(f"   Shape: {data.shape}")
        print(f"   Data Type: {data.dtype}")
        
        # Display sample content based on dimension
        if len(data.shape) == 0:
            print(f"   Value: {data}")
        else:
            print(f"   First 5 elements: {list(data[:5])}")
        print("-" * 40)
    except Exception as e:
        print(f"❌ Error reading {f_name}: {e}")
        print("-" * 40)
