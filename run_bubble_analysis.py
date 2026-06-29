import sys
import os

# Workaround for BubbleID package bug: their internal module tries to import 'ocsort' directly, 
# but it is nested inside the 'BubbleID' package directory. We add it to sys.path.
bubbleid_dir = os.path.join(sys.prefix, "Lib", "site-packages", "BubbleID")
if bubbleid_dir not in sys.path and os.path.exists(bubbleid_dir):
    sys.path.append(bubbleid_dir)

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from BubbleID.BubbleID import DataAnalysis

def bbox_iou(box1, box2):
    """
    Computes Intersection over Union (IoU) of two bounding boxes.
    Box format: [x1, y1, x2, y2]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0

def generate_bubble_video(video_path, image_folder, save_folder, weights_path, bubble_id=14):
    """
    Custom script to recreate the velocity vector video writer.
    It matches bounding boxes from the tracking output to predicted segmentation masks,
    draws green bubble contours, and overlays red velocity arrows frame-by-frame.
    """
    print(f"\n--- Generating Custom Velocity Visualization Video for Bubble {bubble_id} ---")
    
    # 1. Load generated files
    frameind_file = os.path.join(save_folder, "frames_120W.npy")
    tracking_output_file = os.path.join(save_folder, "bb-Boiling-output-120W.txt")
    
    if not os.path.exists(frameind_file) or not os.path.exists(tracking_output_file):
        print("Error: Tracking data files not found. Run the primary analysis first.")
        return
        
    frames = np.load(frameind_file, allow_pickle=True)
    if bubble_id >= len(frames) or len(frames[bubble_id]) == 0:
        print(f"Error: Bubble ID {bubble_id} is not valid or has no tracked frames.")
        return
        
    bubble_frames = frames[bubble_id]
    
    # Load tracking boxes database from file
    pred_data = np.loadtxt(tracking_output_file, delimiter=",").astype(float)
    # Filter rows matching this bubble track ID
    bubble_data = pred_data[pred_data[:, 1].astype(int) == bubble_id]
    
    # Create mapping of 0-indexed frame numbers to bounding boxes
    track_boxes = {}
    for row in bubble_data:
        frame_num = int(row[0]) - 1  # Convert 1-indexed Frame ID to 0-indexed
        track_boxes[frame_num] = row[3:7]  # [x1, y1, x2, y2]
    
    # 2. Get sorted frames
    image_paths = sorted([os.path.join(image_folder, f) for f in os.listdir(image_folder) if f.endswith('.jpg')])
    if not image_paths:
        print("Error: No frame images found in directory.")
        return
        
    # 3. Setup Detectron2 Predictor
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2
    cfg.MODEL.WEIGHTS = weights_path
    if not torch.cuda.is_available():
        cfg.MODEL.DEVICE = 'cpu'
    predictor = DefaultPredictor(cfg)
    
    # Get video properties
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    # 4. Setup Video Writer
    output_video_path = os.path.join(save_folder, f"vel_bubble_{bubble_id}.avi")
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(output_video_path, fourcc, 10, (width, height))
    
    # Extract contours
    contours = []
    print("Extracting bubble contours from frames using IoU box-matching...")
    for i in range(len(bubble_frames)):
        frame_idx = bubble_frames[i]
        if frame_idx >= len(image_paths):
            continue
            
        target_box = track_boxes.get(frame_idx)
        if target_box is None:
            contours.append(np.empty((0, 2)))
            continue
            
        new_im = cv2.imread(image_paths[frame_idx])
        outputs = predictor(new_im)
        boxes = outputs["instances"].pred_boxes.tensor.cpu().numpy()
        masks = outputs["instances"].pred_masks.cpu().numpy()
        
        # Match using IoU overlap (since indices can be re-ordered)
        best_iou = 0
        best_idx = -1
        for idx, box in enumerate(boxes):
            iou = bbox_iou(target_box, box)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
                
        if best_idx != -1 and best_iou > 0.4:
            mask = np.uint8(masks[best_idx]) * 255
            contours1, _ = cv2.findContours(mask, mode=cv2.RETR_TREE, method=cv2.CHAIN_APPROX_NONE)
            if len(contours1) > 0:
                largest_contour = max(contours1, key=cv2.contourArea)
                contours1 = np.array(largest_contour).reshape((-1, 2))
            else:
                contours1 = np.empty((0, 2))
            contours.append(contours1)
        else:
            contours.append(np.empty((0, 2)))
            
    # Write frames with drawn contours and velocity vectors
    print("Writing velocity vectors to video...")
    skip = 5
    for j in range(len(bubble_frames)):
        frame_idx = bubble_frames[j]
        if frame_idx >= len(image_paths):
            continue
        img = cv2.imread(image_paths[frame_idx])
        
        # Draw contour of current bubble
        if j < len(contours) and len(contours[j]) > 0:
            cv2.drawContours(img, [contours[j].reshape((-1, 1, 2)).astype(int)], -1, (0, 255, 0), 2)
            
            # Draw velocity vectors if we can look ahead
            if j + skip < len(contours) and len(contours[j+skip]) > 0:
                tree = cKDTree(contours[j + skip])
                distances, indices = tree.query(contours[j], k=1)
                
                # Draw arrows for a subset of points to avoid clutter
                for i in range(0, len(contours[j]), 8):
                    pt1 = contours[j][i].astype(int)
                    pt2 = contours[j+skip][indices[i]].astype(int)
                    # Draw arrow pointing in movement direction (growth vector)
                    cv2.arrowedLine(img, tuple(pt1), tuple(pt2), (0, 0, 255), 1, tipLength=0.3)
                    
        # Add frame text
        cv2.putText(img, f"Frame: {frame_idx} | Bubble: {bubble_id}", (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        out.write(img)
        
    out.release()
    print(f"Success! Video written to: {output_video_path}")

def run_analysis(video_path, image_folder, save_folder, weights_path):
    """
    Main run script for BubbleID framework analysis.
    """
    # 1. Setup check for data
    if not os.path.exists(video_path) or not os.path.exists(image_folder) or not os.listdir(image_folder):
        print("Error: Input experimental data (video or image frames) not found.")
        print(f"Expected video at: {video_path}")
        print(f"Expected frames folder at: {image_folder}")
        return
        
    # 2. Check for weights
    if not os.path.exists(weights_path):
        print(f"\n[Error] Pretrained model weights not found at: {weights_path}")
        print("Please ensure you download the weights and save them to the path above.")
        return

    # 3. Get Video properties
    print("Reading video properties...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}")
        return
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    print(f"Video Dimensions: {width}x{height}, Frame Rate: {fps} FPS")

    # Ensure save_folder has a trailing slash because BubbleID concatenates paths directly
    if not save_folder.endswith('/') and not save_folder.endswith('\\'):
        save_folder += '/'

    # Define device and pixel calibration factor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    px = 1.0 # Pixel calibration factor (pixels/mm). Set to 1.0 if not doing physical scaling.

    print(f"Initializing BubbleID DataAnalysis on device '{device}'...")
    analysis = DataAnalysis(
        imagesfolder=image_folder,
        videopath=video_path,
        savefolder=save_folder,
        extension="120W",
        modelweightsloc=weights_path,
        device=device,
        height=height,
        width=width,
        fps=fps,
        px=px
    )
    
    print("\nStep 1: Running deep learning segmentation and tracking...")
    # GenerateData takes 'thres' (default 0.5)
    analysis.GenerateData(thres=0.5)
    
    print("\nStep 2: Generating analysis plots...")
    # Generate standard plots from analysis results
    try:
        print("Plotting bubble count...")
        analysis.Plotbc()
    except Exception as e:
        print(f"Error plotting bubble count: {e}")

    try:
        print("Plotting vapor fraction...")
        analysis.Plotvf()
    except Exception as e:
        print(f"Error plotting vapor fraction: {e}")

    # Dynamically detect the largest rising bubble (based on Y-displacement and bounding box area)
    best_bubble_id = 1  # Default fallback
    try:
        tracking_output_file = os.path.join(save_folder, "bb-Boiling-output-120W.txt")
        if os.path.exists(tracking_output_file):
            pred_data = np.loadtxt(tracking_output_file, delimiter=",").astype(float)
            track_ids = pred_data[:, 1].astype(int)
            unique_ids = np.unique(track_ids)
            
            candidates = []
            for tid in unique_ids:
                bubble_rows = pred_data[track_ids == tid]
                frame_count = len(bubble_rows)
                # Ignore very short tracks
                if frame_count < 40:
                    continue
                
                # Bounding box sizes
                w = bubble_rows[:, 5] - bubble_rows[:, 3]
                h = bubble_rows[:, 6] - bubble_rows[:, 4]
                areas = w * h
                max_area = np.max(areas)
                mean_area = np.mean(areas)
                
                # Centroid Y coordinates and displacement
                y_centroids = (bubble_rows[:, 4] + bubble_rows[:, 6]) / 2.0
                sort_idx = np.argsort(bubble_rows[:, 0])
                y_sorted = y_centroids[sort_idx]
                y_start = y_sorted[0]
                y_end = y_sorted[-1]
                
                if y_end < 0:
                    continue
                    
                dy = y_start - y_end
                
                # Must be a rising bubble (displacement > 100 pixels)
                # AND must be a large bubble (max_area > 1000 pixels)
                if dy > 100 and max_area > 1000:
                    candidates.append((tid, frame_count, dy, max_area, mean_area))
                    
            if candidates:
                # Sort by max area (largest bubble first)
                candidates.sort(key=lambda x: -x[3])
                best_bubble_id = candidates[0][0]
                best_bubble_len = candidates[0][1]
                best_bubble_dy = candidates[0][2]
                best_bubble_area = candidates[0][3]
                print(f"Dynamic Detection: Selected large rising Bubble ID {best_bubble_id} "
                      f"(Frames: {best_bubble_len}, Upward Disp: {best_bubble_dy:.1f} px, Max Area: {best_bubble_area:.1f} px^2).")
    except Exception as e:
        print(f"Warning: Dynamic rising bubble detection failed ({e}). Using fallback ID 1.")

    try:
        print(f"Plotting interface velocity for bubble ID {best_bubble_id}...")
        analysis.PlotInterfaceVelocity(best_bubble_id)
    except Exception as e:
        print(f"Warning: Interface velocity plot failed: {e}")
        print("This is an internal BubbleID bug that occurs when tracking frames are misaligned. Skipping velocity plot...")
        
    # Generate the custom velocity visualization video!
    try:
        generate_bubble_video(video_path, image_folder, save_folder, weights_path, bubble_id=best_bubble_id)
    except Exception as e:
        print(f"Error generating velocity video: {e}")

    print(f"\nSuccess! Results and visualizations saved in: {save_folder}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run BubbleID tracking and statistics extraction.")
    parser.add_argument("--video", type=str, default="data/SteadyStateTest/120W.avi", help="Path to input boiling video.")
    parser.add_argument("--frames-dir", type=str, default="data/SteadyStateTest/Images-120W", help="Directory to store/load frames.")
    parser.add_argument("--output-dir", type=str, default="output_results", help="Directory to save tracking results.")
    parser.add_argument("--weights", type=str, default="models/bubbleid_segmentation_weights.pth", help="Path to model weights.")
    
    args = parser.parse_args()
    
    # Ensure folders exist
    os.makedirs(os.path.dirname(args.video) or '.', exist_ok=True)
    os.makedirs(args.frames_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.weights) or '.', exist_ok=True)
    
    run_analysis(args.video, args.frames_dir, args.output_dir, args.weights)
