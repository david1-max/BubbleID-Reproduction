import os
import json
import glob
from PIL import Image

def labelme_to_coco(labelme_dir, output_coco_json):
    """
    Converts LabelMe JSON annotations in a directory to a single COCO format JSON file.
    """
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "bubble", "supercategory": "object"}],
        "info": {"description": "BubbleID Dataset", "version": "1.0"},
        "licenses": []
    }
    
    labelme_files = glob.glob(os.path.join(labelme_dir, "*.json"))
    
    ann_id = 1
    image_id = 1
    
    for json_path in labelme_files:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        image_path = data.get("imagePath")
        # In case imagePath in labelme is relative to the json file
        image_name = os.path.basename(image_path)
        
        height = data.get("imageHeight")
        width = data.get("imageWidth")
        
        # Fallback if dimensions not in JSON, try reading the actual image file
        full_image_path = os.path.join(labelme_dir, image_name)
        if (not height or not width) and os.path.exists(full_image_path):
            with Image.open(full_image_path) as img:
                width, height = img.size
                
        if not height or not width:
            print(f"Skipping {json_path} because image dimensions could not be found.")
            continue
            
        coco["images"].append({
            "id": image_id,
            "file_name": image_name,
            "width": width,
            "height": height
        })
        
        for shape in data.get("shapes", []):
            label = shape.get("label")
            if label != "bubble":
                # Assuming class name is bubble; we can customize this
                continue
                
            points = shape.get("points")
            if len(points) < 3:
                continue # A polygon needs at least 3 points
                
            # COCO polygon format is a list of coordinates: [x1, y1, x2, y2, ...]
            segmentation = [coord for pt in points for coord in pt]
            
            # Compute bbox and area
            xs = [pt[0] for pt in points]
            ys = [pt[1] for pt in points]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            w = max_x - min_x
            h = max_y - min_y
            area = w * h # Simple approximation or polygon area
            
            coco["annotations"].append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": 1,
                "segmentation": [segmentation],
                "area": float(area),
                "bbox": [float(min_x), float(min_y), float(w), float(h)],
                "iscrowd": 0
            })
            ann_id += 1
            
        image_id += 1
        
    with open(output_coco_json, 'w', encoding='utf-8') as f:
        json.dump(coco, f, indent=4)
        
    print(f"Successfully converted {len(labelme_files)} LabelMe files to COCO format: {output_coco_json}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Convert LabelMe annotations to COCO format.")
    parser.add_argument("--labelme-dir", type=str, default="data/annotated_frames", help="Directory containing LabelMe JSON files.")
    parser.add_argument("--output-json", type=str, default="data/bubble_coco.json", help="Path to output COCO JSON file.")
    args = parser.parse_args()
    
    # Ensure directory exists or notify
    if not os.path.exists(args.labelme_dir):
        print(f"Warning: LabelMe directory '{args.labelme_dir}' does not exist yet. Please create it and add your annotations.")
    else:
        labelme_to_coco(args.labelme_dir, args.output_json)
