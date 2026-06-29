import os
from detectron2.data.datasets import register_coco_instances
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultTrainer

def train_model(coco_json_path, image_dir_path, output_dir="output/"):
    """
    Fine-tunes a Mask R-CNN segmentation model on your annotated bubble dataset using Detectron2.
    """
    # 1. Register the custom bubble dataset in COCO format
    dataset_name = "bubble_dataset_train"
    try:
        register_coco_instances(dataset_name, {}, coco_json_path, image_dir_path)
        print(f"Registered dataset: {dataset_name}")
    except AssertionError:
        print(f"Dataset {dataset_name} is already registered.")

    # 2. Configure model hyperparameters
    cfg = get_cfg()
    
    # Load default Mask R-CNN config
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    
    # Specify datasets
    cfg.DATASETS.TRAIN = (dataset_name,)
    cfg.DATASETS.TEST = ()
    cfg.DATALOADER.NUM_WORKERS = 2
    
    # Load pre-trained COCO weights as starting point (Transfer Learning)
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
    
    # Training parameter adjustments
    cfg.SOLVER.IMS_PER_BATCH = 2  # Adjust based on GPU memory capacity
    cfg.SOLVER.BASE_LR = 0.00025   # Learning rate
    cfg.SOLVER.MAX_ITER = 1000     # Number of training steps/iterations
    cfg.SOLVER.STEPS = []          # Do not decay learning rate
    
    # Set classes to 1 (only "bubble")
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    
    # Output directory
    cfg.OUTPUT_DIR = output_dir
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    # 3. Initialize and run training
    print("Initializing trainer...")
    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=False)
    
    print("Starting training process. This may take some time depending on your hardware...")
    trainer.train()
    print(f"Training finished. Trained weights saved to: {os.path.join(output_dir, 'model_final.pth')}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune Detectron2 Mask R-CNN for BubbleID.")
    parser.add_argument("--coco-json", type=str, default="data/bubble_coco.json", help="Path to COCO JSON annotations.")
    parser.add_argument("--image-dir", type=str, default="data/annotated_frames", help="Path to images directory.")
    parser.add_argument("--output-dir", type=str, default="models/custom_weights", help="Where to save model weights.")
    args = parser.parse_args()
    
    if not os.path.exists(args.coco_json) or not os.path.exists(args.image_dir):
        print(f"Error: COCO annotations file '{args.coco_json}' or image directory '{args.image_dir}' not found.")
        print("Please complete Phase 2 (annotation & COCO conversion) first.")
    else:
        train_model(args.coco_json, args.image_dir, args.output_dir)
