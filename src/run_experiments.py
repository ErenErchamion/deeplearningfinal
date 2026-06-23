import os
import shutil
from ultralytics import YOLO

def main():
    runs_dir = os.path.join(os.getcwd(), "runs")
    if os.path.exists(runs_dir):
        try:
            shutil.rmtree(runs_dir, ignore_errors=True)
            print("Deleted old runs directory.")
        except Exception as e:
            print(f"Failed to delete runs directory: {e}")
            
    model_name = "yolov8n.pt"
    data_yaml = "brain-tumor.yaml"
    epochs = 200
    patience = 30
    imgsz = 640
    batch_size = 16
    device = "0"
    
    print("\n" + "="*50)
    print("EXPERIMENT 1: DEFAULT YOLOV8 AUGMENTATION")
    print("="*50)
    
    model_default = YOLO(model_name)
    model_default.train(
        data=data_yaml,
        epochs=epochs,
        patience=patience,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        project="runs/detect",
        name="train_default"
    )
    
    print("\n" + "="*50)
    print("EXPERIMENT 2: CUSTOM MEDICAL AUGMENTATION")
    print("="*50)
    
    model_aug = YOLO(model_name)
    aug_params = {
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.2,
        "degrees": 15.0,
        "translate": 0.1,
        "scale": 0.1,
        "fliplr": 0.5,
        "flipud": 0.0,
        "mosaic": 0.0,
        "mixup": 0.0
    }
    
    model_aug.train(
        data=data_yaml,
        epochs=epochs,
        patience=patience,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        project="runs/detect",
        name="train_augmented",
        **aug_params
    )
    
    print("\n" + "="*50)
    print("TRAINING SESSIONS COMPLETED.")
    print("="*50)

if __name__ == "__main__":
    main()
