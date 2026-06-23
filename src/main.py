from ultralytics import YOLO
from utils import load_config

def main():
    config = load_config()
    train_cfg = config.get("training", {})
    aug_cfg = config.get("augmentation", {})
    
    model_name = train_cfg.get("model", "yolov8n.pt")
    data_yaml = train_cfg.get("data", "brain-tumor.yaml")
    epochs = train_cfg.get("epochs", 50)
    imgsz = train_cfg.get("imgsz", 640)
    batch_size = train_cfg.get("batch_size", 16)
    device = train_cfg.get("device", "0")
    
    print(f"Loading pretrained model {model_name} for Transfer Learning...")
    model = YOLO(model_name)
    
    print("Starting training with custom Data Augmentation strategies for MRI...")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        **aug_cfg
    )
    
    print("Training finished.")

if __name__ == "__main__":
    main()
