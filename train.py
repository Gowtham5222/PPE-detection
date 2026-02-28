from ultralytics import YOLO
import torch

# Check if GPU is available
if torch.cuda.is_available():
    device = 0  # Use first GPU
    device_name = torch.cuda.get_device_name(0)
    print(f"GPU detected: {device_name}")
    print(f"Using GPU for training...")
else:
    device = "cpu"
    print("No GPU detected. Using CPU for training...")
    print("Note: Training will be slower on CPU. Consider installing CUDA-compatible PyTorch for GPU acceleration.")

print("Starting training...")

model = YOLO("yolov8n.pt")

model.train(
    data="ppe.yaml",
    epochs=80,
    imgsz=640,
    batch=16,
    workers=0,
    device=device  # Use GPU if available, otherwise CPU
)

print("Training finished.")
