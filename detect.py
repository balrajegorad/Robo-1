from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

results = model(
    "test-img2.jpeg",
    save=True,
    show=True
)