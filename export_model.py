from ultralytics import YOLO


def main() -> None:
    model = YOLO("yolo26m-sem.pt", task="semantic")
    exported = model.export(format="onnx", imgsz=640, dynamic=False)
    print(f"Exported semantic model: {exported}")


if __name__ == "__main__":
    main()

