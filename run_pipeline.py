import os
import cv2
import numpy as np
import shutil

from src.data_generator import RenderPipeline
from src.trainer import MLTrainer
from src.webcam_inference import WebcamInference

def main():
    print("=== 1. Starting Data Generation ===")
    os.makedirs('data/pipeline_test/dataset', exist_ok=True)

    # Dummy input object (2D image)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = [255, 0, 0] # red square
    cv2.imwrite('data/pipeline_test/test_obj.png', img)

    pipeline = RenderPipeline()
    pipeline.generate_dataset('data/pipeline_test/test_obj.png', 'data/pipeline_test/dataset', num_samples=5, is_2d=True)
    print("Data Generation Complete.\n")

    print("=== 2. Starting ML Trainer ===")
    trainer = MLTrainer('yolov8n.pt')
    results = trainer.train(
        dataset_path='data/pipeline_test/dataset',
        classes=['object'],
        epochs=1,
        imgsz=320,
        batch=2,
        project='runs_pipeline',
        name='pipeline_run'
    )
    print("ML Trainer Complete.\n")

    print("=== 3. Starting Webcam Inference (Dummy Video) ===")
    # Create dummy video
    out = cv2.VideoWriter('data/pipeline_test/dummy.avi', cv2.VideoWriter_fourcc(*'XVID'), 10, (320, 240))
    for i in range(10):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (50+i*2, 50+i*2), (100+i*2, 100+i*2), (255, 0, 0), -1)
        out.write(frame)
    out.release()

    # The weights are saved in runs_pipeline/pipeline_run/weights/best.pt relative to where YOLO is run
    # On some setups YOLO creates the runs directory in the root, on others in the env's path.
    # To be safe and relative, we will assume YOLO created runs_pipeline in the current working directory,
    # but we need to pass the project dir correctly. Ultralytics saves to project/name.
    # We will search for the created best.pt

    best_pt_path = None
    for root, dirs, files in os.walk('.'):
        if 'best.pt' in files and 'runs_pipeline' in root:
            best_pt_path = os.path.join(root, 'best.pt')
            break

    if best_pt_path is None:
        # Fallback to the known ultralytics default path structure if local search fails
        # Note: ultralytics sometimes defaults to saving in ~/.config/Ultralytics or ~/.pyenv/... depending on the environment setup.
        # But when `project` is specified, it *usually* saves locally.
        print("Warning: Could not find best.pt locally. Inference might fail.")
        best_pt_path = 'runs_pipeline/pipeline_run/weights/best.pt'

    print(f"Using model path: {best_pt_path}")

    # Mock imshow/waitKey for headless testing
    cv2.imshow = lambda title, img: None
    cv2.waitKey = lambda time: -1

    try:
        inf = WebcamInference(best_pt_path, real_width_cm=10.0, focal_length=600.0)
        inf.run('data/pipeline_test/dummy.avi')
        print("Webcam Inference Complete.\n")
        print("=== Full Pipeline Test Finished Successfully! ===")
    except Exception as e:
        print(f"Inference failed: {e}")

    # Cleanup dummy files
    shutil.rmtree('data/pipeline_test')

if __name__ == "__main__":
    main()
