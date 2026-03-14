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

    # Try looking where Ultralytics puts it natively
    save_dir = getattr(trainer.model.trainer, 'save_dir', None)

    best_pt_path = None
    if save_dir:
        best_pt_path = os.path.join(str(save_dir), 'weights', 'best.pt')

    if not best_pt_path or not os.path.exists(best_pt_path):
        import glob
        list_of_files = glob.glob('**/best.pt', recursive=True)
        if list_of_files:
            best_pt_path = max(list_of_files, key=os.path.getctime)

    if best_pt_path is None or not os.path.exists(best_pt_path):
        # Fallback to the known pyenv path structure if local search fails
        fallback_path = os.path.expanduser('~/.pyenv/runs/detect/runs_pipeline/pipeline_run/weights/best.pt')
        if os.path.exists(fallback_path):
            best_pt_path = fallback_path
        else:
            print("Warning: Could not find best.pt locally. Inference might fail.")
            best_pt_path = 'runs_pipeline/pipeline_run/weights/best.pt'

    print(f"Using model path: {best_pt_path}")

    # Export the trained model to ONNX format to make it portable
    print("\n=== 4. Exporting Model to ONNX ===")
    try:
        trainer.export_model(best_pt_path, format='onnx')
        print("Model successfully exported to ONNX format (highly portable).")
    except Exception as e:
        print(f"Failed to export model: {e}")

    print("\n=== 5. Testing Inference using ONNX Model ===")

    # Construct expected ONNX path
    onnx_path = best_pt_path.replace('.pt', '.onnx')

    # Mock imshow/waitKey for headless testing
    cv2.imshow = lambda title, img: None
    cv2.waitKey = lambda time: -1

    try:
        inf = WebcamInference(onnx_path, real_width_cm=10.0, focal_length=600.0)
        inf.run('data/pipeline_test/dummy.avi')
        print("Webcam Inference via ONNX Complete.\n")
        print("=== Full Pipeline Test Finished Successfully! ===")
    except Exception as e:
        print(f"Inference failed: {e}")

    # Cleanup dummy files
    shutil.rmtree('data/pipeline_test')

if __name__ == "__main__":
    main()
