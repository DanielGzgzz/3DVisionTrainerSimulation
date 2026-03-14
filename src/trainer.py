import os
import yaml
from ultralytics import YOLO

class MLTrainer:
    def __init__(self, model_size='yolov8n.pt'):
        """Initializes the trainer with a YOLO model.

        Args:
            model_size (str): Name of the YOLO model (e.g., yolov8n.pt, yolov8s.pt)
        """
        self.model = YOLO(model_size)

    def create_data_yaml(self, dataset_path, classes):
        """Creates the data.yaml file required by YOLO.

        Args:
            dataset_path (str): Path to the generated dataset directory
            classes (list): List of class names
        """
        yaml_content = {
            'path': os.path.abspath(dataset_path),
            'train': 'images', # We are just passing the same dir for simplicity
            'val': 'images',   # In production, separate train/val/test splits are needed
            'nc': len(classes),
            'names': classes
        }

        yaml_path = os.path.join(dataset_path, 'data.yaml')
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_content, f, sort_keys=False)

        return yaml_path

    def train(self, dataset_path, classes=['object'], epochs=100, imgsz=640, batch=16, project='runs', name='train'):
        """Trains the YOLO model on the provided dataset.

        Args:
            dataset_path (str): Path to the dataset
            classes (list): List of class names to detect
            epochs (int): Number of training epochs
            imgsz (int): Image size for training
            batch (int): Batch size
            project (str): Project directory for saving runs
            name (str): Experiment name
        """
        yaml_path = self.create_data_yaml(dataset_path, classes)

        print(f"Starting training on {dataset_path} for {epochs} epochs...")

        # Train the model
        results = self.model.train(
            data=yaml_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            project=project,
            name=name,
            device='cpu' # Using CPU by default for broader compatibility, change to '0' for GPU if available
        )

        return results

    def export_model(self, model_path, format='onnx'):
        """Exports the trained model to a highly portable format (like ONNX, TFLite, CoreML).

        Args:
            model_path (str): The path to the best.pt file to be exported
            format (str): The target format, e.g., 'onnx'
        """
        # Load the newly trained model
        trained_model = YOLO(model_path)
        print(f"Exporting model {model_path} to {format} format...")
        success = trained_model.export(format=format)
        return success

if __name__ == "__main__":
    pass
