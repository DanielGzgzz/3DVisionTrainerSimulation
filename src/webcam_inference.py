import cv2
from ultralytics import YOLO

class WebcamInference:
    def __init__(self, model_path, real_width_cm=10.0, focal_length=600.0):
        """Initializes the webcam inference module.

        Args:
            model_path (str): Path to the trained YOLO model (.pt file)
            real_width_cm (float): The actual width of the object in centimeters
            focal_length (float): The camera's focal length in pixels.
                                  Can be calibrated using a known object at a known distance.
                                  Focal_Length = (Pixel_Width * Distance) / Real_Width
        """
        self.model = YOLO(model_path)
        self.real_width_cm = real_width_cm
        self.focal_length = focal_length

    def calculate_distance(self, pixel_width):
        """Calculates the assumed distance to the object using pinhole camera model.

        Formula: Distance = (Real_Width * Focal_Length) / Pixel_Width
        """
        if pixel_width == 0:
            return 0
        return (self.real_width_cm * self.focal_length) / pixel_width

    def run(self, source=0):
        """Runs inference on a video source (webcam or file).

        Args:
            source (int or str): 0 for default webcam, or path to a video file
        """
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            print(f"Error: Could not open video source {source}")
            return

        print("Starting video inference. Press 'q' to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Run YOLO inference
            results = self.model(frame, verbose=False)

            # Process results
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())

                    # Calculate pixel width and distance
                    pixel_width = x2 - x1
                    distance_cm = self.calculate_distance(pixel_width)

                    # Draw bounding box
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

                    # Add label with distance
                    label = f"Obj: {conf:.2f} Dist: {distance_cm:.1f}cm"
                    cv2.putText(frame, label, (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Display the frame
            cv2.imshow("Webcam Inference", frame)

            # Exit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run YOLO webcam inference")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model (.pt)")
    parser.add_argument("--source", type=str, default="0", help="Video source (0 for webcam, or path to video)")
    parser.add_argument("--width", type=float, default=10.0, help="Real width of the object in cm")
    parser.add_argument("--focal", type=float, default=600.0, help="Focal length of camera in pixels")

    args = parser.parse_args()

    # Try converting source to int if it's a digit (for webcam index)
    src = int(args.source) if args.source.isdigit() else args.source

    inference = WebcamInference(args.model, args.width, args.focal)
    inference.run(src)
