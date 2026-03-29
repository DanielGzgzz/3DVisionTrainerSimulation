import os
import cv2
import trimesh
import pyrender
import numpy as np
from PIL import Image

class RenderPipeline:
    def __init__(self, resolution=(640, 640)):
        self.resolution = resolution
        # Setting up headless rendering
        os.environ['PYOPENGL_PLATFORM'] = 'egl'
        self.renderer = pyrender.OffscreenRenderer(viewport_width=resolution[0], viewport_height=resolution[1])

    def load_3d_object(self, file_path):
        """Loads a 3D model."""
        mesh = trimesh.load(file_path)
        # If it's a scene, we might need to combine meshes or just convert it to pyrender.Mesh directly
        if isinstance(mesh, trimesh.Scene):
            # for simplicity we assume single mesh, but handle scenes
            meshes = []
            for geometry in mesh.geometry.values():
                py_mesh = pyrender.Mesh.from_trimesh(geometry)
                meshes.append(py_mesh)
            return meshes
        else:
            return [pyrender.Mesh.from_trimesh(mesh)]

    def create_plane_from_image(self, image_path, plane_size=2.0):
        """Maps a 2D image onto a 3D plane."""
        # Load image
        img = Image.open(image_path)
        img_np = np.array(img)

        # Create material with the image as texture
        material = pyrender.MetallicRoughnessMaterial(
            baseColorTexture=pyrender.Texture(source=img_np, source_channels='RGB' if img_np.shape[-1] == 3 else 'RGBA'),
            roughnessFactor=0.8,
            metallicFactor=0.2,
            doubleSided=True
        )

        # Create a simple trimesh plane
        sm = trimesh.creation.box(extents=[plane_size, plane_size, 0.01])
        # We need to set UVs for the texture
        # Using a simple plane from trimesh is a bit involved to get UVs right, let's create it manually
        vertices = np.array([
            [-plane_size/2, -plane_size/2, 0],
            [ plane_size/2, -plane_size/2, 0],
            [-plane_size/2,  plane_size/2, 0],
            [ plane_size/2,  plane_size/2, 0]
        ])
        faces = np.array([[0, 1, 2], [1, 3, 2]])
        uvs = np.array([
            [0, 0],
            [1, 0],
            [0, 1],
            [1, 1]
        ])

        trimesh_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        trimesh_mesh.visual = trimesh.visual.TextureVisuals(uv=uvs)

        # Convert to pyrender mesh
        mesh = pyrender.Mesh.from_trimesh(trimesh_mesh, material=material)
        return [mesh]

    def render_scene(self, meshes, camera_pose=None, light_pose=None, light_type='directional'):
        """Renders the scene with given meshes and parameters."""
        scene = pyrender.Scene(bg_color=[0, 0, 0, 0])  # Transparent background

        for mesh in meshes:
            scene.add(mesh)

        # Add camera
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0, aspectRatio=self.resolution[0]/self.resolution[1])
        if camera_pose is None:
            camera_pose = np.array([
                [1.0,  0.0,  0.0,  0.0],
                [0.0,  1.0,  0.0,  0.0],
                [0.0,  0.0,  1.0,  3.0], # Moved back
                [0.0,  0.0,  0.0,  1.0],
            ])
        scene.add(camera, pose=camera_pose)

        # Add light
        if light_type == 'directional':
            light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
        else:
            light = pyrender.PointLight(color=[1.0, 1.0, 1.0], intensity=10.0)

        if light_pose is None:
            light_pose = camera_pose # Same position as camera by default

        scene.add(light, pose=light_pose)

        # Render
        color, depth = self.renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        return color, depth

    def apply_augmentations(self, image, bboxes, class_labels, profile='mixed'):
        import albumentations as A

        # Base transforms that might apply to any profile (e.g., slight noise, compression)
        transforms = [
            A.GaussNoise(p=0.1),
            A.ImageCompression(quality_lower=80, quality_upper=100, p=0.3)
        ]

        if profile == 'fog':
            transforms.extend([
                A.RandomFog(fog_coef_lower=0.3, fog_coef_upper=0.7, alpha_coef=0.1, p=1.0),
                A.RandomBrightnessContrast(brightness_limit=(-0.2, 0), contrast_limit=(-0.2, 0), p=1.0)
            ])
        elif profile == 'night':
            transforms.extend([
                A.RandomBrightnessContrast(brightness_limit=(-0.6, -0.3), contrast_limit=(0.1, 0.3), p=1.0),
                A.HueSaturationValue(sat_shift_limit=(-20, 0), p=1.0),
                A.GaussNoise(var_limit=(50.0, 100.0), p=0.8) # More noise at night
            ])
        elif profile == 'sun_flare':
            transforms.extend([
                A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), src_radius=300, src_color=(255, 255, 255), p=1.0),
                A.RandomBrightnessContrast(brightness_limit=(0.1, 0.4), contrast_limit=(0.1, 0.3), p=1.0)
            ])
        elif profile == 'mixed':
            transforms.extend([
                A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.4, alpha_coef=0.08, p=0.2),
                A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), src_radius=200, src_color=(255, 255, 255), p=0.2),
                A.RandomBrightnessContrast(p=0.4),
                A.HueSaturationValue(p=0.3),
                A.GaussNoise(p=0.3),
                A.MotionBlur(p=0.2)
            ])
        elif profile == 'clear':
            # Minimal augmentations for a clear baseline
            transforms = [
                 A.ImageCompression(quality_lower=90, quality_upper=100, p=0.2)
            ]

        transform = A.Compose(transforms, bbox_params=A.BboxParams(format='yolo', min_visibility=0.3, label_fields=['class_labels']))

        # Albumentations expects RGB
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        transformed = transform(image=img_rgb, bboxes=bboxes, class_labels=class_labels)
        return cv2.cvtColor(transformed['image'], cv2.COLOR_RGB2BGR), transformed['bboxes'], transformed['class_labels']

    def extract_bounding_box(self, alpha_channel):
        """Extract bounding box from the alpha channel mask."""
        # Find all non-transparent pixels
        y_indices, x_indices = np.where(alpha_channel > 0)

        if len(x_indices) == 0 or len(y_indices) == 0:
            return None

        # Bounding box in [x_min, y_min, x_max, y_max] format
        x_min, x_max = np.min(x_indices), np.max(x_indices)
        y_min, y_max = np.min(y_indices), np.max(y_indices)

        # Convert to YOLO format [x_center, y_center, width, height] normalized by image dimensions
        img_height, img_width = alpha_channel.shape
        x_center = ((x_min + x_max) / 2.0) / img_width
        y_center = ((y_min + y_max) / 2.0) / img_height
        width = (x_max - x_min) / img_width
        height = (y_max - y_min) / img_height

        # Clip values to [0, 1] range to be safe
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))

        return [x_center, y_center, width, height]

    def overlay_on_background(self, foreground_rgba, background_path=None):
        """Overlays the RGBA foreground onto a background image."""
        if background_path and os.path.exists(background_path):
            bg = cv2.imread(background_path)
            bg = cv2.resize(bg, self.resolution)
        else:
            # Generate random solid/noise background if no path provided
            bg = np.random.randint(0, 255, (self.resolution[1], self.resolution[0], 3), dtype=np.uint8)

        # Extract channels
        fg_rgb = foreground_rgba[:, :, :3]
        alpha = foreground_rgba[:, :, 3] / 255.0

        # Composite
        for c in range(3):
            bg[:, :, c] = fg_rgb[:, :, c] * alpha + bg[:, :, c] * (1 - alpha)

        return bg

    def generate_dataset(self, obj_or_img_path, output_dir, num_samples=100, is_2d=False, backgrounds_dir=None, profile='mixed'):
        """Generates a dataset of synthetic images."""
        images_dir = os.path.join(output_dir, "images")
        labels_dir = os.path.join(output_dir, "labels")
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(labels_dir, exist_ok=True)

        if is_2d:
            meshes = self.create_plane_from_image(obj_or_img_path)
        else:
            meshes = self.load_3d_object(obj_or_img_path)

        background_files = []
        if backgrounds_dir and os.path.exists(backgrounds_dir):
            background_files = [os.path.join(backgrounds_dir, f) for f in os.listdir(backgrounds_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

        for i in range(num_samples):
            # Randomize camera/light pose slightly
            # Object is at origin (0,0,0)
            angle_x = np.random.uniform(-np.pi/4, np.pi/4)
            angle_y = np.random.uniform(-np.pi/4, np.pi/4)
            distance = np.random.uniform(2.5, 5.0)

            # Simple rotation matrix
            from scipy.spatial.transform import Rotation
            rot = Rotation.from_euler('xyz', [angle_x, angle_y, 0]).as_matrix()

            camera_pose = np.eye(4)
            camera_pose[:3, :3] = rot
            camera_pose[:3, 3] = rot @ np.array([0, 0, distance])

            # Random lighting
            light_type = np.random.choice(['directional', 'point'])
            light_pose = np.eye(4)
            light_pose[:3, 3] = [np.random.uniform(-2, 2), np.random.uniform(-2, 2), np.random.uniform(1, 5)]

            # Render
            color, depth = self.render_scene(meshes, camera_pose=camera_pose, light_pose=light_pose, light_type=light_type)

            # Get bbox
            bbox = self.extract_bounding_box(color[:, :, 3])

            if bbox is None:
                continue # Skip if object is not visible

            # Overlay on background
            bg_path = np.random.choice(background_files) if background_files else None
            composite = self.overlay_on_background(color, bg_path)

            # Apply environmental augmentations
            # Assuming class 0 for the single object
            class_id = 0
            final_img, final_bboxes, final_labels = self.apply_augmentations(composite, [bbox], [class_id], profile=profile)

            if not final_bboxes:
                continue

            final_bbox = final_bboxes[0]
            final_class_id = final_labels[0]

            # Save
            img_filename = f"sample_{i:04d}.jpg"
            lbl_filename = f"sample_{i:04d}.txt"

            cv2.imwrite(os.path.join(images_dir, img_filename), final_img)

            with open(os.path.join(labels_dir, lbl_filename), "w") as f:
                f.write(f"{final_class_id} {final_bbox[0]:.6f} {final_bbox[1]:.6f} {final_bbox[2]:.6f} {final_bbox[3]:.6f}\n")

        print(f"Generated {num_samples} samples in {output_dir}")

if __name__ == "__main__":
    pass
