"""
Stage 2-3 inference: keypoint detection (Keypoint R-CNN), ankle angle
calculation, and gait cycle classification (ResNet-18).

Input  : ROI images (1024 x 1024) cropped around the rat using the
         bounding box from the rat_detection stage.
Output : one JSON file per image with the predicted keypoints, ankle angle,
         and gait cycle; optionally an image with the keypoints drawn on it.

Example
    python inference.py --input_dir roi_images --output_dir results \
        --keypoint_weights keypoint_rcnn.pth \
        --classifier_weights classifier_resnet18.pth
"""
import os
import json
import argparse

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

# Label order used in dataloader.py
CLASS_NAMES = {
    0: "initialcontact",
    1: "toeoff",
    2: "midswing",
    3: "midstance",
}


def get_keypoint_model(num_keypoints=3):
    # Keypoint R-CNN for keypoint detection.
    # "resnet50_fpn" is the feature-extraction backbone of Keypoint R-CNN (torchvision's model name);
    # it is NOT the gait cycle classifier, which is ResNet-18 (see ResNetClassifier below).
    # Build the model the same way as in train.py (pretrained=True); the trained weights are loaded afterwards.
    model = torchvision.models.detection.keypointrcnn_resnet50_fpn(pretrained=True)
    in_features = model.roi_heads.keypoint_predictor.kps_score_lowres.in_channels
    model.roi_heads.keypoint_predictor = torchvision.models.detection.keypoint_rcnn.KeypointRCNNPredictor(
        in_features, num_keypoints)
    return model


class ResNetClassifier(nn.Module):
    # ResNet-18 gait cycle classifier (initial contact, toe-off, mid-swing, mid-stance).
    def __init__(self, num_classes=4):
        super(ResNetClassifier, self).__init__()
        self.model = models.resnet18(weights=None)
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)


def calculate_ankle_angle(keypoints):
    """Angle (degrees) at the calcaneus between the 5th metatarsal head and the tibia.

    keypoints order: [point_foot, point_ankle, point_thigh]
    """
    A, M, B = keypoints[0], keypoints[1], keypoints[2]
    V1 = np.array([A[0] - M[0], A[1] - M[1]])
    V2 = np.array([B[0] - M[0], B[1] - M[1]])

    norm_V1 = np.linalg.norm(V1)
    norm_V2 = np.linalg.norm(V2)
    if norm_V1 == 0 or norm_V2 == 0:
        return None

    angle_rad = np.arccos(np.dot(V1, V2) / (norm_V1 * norm_V2))
    return round(float(np.degrees(angle_rad)), 2)


def crop_image_by_keypoints(image, keypoints, padding=50, output_size=(512, 512)):
    """Crop the smallest box enclosing the keypoints (+ padding) and resize it.

    image     : tensor (C, H, W), values in [0, 1]
    keypoints : array (N, 2 or 3)
    Regions outside the image are zero-padded.
    """
    x_coords = [int(pt[0]) for pt in keypoints]
    y_coords = [int(pt[1]) for pt in keypoints]

    x_min = min(x_coords) - padding
    x_max = max(x_coords) + padding
    y_min = min(y_coords) - padding
    y_max = max(y_coords) + padding

    image_np = image.permute(1, 2, 0).cpu().numpy()
    image_h, image_w, _ = image_np.shape

    if x_min < 0 or y_min < 0 or x_max >= image_w or y_max >= image_h:
        pad_top = abs(min(y_min, 0))
        pad_left = abs(min(x_min, 0))
        pad_bottom = max(y_max - image_h + 1, 0)
        pad_right = max(x_max - image_w + 1, 0)
        image_np = np.pad(image_np, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                          mode='constant', constant_values=0)

        x_min = max(x_min, 0)
        y_min = max(y_min, 0)
        x_max = min(x_max, image_np.shape[1] - 1)
        y_max = min(y_max, image_np.shape[0] - 1)

    cropped_image = image_np[y_min:y_max + 1, x_min:x_max + 1]
    return cv2.resize(cropped_image, output_size, interpolation=cv2.INTER_LINEAR)


def draw_results(image, keypoints, angle, predicted_class):
    """Draw keypoints, ankle angle, and gait cycle on the image (BGR, uint8)."""
    image = cv2.cvtColor((image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    image = np.ascontiguousarray(image)
    A, M, B = [tuple(map(int, pt[:2])) for pt in keypoints]

    cv2.line(image, A, M, (255, 0, 0), 2)
    cv2.line(image, B, M, (255, 0, 0), 2)
    for point in (A, M, B):
        cv2.circle(image, point, 5, (0, 255, 0), -1)
    if angle is not None:
        cv2.putText(image, f"{angle:.2f}", (M[0] + 10, M[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(image, predicted_class, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return image


def save_json(output_path, image_name, keypoints, angle, probabilities):
    """probabilities is None when the keypoint confidence is below the threshold."""
    if probabilities is None:
        result = {
            "image_name": image_name,
            "toe_off_angle": "none",
            "predicted_class": "none",
            "predicted_probability": "none",
            "class_probabilities": {},
            "keypoints": keypoints.tolist(),
            "status": "low_confidence",
        }
    else:
        idx = int(np.argmax(probabilities))
        result = {
            "image_name": image_name,
            "toe_off_angle": float(angle) if angle is not None else "none",
            "predicted_class": CLASS_NAMES[idx],
            "predicted_probability": float(probabilities[idx]),
            "class_probabilities": {CLASS_NAMES[i]: float(p) for i, p in enumerate(probabilities)},
            "keypoints": keypoints.tolist(),
            "status": "success",
        }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=4)


def main():
    parser = argparse.ArgumentParser(description="Keypoint detection, ankle angle, and gait cycle classification")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory of ROI images (.png, searched recursively)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save results")
    parser.add_argument("--keypoint_weights", type=str, required=True, help="Trained Keypoint R-CNN weights (.pth)")
    parser.add_argument("--classifier_weights", type=str, required=True, help="Trained ResNet-18 classifier weights (.pth)")
    parser.add_argument("--score_threshold", type=float, default=0.96, help="Minimum keypoint detection score")
    parser.add_argument("--save_images", action="store_true", help="Also save images with the results drawn on them")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    keypoint_model = get_keypoint_model(num_keypoints=3)
    keypoint_model.load_state_dict(torch.load(args.keypoint_weights, map_location=device))
    keypoint_model.to(device).eval()

    classifier_model = ResNetClassifier(num_classes=4)
    classifier_model.load_state_dict(torch.load(args.classifier_weights, map_location=device))
    classifier_model.to(device).eval()

    transform = T.Compose([T.ToTensor()])

    image_paths = sorted(
        os.path.join(root, f)
        for root, _, files in os.walk(args.input_dir)
        for f in files if f.lower().endswith(".png")
    )
    print(f"Found {len(image_paths)} images")

    for image_path in image_paths:
        image_name = os.path.basename(image_path)
        relative_dir = os.path.relpath(os.path.dirname(image_path), args.input_dir)
        output_dir = os.path.join(args.output_dir, relative_dir)
        os.makedirs(output_dir, exist_ok=True)
        json_path = os.path.join(output_dir, f"{os.path.splitext(image_name)[0]}_result.json")

        image = transform(Image.open(image_path).convert("RGB")).to(device)

        with torch.no_grad():
            output = keypoint_model([image])[0]
            if len(output["keypoints"]) == 0:
                print(f"No keypoints detected: {image_name}")
                continue

            keypoints = output["keypoints"][0].cpu().numpy()
            if output["scores"].max().item() < args.score_threshold:
                save_json(json_path, image_name, keypoints, None, None)
                continue

            angle = calculate_ankle_angle(keypoints)

            cropped = crop_image_by_keypoints(image, keypoints, padding=50)
            cropped = torch.tensor(cropped).float().permute(2, 0, 1).unsqueeze(0).to(device)
            probabilities = torch.softmax(classifier_model(cropped), dim=1).cpu().numpy()[0]

        save_json(json_path, image_name, keypoints, angle, probabilities)

        if args.save_images:
            predicted_class = CLASS_NAMES[int(np.argmax(probabilities))]
            cv2.imwrite(os.path.join(output_dir, image_name),
                        draw_results(image, keypoints, angle, predicted_class))

    print("Done")


if __name__ == "__main__":
    main()
