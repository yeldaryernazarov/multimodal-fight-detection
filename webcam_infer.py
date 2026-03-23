import argparse
from collections import deque
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

from model import Model


def build_visual_feature_extractor(use_pretrained: bool) -> nn.Module:
    # This project expects pre-extracted RGB features. The repo doesn't include that extractor,
    # so for "it runs on webcam" we use a light visual backbone and adapt it by padding/truncation.
    # Expected RGB feature length here is 1024 (because MIX2 uses 1024+128=1152).
    weights = ResNet18_Weights.DEFAULT if use_pretrained else None
    backbone = models.resnet18(weights=weights)
    backbone.fc = nn.Identity()  # output: (B, 512)
    backbone.eval()
    return backbone


@torch.no_grad()
def extract_frame_feature(
    frame_bgr: np.ndarray,
    backbone: nn.Module,
    device: torch.device,
) -> torch.Tensor:
    # Convert BGR -> RGB and resize to ImageNet resolution.
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)

    # (H,W,C) -> (1,3,H,W)
    x = torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0
    x = x.unsqueeze(0).to(device)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    x = (x - mean) / std

    feat512 = backbone(x)  # (1,512)
    feat512 = feat512.squeeze(0)  # (512,)

    # Adapt to expected RGB feature length = 1024 by padding zeros.
    rgb_feat = torch.zeros(1024, device=device, dtype=torch.float32)
    rgb_feat[: feat512.numel()] = feat512[: rgb_feat.numel()]

    # Audio features are not extracted in this script.
    audio_feat = torch.zeros(128, device=device, dtype=torch.float32)

    # MIX2 = concat(RGB 1024, AUDIO 128) => 1152
    return torch.cat([rgb_feat, audio_feat], dim=0)  # (1152,)


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam inference for XDVioDet model")
    parser.add_argument("--ckpt", default="ckpt/wsanodet_mix2.pkl", help="Path to checkpoint")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--max-seqlen", type=int, default=200, help="Sequence length (T)")
    parser.add_argument("--feature-size", type=int, default=1024 + 128, help="Expected feature dim (C)")
    parser.add_argument("--num-classes", type=int, default=1, help="Number of classes (usually 1)")
    parser.add_argument("--frame-step", type=int, default=1, help="Use every N-th frame for features")
    parser.add_argument("--infer-every", type=int, default=10, help="Run model every N feature steps")
    parser.add_argument("--visual-pretrained", action="store_true", help="Use pretrained ResNet18 weights")
    args = parser.parse_args()

    device = torch.device("cpu")

    # Build model.
    model_args = argparse.Namespace(
        feature_size=args.feature_size,
        num_classes=args.num_classes,
    )
    model = Model(model_args).to(device)
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    model.eval()

    visual_backbone = build_visual_feature_extractor(use_pretrained=args.visual_pretrained).to(device)

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index={args.camera_index}")

    # Keep a rolling window of extracted features.
    feat_queue: deque[torch.Tensor] = deque(maxlen=args.max_seqlen)

    last_score = None
    t0 = time.time()
    frame_id = 0
    feature_id = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_id += 1

        # Extract features only for some frames.
        if frame_id % args.frame_step != 0:
            # Still show last score.
            if last_score is not None:
                cv2.putText(
                    frame,
                    f"anomaly_score: {last_score:.4f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
            cv2.imshow("XDVioDet Webcam", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        feature = extract_frame_feature(frame, visual_backbone, device=device)  # (C,)
        feat_queue.append(feature)
        feature_id += 1

        if len(feat_queue) == args.max_seqlen and (feature_id % args.infer_every == 0):
            seq = torch.stack(list(feat_queue), dim=0).unsqueeze(0)  # (1,T,C)
            with torch.no_grad():
                logits, _ = model(inputs=seq, seq_len=None)
                # logits: (1,T,1)
                score_seq = torch.sigmoid(logits).squeeze(0).squeeze(-1)  # (T,)
                last_score = float(score_seq.mean().item())

        # Overlay info.
        elapsed = time.time() - t0
        cv2.putText(
            frame,
            f"T={len(feat_queue)}/{args.max_seqlen}, score={last_score if last_score is not None else '...'}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"fps≈{feature_id / max(1e-6, elapsed):.2f} (features/sec step)",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("XDVioDet Webcam", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

