import torch
import torchvision.transforms as T
import cv2
import argparse
import yaml
import numpy as np
from src.model import VideoRiskModel
import matplotlib.pyplot as plt
from tqdm import tqdm

def get_risk_color(risk):
    # Green to Red
    # risk 0 -> (0, 255, 0)
    # risk 1 -> (0, 0, 255)
    return (0, int(255 * (1 - risk)), int(255 * risk))

def main():
    parser = argparse.ArgumentParser(description="Inference for Video Risk Model")
    parser.add_argument('--config', type=str, default='configs/default.yaml', help='Path to config file')
    parser.add_argument('--video_path', type=str, required=True, help='Path to input video')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output_path', type=str, default='output.mp4', help='Path to output video')
    args = parser.parse_args()

    # Load Config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Model
    model = VideoRiskModel(
        pretrained=False, # Weights loaded from checkpoint
        num_classes=config['model']['num_classes'],
        dropout=config['model']['dropout']
    )
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    model.eval()

    # Transforms
    img_size = config['data']['img_size']
    transform = T.Compose([
        T.ConvertImageDtype(torch.float32),
        T.Resize((img_size, img_size)),
        T.Normalize(mean=[0.43216, 0.394666, 0.37645], std=[0.22803, 0.22145, 0.216989])
    ])

    # Open Video
    cap = cv2.VideoCapture(args.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Output Video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_path, fourcc, fps, (width, height))

    # Buffer for clip
    clip_len = config['data']['clip_len']
    frame_interval = config['data']['frame_interval']
    buffer_size = clip_len * frame_interval
    
    frame_buffer = []
    risks = []
    
    # Processing Loop
    # We will slide a window. For efficiency, we update every frame but run model every `frame_interval` frames?
    # Or just run model every frame for smooth output (expensive)?
    # Let's run model every frame but using the past window.
    
    pbar = tqdm(total=total_frames)
    
    current_risk = 0.0
    
    # Pre-filling buffer handling is tricky for streaming. 
    # We'll just append frames and start predicting once we have enough.
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert BGR to RGB for model transform
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1) # (C, H, W)
        
        frame_buffer.append(frame_tensor)
        if len(frame_buffer) > buffer_size:
            frame_buffer.pop(0)
            
        # Prediction
        if len(frame_buffer) == buffer_size:
            # Sample frames for model
            indices = list(range(0, buffer_size, frame_interval))
            clip = torch.stack([frame_buffer[i] for i in indices]) # (T, C, H, W)
            clip = transform(clip) # (T, C, H, W) -> resized and normalized
            clip = clip.permute(1, 0, 2, 3) # (C, T, H, W)
            clip = clip.unsqueeze(0).to(device) # (B, C, T, H, W)
            
            with torch.no_grad():
                output = model(clip)
                prob = torch.sigmoid(output).item()
                current_risk = prob
                
        risks.append(current_risk)
        
        # Visualization
        # Draw risk bar
        bar_width = 300
        bar_height = 20
        x_start = 50
        y_start = height - 50
        
        # Background
        cv2.rectangle(frame, (x_start, y_start), (x_start + bar_width, y_start + bar_height), (50, 50, 50), -1)
        # Foreground
        fill_width = int(current_risk * bar_width)
        color = get_risk_color(current_risk) # BGR
        cv2.rectangle(frame, (x_start, y_start), (x_start + fill_width, y_start + bar_height), color, -1)
        
        # Text
        cv2.putText(frame, f"Risk: {current_risk:.2f}", (x_start, y_start - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        out.write(frame)
        pbar.update(1)

    cap.release()
    out.release()
    pbar.close()
    
    # Save risk timeline
    np.save(args.output_path.replace('.mp4', '_risk.npy'), np.array(risks))
    print(f"Saved annotated video to {args.output_path}")

if __name__ == '__main__':
    main()
