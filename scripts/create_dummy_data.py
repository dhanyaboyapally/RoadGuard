import cv2
import numpy as np
import os
import pandas as pd
import random

def create_dummy_video(filename, duration=2, fps=30, width=224, height=224):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    
    frames = duration * fps
    for i in range(frames):
        # Create a random noise frame or moving shape
        frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        # Add a moving circle
        cv2.circle(frame, (i % width, i % height), 20, (0, 0, 255), -1)
        out.write(frame)
    
    out.release()

def main():
    os.makedirs('data/videos', exist_ok=True)
    
    video_files = []
    labels = []
    
    print("Generating dummy videos...")
    for i in range(10):
        name = f"video_{i:03d}.mp4"
        path = os.path.join('data/videos', name)
        create_dummy_video(path)
        video_files.append(name)
        labels.append(random.randint(0, 1))
        
    df = pd.DataFrame({'video_path': video_files, 'label': labels})
    
    # Split
    train_df = df.iloc[:8]
    val_df = df.iloc[8:]
    
    train_df.to_csv('data/train.csv', index=False)
    val_df.to_csv('data/val.csv', index=False)
    print("Created data/train.csv and data/val.csv")

if __name__ == '__main__':
    main()
