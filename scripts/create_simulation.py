import cv2
import numpy as np
import os

def create_simulation_video(filename, duration=5, fps=30, width=640, height=480):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    
    frames = duration * fps
    
    # Colors (BGR)
    road_color = (50, 50, 50)
    line_color = (255, 255, 255)
    sky_color = (255, 200, 150) # Dusk sky
    car_hood_color = (0, 0, 200)
    
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Draw Sky
        cv2.rectangle(frame, (0, 0), (width, height//2), sky_color, -1)
        
        # Draw Road
        cv2.rectangle(frame, (0, height//2), (width, height), road_color, -1)
        
        # Draw Moving Lane Lines
        # Perspective effect is hard, just doing 2D scrolling lines for demo
        lane_width = 20
        center_x = width // 2
        
        offset = (i * 10) % 100
        for y in range(height//2, height, 60):
            # Left line
            y_pos = y + offset
            if y_pos < height:
                cv2.line(frame, (center_x - 100, y_pos), (center_x - 100, y_pos + 30), line_color, 5)
            # Right line
            if y_pos < height:
                cv2.line(frame, (center_x + 100, y_pos), (center_x + 100, y_pos + 30), line_color, 5)

        # Draw "Hood" of the car
        cv2.rectangle(frame, (0, height - 80), (width, height), car_hood_color, -1)
        
        # Draw a "Risk" object appearing
        if 60 < i < 90: # Risk appears between frame 60 and 90
            # Red box simulating a braking car ahead
            obj_size = int((i - 60) * 5)
            cv2.rectangle(frame, (center_x - obj_size, height//2 + 50 - obj_size), 
                                 (center_x + obj_size, height//2 + 50 + obj_size), (0, 0, 255), -1)

        out.write(frame)
    
    out.release()
    print(f"Saved simulation video to {filename}")

if __name__ == '__main__':
    os.makedirs('data/videos', exist_ok=True)
    create_simulation_video('data/videos/simulation.mp4')
