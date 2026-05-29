#!/usr/bin/env python3
"""
Download MediaPipe Face Landmarker model
Run this script to download the face_landmarker.task model file
"""

import os
import sys
import requests
from pathlib import Path

def download_mediapipe_model():
    """Download the MediaPipe face_landmarker.task model"""
    
    model_dir = Path("d:/GLANCE/models").resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "face_landmarker.task"
    
    # Alternative sources to try
    urls = [
        # Official MediaPipe CDN
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker.task",
        # GitHub releases
        "https://github.com/google-ai-edge/mediapipe/releases/download/v0.10.0/face_landmarker.task",
        # Alternative CDN
        "https://cdn-releases.huggingface.co/mediapipe/face_landmarker.task",
    ]
    
    for url in urls:
        print(f"\n{'='*60}")
        print(f"Attempting: {url}")
        print('='*60)
        
        try:
            response = requests.get(
                url, 
                timeout=60, 
                stream=True,
                verify=False,
                headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                }
            )
            
            print(f"Status Code: {response.status_code}")
            
            if response.status_code == 200:
                total_size = int(response.headers.get('content-length', 0))
                print(f"File size: {total_size / (1024*1024):.1f} MB")
                print("Downloading...", end='', flush=True)
                
                with open(model_path, 'wb') as f:
                    downloaded = 0
                    for chunk in response.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total_size > 0:
                                progress = (downloaded / total_size) * 100
                                print(f"\rProgress: {progress:5.1f}%", end='', flush=True)
                
                final_size = os.path.getsize(model_path)
                print(f"\n\n✓ SUCCESS!")
                print(f"Model saved to: {model_path}")
                print(f"File size: {final_size / (1024*1024):.1f} MB")
                return True
            
        except requests.exceptions.RequestException as e:
            print(f"✗ Failed: {type(e).__name__}")
            continue
        except Exception as e:
            print(f"✗ Error: {e}")
            continue
    
    print(f"\n{'='*60}")
    print("⚠ All download attempts failed!")
    print(f"{'='*60}")
    print("\nManual download options:")
    print("1. Visit: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker.task")
    print(f"2. Save the file to: {model_path}")
    print("\nOr try these alternative sources:")
    for i, url in enumerate(urls, 1):
        print(f"  {i}. {url}")
    
    return False

if __name__ == "__main__":
    print("MediaPipe Face Landmarker Model Downloader")
    print("==========================================\n")
    
    if download_mediapipe_model():
        print("\n✓ MediaPipe model is ready!")
        print("Run your app with: python app/ui.py")
        sys.exit(0)
    else:
        print("\n✗ Could not download model automatically")
        print("Please download manually or use OpenCV fallback")
        sys.exit(1)
