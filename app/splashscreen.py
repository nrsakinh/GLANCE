import tkinter as tk
from PIL import Image, ImageTk
import threading
import time
import numpy as np

class CinematicSplashScreen:
    def __init__(self, root, video_path, on_complete_callback):
        self.root = root
        self.on_complete_callback = on_complete_callback
        self.video_path = video_path
        
        # 1. Setup Window - Transparent background using chromakey
        self.root.overrideredirect(True)
        self.root.attributes('-transparentcolor', '#FF00FF')
        self.root.configure(bg="#FF00FF")
        
        # Center the window
        w, h = 500, 300
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = (sw - w) // 2
        y = (sh - h) // 2
        self.root.geometry(f"{w}x{h}+{x}+{y}")

        # 2. UI Elements - Just the canvas for the GIF
        self.canvas = tk.Canvas(self.root, width=w, height=h, bg="#FF00FF", highlightthickness=0)
        self.canvas.pack()

        # 3. Start GIF animation thread
        self.is_running = True
        self.thread = threading.Thread(target=self._play_video, daemon=True)
        self.thread.start()

    def _play_video(self):
        """Plays GIF animation."""
        gif = Image.open(self.video_path)
        
        w, h = 500, 300
        
        frame_num = 0
        while self.is_running:
            loop_start = time.time()
            try:
                gif.seek(frame_num)
                frame = gif.copy().resize((w, h))
                
                if frame.mode != 'RGBA':
                    frame = frame.convert('RGBA')
                
                data = np.array(frame)
                # Performance: Only do masking if we really needed it for black background
                # (This is the heavy part)
                black_mask = (data[:,:,0] < 15) & (data[:,:,1] < 15) & (data[:,:,2] < 15)
                data[black_mask] = [255, 0, 255, 255]
                
                frame = Image.fromarray(data)
                # Creating PhotoImage in a thread can be risky, but if it works we keep it.
                # Ideally move to main thread via after(), but that adds lag to the UI thread.
                photo = ImageTk.PhotoImage(frame)
                
                self.root.after(0, lambda p=photo: self.canvas.create_image(w//2, h//2, image=p, anchor="center"))
                self.canvas.image = photo
                
                # --- TIMING FIX ---
                # Subtract processing time from the frame duration
                duration_ms = gif.info.get('duration', 100)
                # Handle 0 duration (GIF spec says 0 means "fast as possible", usually capped at 100ms or 10ms in browsers)
                if duration_ms < 10: duration_ms = 100 
                
                target_delay = duration_ms / 1000.0
                elapsed = time.time() - loop_start
                sleep_time = max(0.001, target_delay - elapsed)
                time.sleep(sleep_time)
                
                frame_num += 1
            except EOFError:
                break
        
        self.root.after(0, self._finish)

    def _finish(self):
        """Clean up and transition."""
        self.is_running = False
        self.root.destroy()
        self.on_complete_callback()  # No model passed

# ==========================================
# HOW TO INTEGRATE INTO YOUR MAIN APP
# ==========================================
if __name__ == "__main__":
    import os
    
    def start_main_app():
        print(">> ZOOM COMPLETE. FADING IN MAIN UI...")
        main_root = tk.Tk()
        tk.Label(main_root, text="MAIN APP LOADED", font=("Arial", 20)).pack(padx=50, pady=50)
        main_root.mainloop()

    root = tk.Tk()
    
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    video_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "splashscreeen.gif")
    splash = CinematicSplashScreen(root, video_path, start_main_app)
    root.mainloop()