Import io
Import requests
Import PySimpleGUI as sg
Import numpy as np
Import cv2
From PIL import Image, ImageGrab
Import matplotlib.pyplot as plt
From matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
Import threading
Import time

# ==============================
# Configuration
# ==============================
#API_KEY = “YOUR_GOOGLE_MAPS_API_KEY”  # Replace with your API key
BASE_URL = https://maps.googleapis.com/maps/api/staticmap?
#THEME = “DarkTeal2”
#ANALYSIS_TYPES = [“Agriculture”, “Roads”, “Urban Areas”, “Water Bodies”]
DEFAULT_LOCATIONS = {
    #“New York”: (40.7128, -74.0060),
    #“Farmland”: (38.5449, -121.7405),
   # “Highway”: (34.0522, -118.2437),
    #“Amazon Rainforest”: (-3.4653, -62.2159)
}

# ==============================
# Image Processing Functions
# ==============================
#Def get_satellite_image(lat, lon, zoom=18, size=”640x480”):
    “””Fetch satellite image from Google Static Maps API”””
    Params = {
        “center”: f”{lat},{lon}”,
        “zoom”: zoom,
        “size”: size,
        “maptype”: “satellite”,
        “key”: API_KEY
    }
    Response = requests.get(BASE_URL, params=params)
    Return Image.open(io.BytesIO(response.content))

Def capture_desktop():
    “””Capture current desktop screen”””
    Return ImageGrab.grab()

Def analyze_agriculture(img):
    “””Analyze vegetation health using NDVI approximation”””
    Np_img = np.array(img)
    R = np_img[:, :, 0].astype(float)
    G = np_img[:, :, 1].astype(float)
    B = np_img[:, :, 2].astype(float)
    
    # Calculate pseudo-NDVI
    With np.errstate(divide=’ignore’, invalid=’ignore’):
        Ndvi = (g – r) / (g + r + 1e-10)
    Ndvi = np.nan_to_num(ndvi)
    Ndvi = (ndvi + 1) / 2  # Scale to 0-1
    
    # Create vegetation health classification
    Healthy = ndvi > 0.6
    Moderate = (ndvi >= 0.3) & (ndvi < 0.6)
    Poor = ndvi < 0.3
    
    # Create visualization
    Result = np.zeros_like(np_img)
    Result[healthy] = [0, 128, 0]     # Dark green – healthy
    Result[moderate] = [173, 255, 47]  # Green-yellow – moderate
    Result[poor] = [205, 133, 63]      # Brown – poor
    
    # Calculate statistics
    Stats = {
        “Healthy”: round(np.sum(healthy) / np.size(healthy) * 100, 1),
        “Moderate”: round(np.sum(moderate) / np.size(moderate) * 100, 1),
        “Poor”: round(np.sum(poor) / np.size(poor) * 100, 1)
    }
    
    Return result, stats

Def analyze_roads(img):
    “””Detect roads and infrastructure”””
    Np_img = np.array(img)
    Gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
    Blur = cv2.GaussianBlur(gray, (5, 5), 0)
    Edges = cv2.Canny(blur, 50, 150)
    
    # Detect lines (roads)
    Lines = cv2.HoughLinesP(
        Edges, 
        Rho=1, 
        Theta=np.pi/180, 
        Threshold=25, 
        minLineLength=50, 
        maxLineGap=20
    )
    
    # Draw detected lines
    Line_img = np.zeros_like(np_img)
    If lines is not None:
        For line in lines:
            X1, y1, x2, y2 = line[0]
            Cv2.line(line_img, (x1, y1), (x2, y2), (0, 255, 255), 3)
    
    # Combine with original image
    Result = cv2.addWeighted(np_img, 0.7, line_img, 0.7, 0)
    
    # Calculate statistics
    Stats = {
        “Road Density”: f”{len(lines) // 10}%” if lines is not None else “0%”,
        “Detected Roads”: len(lines) if lines is not None else 0
    }
    
    Return result, stats

Def analyze_urban(img):
    “””Detect urban areas”””
    Np_img = np.array(img)
    Hsv = cv2.cvtColor(np_img, cv2.COLOR_RGB2HSV)
    
    # Define range for man-made structures (concrete, asphalt, etc.)
    Lower = np.array([0, 0, 50])
    Upper = np.array([180, 50, 200])
    Mask = cv2.inRange(hsv, lower, upper)
    
    # Apply morphological operations
    Kernel = np.ones((5, 5), np.uint8)
    Mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    Mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Create visualization
    Result = np_img.copy()
    Result[mask > 0] = [255, 0, 0]  # Highlight urban areas in blue
    
    # Calculate statistics
    Urban_percent = round(np.sum(mask > 0) / np.prod(mask.shape) * 100, 1)
    Stats = {“Urban Coverage”: f”{urban_percent}%”}
    
    Return result, stats

Def analyze_water(img):
    “””Detect water bodies”””
    Np_img = np.array(img)
    Hsv = cv2.cvtColor(np_img, cv2.COLOR_RGB2HSV)
    
    # Define range for water (blue hues)
    Lower = np.array([90, 50, 70])
    Upper = np.array([130, 255, 255])
    Mask = cv2.inRange(hsv, lower, upper)
    
    # Create visualization
    Result = np_img.copy()
    Result[mask > 0] = [0, 0, 255]  # Highlight water in red
    
    # Calculate statistics
    Water_percent = round(np.sum(mask > 0) / np.prod(mask.shape) * 100, 1)
    Stats = {“Water Coverage”: f”{water_percent}%”}
    
    Return result, stats

# ==============================
# UI Components
# ==============================
Def create_figure():
    “””Create empty matplotlib figure”””
    Fig = plt.figure(figsize=(5, 2))
    Fig.patch.set_facecolor(‘#2c2c2c’)
    Ax = fig.add_subplot(111)
    Ax.set_facecolor(‘#2c2c2c’)
    Ax.tick_params(colors=’white’)
    Return fig

Def draw_figure(canvas, figure):
    “””Draw matplotlib figure on PySimpleGUI canvas”””
    Figure_canvas_agg = FigureCanvasTkAgg(figure, canvas.TKCanvas)
    Figure_canvas_agg.draw()
    Figure_canvas_agg.get_tk_widget().pack(side=’top’, fill=’both’, expand=1)
    Return figure_canvas_agg

Def create_layout():
    “””Create application layout”””
    Sg.theme(THEME)
    
    # Image display column
    Image_col = [
        [sg.Image(key=”-IMAGE-“, size=(640, 480), background_color=’#333333’)],
        [sg.ProgressBar(100, orientation=’h’, size=(50, 10), key=”-PROGRESS-“, visible=False)]
    ]
    
    # Controls column
    Controls_col = [
        [sg.Frame(“Satellite Data”, [
            [sg.Text(“Location:”), 
             Sg.Combo(list(DEFAULT_LOCATIONS.keys()), key=”-LOCATION-“, size=15),
             Sg.Button(“Load”, key=”-LOAD-“)],
            [sg.Text(“Latitude:”), sg.Input(“40.7128”, key=”-LAT-“, size=15),
             Sg.Text(“Longitude:”), sg.Input(“-74.0060”, key=”-LON-“, size=15)],
            [sg.Text(“Zoom:”), sg.Slider(range=(10, 20), default_value=16, 
                                        Orientation=’h’, key=”-ZOOM-“, size=(20, 15))]
        ])],
        
        [sg.Frame(“Desktop Capture”, [
            [sg.Button(“Capture Desktop”, key=”-CAPTURE-“, size=(15, 1))],
            [sg.Text(“Auto Capture:”), 
             Sg.Checkbox(“Enable”, key=”-AUTO-CAPTURE-“, enable_events=True),
             Sg.Text(“Interval (s):”), sg.Input(“5”, key=”-INTERVAL-“, size=5)]
        ])],
        
        [sg.Frame(“Analysis”, [
            [sg.Text(“Analysis Type:”), 
             Sg.Combo(ANALYSIS_TYPES, default_value=”Agriculture”, key=”-ANALYSIS-TYPE-“, size=15)],
            [sg.Button(“Run Analysis”, key=”-ANALYZE-“, size=(15, 1)),
             Sg.Button(“Save Results”, key=”-SAVE-“, size=(15, 1))]
        ])],
        
        [sg.Frame(“Statistics”, [
            [sg.Multiline(“No analysis performed”, key=”-STATS-“, size=(30, 8), 
                          Background_color=’#333333’, text_color=’white’)]
        ])],
        
        [sg.Button(“Exit”, size=(10, 1), button_color=(‘white’, ‘firebrick3’))]
    ]
    
    # Graph column
    Graph_col = [
        [sg.Text(“Analysis Visualization”, font=(“Arial”, 10))],
        [sg.Canvas(key=”-CANVAS-“, size=(400, 200), background_color=’#2c2c2c’)],
        [sg.Text(“Vegetation Health Distribution”, key=”-GRAPH-TITLE-“, 
                 Font=(“Arial”, 10), visible=False)],
        [sg.Canvas(key=”-HISTOGRAM-“, size=(400, 200), background_color=’#2c2c2c’)]
    ]
    
    # Main layout
    Layout = [
        [sg.Text(“Satellite Image Analyzer”, font=(“Arial”, 16), 
                 Justification=’center’, expand_x=True)],
        [sg.Column(image_col), sg.VSeparator(), 
         Sg.Column(controls_col), sg.VSeparator(),
         Sg.Column(graph_col)],
        [sg.StatusBar(“Ready”, key=”-STATUS-“, expand_x=True)]
    ]
    
    Return sg.Window(“Satellite Analyzer”, layout, finalize=True, resizable=True)

# ==============================
# Main Application
# ==============================
Def main():
    Window = create_layout()
    Current_image = None
    Fig_agg = None
    Hist_agg = None
    Auto_capture_active = False
    Last_capture_time = 0
    
    Def update_status(message):
        “””Update status bar”””
        Window[“-STATUS-“].update(message)
        Window.refresh()
    
    Def perform_analysis():
        “””Run selected analysis on current image”””
        If current_image is None:
            Sg.popup_error(“No image available for analysis”)
            Return None, {}
        
        Analysis_type = values[“-ANALYSIS-TYPE-“]
        Update_status(f”Analyzing: {analysis_type}…”)
        
        Np_img = np.array(current_image)
        
        If analysis_type == “Agriculture”:
            Return analyze_agriculture(np_img)
        Elif analysis_type == “Roads”:
            Return analyze_roads(np_img)
        Elif analysis_type == “Urban Areas”:
            Return analyze_urban(np_img)
        Elif analysis_type == “Water Bodies”:
            Return analyze_water(np_img)
        Return np_img, {}
    
    Def update_visualization(result, stats):
        “””Update analysis visualization”””
        Nonlocal fig_agg
        
        # Clear previous figure
        If fig_agg:
            Fig_agg.get_tk_widget().destroy()
        
        # Create new visualization
        Fig = create_figure()
        Ax = fig.gca()
        Ax.imshow(result)
        Ax.axis(‘off’)
        Ax.set_title(f”{values[‘-ANALYSIS-TYPE-‘]} Analysis”, color=’white’)
        
        # Draw on canvas
        Fig_agg = draw_figure(window[“-CANVAS-“].TKCanvas, fig)
        
        # Update statistics
        Stats_text = “\n”.join([f”{k}: {v}” for k, v in stats.items()])
        Window[“-STATS-“].update(stats_text)
        
        # Create histogram if agriculture analysis
        If values[“-ANALYSIS-TYPE-“] == “Agriculture”:
            Window[“-GRAPH-TITLE-“].update(visible=True)
            Categories = [“Healthy”, “Moderate”, “Poor”]
            Percentages = [stats.get(c, 0) for c in categories]
            
            # Create histogram figure
            If hist_agg:
                Hist_agg.get_tk_widget().destroy()
            
            Fig_hist = plt.figure(figsize=(5, 2))
            Fig_hist.patch.set_facecolor(‘#2c2c2c’)
            Ax_hist = fig_hist.add_subplot(111)
            Ax_hist.set_facecolor(‘#2c2c2c’)
            Ax_hist.tick_params(colors=’white’)
            
            Bars = ax_hist.bar(categories, percentages, color=[‘green’, ‘yellow’, ‘brown’])
            Ax_hist.set_ylim(0, 100)
            Ax_hist.set_ylabel(‘Percentage (%)’, color=’white’)
            
            # Add value labels
            For bar in bars:
                Height = bar.get_height()
                Ax_hist.text(bar.get_x() + bar.get_width()/2., height,
                            F’{height}%’, ha=’center’, va=’bottom’, color=’white’)
            
            Hist_agg = draw_figure(window[“-HISTOGRAM-“].TKCanvas, fig_hist)
    
    # Main event loop
    While True:
        Event, values = window.read(timeout=100)
        
        If event in (sg.WIN_CLOSED, “Exit”):
            Break
            
        # Auto-capture handling
        If auto_capture_active and time.time() – last_capture_time > int(values[“-INTERVAL-“]):
            Current_image = capture_desktop()
            Bio = io.BytesIO()
            Current_image.save(bio, format=”PNG”)
            Window[“-IMAGE-“].update(data=bio.getvalue())
            Last_capture_time = time.time()
            Update_status(f”Auto-captured desktop at {time.strftime(‘%H:%M:%S’)}”)
        
        If event == “-LOAD-“:
            Location = values[“-LOCATION-“]
            If location in DEFAULT_LOCATIONS:
                Lat, lon = DEFAULT_LOCATIONS[location]
                Window[“-LAT-“].update(lat)
                Window[“-LON-“].update(lon)
                Update_status(f”Loaded location: {location}”)
        
        If event == “-CAPTURE-“:
            Try:
                Window[“-PROGRESS-“].update(0, visible=True)
                Update_status(“Capturing desktop…”)
                Window.refresh()
                
                Current_image = capture_desktop()
                Bio = io.BytesIO()
                Current_image.save(bio, format=”PNG”)
                Window[“-IMAGE-“].update(data=bio.getvalue())
                
                Window[“-PROGRESS-“].update(100, visible=False)
                Update_status(“Desktop captured successfully”)
            Except Exception as e:
                Sg.popup_error(f”Capture error: {str€}”)
        
        If event == “-AUTO-CAPTURE-“:
            Auto_capture_active = values[“-AUTO-CAPTURE-“]
            If auto_capture_active:
                Last_capture_time = time.time()
                Update_status(“Auto-capture enabled”)
            Else:
                Update_status(“Auto-capture disabled”)
        
        If event == “-ANALYZE-“:
            Window[“-PROGRESS-“].update(0, visible=True)
            
            # Run analysis in a thread to keep UI responsive
            Def analysis_thread():
                For I in range(101):
                    Window[“-PROGRESS-“].update(i)
                    Time.sleep(0.01)
                
                Result, stats = perform_analysis()
                Update_visualization(result, stats)
                Window[“-PROGRESS-“].update(0, visible=False)
                Update_status(f”Analysis completed: {values[‘-ANALYSIS-TYPE-‘]}”)
            
            Threading.Thread(target=analysis_thread, daemon=True).start()
        
        If event == “-SAVE-“:
            If current_image:
                Filename = sg.popup_get_file(“Save image”, save_as=True, 
                                            Default_extension=”.png”, 
                                            File_types=((“PNG Files”, “*.png”),))
                If filename:
                    Current_image.save(filename)
                    Update_status(f”Image saved to {filename}”)
    
    Window.close()

If __name__ == “__main__”:
    Main()

