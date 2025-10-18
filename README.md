# AI_Film_Editing
# 🎬 AI Video Editor

An AI-powered video editing tool that automatically removes silent parts from videos using **speech detection** and **machine learning**.

## 🚀 Features
- Detects silent or blank parts of a video.
- Automatically trims silent sections.
- Outputs a clean, concise video with only speech segments.
- Built with Python, MoviePy, and WebRTC VAD.

## 🧠 Tech Stack
- **Python**
- **MoviePy**
- **FFmpeg**
- **WebRTC Voice Activity Detection (VAD)**

## 📂 Folder Structure
AI_VideoEditor/

├── backend/

│ ├── main.py

│ ├── services/

│ │ └── auto_cut_silence.py

│ └── requirements.txt

└── samples/

🧰 Setup Instructions

1. Clone the repo  
   ```bash
   git clone https://github.com/yourusername/AI_VideoEditor.git
   cd AI_VideoEditor/backend
2. Install dependencies
pip install -r requirements.txt
3. Run the program
python main.py
📸 Output

Input Video → Silence Removed → Output Video

📝 License

This project is licensed under the MIT License - see the LICENSE file for details.
