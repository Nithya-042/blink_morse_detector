Blink Morse Detector

A Python-based computer vision project that uses eye blink detection to encode and decode Morse code.
This can be used as an assistive communication tool for people with limited motor abilities.

🚀 Features

Real-time face and eye tracking using dlib / MediaPipe

Detects eye blinks and classifies them as dots (·) or dashes (–)

Converts blink sequences into Morse code

Decodes Morse code into text in real-time

Works with any standard webcam

📦 Requirements

Install the dependencies via requirements.txt:

pip install -r requirements.txt


Or manually install the essentials:

pip install opencv-python dlib mediapipe numpy scipy

⚙️ Setup

Clone this repository:

git clone https://github.com/Nithya-042/blink_morse_detector.git
cd blink_morse_detector


(Optional) Create and activate a virtual environment:

python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # Linux/Mac


Install requirements:

pip install -r requirements.txt


Download the dlib landmark predictor file if not already present:

shape_predictor_68_face_landmarks.dat.bz2

Extract it and place it in your project folder.

▶️ Usage

Run the blink Morse detector:

python blink_detector.py


The webcam will open.

Blink shortly = Dot (·)

Blink longer = Dash (–)

Sequences will be decoded into letters/words.

Press Q to quit.

📁 Project Structure
blink_morse_detector/
│── blink_detector.py        # Main code
│── shape_predictor_68_face_landmarks.dat   # Dlib face landmarks model
│── requirements.txt         # Python dependencies
│── README.md                # Project documentation
│── .venv/                   # Virtual environment (ignored in git)
│── .idea/                   # PyCharm project settings (optional)
