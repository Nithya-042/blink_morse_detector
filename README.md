# ✨ Blink Morse Detector  

A Python-based computer vision project that uses **eye blink detection** to encode and decode **Morse code**.  
This can be used as an assistive communication tool for people with limited motor abilities.  


## 🚀 Features  
- 🎯 Real-time face and eye tracking using **MediaPipe**  
- 👀 Detects blinks and classifies them as **dots (·)** or **dashes (–)**  
- 🔡 Converts blink sequences into **Morse code**  
- 📝 Decodes Morse code into **text in real-time**  
- 💻 Works with any standard **webcam**  


## ⚙️ Setup

### Clone this repository
```bash
git clone https://github.com/Nithya-042/blink_morse_detector.git
cd blink_morse_detector 
```
  

## 📦 Requirements

Install dependencies via `requirements.txt`:  

```bash
pip install -r requirements.txt
```

```

blink_morse_detector/
│── blink_detector.py                   # Main code
│── shape_predictor_68_face_landmarks.dat   # Dlib face landmarks model
│── requirements.txt                    # Python dependencies
│── README.md                           # Project documentation
│── .venv/                              # Virtual environment (ignored in git)
│── .idea/                              # PyCharm project settings (optional)
```


## ▶️ Usage

Run the Blink Detector and count:
```bash
python blink_detector.py
```

Run blink morse decoder:
```bash
python morse_code.py
```
