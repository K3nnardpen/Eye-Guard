# Eye-Guard
An adaptive fuzzy logic and computer vision-based eye fatigue monitoring system.

Run on python 3.11.9-amd64
[Install]
python --version //checking 
pip install opencv-python mediapipe numpy

[verify]
For verify:
python -m pip install opencv-python mediapipe numpy
python -c "import cv2, mediapipe, numpy; print('Everything works!')"

Test run: 
python eye_guard_adaptive.py

IF ERROR:
G:\Tugas-tugas\wleo>python eye_guard_adaptive.py
Traceback (most recent call last):
	File "G:\Tugas-tugas\wleo\eye_guard_adaptive.py", line 425, in <module> 
		main()
	File "G:\Tugas-tugas\wleo\eye_guard_adaptive.py", line 420, in main 
		EyeGuard(root)
	File "G:\Tugas-tugas\wleo\eye_guard_adaptive.py", line 170, in __init__ 
		self.mesh = mp.solutions.face_mesh.FaceMesh(
			    ^^^^^^^^^^^^
AttributeError: module 'mediapipe' has no attribute 'solutions'

do:
1. python -m pip uninstall mediapipe -y
2. python -m pip install mediapipe==0.10.21
3. python -c "import mediapipe as mp; print(mp.__version__); print(hasattr(mp, 'solutions'))"

Result must be: 
0.10.21
True

then run again!~

This program require administrator permission, Write this in cmd on the folder before launch:

powershell -Command "Start-Process cmd -Verb RunAs -ArgumentList '/k cd /d \"%cd%\"'"
