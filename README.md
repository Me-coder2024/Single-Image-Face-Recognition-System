# Single-image face recognition and tracking

The script compares faces in a video with one reference photograph. Once it finds a match, it uses an OpenCV tracker to follow the selected region between frames.

## From reference image to video track

1. MTCNN locates faces. InceptionResnetV1 uses pretrained VGGFace2 weights to turn each crop into an embedding.
2. The script computes cosine similarity against the reference. A score above `0.7` starts a KCF track. The threshold is a configuration choice, not an accuracy score.
3. OpenCV draws the tracking box and movement information. Press `q` to close the video window.

## Local requirements

The script imports PyTorch, facenet-pytorch, Pillow, NumPy and OpenCV. The OpenCV build must expose `cv2.TrackerKCF_create`. The default video source is camera 0. Replace the machine-specific reference path at the end of the script with a consented local photograph before starting it.

## Repository guide

- [face_tracking.py](./face_tracking.py)

## Limitations and next steps

One reference image gives limited coverage of pose and lighting. Measure false matches and missed matches on consented clips before selecting a threshold.
