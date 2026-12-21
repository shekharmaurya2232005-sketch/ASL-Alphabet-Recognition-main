import numpy as np
import cv2 as cv
import os
import joblib
import warnings

warnings.filterwarnings('ignore')
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
model_path="models\\hand_landmarker.task"
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
import tensorflow as tf
from tensorflow.keras.models import load_model
model_xg=joblib.load("models\\xgboost_model2.joblib")
model_tf=load_model("models\\asl_mlp2.keras")
encoder=joblib.load("models\\encoder2.joblib")
sc=joblib.load("models\\scaler2.joblib")
def print_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    print('hand landmarker result: {}'.format(result))
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO)
def coordinate(result):
    
    if len(result.hand_landmarks) == 0:
        return []
    hand = result.hand_landmarks[0]
    coordinates = []
    for lm in hand:
        coordinates.append((lm.x, lm.y, lm.z))

    return coordinates
def feature_extraction(result):
    if len(result.hand_landmarks) == 0:
        return [0.0] * 63

    hand = result.hand_landmarks[0]

    features = []

    for lm in hand:
        features.append(lm.x)
        features.append(lm.y)
        features.append(lm.z)

    return features
def predict(result):
    features = feature_extraction(result)

    features = np.array(features).reshape(1, -1)
    features = sc.transform(features)

    pred = model_xg.predict(features)

    probs = model_xg.predict_proba(features)[0]
    best = np.argmax(probs)
    confidence = probs[best]

    letter = encoder.inverse_transform(pred)[0]

    if confidence > 0.90:
        if letter != "nothing":
            return letter

    return ""
def predict_tf(result):
    features = feature_extraction(result)

    features = np.array(features).reshape(1, -1)
    features = sc.transform(features)

    
    probs = model_tf.predict(features, verbose=0)[0]

    best = np.argmax(probs)
    confidence = probs[best]

   
    letter = encoder.inverse_transform([best])[0]

    if confidence > 0.90:
        if letter != "nothing":
            return letter

    return ""
def draw_circle(coords,frame):
    if(coords!=[]):
        h,w,_=frame.shape
        for x,y,z in coords:
            c_x=int(x*w)
            c_y=int(y*h)
            cv.circle(frame,(c_x,c_y),5,(0,255,0),-1)
        
def camera():

    import time
    last=""
    cnt=0
    write_to_sentence=False
    sentence=""

    with HandLandmarker.create_from_options(options) as landmarker:

        cap=cv.VideoCapture(1)

        while True:

            ret,frame=cap.read()

            if not ret:
                break
            timestamp_ms=int(time.time()*1000)
            rgb=cv.cvtColor(frame,cv.COLOR_BGR2RGB)
            mp_image=mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )
            result=landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )
            coords=coordinate(result)
            draw_circle(coords,frame)
            letter=predict_tf(result)
            if letter==last:
                cnt+=1
            else:
                last=letter
                cnt=1
            if cnt>=10 and not write_to_sentence:
                if letter=="space":
                    sentence+=" "
                elif letter=="del":
                    sentence=sentence[:-1]
                elif letter!="":
                    sentence+=letter
                write_to_sentence=True
            if letter=="":
                cnt=0
                last=""
                write_to_sentence=False
            cv.putText(
                frame,
                sentence,
                (20,50),
                cv.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )
            cv.imshow("Camera",frame)
            if cv.waitKey(1)&0xff==ord('q'):
                break
        cap.release()
        cv.destroyAllWindows()
if __name__ == "__main__":
    camera()