import numpy as np
import torch

def landmarkList_to_array(landmarkList):
    '''
        Casts mediapipe NormalizedLandmarkList to dict of arrays
        for given landmarks 
    '''
    if isinstance(landmarkList, np.ndarray):
        return landmarkList
    return np.array([[landmark.x, landmark.y, landmark.z, landmark.visibility] for landmark in landmarkList.landmark])

def handle_landmarks(result):
    '''
        Casts results from attributes of NormalizedLandmarkLists to array
        for pose, right hand and left hand landmarks
    '''
    extracted_landmarks = np.concatenate((landmarkList_to_array(result.right_hand_landmarks or np.zeros((21, 4))), # 21 Landmarks per hand
                          landmarkList_to_array(result.left_hand_landmarks or np.zeros((21, 4))), # 21 Landmarks per hand
                          landmarkList_to_array(result.pose_landmarks or np.zeros((33, 4)))), axis=0) # 33 Landmarks for pose
    normalised_landmarks = normalise_landmarks(extracted_landmarks)
    
    return torch.tensor(normalised_landmarks.reshape(1, -1), dtype=torch.float32)

def normalise_landmarks(landmarks):
    '''
        Normalises landmarks to be within a certain range
    '''
    return landmarks