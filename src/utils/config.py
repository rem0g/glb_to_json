"""
MediaPipe Pose landmark definitions and configuration constants.
"""

from enum import IntEnum
from typing import Dict, List, Tuple


class MediaPipeLandmark(IntEnum):
    """MediaPipe Pose landmark indices (33 total)."""
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


# Landmark names for JSON output
LANDMARK_NAMES: Dict[int, str] = {
    0: "nose",
    1: "left_eye_inner",
    2: "left_eye",
    3: "left_eye_outer",
    4: "right_eye_inner",
    5: "right_eye",
    6: "right_eye_outer",
    7: "left_ear",
    8: "right_ear",
    9: "mouth_left",
    10: "mouth_right",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    17: "left_pinky",
    18: "right_pinky",
    19: "left_index",
    20: "right_index",
    21: "left_thumb",
    22: "right_thumb",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}


# Common joint name variations for skeleton mapping
JOINT_NAME_MAPPING: Dict[str, List[str]] = {
    "nose": ["nose", "head", "skull", "face"],
    "left_eye_inner": ["left_eye_inner", "lefteye_inner", "l_eye_inner"],
    "left_eye": ["left_eye", "lefteye", "l_eye", "eye_l"],
    "left_eye_outer": ["left_eye_outer", "lefteye_outer", "l_eye_outer"],
    "right_eye_inner": ["right_eye_inner", "righteye_inner", "r_eye_inner"],
    "right_eye": ["right_eye", "righteye", "r_eye", "eye_r"],
    "right_eye_outer": ["right_eye_outer", "righteye_outer", "r_eye_outer"],
    "left_ear": ["left_ear", "leftear", "l_ear", "ear_l"],
    "right_ear": ["right_ear", "rightear", "r_ear", "ear_r"],
    "mouth_left": ["mouth_left", "mouthleft", "l_mouth"],
    "mouth_right": ["mouth_right", "mouthright", "r_mouth"],
    "left_shoulder": ["left_shoulder", "leftshoulder", "l_shoulder", "shoulder_l", "upperarm_l"],
    "right_shoulder": ["right_shoulder", "rightshoulder", "r_shoulder", "shoulder_r", "upperarm_r"],
    "left_elbow": ["left_elbow", "leftelbow", "l_elbow", "elbow_l", "lowerarm_l"],
    "right_elbow": ["right_elbow", "rightelbow", "r_elbow", "elbow_r", "lowerarm_r"],
    "left_wrist": ["left_wrist", "leftwrist", "l_wrist", "wrist_l", "hand_l"],
    "right_wrist": ["right_wrist", "rightwrist", "r_wrist", "wrist_r", "hand_r"],
    "left_pinky": ["left_pinky", "leftpinky", "l_pinky", "pinky_l"],
    "right_pinky": ["right_pinky", "rightpinky", "r_pinky", "pinky_r"],
    "left_index": ["left_index", "leftindex", "l_index", "index_l"],
    "right_index": ["right_index", "rightindex", "r_index", "index_r"],
    "left_thumb": ["left_thumb", "leftthumb", "l_thumb", "thumb_l"],
    "right_thumb": ["right_thumb", "rightthumb", "r_thumb", "thumb_r"],
    "left_hip": ["left_hip", "lefthip", "l_hip", "hip_l", "upleg_l", "thigh_l"],
    "right_hip": ["right_hip", "righthip", "r_hip", "hip_r", "upleg_r", "thigh_r"],
    "left_knee": ["left_knee", "leftknee", "l_knee", "knee_l", "lowerleg_l", "shin_l"],
    "right_knee": ["right_knee", "rightknee", "r_knee", "knee_r", "lowerleg_r", "shin_r"],
    "left_ankle": ["left_ankle", "leftankle", "l_ankle", "ankle_l", "foot_l"],
    "right_ankle": ["right_ankle", "rightankle", "r_ankle", "ankle_r", "foot_r"],
    "left_heel": ["left_heel", "leftheel", "l_heel", "heel_l"],
    "right_heel": ["right_heel", "rightheel", "r_heel", "heel_r"],
    "left_foot_index": ["left_foot_index", "leftfoot_index", "l_foot_index", "toe_l"],
    "right_foot_index": ["right_foot_index", "rightfoot_index", "r_foot_index", "toe_r"],
}


# Bilateral landmark pairs for symmetry validation
BILATERAL_PAIRS: List[Tuple[int, int]] = [
    (MediaPipeLandmark.LEFT_EYE, MediaPipeLandmark.RIGHT_EYE),
    (MediaPipeLandmark.LEFT_EAR, MediaPipeLandmark.RIGHT_EAR),
    (MediaPipeLandmark.LEFT_SHOULDER, MediaPipeLandmark.RIGHT_SHOULDER),
    (MediaPipeLandmark.LEFT_ELBOW, MediaPipeLandmark.RIGHT_ELBOW),
    (MediaPipeLandmark.LEFT_WRIST, MediaPipeLandmark.RIGHT_WRIST),
    (MediaPipeLandmark.LEFT_HIP, MediaPipeLandmark.RIGHT_HIP),
    (MediaPipeLandmark.LEFT_KNEE, MediaPipeLandmark.RIGHT_KNEE),
    (MediaPipeLandmark.LEFT_ANKLE, MediaPipeLandmark.RIGHT_ANKLE),
]


# Expected bone length ratios (for anatomical validation)
# Format: (joint1, joint2, min_ratio, max_ratio) relative to body height
BONE_LENGTH_CONSTRAINTS: List[Tuple[int, int, float, float]] = [
    # Upper body
    (MediaPipeLandmark.LEFT_SHOULDER, MediaPipeLandmark.LEFT_ELBOW, 0.12, 0.20),
    (MediaPipeLandmark.LEFT_ELBOW, MediaPipeLandmark.LEFT_WRIST, 0.10, 0.18),
    (MediaPipeLandmark.RIGHT_SHOULDER, MediaPipeLandmark.RIGHT_ELBOW, 0.12, 0.20),
    (MediaPipeLandmark.RIGHT_ELBOW, MediaPipeLandmark.RIGHT_WRIST, 0.10, 0.18),
    # Lower body
    (MediaPipeLandmark.LEFT_HIP, MediaPipeLandmark.LEFT_KNEE, 0.20, 0.30),
    (MediaPipeLandmark.LEFT_KNEE, MediaPipeLandmark.LEFT_ANKLE, 0.20, 0.30),
    (MediaPipeLandmark.RIGHT_HIP, MediaPipeLandmark.RIGHT_KNEE, 0.20, 0.30),
    (MediaPipeLandmark.RIGHT_KNEE, MediaPipeLandmark.RIGHT_ANKLE, 0.20, 0.30),
]


# Rendering configuration
RENDER_CONFIG = {
    "resolution": (512, 512),
    "camera_angles": [
        {"azimuth": 0, "elevation": 0, "name": "front"},
        {"azimuth": 180, "elevation": 0, "name": "back"},
        {"azimuth": 90, "elevation": 0, "name": "left"},
        {"azimuth": -90, "elevation": 0, "name": "right"},
        {"azimuth": 45, "elevation": 15, "name": "angle"},
    ],
    "background_color": [1.0, 1.0, 1.0, 1.0],  # White background for better contrast
    "ambient_light_intensity": 0.5,
    "directional_light_intensity": 0.8,
}


# Confidence thresholds
CONFIDENCE_THRESHOLDS = {
    "skeleton_method_min": 0.3,  # Minimum confidence to use skeleton method (lowered for testing)
    "landmark_visibility_min": 0.5,  # Minimum visibility to consider valid
    "pose_validation_min": 0.5,  # Minimum overall pose quality (lowered for testing)
    "hand_detection_min": 0.5,  # Minimum confidence for hand detection
}


# ============================================================================
# MediaPipe Hand Landmarks (21 landmarks per hand)
# ============================================================================

class MediaPipeHandLandmark(IntEnum):
    """MediaPipe Hand landmark indices (21 per hand)."""
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_PIP = 6
    INDEX_FINGER_DIP = 7
    INDEX_FINGER_TIP = 8
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_PIP = 10
    MIDDLE_FINGER_DIP = 11
    MIDDLE_FINGER_TIP = 12
    RING_FINGER_MCP = 13
    RING_FINGER_PIP = 14
    RING_FINGER_DIP = 15
    RING_FINGER_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


# Hand landmark names for JSON output
HAND_LANDMARK_NAMES: Dict[int, str] = {
    0: "wrist",
    1: "thumb_cmc",
    2: "thumb_mcp",
    3: "thumb_ip",
    4: "thumb_tip",
    5: "index_finger_mcp",
    6: "index_finger_pip",
    7: "index_finger_dip",
    8: "index_finger_tip",
    9: "middle_finger_mcp",
    10: "middle_finger_pip",
    11: "middle_finger_dip",
    12: "middle_finger_tip",
    13: "ring_finger_mcp",
    14: "ring_finger_pip",
    15: "ring_finger_dip",
    16: "ring_finger_tip",
    17: "pinky_mcp",
    18: "pinky_pip",
    19: "pinky_dip",
    20: "pinky_tip",
}


# Hand skeleton connections for visualization
# Each tuple is (start_landmark_id, end_landmark_id)
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    # Wrist to palm base
    (0, 1), (0, 5), (0, 17),
    # Thumb
    (1, 2), (2, 3), (3, 4),
    # Index finger
    (5, 6), (6, 7), (7, 8),
    # Middle finger
    (9, 10), (10, 11), (11, 12),
    # Ring finger
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (17, 18), (18, 19), (19, 20),
    # Palm connections
    (5, 9), (9, 13), (13, 17),
]


# Pose skeleton connections for visualization
POSE_CONNECTIONS: List[Tuple[int, int]] = [
    # Face
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (0, 8),
    (9, 10),
    # Upper body
    (11, 12),  # Shoulders
    (11, 13), (13, 15),  # Left arm
    (12, 14), (14, 16),  # Right arm
    (11, 23), (12, 24),  # Torso
    (23, 24),  # Hips
    # Lower body
    (23, 25), (25, 27),  # Left leg
    (24, 26), (26, 28),  # Right leg
    (27, 29), (29, 31),  # Left foot
    (28, 30), (30, 32),  # Right foot
    # Hands (finger tips)
    (15, 17), (15, 19), (15, 21),  # Left hand
    (16, 18), (16, 20), (16, 22),  # Right hand
]
