import dataclasses
from typing import List, Dict


@dataclasses.dataclass(frozen=True)
class RobotConfig:
    motors: List[str]
    cameras: List[str]
    camera_to_image_key: Dict[str, str]
    json_state_data_name: List[str]
    json_action_data_name: List[str]


Z1_CONFIG = RobotConfig(
    motors=[
        "kLeftWaist",
        "kLeftShoulder",
        "kLeftElbow",
        "kLeftForearmRoll",
        "kLeftWristAngle",
        "kLeftWristRotate",
        "kLeftGripper",
        "kRightWaist",
        "kRightShoulder",
        "kRightElbow",
        "kRightForearmRoll",
        "kRightWristAngle",
        "kRightWristRotate",
        "kRightGripper",
    ],
    cameras=[
        "cam_high",
        "cam_left_wrist",
        "cam_right_wrist",
    ],
    camera_to_image_key={"color_0": "cam_high", "color_1": "cam_left_wrist", "color_2": "cam_right_wrist"},
    json_state_data_name=["left_arm", "right_arm"],
    json_action_data_name=["left_arm", "right_arm"],
)


Z1_SINGLE_CONFIG = RobotConfig(
    motors=[
        "kWaist",
        "kShoulder",
        "kElbow",
        "kForearmRoll",
        "kWristAngle",
        "kWristRotate",
        "kGripper",
    ],
    cameras=[
        "cam_high",
        "cam_wrist",
    ],
    camera_to_image_key={"color_0": "cam_high", "color_1": "cam_wrist"},
    json_state_data_name=["left_arm", "right_arm"],
    json_action_data_name=["left_arm", "right_arm"],
)


G1_DEX1_CONFIG = RobotConfig(
    motors=[
        "kLeftShoulderPitch",
        "kLeftShoulderRoll",
        "kLeftShoulderYaw",
        "kLeftElbow",
        "kLeftWristRoll",
        "kLeftWristPitch",
        "kLeftWristYaw",
        "kRightShoulderPitch",
        "kRightShoulderRoll",
        "kRightShoulderYaw",
        "kRightElbow",
        "kRightWristRoll",
        "kRightWristPitch",
        "kRightWristYaw",
        "kLeftGripper",
        "kRightGripper",
    ],
    cameras=[
        "cam_left_high",
        "cam_right_high",
        "cam_left_wrist",
        "cam_right_wrist",
    ],
    camera_to_image_key={
        "color_0": "cam_left_high",
        "color_1": "cam_right_high",
        "color_2": "cam_left_wrist",
        "color_3": "cam_right_wrist",
    },
    json_state_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
    json_action_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
)


G1_DEX1_CONFIG_SIM = RobotConfig(
    motors=[
        "kLeftShoulderPitch",
        "kLeftShoulderRoll",
        "kLeftShoulderYaw",
        "kLeftElbow",
        "kLeftWristRoll",
        "kLeftWristPitch",
        "kLeftWristYaw",
        "kRightShoulderPitch",
        "kRightShoulderRoll",
        "kRightShoulderYaw",
        "kRightElbow",
        "kRightWristRoll",
        "kRightWristPitch",
        "kRightWristYaw",
        "kLeftGripper",
        "kRightGripper",
    ],
    cameras=[
        "cam_left_high",
        "cam_left_wrist",
        "cam_right_wrist",
    ],
    camera_to_image_key={
        "color_0": "cam_left_high",
        "color_1": "cam_left_wrist",
        "color_2": "cam_right_wrist",
    },
    json_state_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
    json_action_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
)


G1_DEX3_CONFIG = RobotConfig(
    motors=[
        "kLeftShoulderPitch",
        "kLeftShoulderRoll",
        "kLeftShoulderYaw",
        "kLeftElbow",
        "kLeftWristRoll",
        "kLeftWristPitch",
        "kLeftWristYaw",
        "kRightShoulderPitch",
        "kRightShoulderRoll",
        "kRightShoulderYaw",
        "kRightElbow",
        "kRightWristRoll",
        "kRightWristPitch",
        "kRightWristYaw",
        "kLeftHandThumb0",
        "kLeftHandThumb1",
        "kLeftHandThumb2",
        "kLeftHandMiddle0",
        "kLeftHandMiddle1",
        "kLeftHandIndex0",
        "kLeftHandIndex1",
        "kRightHandThumb0",
        "kRightHandThumb1",
        "kRightHandThumb2",
        "kRightHandIndex0",
        "kRightHandIndex1",
        "kRightHandMiddle0",
        "kRightHandMiddle1",
    ],
    cameras=[
        "cam_left_high",
        "cam_right_high",
        "cam_left_wrist",
        "cam_right_wrist",
    ],
    camera_to_image_key={
        "color_0": "cam_left_high",
        "color_1": "cam_right_high",
        "color_2": "cam_left_wrist",
        "color_3": "cam_right_wrist",
    },
    json_state_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
    json_action_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
)


G1_BRAINCO_CONFIG = RobotConfig(
    motors=[
        "kLeftShoulderPitch",
        "kLeftShoulderRoll",
        "kLeftShoulderYaw",
        "kLeftElbow",
        "kLeftWristRoll",
        "kLeftWristPitch",
        "kLeftWristYaw",
        "kRightShoulderPitch",
        "kRightShoulderRoll",
        "kRightShoulderYaw",
        "kRightElbow",
        "kRightWristRoll",
        "kRightWristPitch",
        "kRightWristYaw",
        "kLeftHandThumb",
        "kLeftHandThumbAux",
        "kLeftHandIndex",
        "kLeftHandMiddle",
        "kLeftHandRing",
        "kLeftHandPinky",
        "kRightHandThumb",
        "kRightHandThumbAux",
        "kRightHandIndex",
        "kRightHandMiddle",
        "kRightHandRing",
        "kRightHandPinky",
    ],
    cameras=[
        "cam_left_high",
        "cam_right_high",
        "cam_left_wrist",
        "cam_right_wrist",
    ],
    camera_to_image_key={
        "color_0": "cam_left_high",
        "color_1": "cam_right_high",
        "color_2": "cam_left_wrist",
        "color_3": "cam_right_wrist",
    },
    json_state_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
    json_action_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
)


G1_INSPIRE_CONFIG = RobotConfig(
    motors=[
        "kLeftShoulderPitch",
        "kLeftShoulderRoll",
        "kLeftShoulderYaw",
        "kLeftElbow",
        "kLeftWristRoll",
        "kLeftWristPitch",
        "kLeftWristYaw",
        "kRightShoulderPitch",
        "kRightShoulderRoll",
        "kRightShoulderYaw",
        "kRightElbow",
        "kRightWristRoll",
        "kRightWristPitch",
        "kRightWristYaw",
        "kLeftHandPinky",
        "kLeftHandRing",
        "kLeftHandMiddle",
        "kLeftHandIndex",
        "kLeftHandThumbBend",
        "kLeftHandThumbRotation",
        "kRightHandPinky",
        "kRightHandRing",
        "kRightHandMiddle",
        "kRightHandIndex",
        "kRightHandThumbBend",
        "kRightHandThumbRotation",
    ],
    cameras=[
        "cam_left_high",
        "cam_right_high",
        "cam_left_wrist",
        "cam_right_wrist",
    ],
    camera_to_image_key={
        "color_0": "cam_left_high",
        "color_1": "cam_right_high",
        "color_2": "cam_left_wrist",
        "color_3": "cam_right_wrist",
    },
    json_state_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
    json_action_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
)


# G1 + Dex3配置：仅单个头部相机
# 相机布局：1个头部中央相机（共1个相机）
G1_DEX3_ONLY_HIGH_CONFIG = RobotConfig(
    motors=[
        "kLeftShoulderPitch",      # 左肩俯仰
        "kLeftShoulderRoll",       # 左肩侧摆
        "kLeftShoulderYaw",        # 左肩旋转
        "kLeftElbow",              # 左肘
        "kLeftWristRoll",          # 左腕翻滚
        "kLeftWristPitch",         # 左腕俯仰
        "kLeftWristYaw",           # 左腕旋转

        "kRightShoulderPitch",     # 右肩俯仰
        "kRightShoulderRoll",      # 右肩侧摆
        "kRightShoulderYaw",       # 右肩旋转
        "kRightElbow",             # 右肘
        "kRightWristRoll",         # 右腕翻滚
        "kRightWristPitch",        # 右腕俯仰
        "kRightWristYaw",          # 右腕旋转

        "kLeftHandThumb0",         # 左手拇指关节0
        "kLeftHandThumb1",         # 左手拇指关节1
        "kLeftHandThumb2",         # 左手拇指关节2
        "kLeftHandMiddle0",        # 左手中指关节0
        "kLeftHandMiddle1",        # 左手中指关节1
        "kLeftHandIndex0",         # 左手食指关节0
        "kLeftHandIndex1",         # 左手食指关节1
        
        "kRightHandThumb0",        # 右手拇指关节0
        "kRightHandThumb1",        # 右手拇指关节1
        "kRightHandThumb2",        # 右手拇指关节2
        "kRightHandIndex0",        # 右手食指关节0
        "kRightHandIndex1",        # 右手食指关节1
        "kRightHandMiddle0",       # 右手中指关节0
        "kRightHandMiddle1",       # 右手中指关节1
    ],
    cameras=[
        "cam_high",           # 头部中央相机
    ],
    camera_to_image_key={
        "color_0": "cam_high",           # 头部中央相机
    },
    json_state_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
    json_action_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
)


# G1 + Dex3配置：单个头部相机 + 双腕部相机
# 相机布局：1个头部中央相机 + 左右各1个腕部相机（共3个相机）
G1_DEX3_THREE_CONFIG = RobotConfig(
    motors=[
        "kLeftShoulderPitch",      # 左肩俯仰
        "kLeftShoulderRoll",       # 左肩侧摆
        "kLeftShoulderYaw",        # 左肩旋转
        "kLeftElbow",              # 左肘
        "kLeftWristRoll",          # 左腕翻滚
        "kLeftWristPitch",         # 左腕俯仰
        "kLeftWristYaw",           # 左腕旋转
        "kRightShoulderPitch",     # 右肩俯仰
        "kRightShoulderRoll",      # 右肩侧摆
        "kRightShoulderYaw",       # 右肩旋转
        "kRightElbow",             # 右肘
        "kRightWristRoll",         # 右腕翻滚
        "kRightWristPitch",        # 右腕俯仰
        "kRightWristYaw",          # 右腕旋转
        "kLeftHandThumb0",         # 左手拇指关节0
        "kLeftHandThumb1",         # 左手拇指关节1
        "kLeftHandThumb2",         # 左手拇指关节2
        "kLeftHandMiddle0",        # 左手中指关节0
        "kLeftHandMiddle1",        # 左手中指关节1
        "kLeftHandIndex0",         # 左手食指关节0
        "kLeftHandIndex1",         # 左手食指关节1
        "kRightHandThumb0",        # 右手拇指关节0
        "kRightHandThumb1",        # 右手拇指关节1
        "kRightHandThumb2",        # 右手拇指关节2
        "kRightHandIndex0",        # 右手食指关节0
        "kRightHandIndex1",        # 右手食指关节1
        "kRightHandMiddle0",       # 右手中指关节0
        "kRightHandMiddle1",       # 右手中指关节1
    ],
    cameras=[
        "cam_high",           # 头部中央相机
        "cam_left_wrist",     # 左腕相机
        "cam_right_wrist",    # 右腕相机
    ],
    camera_to_image_key={
        "color_0": "cam_high",           # 头部中央相机
        "color_1": "cam_left_wrist",     # 左腕相机
        "color_2": "cam_right_wrist",    # 右腕相机
    },
    json_state_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
    json_action_data_name=["left_arm", "right_arm", "left_ee", "right_ee"],
)



ROBOT_CONFIGS = {
    "Unitree_Z1_Single": Z1_SINGLE_CONFIG,
    "Unitree_Z1_Dual": Z1_CONFIG,
    "Unitree_G1_Dex1": G1_DEX1_CONFIG,
    "Unitree_G1_Dex1_Sim": G1_DEX1_CONFIG_SIM,
    "Unitree_G1_Dex3": G1_DEX3_CONFIG,  # G1 + Dex3 + 双头部相机 + 双腕部相机（4相机）
    "Unitree_G1_Dex3_ThreeCam": G1_DEX3_THREE_CONFIG,  # G1 + Dex3 + 单头部相机 + 双腕部相机（3相机）
    "Unitree_G1_Dex3_OnlyCam": G1_DEX3_ONLY_HIGH_CONFIG,  # G1 + Dex3 + 仅头部相机（1相机）
    "Unitree_G1_Brainco": G1_BRAINCO_CONFIG,
    "Unitree_G1_Inspire": G1_INSPIRE_CONFIG,
}
