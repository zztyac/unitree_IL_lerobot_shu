"""
机器人接口设置模块

功能说明:
    这个模块提供了机器人评估和控制所需的核心接口设置功能，包括：
    - 图像采集客户端的初始化（头部相机和腕部相机）
    - 机器人手臂控制器和逆运动学求解器的配置
    - 末端执行器（灵巧手）的控制接口设置
    - 图像数据处理和观察值生成
    - 仿真环境支持（可选）

主要函数:
    - setup_image_client: 配置并启动图像采集客户端
    - setup_robot_interface: 初始化机器人控制接口（手臂+末端执行器）
    - process_images_and_observations: 处理相机图像并生成策略所需的观察数据
    - publish_reset_category: 发布仿真场景重置信号
"""

from multiprocessing import shared_memory, Value, Array, Lock
from typing import Any
import numpy as np
import argparse
import threading
import torch
from unitree_lerobot.eval_robot.image_server.image_client import ImageClient
from unitree_lerobot.eval_robot.robot_control.robot_arm import (
    G1_29_ArmController,
    G1_23_ArmController,
)
from unitree_lerobot.eval_robot.robot_control.robot_arm_ik import G1_29_ArmIK, G1_23_ArmIK
from unitree_lerobot.eval_robot.robot_control.robot_hand_unitree import (
    Dex3_1_Controller,
    Dex1_1_Gripper_Controller,
)

from unitree_lerobot.eval_robot.utils.episode_writer import EpisodeWriter

from unitree_lerobot.eval_robot.robot_control.robot_hand_inspire import Inspire_Controller
from unitree_lerobot.eval_robot.robot_control.robot_hand_brainco import Brainco_Controller


from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

import logging_mp

# 配置多进程日志记录
logging_mp.basic_config(level=logging_mp.INFO)
logger_mp = logging_mp.get_logger(__name__)

# 机器人手臂配置字典
# 包含不同型号G1机器人的控制器、逆运动学求解器和自由度信息
ARM_CONFIG = {
    "G1_29": {"controller": G1_29_ArmController, "ik_solver": G1_29_ArmIK, "dof": 14},  # G1-29型号（29自由度身体）
    "G1_23": {"controller": G1_23_ArmController, "ik_solver": G1_23_ArmIK, "dof": 14},  # G1-23型号（23自由度身体）
    # 可在此添加其他手臂配置
}

# 末端执行器配置字典
# 包含不同类型灵巧手/夹爪的控制器、自由度和共享内存配置
EE_CONFIG: dict[str, dict[str, Any]] = {
    "dex3": {
        "controller": Dex3_1_Controller,  # Unitree Dex3灵巧手控制器
        "dof": 7,  # 单手自由度（每只手7个关节）
        "shared_mem_type": "Array",  # 使用数组类型的共享内存
        "shared_mem_size": 7,  # 共享内存数组大小
        # "out_len": 14,  # 输出长度（左右手共14个关节）
    },
    "dex1": {
        "controller": Dex1_1_Gripper_Controller,  # Unitree Dex1夹爪控制器
        "dof": 1,  # 单手自由度（每只手1个关节）
        "shared_mem_type": "Value",  # 使用单值类型的共享内存
        # "out_len": 2,  # 输出长度（左右手共2个关节）
    },
    "inspire1": {
        "controller": Inspire_Controller,  # Inspire灵巧手控制器
        "dof": 6,  # 单手自由度（每只手6个关节）
        "shared_mem_type": "Array",
        "shared_mem_size": 6,
        # "out_len": 12,  # 输出长度（左右手共12个关节）
    },
    "brainco": {
        "controller": Brainco_Controller,  # BrainCo灵巧手控制器
        "dof": 6,  # 单手自由度（每只手6个关节）
        "shared_mem_type": "Array",
        "shared_mem_size": 6,
        # "out_len": 12,  # 输出长度（左右手共12个关节）
    },
}


def setup_image_client(args: argparse.Namespace) -> dict[str, Any]:
    """
    初始化并启动图像采集客户端和共享内存
    
    参数:
        args: 包含配置参数的命名空间对象
    
    返回:
        包含图像数组、形状、相机配置等信息的字典
    
    说明:
        - 根据是否为仿真模式配置不同的相机参数
        - 创建共享内存用于高效的图像数据传输
        - 启动后台线程持续接收图像数据
    """
    # 图像客户端配置：需要与机器人端的image_server.py配置保持一致
    if getattr(args, "sim", False):
        # 仿真模式配置
        img_config = {
            "fps": 30,
            "head_camera_type": "opencv",
            "head_camera_image_shape": [480, 640],  # 头部相机分辨率（仿真）
            "head_camera_id_numbers": [0],
            "wrist_camera_type": "opencv",
            "wrist_camera_image_shape": [480, 640],  # 腕部相机分辨率
            "wrist_camera_id_numbers": [2, 4],
        }
    else:
        # 真实机器人模式配置
        img_config = {
            "fps": 30,
            "head_camera_type": "opencv",
            "head_camera_image_shape": [480, 1280],  # 头部相机分辨率（真实机器人，双目拼接）
            "head_camera_id_numbers": [0],
            "wrist_camera_type": "opencv",
            "wrist_camera_image_shape": [480, 640],  # 腕部相机分辨率
            "wrist_camera_id_numbers": [2, 4],
        }

    # 判断是否为双目相机：宽高比超过阈值或有多个相机ID
    ASPECT_RATIO_THRESHOLD = 2.0  # 宽高比阈值，超过此值视为双目拼接图像
    if len(img_config["head_camera_id_numbers"]) > 1 or (
        img_config["head_camera_image_shape"][1] / img_config["head_camera_image_shape"][0] > ASPECT_RATIO_THRESHOLD
    ):
        BINOCULAR = True
    else:
        BINOCULAR = False
    
    # 判断是否有腕部相机
    if "wrist_camera_type" in img_config:
        WRIST = True
    else:
        WRIST = False

    # 确定头部相机图像的最终形状
    if BINOCULAR and not (
        img_config["head_camera_image_shape"][1] / img_config["head_camera_image_shape"][0] > ASPECT_RATIO_THRESHOLD
    ):
        # 双目相机分开拼接的情况
        tv_img_shape = (img_config["head_camera_image_shape"][0], img_config["head_camera_image_shape"][1] * 2, 3)
    else:
        # 单目相机或已拼接好的双目图像
        tv_img_shape = (img_config["head_camera_image_shape"][0], img_config["head_camera_image_shape"][1], 3)

    # 创建头部相机的共享内存
    tv_img_shm = shared_memory.SharedMemory(create=True, size=np.prod(tv_img_shape) * np.uint8().itemsize)
    tv_img_array = np.ndarray(tv_img_shape, dtype=np.uint8, buffer=tv_img_shm.buf)

    # 根据配置创建腕部相机共享内存和图像客户端
    if WRIST and getattr(args, "sim", False):
        # 仿真模式 + 腕部相机：左右腕相机拼接
        wrist_img_shape = (img_config["wrist_camera_image_shape"][0], img_config["wrist_camera_image_shape"][1] * 2, 3)
        wrist_img_shm = shared_memory.SharedMemory(create=True, size=np.prod(wrist_img_shape) * np.uint8().itemsize)
        wrist_img_array = np.ndarray(wrist_img_shape, dtype=np.uint8, buffer=wrist_img_shm.buf)
        img_client = ImageClient(
            tv_img_shape=tv_img_shape,
            tv_img_shm_name=tv_img_shm.name,
            wrist_img_shape=wrist_img_shape,
            wrist_img_shm_name=wrist_img_shm.name,
            server_address="127.0.0.1",  # 仿真服务器地址
        )
    elif WRIST and not getattr(args, "sim", False):
        # 真实机器人 + 腕部相机：左右腕相机拼接
        wrist_img_shape = (img_config["wrist_camera_image_shape"][0], img_config["wrist_camera_image_shape"][1] * 2, 3)
        wrist_img_shm = shared_memory.SharedMemory(create=True, size=np.prod(wrist_img_shape) * np.uint8().itemsize)
        wrist_img_array = np.ndarray(wrist_img_shape, dtype=np.uint8, buffer=wrist_img_shm.buf)
        img_client = ImageClient(
            tv_img_shape=tv_img_shape,
            tv_img_shm_name=tv_img_shm.name,
            wrist_img_shape=wrist_img_shape,
            wrist_img_shm_name=wrist_img_shm.name,
        )
    else:
        # 仅头部相机，无腕部相机
        img_client = ImageClient(tv_img_shape=tv_img_shape, tv_img_shm_name=tv_img_shm.name)

    has_wrist_cam = "wrist_camera_type" in img_config

    # 启动后台线程持续接收图像数据
    image_receive_thread = threading.Thread(target=img_client.receive_process, daemon=True)
    image_receive_thread.daemon = True
    image_receive_thread.start()

    # 返回图像相关的所有资源和配置信息
    return {
        "tv_img_array": tv_img_array,  # 头部相机图像数组
        "wrist_img_array": wrist_img_array,  # 腕部相机图像数组
        "tv_img_shape": tv_img_shape,  # 头部相机图像形状
        "wrist_img_shape": wrist_img_shape,  # 腕部相机图像形状
        "is_binocular": BINOCULAR,  # 是否为双目相机
        "has_wrist_cam": has_wrist_cam,  # 是否有腕部相机
        "shm_resources": [tv_img_shm, wrist_img_shm],  # 共享内存资源列表（用于清理）
    }


def _resolve_out_len(spec: dict[str, Any]) -> int:
    """解析输出长度，默认为自由度的2倍（左右手）"""
    return int(spec.get("out_len", 2 * int(spec["dof"])))


def setup_robot_interface(args: argparse.Namespace) -> dict[str, Any]:
    """
    根据配置初始化机器人控制器和逆运动学求解器
    
    参数:
        args: 包含机器人配置参数的命名空间对象
              - args.arm: 手臂类型（如"G1_29", "G1_23"）
              - args.motion: 运动模式
              - args.ee: 末端执行器类型（可选）
              - args.sim: 是否为仿真模式
    
    返回:
        包含机器人控制接口的字典
    """
    # ---------- 手臂控制器初始化 ----------
    arm_spec = ARM_CONFIG[args.arm]
    arm_ik = arm_spec["ik_solver"]()  # 实例化逆运动学求解器
    is_sim = getattr(args, "sim", False)
    arm_ctrl = arm_spec["controller"](motion_mode=args.motion, simulation_mode=is_sim)  # 实例化手臂控制器

    # ---------- 末端执行器初始化（可选） ----------
    ee_ctrl, ee_shared_mem, ee_dof = None, {}, 0

    if ee_key := getattr(args, "ee", "").lower():
        if ee_key not in EE_CONFIG:
            raise ValueError(f"Unknown end-effector '{args.ee}'. Available: {list(EE_CONFIG.keys())}")

        spec = EE_CONFIG[ee_key]
        mem_type, out_len, ee_dof = spec["shared_mem_type"].lower(), _resolve_out_len(spec), spec["dof"]
        data_lock = Lock()  # 创建锁用于多进程同步

        # 根据共享内存类型创建输入变量（用于接收策略输出的动作）
        left_in, right_in = (
            (Array("d", spec["shared_mem_size"], lock=True), Array("d", spec["shared_mem_size"], lock=True))
            if mem_type == "array"
            else (Value("d", 0.0, lock=True), Value("d", 0.0, lock=True))
        )

        # 创建状态和动作数组（用于与主进程共享数据）
        state_arr, action_arr = Array("d", out_len, lock=False), Array("d", out_len, lock=False)

        # 实例化末端执行器控制器
        ee_ctrl = spec["controller"](left_in, right_in, data_lock, state_arr, action_arr, simulation_mode=is_sim)

        # 组织末端执行器的共享内存接口
        ee_shared_mem = {
            "left": left_in,  # 左手输入
            "right": right_in,  # 右手输入
            "state": state_arr,  # 当前状态
            "action": action_arr,  # 执行的动作
            "lock": data_lock,  # 同步锁
        }

    # ---------- 仿真辅助工具（可选） ----------
    episode_writer = None
    if is_sim:
        # 创建场景重置发布器（用于仿真环境重置）
        reset_pose_publisher = ChannelPublisher("rt/reset_pose/cmd", String_)
        reset_pose_publisher.Init()
        from unitree_lerobot.eval_robot.utils.sim_state_topic import (
            start_sim_state_subscribe,
            start_sim_reward_subscribe,
        )

        # 启动仿真状态和奖励订阅器
        sim_state_subscriber = start_sim_state_subscribe()
        sim_reward_subscriber = start_sim_reward_subscribe()
        
        # 如果需要保存数据，创建Episode写入器
        if getattr(args, "save_data", False) and getattr(args, "task_dir", None):
            episode_writer = EpisodeWriter(args.task_dir, frequency=30, image_size=[640, 480])
        
        # 返回仿真模式的完整接口
        return {
            "arm_ctrl": arm_ctrl,  # 手臂控制器
            "arm_ik": arm_ik,  # 逆运动学求解器
            "ee_ctrl": ee_ctrl,  # 末端执行器控制器
            "ee_shared_mem": ee_shared_mem,  # 末端执行器共享内存
            "arm_dof": int(arm_spec["dof"]),  # 手臂自由度
            "ee_dof": ee_dof,  # 末端执行器自由度
            "sim_state_subscriber": sim_state_subscriber,  # 仿真状态订阅器
            "sim_reward_subscriber": sim_reward_subscriber,  # 仿真奖励订阅器
            "episode_writer": episode_writer,  # Episode数据写入器
            "reset_pose_publisher": reset_pose_publisher,  # 重置姿态发布器
        }
    
    # 返回真实机器人模式的接口
    return {
        "arm_ctrl": arm_ctrl,  # 手臂控制器
        "arm_ik": arm_ik,  # 逆运动学求解器
        "ee_ctrl": ee_ctrl,  # 末端执行器控制器
        "ee_shared_mem": ee_shared_mem,  # 末端执行器共享内存
        "arm_dof": int(arm_spec["dof"]),  # 手臂自由度
        "ee_dof": ee_dof,  # 末端执行器自由度
    }


def process_images_and_observations(
    tv_img_array, wrist_img_array, tv_img_shape, wrist_img_shape, is_binocular, has_wrist_cam, arm_ctrl
):
    """
    处理相机图像并生成策略所需的观察数据
    
    参数:
        tv_img_array: 头部相机图像数组（共享内存）
        wrist_img_array: 腕部相机图像数组（共享内存）
        tv_img_shape: 头部相机图像形状
        wrist_img_shape: 腕部相机图像形状
        is_binocular: 是否为双目头部相机
        has_wrist_cam: 是否有腕部相机
        arm_ctrl: 手臂控制器对象
    
    返回:
        observation: 包含所有相机图像的观察字典
        current_arm_q: 当前手臂关节角度
    """
    # 复制当前图像（避免在处理过程中图像被更新）
    current_tv_image = tv_img_array.copy()
    current_wrist_image = wrist_img_array.copy() if has_wrist_cam else None

    # 分离双目头部相机的左右图像
    left_top_cam = current_tv_image[:, : tv_img_shape[1] // 2] if is_binocular else current_tv_image
    right_top_cam = current_tv_image[:, tv_img_shape[1] // 2 :] if is_binocular else None

    # 分离双腕相机的左右图像
    left_wrist_cam = right_wrist_cam = None
    if has_wrist_cam and current_wrist_image is not None:
        left_wrist_cam = current_wrist_image[:, : wrist_img_shape[1] // 2]
        right_wrist_cam = current_wrist_image[:, wrist_img_shape[1] // 2 :]
    
    # 构建观察字典（策略模型的输入格式）
    observation = {
        "observation.images.cam_left_high": torch.from_numpy(left_top_cam),
        "observation.images.cam_right_high": torch.from_numpy(right_top_cam) if is_binocular else None,
        "observation.images.cam_left_wrist": torch.from_numpy(left_wrist_cam) if has_wrist_cam else None,
        "observation.images.cam_right_wrist": torch.from_numpy(right_wrist_cam) if has_wrist_cam else None,
    }
    
    # 获取当前双臂关节角度
    current_arm_q = arm_ctrl.get_current_dual_arm_q()

    return observation, current_arm_q


def publish_reset_category(category: int, publisher):
    """
    发布仿真场景重置信号
    
    参数:
        category: 场景类别编号（用于指定重置到哪个场景）
        publisher: 重置消息发布器对象
    
    说明:
        在仿真模式下，通过发布重置信号来重置环境到指定场景
    """
    msg = String_(data=str(category))
    publisher.Write(msg)
    logger_mp.info(f"published reset category: {category}")
