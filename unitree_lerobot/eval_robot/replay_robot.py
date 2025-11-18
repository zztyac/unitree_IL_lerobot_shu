"""
机器人数据集回放脚本
参考代码:
    - lerobot/lerobot/scripts/eval.py
    - lerobot/lerobot/scripts/econtrol_robot.py
    - lerobot/robot_devices/control_utils.py

使用示例:
    python unitree_lerobot/eval_robot/replay_robot.py \
        --repo_id=unitreerobotics/G1_Dex3_ToastedBread_Dataset \
        --root="" \
        --episodes=0 \
        --num-loops=3 \
        --frequency=15 \
        --arm="G1_29" \
        --ee="dex3" \
        --visualization=false \
        --motion=true
"""

import time
import numpy as np

# 多进程共享内存数组类型，用于末端执行器控制
from multiprocessing.sharedctypes import SynchronizedArray
from lerobot.configs import parser
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from unitree_lerobot.eval_robot.make_robot import (
    setup_image_client,        # 设置图像客户端（连接图像服务器）
    setup_robot_interface,     # 设置机器人接口（手臂控制器、IK求解器等）
    process_images_and_observations,  # 处理图像和观测数据
)

from unitree_lerobot.eval_robot.utils.utils import cleanup_resources, EvalRealConfig
from unitree_lerobot.eval_robot.utils.rerun_visualizer import RerunLogger, visualization_data
from unitree_lerobot.eval_robot.utils.utils import to_list, to_scalar

import logging_mp

logging_mp.basic_config(level=logging_mp.INFO)
logger_mp = logging_mp.get_logger(__name__)


@parser.wrap()  
def replay_main(cfg: EvalRealConfig):
    logger_mp.info(f"Arguments: {cfg}")
    if cfg.visualization:
        rerun_logger = RerunLogger()

    # ===== 步骤1: 初始化硬件接口 =====
    image_info = setup_image_client(cfg)
    # 设置机器人接口（包括手臂控制器、IK求解器、末端执行器共享内存等）
    robot_interface = setup_robot_interface(cfg)

    # ===== 步骤2: 解包接口对象以便后续使用 =====
    # 从robot_interface字典中提取关键组件
    arm_ctrl, arm_ik, ee_shared_mem, arm_dof, ee_dof = (
        robot_interface[key] for key in ["arm_ctrl", "arm_ik", "ee_shared_mem", "arm_dof", "ee_dof"]
    )
    # arm_ctrl: 手臂控制器对象（用于发送关节指令）
    # arm_ik: 逆运动学求解器（用于计算关节力矩tau）
    # ee_shared_mem: 末端执行器共享内存（用于多进程通信）
    # arm_dof: 手臂自由度数量（如G1_29为14：双臂各7个关节）
    # ee_dof: 末端执行器自由度数量（如Dex3为6：3指×2关节）
    
    # 从image_info字典中提取图像相关信息
    tv_img_array, wrist_img_array, tv_img_shape, wrist_img_shape, is_binocular, has_wrist_cam = (
        image_info[key]
        for key in [
            "tv_img_array",      # 头部相机图像数组（共享内存）
            "wrist_img_array",   # 腕部相机图像数组（共享内存）
            "tv_img_shape",      # 头部相机图像尺寸
            "wrist_img_shape",   # 腕部相机图像尺寸
            "is_binocular",      # 是否为双目相机
            "has_wrist_cam",     # 是否有腕部相机
        ]
    )

    logger_mp.info(f"Starting evaluation loop at {cfg.frequency} Hz.")

    # ===== 步骤3: 加载数据集 =====
    # 从HuggingFace Hub或本地加载LeRobot数据集，只加载指定的episode
    dataset = LeRobotDataset(repo_id=cfg.repo_id, root=cfg.root, episodes=[cfg.episodes])

    # 提取动作列（action）用于回放
    actions = dataset.hf_dataset.select_columns("action")

    # ===== 步骤4: 获取初始姿态 =====
    from_idx = dataset.episode_data_index["from"][0].item()
    step = dataset[from_idx]
    init_left_arm_pose = step["observation.state"][:14].cpu().numpy()

    # ===== 步骤5: 等待用户确认开始 =====
    if cfg.num_loops < 1:
        raise ValueError(f"num_loops must be >= 1, got {cfg.num_loops}")

    user_input = input("Please enter the start signal (enter 's' to start the subsequent program):")
    if user_input.lower() == "s":
        for loop_idx in range(cfg.num_loops):
            logger_mp.info(f"Initializing robot to starting pose (loop {loop_idx + 1}/{cfg.num_loops})...")
            tau = arm_ik.solve_tau(init_left_arm_pose)
            arm_ctrl.ctrl_dual_arm(init_left_arm_pose, tau)
            time.sleep(1)

            logger_mp.info(f"Starting replay loop {loop_idx + 1}/{cfg.num_loops}")
            # ===== 步骤6: 主回放循环 =====
            for idx in range(dataset.num_frames):
                loop_start_time = time.perf_counter()

                # 初始化末端执行器状态为空数组
                left_ee_state = right_ee_state = np.array([])
                # 获取当前帧的动作数据并转换为numpy数组
                action_np = actions[idx]["action"].numpy()

                # --- 执行手臂动作 ---
                # 提取手臂动作（前arm_dof维）
                arm_action = action_np[:arm_dof]
                # 计算关节力矩
                tau = arm_ik.solve_tau(arm_action)
                # 通过DDS发送控制指令到机器人
                arm_ctrl.ctrl_dual_arm(arm_action, tau)
                logger_mp.info(f"arm_action {arm_action}, tau {tau}")

                # --- 执行末端执行器动作（如果配置了末端执行器）---
                if cfg.ee:
                    # 计算末端执行器动作的起始索引（手臂动作之后）
                    ee_action_start_idx = arm_dof
                    # 提取左手末端执行器动作（接下来的ee_dof维）
                    left_ee_action = action_np[ee_action_start_idx : ee_action_start_idx + ee_dof]
                    # 提取右手末端执行器动作（再接下来的ee_dof维）
                    right_ee_action = action_np[ee_action_start_idx + ee_dof : ee_action_start_idx + 2 * ee_dof]
                    logger_mp.info(f"EE Action: left {left_ee_action}, right {right_ee_action}")

                    # 从共享内存读取末端执行器当前状态（用于可视化）
                    # 使用锁保证多进程安全
                    with ee_shared_mem["lock"]:
                        full_state = np.array(ee_shared_mem["state"][:])
                        left_ee_state = full_state[:ee_dof]
                        right_ee_state = full_state[ee_dof:]

                    # 将末端执行器动作写入共享内存
                    if isinstance(ee_shared_mem["left"], SynchronizedArray):
                        # 多维末端执行器（如Dex3）使用数组
                        ee_shared_mem["left"][:] = to_list(left_ee_action)
                        ee_shared_mem["right"][:] = to_list(right_ee_action)
                    elif hasattr(ee_shared_mem["left"], "value") and hasattr(ee_shared_mem["right"], "value"):
                        # 单维末端执行器（如Dex1夹爪）使用标量值
                        ee_shared_mem["left"].value = to_scalar(left_ee_action)
                        ee_shared_mem["right"].value = to_scalar(right_ee_action)

                if cfg.visualization:
                    observation, current_arm_q = process_images_and_observations(
                        tv_img_array,
                        wrist_img_array,
                        tv_img_shape,
                        wrist_img_shape,
                        is_binocular,
                        has_wrist_cam,
                        arm_ctrl,
                    )
                    state = np.concatenate((current_arm_q, left_ee_state, right_ee_state))
                    visualization_data(idx, observation, state, action_np, rerun_logger)

                # --- 频率控制 ---
                elapsed_time = time.perf_counter() - loop_start_time
                sleep_time = max(0, (1.0 / cfg.frequency) - elapsed_time)
                time.sleep(sleep_time)
    else:
        logger_mp.info("Start signal not received. Aborting replay.")

    # ===== 步骤7: 清理资源 =====
    cleanup_resources(image_info)


if __name__ == "__main__":
    replay_main()
