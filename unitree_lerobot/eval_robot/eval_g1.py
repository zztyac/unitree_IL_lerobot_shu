"""
G1机器人策略评估脚本

参考代码:
    lerobot/lerobot/scripts/eval.py
    lerobot/lerobot/scripts/econtrol_robot.py
    lerobot/robot_devices/control_utils.py
使用示例:
    python unitree_lerobot/eval_robot/eval_g1.py  \
    --policy.path=unitree_lerobot/lerobot/outputs/train/2025-03-25/22-11-16_diffusion/checkpoints/100000/pretrained_model \
    --repo_id=unitreerobotics/G1_Dex3_ToastedBread_Dataset \
    --root="" \
    --frequency=30 \
    --arm="G1_29" \
    --ee="dex3" \
    --visualization=false
"""

import time
import torch
import logging

import numpy as np
from pprint import pformat
from dataclasses import asdict
from torch import nn
from contextlib import nullcontext

from lerobot.policies.factory import make_policy
from lerobot.utils.utils import (
    get_safe_torch_device,
    init_logging,
)
from lerobot.configs import parser
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from multiprocessing.sharedctypes import SynchronizedArray

from unitree_lerobot.eval_robot.make_robot import (
    setup_image_client,
    setup_robot_interface,
    process_images_and_observations,
)
from unitree_lerobot.eval_robot.utils.utils import (
    cleanup_resources,
    predict_action,
    to_list,
    to_scalar,
    EvalRealConfig,
)
from unitree_lerobot.eval_robot.utils.rerun_visualizer import RerunLogger, visualization_data

import logging_mp

# 配置多进程日志记录
logging_mp.basic_config(level=logging_mp.INFO)
logger_mp = logging_mp.get_logger(__name__)


def eval_policy(
    cfg: EvalRealConfig,
    policy: torch.nn.Module,
    dataset: LeRobotDataset,
):
    """
    在真实机器人上评估策略模型
    
    参数:
        cfg: 评估配置，包含机器人类型、频率、设备等设置
        policy: 已训练的策略神经网络模型
        dataset: LeRobot数据集，用于获取初始姿态和任务信息
    """
    assert isinstance(policy, nn.Module), "Policy must be a PyTorch nn module."

    logger_mp.info(f"Arguments: {cfg}")

    # 如果需要可视化，初始化Rerun日志记录器
    if cfg.visualization:
        rerun_logger = RerunLogger()

    policy.reset()  # 重置策略模型，设置为评估模式

    image_info = None
    try:
        # --- 初始化阶段 ---
        # 设置图像客户端，连接到机器人的相机服务
        image_info = setup_image_client(cfg)
        # 设置机器人接口，包括臂控制、逆运动学和末端执行器
        robot_interface = setup_robot_interface(cfg)

        # 解包机器人接口以便使用
        # arm_ctrl: 双臂控制器
        # arm_ik: 逆运动学求解器
        # ee_shared_mem: 末端执行器共享内存
        # arm_dof: 手臂自由度数量
        # ee_dof: 单个末端执行器自由度数量
        arm_ctrl, arm_ik, ee_shared_mem, arm_dof, ee_dof = (
            robot_interface[key] for key in ["arm_ctrl", "arm_ik", "ee_shared_mem", "arm_dof", "ee_dof"]
        )
        
        # 解包图像信息
        # tv_img_array: 头部相机图像共享内存数组
        # wrist_img_array: 腕部相机图像共享内存数组
        # tv_img_shape: 头部相机图像形状
        # wrist_img_shape: 腕部相机图像形状
        # is_binocular: 是否有双目头部相机
        # has_wrist_cam: 是否有腕部相机
        tv_img_array, wrist_img_array, tv_img_shape, wrist_img_shape, is_binocular, has_wrist_cam = (
            image_info[key]
            for key in [
                "tv_img_array",
                "wrist_img_array",
                "tv_img_shape",
                "wrist_img_shape",
                "is_binocular",
                "has_wrist_cam",
            ]
        )

        # 从数据集的第一步获取初始姿态
        from_idx = dataset.episode_data_index["from"][0].item()
        step = dataset[from_idx]
        init_arm_pose = step["observation.state"][:arm_dof].cpu().numpy()

        # 等待用户确认开始评估
        user_input = input("Enter 's' to initialize the robot and start the evaluation: ")
        idx = 0
        print(f"user_input: {user_input}")
        full_state = None
        if user_input.lower() == "s":
            # 将机器人初始化到数据记录时的初始位置
            logger_mp.info("Initializing robot to starting pose...")
            tau = robot_interface["arm_ik"].solve_tau(init_arm_pose)
            robot_interface["arm_ctrl"].ctrl_dual_arm(init_arm_pose, tau)
            time.sleep(1.0)  # 给机器人移动的时间
            
            # --- 运行主循环 ---
            logger_mp.info(f"Starting evaluation loop at {cfg.frequency} Hz.")
            while True:
                loop_start_time = time.perf_counter()
                
                # 步骤1: 获取观察数据
                observation, current_arm_q = process_images_and_observations(
                    tv_img_array, wrist_img_array, tv_img_shape, wrist_img_shape, is_binocular, has_wrist_cam, arm_ctrl
                )
                # 获取末端执行器状态（如果启用）
                left_ee_state = right_ee_state = np.array([])
                if cfg.ee:
                    with ee_shared_mem["lock"]:
                        full_state = np.array(ee_shared_mem["state"][:])
                        left_ee_state = full_state[:ee_dof]  # 左手末端执行器状态
                        right_ee_state = full_state[ee_dof:]  # 右手末端执行器状态
                
                # 将手臂和末端执行器状态拼接成完整的状态向量
                state_tensor = torch.from_numpy(
                    np.concatenate((current_arm_q, left_ee_state, right_ee_state), axis=0)
                ).float()
                observation["observation.state"] = state_tensor
                
                # 步骤2: 使用策略预测动作
                action = predict_action(
                    observation,
                    policy,
                    get_safe_torch_device(policy.config.device),
                    policy.config.use_amp,
                    step["task"],
                    use_dataset=cfg.use_dataset,
                )
                action_np = action.cpu().numpy()
                
                # 步骤3: 执行动作
                # 3.1 执行手臂动作
                arm_action = action_np[:arm_dof]
                tau = arm_ik.solve_tau(arm_action)  # 求解关节力矩
                arm_ctrl.ctrl_dual_arm(arm_action, tau)  # 控制双臂

                # 3.2 执行末端执行器动作（如果启用）
                if cfg.ee:
                    ee_action_start_idx = arm_dof
                    left_ee_action = action_np[ee_action_start_idx : ee_action_start_idx + ee_dof]
                    right_ee_action = action_np[ee_action_start_idx + ee_dof : ee_action_start_idx + 2 * ee_dof]
                    # logger_mp.info(f"EE Action: left {left_ee_action}, right {right_ee_action}")

                    # 通过共享内存发送末端执行器动作
                    if isinstance(ee_shared_mem["left"], SynchronizedArray):
                        ee_shared_mem["left"][:] = to_list(left_ee_action)
                        ee_shared_mem["right"][:] = to_list(right_ee_action)
                    elif hasattr(ee_shared_mem["left"], "value") and hasattr(ee_shared_mem["right"], "value"):
                        ee_shared_mem["left"].value = to_scalar(left_ee_action)
                        ee_shared_mem["right"].value = to_scalar(right_ee_action)

                # 可视化（如果启用）
                if cfg.visualization:
                    visualization_data(idx, observation, state_tensor.numpy(), action_np, rerun_logger)
                idx += 1
                
                # 维持控制频率
                time.sleep(max(0, (1.0 / cfg.frequency) - (time.perf_counter() - loop_start_time)))
    except Exception as e:
        logger_mp.info(f"An error occurred: {e}")
    finally:
        # 清理资源，关闭图像客户端连接
        if image_info:
            cleanup_resources(image_info)


@parser.wrap()
def eval_main(cfg: EvalRealConfig):
    """
    主评估函数入口
    
    参数:
        cfg: 评估配置参数，通过命令行或配置文件传入
    """
    logging.info(pformat(asdict(cfg)))
    device = get_safe_torch_device(cfg.policy.device, log=True)

    # 优化CUDA性能
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    logging.info("Making policy.")

    # 加载数据集，用于获取元数据和初始姿态
    dataset = LeRobotDataset(repo_id=cfg.repo_id)

    # 根据配置和数据集元数据创建策略模型
    policy = make_policy(cfg=cfg.policy, ds_meta=dataset.meta)
    policy.eval()  # 设置为评估模式

    # 在推理时禁用梯度计算，可选混合精度推理
    with torch.no_grad(), torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext():
        eval_policy(cfg=cfg, policy=policy, dataset=dataset)

    logging.info("End of eval")


if __name__ == "__main__":
    init_logging()
    eval_main()
