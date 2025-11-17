"""
将JSON格式的机器人数据集转换为HDF5格式的脚本
"""

import os
import tyro
import json
import h5py
import cv2
import tqdm
import glob
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from collections import defaultdict
from unitree_lerobot.utils.constants import ROBOT_CONFIGS


class JsonDataset:
    def __init__(self, data_dirs: Path, robot_type: str) -> None:
        assert data_dirs is not None, "数据目录不能为空"
        assert robot_type is not None, "机器人类型不能为空"
        self.data_dirs = data_dirs
        self.json_file = "data.json"  

        # 初始化路径和缓存
        self._init_paths()  # 扫描并收集所有episode路径
        self._init_cache()  # 预加载所有JSON数据到内存
        
        # 从机器人配置中获取数据字段名称映射
        self.json_state_data_name = ROBOT_CONFIGS[robot_type].json_state_data_name  # 状态数据字段名（如['left_arm', 'right_arm']）
        self.json_action_data_name = ROBOT_CONFIGS[robot_type].json_action_data_name  # 动作数据字段名
        self.camera_to_image_key = ROBOT_CONFIGS[robot_type].camera_to_image_key  # 相机名称到图像键的映射（如{'color_0': 'wrist_left'}）

    def _init_paths(self) -> None:
        """
        初始化episode和task路径
        
        功能:
            扫描数据目录，收集所有任务目录和episode目录的路径
            目录结构示例:
                data_dirs/
                    task1/
                        episode_000000/
                        episode_000001/
                    task2/
                        episode_000000/
        """
        self.episode_paths = []  
        self.task_paths = []  
        for task_path in glob.glob(os.path.join(self.data_dirs, "*")):
            if os.path.isdir(task_path):
                episode_paths = glob.glob(os.path.join(task_path, "*"))
                if episode_paths:
                    self.task_paths.append(task_path)
                    self.episode_paths.extend(episode_paths)

        self.episode_paths = sorted(self.episode_paths)
        self.episode_ids = list(range(len(self.episode_paths)))  

    def __len__(self) -> int:
        return len(self.episode_paths)

    def _init_cache(self) -> List:
        self.episodes_data_cached = []
        
        # 遍历所有episode路径，加载JSON数据
        for episode_path in tqdm.tqdm(self.episode_paths, desc="Loading Cache Json"):
            json_path = os.path.join(episode_path, self.json_file)
            with open(json_path, "r", encoding="utf-8") as jsonf:
                self.episodes_data_cached.append(json.load(jsonf))

        print(f"==> 已缓存 {len(self.episodes_data_cached)} 个episode")

        return self.episodes_data_cached

    def _extract_data(self, episode_data: Dict, key: str, parts: List[str]) -> np.ndarray:
        """
        从episode字典中提取指定部分的数据

        参数:
            episode_data: 包含episode数据的字典
            key: 要提取的数据键名（'states' 或 'actions'）
            parts: 要包含的部件列表（如 ['body', 'left_arm', 'right_arm', 'left_ee', 'right_ee']）
                   对于全身配置：body(15维) + left_arm(7维) + right_arm(7维) + left_ee(7维) + right_ee(7维) = 43维

        返回:
            拼接后的numpy数组，形状为 (episode_length, total_dim)
            例如：
            - 全身机器人：返回 (N, 43) 的数组（body 15维 + left_arm 7维 + right_arm 7维 + left_ee 7维 + right_ee 7维）
        """
        result = []
        # 遍历episode中的每个时间步数据
        for sample_data in episode_data["data"]:
            data_array = np.array([], dtype=np.float32)
            # 遍历指定的部件（如左臂、右臂）
            for part in parts:
                # 检查该部件是否存在且不为None
                if part in sample_data[key] and sample_data[key][part] is not None:
                    # 提取关节位置数据（qpos）
                    qpos = np.array(sample_data[key][part]["qpos"], dtype=np.float32)
                    # 将多个部件的数据拼接在一起
                    data_array = np.concatenate([data_array, qpos])
            result.append(data_array)
        return np.array(result)

    def _parse_images(self, episode_path: str, episode_data) -> dict[str, list[np.ndarray]]:
        images = defaultdict(list)  # 使用defaultdict自动创建空列表

        # 从第一个时间步的数据中获取所有相机键名
        keys = episode_data["data"][0]["colors"].keys()
        # 过滤掉深度图像，只保留彩色图像
        cameras = [key for key in keys if "depth" not in key]

        # 遍历每个相机
        for camera in cameras:
            # 将原始相机键名（如'color_0'）映射为有意义的名称（如'wrist_left'）
            image_key = self.camera_to_image_key.get(camera)

            # 遍历episode中的每个时间步
            for sample_data in episode_data["data"]:
                # 构建图像文件的完整路径
                image_path = os.path.join(episode_path, sample_data["colors"].get(camera))
                if not os.path.exists(image_path):
                    raise FileNotFoundError(f"图像路径不存在: {image_path}")

                # 使用OpenCV读取图像（BGR格式）
                image = cv2.imread(image_path)
                if image is None:
                    raise RuntimeError(f"读取图像失败: {image_path}")

                # 将BGR格式转换为RGB格式（LeRobot标准格式）
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                images[image_key].append(image_rgb)

        return images

    def get_item(
        self,
        index: Optional[int] = None,
    ) -> Dict:
        # 如果未指定索引，随机选择一个episode；否则使用指定索引
        file_path = np.random.choice(self.episode_paths) if index is None else self.episode_paths[index]
        episode_data = self.episodes_data_cached[index]

        # 加载状态和动作数据
        # 从JSON数据中提取动作数据（目标关节位置）
        action = self._extract_data(episode_data, "actions", self.json_action_data_name)
        # 从JSON数据中提取状态数据（当前关节位置）
        state = self._extract_data(episode_data, "states", self.json_state_data_name)
        episode_length = len(state)  # episode的时间步数
        
        # 计算状态和动作的维度
        # 处理一维数组的情况（单时间步）
        state_dim = state.shape[1] if len(state.shape) == 2 else state.shape[0]
        action_dim = action.shape[1] if len(action.shape) == 2 else action.shape[0]

        # 加载任务描述文本
        task = episode_data.get("text", {}).get("goal", "")

        # 加载相机图像
        cameras = self._parse_images(file_path, episode_data)

        # 提取相机配置信息（从第一个非空图像中获取尺寸）
        cam_height, cam_width = next(img for imgs in cameras.values() if imgs for img in imgs).shape[:2]
        data_cfg = {
            "camera_names": list(cameras.keys()),  # 相机名称列表
            "cam_height": cam_height,  # 图像高度
            "cam_width": cam_width,  # 图像宽度
            "state_dim": state_dim,  # 状态维度
            "action_dim": action_dim,  # 动作维度
        }

        return {
            "episode_index": index,
            "episode_length": episode_length,
            "state": state,
            "action": action,
            "cameras": cameras,
            "task": task,
            "data_cfg": data_cfg,
        }


class H5Writer:
    """
    HDF5文件写入器
    
    功能:
        将episode数据写入HDF5格式文件，符合LeRobot框架的数据格式要求
        HDF5文件结构:
            /observations/
                /qpos: 关节位置 (N, state_dim)
                /qvel: 关节速度 (N, state_dim)
                /images/
                    /camera_name: 相机图像 (N, H, W, 3)
            /action: 动作数据 (N, action_dim)
            /language_raw: 任务描述文本
            /substep_reasonings: 子步骤推理文本 (N,)
            /is_edited: 是否编辑标志
    """
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)  # 如果目录不存在则创建

    def write_to_h5(self, episode: dict) -> None:
        episode_length = episode["episode_length"]  # episode长度
        episode_index = episode["episode_index"]  # episode索引
        state = episode["state"]  # 状态数据 (N, state_dim)
        action = episode["action"]  # 动作数据 (N, action_dim)
        qvel = np.zeros_like(episode["state"])  # 关节速度（当前未使用，填充为0）
        cameras = episode["cameras"]  # 相机图像字典
        task = episode["task"]  # 任务描述文本
        data_cfg = episode["data_cfg"]  # 数据配置信息

        # 准备数据字典（用于批量写入）
        data_dict = {
            "/observations/qpos": [state],  # 关节位置
            "/observations/qvel": [qvel],  # 关节速度
            "/action": [action],  # 动作
            # 为每个相机创建图像数据路径
            **{f"/observations/images/{k}": [v] for k, v in cameras.items()},
        }

        # 构建HDF5文件路径
        h5_path = os.path.join(self.output_dir, f"episode_{episode_index}.hdf5")

        # 创建HDF5文件并写入数据
        with h5py.File(h5_path, "w", rdcc_nbytes=1024**2 * 2, libver="latest") as root:
            # 设置文件属性
            root.attrs["sim"] = False  # 标记为真实机器人数据（非仿真）

            # 创建数据集组
            obs = root.create_group("observations")  # 观测数据组
            image = obs.create_group("images")  # 图像数据组

            # 写入相机图像数据
            for cam_name, images in cameras.items():
                # 为每个相机创建数据集（使用chunked存储和gzip压缩以节省空间）
                image.create_dataset(
                    cam_name,
                    shape=(episode_length, data_cfg["cam_height"], data_cfg["cam_width"], 3),
                    dtype="uint8",  # 图像数据类型为uint8
                    chunks=(1, data_cfg["cam_height"], data_cfg["cam_width"], 3),  # 每个chunk存储一帧图像
                    compression="gzip",  # 使用gzip压缩
                )
                # 注意：这里只创建了数据集结构，实际数据在下面通过data_dict写入
                # root[f'/observations/images/{cam_name}'][...] = images

            # 写入状态和动作数据
            obs.create_dataset("qpos", (episode_length, data_cfg["state_dim"]), dtype="float32", compression="gzip")
            obs.create_dataset("qvel", (episode_length, data_cfg["state_dim"]), dtype="float32", compression="gzip")
            root.create_dataset("action", (episode_length, data_cfg["action_dim"]), dtype="float32", compression="gzip")

            # 写入元数据
            root.create_dataset("is_edited", (1,), dtype="uint8")  # 是否编辑标志（LeRobot格式要求）
            # 子步骤推理文本（每个时间步一个任务描述）
            substep_reasonings = root.create_dataset(
                "substep_reasonings", (episode_length,), dtype=h5py.string_dtype(encoding="utf-8"), compression="gzip"
            )
            root.create_dataset("language_raw", data=task)  # 原始任务描述文本
            substep_reasonings[:] = [task] * episode_length  # 为每个时间步填充任务描述

            # 写入所有数据（包括图像、状态、动作等）
            for name, array in data_dict.items():
                root[name][...] = array


def json_to_h5(
    data_dirs: Path,
    output_dir: Path,
    robot_type: str,
) -> None:
    # 创建JSON数据集加载器
    dataset = JsonDataset(data_dirs, robot_type)
    # 创建HDF5写入器
    h5_writer = H5Writer(output_dir)

    # 遍历所有episode，进行转换
    for i in tqdm.tqdm(range(len(dataset))):
        # 获取第i个episode的数据
        episode = dataset.get_item(i)
        # 将episode数据写入HDF5文件
        h5_writer.write_to_h5(episode)


if __name__ == "__main__":
    # 使用tyro库解析命令行参数并调用主函数
    tyro.cli(json_to_h5)
