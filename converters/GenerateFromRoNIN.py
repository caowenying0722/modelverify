"""
RoNIN 数据集转换工具

本模块用于将 RoNIN 数据集从 HDF5 格式转换为项目标准化的数据格式。

=== 数据集信息 ===
数据集名称：RoNIN Dataset
数据集地址：https://github.com/xiaocsgr/Ronin
相关论文：https://ieeexplore.ieee.org/document/8658806

引用信息：
H. Sun, Z. Liu, H. Qin, S. Wang and S. Shen, "RoNIN: Robust Neural Inertial Navigation in the Wild,"
in IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2022.

=== 数据集结构 ===
HDF5 文件包含以下分组：
- synced: 时间同步后的 200Hz IMU 数据
  - time: 系统时间（秒）
  - gyro: 陀螺仪数据 (rad/s)
  - gyro_uncalib: 未校准陀螺仪数据
  - acce: 加速度计数据 (m/s^2)
  - magnet: 磁力计数据
  - game_rv: 游戏旋转四元数
  - gravity: 重力向量
  - linacce: 线性加速度
- pose: 地面真值位姿（与 synced/time 对齐）
  - tango_pos: 位置 (x, y, z)
  - tango_ori: 方向四元数 (x, y, z, w) - scalar-last 格式
  - ekf_ori: 传感器融合方向（可选）

目录结构：
- train_dataset_1: 训练数据集 1
- train_dataset_2: 训练数据集 2
- seen_subjects_test_set: 可见被试测试集
- unseen_subjects_test_set: 不可见被试测试集

=== 转换功能 ===
本模块提供以下功能：
1. 从 HDF5 文件中读取 IMU 数据和地面真值数据
2. 将时间戳转换为微秒格式（uint64）
3. 将四元数从 scalar-last 格式转换为 scalar-first 格式
4. 保存为 Base 格式（imu.csv 和 gt.csv）

=== 使用示例 ===
    # 转换整个数据集
    uv run python converters/GenerateFromRoNIN.py -d imudata/RoNIN/Data

    # 转换特定子集
    uv run python converters/GenerateFromRoNIN.py -d imudata/RoNIN/Data/train_dataset_1

    # 转换单个文件
    uv run python converters/GenerateFromRoNIN.py -d imudata/RoNIN/Data/train_dataset_1/a000_1/data.hdf5

    # 生成的文件结构：
    # output_dir/
    #   ├── train_dataset_1/
    #   │   ├── a000_1/
    #   │   │   ├── imu.csv
    #   │   │   └── gt.csv
    #   │   └── a000_2/
    #   └── ...
"""

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
from h5py import Group
from scipy.spatial.transform import Rotation

from base.datatype import GroundTruthData, ImuData
from base.serialize import UnitSerializer

# RoNIN 数据集分组
DATASET_GROUPS = [
    "train_dataset_1",
    "train_dataset_2",
    "seen_subjects_test_set",
    "unseen_subjects_test_set",
]


class RoNINLoader:
    """RoNIN 数据集加载器"""

    def __init__(self, input_path: str, output_dir: str | None = None) -> None:
        self.input_path = Path(input_path)
        if output_dir is None:
            self.output_dir = self.input_path.parent / f"{self.input_path.name}_converted"
        else:
            self.output_dir = Path(output_dir)

    def _parse_sequence(self, hdf5_path: Path) -> tuple[ImuData, GroundTruthData]:
        """
        从 HDF5 文件中解析 IMU 数据和地面真值数据

        Returns:
            (imu_data, gt_data): IMU 数据和地面真值数据
        """
        # 读取 info.json 获取标定参数
        info_path = hdf5_path.parent / "info.json"
        start_frame = 0
        imu_time_offset = 0.0
        align_tango_to_body = None
        
        if info_path.exists():
            with open(info_path, 'r') as info_file:
                info_data = json.load(info_file)
            
            start_frame = info_data.get('start_frame', 0)
            imu_time_offset = info_data.get('imu_time_offset', 0.0)
            
            if 'align_tango_to_body' in info_data:
                align_q = np.array(info_data['align_tango_to_body'])
                align_tango_to_body = Rotation.from_quat(align_q)
            
            print(f"  -> start_frame: {start_frame}, imu_time_offset: {imu_time_offset:.4f}s")

        with h5py.File(hdf5_path, "r") as f:
            # 读取 synced 数据
            synced = f["synced"]
            time = np.array(synced["time"])[start_frame:]  # 秒
            gyro = np.array(synced["gyro"])[start_frame:]
            acce = np.array(synced["acce"])[start_frame:]
            magnet = np.array(synced["magnet"])[start_frame:]
            game_rv = np.array(synced["game_rv"])[start_frame:]  # 游戏旋转四元数 (x, y, z, w)

            # 读取 pose 数据
            pose = f["pose"]
            tango_pos = np.array(pose["tango_pos"])[start_frame:]
            tango_ori = np.array(pose["tango_ori"])[start_frame:]  # 四元数 (x, y, z, w)

            # 应用 IMU 时间偏移
            time = time + imu_time_offset

            # 时间戳转换为微秒
            t_us = (time * 1e6).astype(np.uint64)

            # 四元数格式：RoNIN 数据使用 scalar-last (x, y, z, w) 格式，scipy Rotation.from_quat() 也使用此格式
            rots = Rotation.from_quat(tango_ori)
            ahrs = Rotation.from_quat(game_rv)

            # 创建 IMU 数据和地面真值数据
            imu_data = ImuData(t_us, gyro, acce, ahrs, magnet, "local")
            gt_data = GroundTruthData(t_us, rots, tango_pos)

        return imu_data, gt_data

    def _convert_single_file(self, hdf5_path: Path) -> None:
        """转换单个 HDF5 文件"""
        print(f"Processing: {hdf5_path}")

        try:
            # 解析数据
            imu_data, gt_data = self._parse_sequence(hdf5_path)

            # 计算输出路径：使用父目录名作为序列名
            if self.input_path.is_file():
                # 单个文件输入时，使用父目录名作为输出名
                output_path = self.output_dir / hdf5_path.parent.name
            else:
                # 目录输入时，计算相对路径
                relative_path = hdf5_path.parent.relative_to(self.input_path)
                output_path = self.output_dir / relative_path

            # 保存数据
            UnitSerializer(imu_data, gt_data).save(output_path)

        except Exception as e:
            print(f"Error processing {hdf5_path}: {e}")

    def _convert_directory(self, directory: Path) -> None:
        """递归转换目录中的所有 HDF5 文件"""
        if not directory.exists():
            print(f"Directory not found: {directory}")
            return

        # 查找所有 .hdf5 文件
        hdf5_files = list(directory.rglob("*.hdf5")) + list(directory.rglob("*.h5"))

        if not hdf5_files:
            print(f"No HDF5 files found in {directory}")
            return

        print(f"Found {len(hdf5_files)} HDF5 files in {directory}")

        for hdf5_file in hdf5_files:
            self._convert_single_file(hdf5_file)

    def convert(self) -> None:
        """执行转换"""
        if self.input_path.is_file():
            # 单个文件
            self._convert_single_file(self.input_path)
        elif self.input_path.is_dir():
            # 目录
            self._convert_directory(self.input_path)
        else:
            print(f"Invalid path: {self.input_path}")

        print(f"\n转换完成！")
        print(f"输出目录: {self.output_dir}")


def main():
    parser = argparse.ArgumentParser(description="将 RoNIN HDF5 数据集转换为项目标准格式")
    parser.add_argument(
        "-d",
        "--dataset",
        type=str,
        required=True,
        help="RoNIN 数据集路径（目录或单个 HDF5 文件）",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="输出目录（默认：<输入目录>_converted）",
    )

    args = parser.parse_args()

    # 创建加载器并执行转换
    loader = RoNINLoader(args.dataset, args.output)
    loader.convert()


if __name__ == "__main__":
    main()
