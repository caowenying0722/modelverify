#!/usr/bin/env python3
"""
验证模型效果（从H5数据集）

验证单个模型在H5数据集上的效果，生成CDF图和ATE/APE/RPE等评估指标。

用法:
    # 验证H5数据集
    uv run python validators/VaildModelFromH5.py -d <h5_dataset_path> -m model_name

    # 指定模型文件夹
    uv run python validators/VaildModelFromH5.py -d <h5_dataset_path> -m model_name --models_path /path/to/models

参数:
    -d, --dataset: 指定H5数据集路径
    -m, --models: 指定模型文件名（支持多个）
    --models_path: 指定模型文件夹路径（默认为"models"）

输出:
    - results/<model_name>/<dataset_name>/: 数据集结果目录
      - CDF.png: 误差累积分布函数图
      - Eval.json: 评估指标（ATE/APE/RPE）
    - results/<model_name>/temp/: 临时结果缓存
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

import base.rerun_ext as bre
from base.args_parser import DatasetArgsParser
from base.dataset import H5SplitDataset, H5UnitData
from base.datatype import UnitData
from base.draw.Bar import Bar
from base.draw.CDF import plot_one_cdf
from base.draw.Poses import draw_trajectory_2d_compare
from base.draw.Scatter import Scatter
from base.evaluate import Evaluation, get_cdf_from_err
from base.interpolate import get_time_series
from base.model import DataRunner, InertialNetworkData, ModelLoader, NetworkResult
from base.obj import Obj
from base.utils import angle_between_vectors, angle_with_x_axis


def main():
    dap = DatasetArgsParser()
    dap.parser.add_argument("-m", "--models", nargs="+", help="模型")
    dap.parser.add_argument("--models_path", type=str, help="模型文件夹")
    dap.parser.add_argument("-c", "--config", type=str, help="配置文件")
    dap.parse()

    # regen_fusion = dap.regen
    model_names = dap.args.models
    if model_names is None or len(model_names) == 0:
        model_names = ["model_resnet_0111_96"]

    models_path = "models"
    if dap.args.models_path is not None:
        models_path = dap.args.models_path

    # 结果输出路径
    EvalDir = Path(dap.output) if dap.output else Path("results")

    loader = ModelLoader(models_path)
    Data = InertialNetworkData.set_step(20).no_rerun()
    nets = loader.get_by_names(model_names)

    def action(ud: UnitData, res_dir: Path):
        # 数据保存路径
        unit_out_dir = res_dir / ud.name
        unit_out_dir.mkdir(parents=True, exist_ok=True)

        obj_path = res_dir / "temp" / f"action_{ud.name}.pkl"
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        # 如果已经计算过
        if obj_path.exists():
            nr_list, evaluator = Obj.load(obj_path)
            assert isinstance(nr_list, list)
            assert isinstance(evaluator, Evaluation)

            nr = nr_list[0]
        else:
            # 加载数据
            print(f"> Loading data: {ud.name}")
            ud.load_data(using_opt=True)
            print(f"> Data loaded: {ud.name}, gyro shape: {ud.imu_data.gyro.shape}, acce shape: {ud.imu_data.acce.shape}")
            if dap.args.config:
                print(f"> 加载配置文件：{dap.args.config}")
                ud.imu_data.calibrate_with(dap.args.config)

            # 可视化
            if Data.using_rerun:
                print("> Using rerun")
                bre.RerunView().add_spatial_view().send(ud.name)
                bre.send_pose_data(ud.gt_data, "Groundtruth", color=[192, 72, 72])

            # 模型推理
            print(f"> Running inference: {ud.name}")
            dr = DataRunner(ud, Data, has_init_rerun=True)
            nr_list = dr.predict_batch(nets)
            nr = nr_list[0]
            print(f"> Inference complete: {ud.name}")

            # 计算 ATE
            print(f"> Computing ATE: {ud.name}")
            print(f"  gt_data.t_us shape: {ud.gt_data.t_us.shape}")
            print(f"  nr.poses.t_us shape: {nr_list[0].poses.t_us.shape}")
            print(f"  nr.poses.ps shape: {nr_list[0].poses.ps.shape}")
            evaluator = Evaluation(ud.gt_data, name=ud.name, rel_duration=1)
            print(f"  Evaluator created")
            print(f"  Calling get_eval...")
            evaluator.get_eval(nr_list[0].poses, f"{nets[0].name}_{ud.name}")
            print(f"  get_eval completed")
            evaluator.save(unit_out_dir / "Eval.json")
            print(f"> ATE computed: {ud.name}")

            # 保存结果
            print(f"> Saving result: {ud.name}")
            Obj.save((nr_list, evaluator), obj_path)
            print(f"> Result saved: {ud.name}")

            # 绘制 CDF
            print(f"> Plotting CDF: {ud.name}")
            model_cdf = get_cdf_from_err(nr.err_list, nets[0].name)
            plot_one_cdf(model_cdf, unit_out_dir / "CDF.png", show=False)
            print(f"> CDF plotted: {ud.name}")

            # 绘制预测轨迹 vs 真值轨迹对比图（需要先插值对齐）
            print(f"> Plotting trajectory comparison: {ud.name}")
            # 使用与 evaluator 相同的插值逻辑
            t_new_us = get_time_series([ud.gt_data.t_us, nr.poses.t_us], rate=200)
            gt_interp = ud.gt_data.interpolate(t_new_us)
            pred_interp = nr.poses.interpolate(t_new_us)
            draw_trajectory_2d_compare(
                poses_data_list=[gt_interp, pred_interp],
                labels=["Groundtruth", "Prediction"],
                colors=["blue", "red"],
                title=f"Trajectory Comparison - {ud.name}",
                save_path=unit_out_dir / "Trajectory_Compare.png",
                show=False,
            )
            print(f"> Trajectory comparison plotted: {ud.name}")

            if "eval_t_list" in nr.__dict__:
                Bar(
                    x=None,
                    y=nr.eval_t_list,
                    x_label="x",
                    y_label="Time(s)",
                    title=f"Inference Latency with {nr_list[0].network_device_name}",
                ).save(unit_out_dir)

        return nr_list, evaluator

    assert dap.dataset is not None, "Dataset path is not provided"

    dataset_path = Path(dap.dataset)
    datas = H5SplitDataset(dataset_path, split="test")

    # 使用 网络名称 + 设备名称
    res_dir = EvalDir / f"{nets[0].name}_{datas.name}"
    res_dir.mkdir(parents=True, exist_ok=True)
    # 存储结果
    netres_list: list[NetworkResult] = []

    # 单位是-180~180度数，遵循右手螺旋定律
    angle_list = []
    angle_error_list = []

    for ud in tqdm(datas, desc="Evaluating"):
        assert isinstance(ud, H5UnitData)
        nr_list, evaluator = action(ud, res_dir)
        netres_list.extend(nr_list)
        nr = nr_list[0]

        for meas, gt in zip(nr.meas_list, nr.gt_list):
            angle = angle_with_x_axis(gt)
            angle_error = angle_between_vectors(meas, gt)

            if abs(angle_error) < 45:
                angle_list.append(angle)
                angle_error_list.append(angle_error)

    # 角度分析
    if len(angle_error_list) > 0:
        mean_angle_error = np.mean(angle_error_list)
        print(f"Mean Angle Error: {mean_angle_error:.2f} degrees")
        Scatter(
            x=angle_list,
            y=angle_error_list,
            title="Angle Error",
            x_label="Angle",
            y_label="Error",
        ).save(res_dir)
    else:
        print("Warning: No angle error data to plot")

    # 合并所有netres的误差项
    all_errors = []
    for nr in netres_list:
        assert isinstance(nr, NetworkResult)
        meas = np.array(nr.meas_list)
        gt = np.array(nr.gt_list)

        err = meas - gt
        err_norm = np.linalg.norm(err, axis=1)
        all_errors.extend(err_norm)

    # 绘制总体的结果
    model_cdf = get_cdf_from_err(all_errors, nets[0].name)
    plot_one_cdf(model_cdf, res_dir / "CDF.png", show=False)


if __name__ == "__main__":
    main()
