
# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
from core.scaler_manager import ScalerManager
import pandas as pd
import torch
import time


def _ensure_time_column(df):
    """
    Ensure dataframe has a 'time' column.

    New chronological-split files may provide time_abs, an absolute seconds
    axis with a common origin across train/test.  When present, it must be
    preserved rather than re-normalized independently for train and test.
    """
    if 'time_abs' in df.columns:
        df['time'] = pd.to_numeric(df['time_abs'], errors='coerce')
        return df
    if 'time' in df.columns:
        if pd.api.types.is_numeric_dtype(df['time']):
            return df
        try:
            df['time'] = pd.to_datetime(df['time'])
            df['time'] = (df['time'] - df['time'].min()).dt.total_seconds()
        except Exception:
            pass
    elif 'date' in df.columns:
        df['time'] = pd.to_datetime(df['date'])
        df['time'] = (df['time'] - df['time'].min()).dt.total_seconds()
    else:
        raise KeyError("Input CSV must contain either a 'time' or 'date' column. Found columns: "
                       + ", ".join(df.columns.tolist()))
    return df


def _ensure_seasonal_time_column(df):
    """Set time to annual phase in [0,1] for seasonal sine/cosine features."""
    df = df.copy()
    if "t_numeric" in df.columns:
        day = pd.to_numeric(df["t_numeric"], errors="coerce")
    elif "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")
        day = dt.dt.dayofyear - 1.0
    elif "time" in df.columns:
        day = pd.to_numeric(df["time"], errors="coerce")
    else:
        raise KeyError("seasonal mode requires t_numeric, date, or time")
    df["time"] = (day % 365.0) / 365.0
    df["time_abs"] = df["time"]
    return df


def load_csv_data(file_path, device='cpu', seasonal_time=False):
    df = pd.read_csv(file_path)

    # Ensure time column. Seasonal mode uses annual phase 0..1.
    df = _ensure_seasonal_time_column(df) if seasonal_time else _ensure_time_column(df)

    # 初始化 ScalerManager 并拟合
    scaler_mgr = ScalerManager(seasonal_time=seasonal_time)
    scaler_mgr.fit(df)

    # 归一化输入特征
    features_norm = scaler_mgr.transform_all(df)
    inputs = torch.tensor(features_norm, dtype=torch.float32).to(device)

    # 提取目标速度（及其它物理量如果需要）
    targets = df[['uo', 'vo']].values
    targets = torch.tensor(targets, dtype=torch.float32).to(device)

    # 拆分归一化特征
    t_norm = inputs[:, 0:1]
    x_norm = inputs[:, 1:2]
    y_norm = inputs[:, 2:3]
    z_norm = inputs[:, 3:4]
    u_true = targets[:, 0:1]
    v_true = targets[:, 1:2]

    return t_norm, x_norm, y_norm, z_norm, u_true, v_true, scaler_mgr, df


def split_dataset_random(csv_path, train_ratio=0.8, seed=None):
    if seed is None:
        seed = int(time.time() * 1000 % 2 ** 32)

    df = pd.read_csv(csv_path)

    # Ensure time is present as seconds (accept 'time' or 'date')
    df = _ensure_time_column(df)

    # 随机打乱
    df_shuffled = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # 按比例划分
    split_index = int(len(df_shuffled) * train_ratio)
    train_df = df_shuffled.iloc[:split_index].copy()
    test_df = df_shuffled.iloc[split_index:].copy()

    print(f"✅ 随机划分完成：训练集 {len(train_df)} 条，测试集 {len(test_df)} 条")
    return train_df, test_df


def load_csv_data_from_df(df, device='cpu', scaler_mgr=None, fit_scaler=True, seasonal_time=False):
    """
    输入：
      df: pandas.DataFrame（已经读取的训练或测试 DataFrame）
      device: torch device 字符串或对象
      scaler_mgr: 如果为 None 且 fit_scaler=True，会新建并 fit；如果提供且 fit_scaler=False，会复用该 scaler_mgr 对 df 做 transform
      fit_scaler: 布尔，训练时为 True（fit scaler），测试/验证时为 False（复用 scaler_mgr）
    返回：
      t_norm, x_norm, y_norm, z_norm, u_true, v_true, scaler_mgr, df
    """
    from core.scaler_manager import ScalerManager
    import torch

    # 确保 time 列存在；季节模式使用年内相位 0..1
    df = _ensure_seasonal_time_column(df) if seasonal_time else _ensure_time_column(df)

    if fit_scaler:
        scaler_mgr = ScalerManager(seasonal_time=seasonal_time)
        scaler_mgr.fit(df)
    else:
        if scaler_mgr is None:
            raise ValueError("scaler_mgr must be provided when fit_scaler=False (for test/validation data).")

    # 归一化输入特征（使用 scaler_mgr）
    features_norm = scaler_mgr.transform_all(df)
    inputs = torch.tensor(features_norm, dtype=torch.float32).to(device)

    # 提取目标速度
    targets = df[['uo', 'vo']].values
    targets = torch.tensor(targets, dtype=torch.float32).to(device)

    # 拆分归一化特征
    t_norm = inputs[:, 0:1]
    x_norm = inputs[:, 1:2]
    y_norm = inputs[:, 2:3]
    z_norm = inputs[:, 3:4]
    u_true = targets[:, 0:1]
    v_true = targets[:, 1:2]

    return t_norm, x_norm, y_norm, z_norm, u_true, v_true, scaler_mgr, df