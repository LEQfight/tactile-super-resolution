# 触觉图像 10 倍超分辨率

从 XYZ 三方向的 4×4 触觉阵列重建 40×40 的 Z 向灰度图。此仓库对应课程第二次提交。官方 200 组测试样本得分为 **40.4296 dB PSNR / 0.99155 SSIM**。

## 方法与结果

- **双尺度查询 Transformer**。将 16 个触点编码后，由 100 个空间查询通过距离偏置的交叉注意力读取触点特征。每个查询预测一个重叠的 6×6 残差图块，经加权拼接和卷积修正后，加到 Z 向双三次插值上。
- **Matérn 核岭回归**。用 XYZ 的绿通道读数预测双三次初值的残差。最终权重为 **37.5% 100M 网络 + 37.5% 25M 网络 + 25% 核岭**。两种网络的可训练参数量分别为 100,693,883 和 25,243,552。
- **评估**。按样本编号首段分组，保留 369 组独立留出样本，另外 3492 组做三折验证。权重由折外预测确定，最终用 3861 组标注数据全量重训，每个网络训练两个种子并平均预测。官方测试集只用于推理。

| 评估集 | PSNR (dB) | SSIM |
|---|---:|---:|
| 三折折外预测 | 27.8668 | 0.91465 |
| 369 组留出集 | 28.5019 | 0.89175 |
| 官方测试集（第二次提交） | 40.4296 | 0.99155 |

本地留出结果来自三折模型的预测，官方结果来自全量重训后的模型。单模型指标和最佳轮次见 [完整记录](results/metrics.json)。

## 目录

| 路径 | 用途 |
|---|---|
| tactile_sr/data.py | 将课程图片打包为缓存、分组划分、双三次插值 |
| tactile_sr/model.py | 25M 和 100M 查询网络 |
| tactile_sr/kernel.py | Matérn 核岭残差预测 |
| tactile_sr/metrics.py | 8 位量化、PSNR 和 SSIM |
| tactile_sr/train.py | 三折验证、断点恢复、全量训练和提交包导出 |
| results/metrics.json | 离线指标和已确认的官方成绩 |

## 复现

需要 Python 3.10+。正式实验使用 PyTorch 2.8.0、CUDA 12.8、BF16 和单张 RTX 4080 SUPER。按本机驱动安装适用的 PyTorch 后，安装其余依赖：

```bash
python -m pip install -r requirements.txt
```

课程数据目录应包含 `train/<编号>/LR/{x,y,z}.png`、`train/<编号>/HR/z.png` 和 `test_LR/<编号>/{x,y,z}.png`。自行准备有权使用的课程数据，运行：

```bash
python -m tactile_sr.data data/raw data/cache
python -m tactile_sr.train all --data data/cache --out runs/v2
```

默认使用实际运行的配置，包括每折 220 轮、批大小 64、学习率 0.00025、8 轮预热、EMA、输入微扰和后期 SSIM 损失。全量训练沿用原调度，停在各网络三折最佳轮次的中位数。以相同命令和路径重启可继续训练。

只验证时将 `all` 换成 `validate`，随后可在同一运行目录执行 `refit`。已有同一运行的 `metrics.json` 和全量权重时，可直接导出：

```bash
python -m tactile_sr.train predict --data data/cache --out runs/v2
```

输出为 `runs/v2/submission.zip`，包含 `predicted/000.png` 到 `predicted/199.png` 共 200 张 40×40 的灰度 PNG。

仓库提供代码与汇总指标。课程原始数据、模型权重及提交文件须另行准备。
