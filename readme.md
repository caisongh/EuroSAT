## 代码结构

- `data.py`：EuroSAT 数据加载与预处理。
- `model.py`：实现 `Tensor`（计算图 + 自动微分）、`Dense`、`MLP`、损失函数（交叉熵）与激活函数切换。 
- `train.py`：训练循环、SGD 优化器、学习率衰减、早停、保存最优模型。 
- `evaluate.py`：评估函数、混淆矩阵。 
- `visualize.py`：绘制训练/验证损失曲线与验证精度曲线、第一层权重可视化。
- `hyperparam_search.py`：网格搜索实现。
- `main.py`：主入口，数据加载、超参搜索/加载、训练、评估与可视化。


## 运行与复现说明

安装依赖：
```bash
pip install -r requirements.txt
```

网格搜索并保存最优超参，并进行一次完整训练：
```bash
python main.py --search
```

用已保存的最优超参训练：
```bash
python main.py --load-best-hyperparams --early-stopping --patience 5
```


## 实验结果

- 验证曲线：`visualizations/training_curves.png`
- 混淆矩阵：`visualizations/confusion_matrix.png` / `.csv`
- 第一层权重可视化：`visualizations/first_layer_weights.png`