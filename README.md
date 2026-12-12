# solo-0205-slate-gradient

用于 CPU 微型排序训练的可调用库。按查询组汇总任意分片的候选，计算排名损失、逐项梯度和检索指标，再把梯度回传给线性模型或各工作者。

## 最小示例

```python
from slate_gradient import Row, Shard, evaluate

first = Shard('cpu-0', (Row('search', 'red', 0.3, 2),))
second = Shard('cpu-1', (Row('search', 'blue', 0.7, 0),))
print(evaluate([first, second], objective='pairwise', k=1))
```

查询可以跨分片。工作者 ID 和 `(query, item)` 全局唯一，重复输入报错。预测同分按项 ID 排序。
查询之间取等权宏平均，空训练批的目标为零。三种目标分别计算成对逻辑损失、稳定排序下的列表似然、相关性分布交叉熵；`tied` 目标把同级候选的所有兼容排序视为同一事件的并列似然。
`train_step` 接受 `(worker_id, iterable[Example])`，一次更新线性权重。各分片是进程内输入，适用于验证多工作者合并语义。

## 并列榜单与方向反馈

```python
from slate_gradient import Example, train_direction

workers = [('gpu-0', [Example('q', 'x', (1.0, 0.0), 2), Example('q', 'y', (0.0, 1.0), 2)]),
           ('gpu-1', [Example('q', 'z', (1.0, 1.0), 0)])]
print(train_direction(workers, (0.3, -0.2), (0.7, 0.4), objective='tied'))
```

`objective='tied'`（可用于 `evaluate`、`train_step`、`train_direction`）把同一查询内相同相关等级的候选视为同级：所有遵守等级先后关系的完整排序是同一事件，损失与梯度按并列榜单的加权 Plackett-Luce 似然计算，候选跨分片汇总。无并列时退化为既有 `listwise` 口径。同级组至多 16 项；96 项榜单的峰值工作内存低于 32 MiB。候选重新编号或重新分片后，损失、梯度、更新与方向反馈的各项误差不超过参考值绝对值的 1e-8 加 1e-9。

`train_direction(shards, parameters, direction, objective='tied')` 沿给定参数方向一次计算各候选分数的变化率（按工作者返回，逐样本结果不出所属站）和整批参数梯度的变化率（Hessian 向量积）。方向维度与参数不一致、方向含非有限值或候选重复时整批拒绝。`tied_curvature(rows, direction)` 在分数空间提供同一 Hessian 向量积。

## 列表似然与曲率

```python
from slate_gradient import Row, listwise_curvature

rows = [Row('q', 'a', 0.4, 2), Row('q', 'b', 0.8, 1), Row('q', 'c', -0.3, 0)]
print(listwise_curvature(rows, {'a': 1.0, 'b': -1.0, 'c': 0.0}))
```

后缀递推共享各轮归一化结果，排序后用 `O(n)` 时间计算 ListMLE 损失和梯度。曲率接口对一个查询的分数计算解析 Hessian 向量积，同样在排序后用 `O(n)` 时间，无需构造 Hessian。方向必须覆盖查询中每个唯一项。

## Linux 验证

项目使用 CPython 3.11.2 标准库。从仓库根目录运行：

```sh
python3 --version
python3 -m unittest discover -s tests -v
```

也可在仓库根目录构建 Debian Bookworm 镜像并运行测试：

```sh
docker build -t solo-0205-slate-gradient .
docker run --rm solo-0205-slate-gradient
```
