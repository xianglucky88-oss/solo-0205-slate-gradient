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
查询之间取等权宏平均，空训练批的目标为零。三种目标分别计算成对逻辑损失、稳定排序下的列表似然、相关性分布交叉熵。
`train_step` 接受 `(worker_id, iterable[Example])`，一次更新线性权重。各分片是进程内输入，适用于验证多工作者合并语义。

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
