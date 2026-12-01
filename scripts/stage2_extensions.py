"""Stage2 训练器可选扩展钩子注册表。

默认 EXTENSIONS 为空，train_stage2.py 行为与原生完全一致；
外部入口（如 LIHAN/scripts/planC1128/stage3_planC_entry.py）在 runpy 执行训练前注册扩展。
扩展对象可实现以下任意方法（缺省即跳过）：
  attach(trainer)                                         Trainer.__init__ 末尾调用一次
  geometry_schedule(trainer) -> None | (active, ramp)     覆盖原生几何微调窗口/学习率日程
  extra_loss(trainer, pkg, gt, camera, result, loss) -> loss   反传前追加损失
  after_step(trainer, loss, result, l1)                   no_grad 日志钩子
"""
EXTENSIONS = []


def register(extension):
    EXTENSIONS.append(extension)


def has(name):
    return any(hasattr(e, name) for e in EXTENSIONS)
