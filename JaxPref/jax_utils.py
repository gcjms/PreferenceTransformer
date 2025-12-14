import numpy as np
import jax
import jax.numpy as jnp
import optax

class JaxRNG(object):
    def __init__(self, seed):
        self.rng = jax.random.PRNGKey(seed)

    def __call__(self):
        self.rng, next_rng = jax.random.split(self.rng)
        return next_rng


def init_rng(seed):
    global jax_utils_rng
    jax_utils_rng = JaxRNG(seed)


def next_rng():
    global jax_utils_rng
    return jax_utils_rng()


def extend_and_repeat(tensor, axis, repeat):
    return jnp.repeat(jnp.expand_dims(tensor, axis), repeat, axis=axis)


def mse_loss(val, target):
    return jnp.mean(jnp.square(val - target))

def cross_ent_loss(logits, target):
    """
    计算偏好预测的交叉熵损失(二分类问题)
    
    Args:
        logits: [B, 2] - 模型预测的未归一化分数 [sum_r1, sum_r2]
                例如: [[0.8, 0.3], [0.5, 0.9]] 表示两个样本对两个片段的奖励预测
        target: [B, 2] 或 [B] - 人类偏好标签
                如果是one-hot形式: [B, 2] 例如 [[1, 0], [0, 1]] 
                    [1, 0]表示偏好片段1, [0, 1]表示偏好片段2
                如果是类别索引形式: [B] 例如 [0, 1]
                    0表示偏好片段1, 1表示偏好片段2
    
    Returns:
        loss: 标量 - 批次平均的交叉熵损失
    
    工作流程:
        1. 检查target格式,如果是类别索引[B]则转换为one-hot [B, 2]
        2. 对logits应用softmax得到概率分布: P(偏好片段1), P(偏好片段2)
        3. 计算交叉熵: -sum(label * log(P))
        4. 对批次求平均
    
    示例:
        logits = [[2.0, 1.0]]  # 模型认为片段1更好(累积奖励2.0 > 1.0)
        target = [[1, 0]]      # 人类确实偏好片段1
        
        softmax(logits) = [[0.73, 0.27]]  # 模型预测: 73%概率偏好片段1
        loss = -[1*log(0.73) + 0*log(0.27)] = 0.31  # 损失较小,预测正确
        
        如果 target = [[0, 1]]  # 人类偏好片段2,但模型预测片段1
        loss = -[0*log(0.73) + 1*log(0.27)] = 1.31  # 损失较大,预测错误
    """
    
    # 统一label格式: 如果是类别索引[B],转换为one-hot [B, 2]
    if len(target.shape) == 1:
        # target = [0, 1, 0] -> label = [[1,0], [0,1], [1,0]]
        label = jax.nn.one_hot(target, num_classes=2)
    else:
        # target已经是one-hot格式 [[1,0], [0,1]]
        label = target
    
    # 计算交叉熵损失
    # optax.softmax_cross_entropy内部会:
    #   1. 对logits应用softmax: probs = exp(logits) / sum(exp(logits))
    #   2. 计算交叉熵: -sum(label * log(probs))
    # 返回每个样本的损失 [B]
    loss = jnp.mean(optax.softmax_cross_entropy(
        logits=logits,   # [B, 2] 模型预测的logits
        labels=label))   # [B, 2] one-hot标签
    
    return loss  # 标量: 批次平均损失

def kld_loss(p, q):
    return jnp.mean(jnp.sum(jnp.where(p != 0, p * (jnp.log(p) - jnp.log(q)), 0), axis=-1))

def custom_softmax(array, axis=-1, temperature=1.0):
    array = array / temperature
    return jax.nn.softmax(array, axis=axis)


def pref_accuracy(logits, target):
    predicted_class = jnp.argmax(logits, axis=1)
    target_class = jnp.argmax(target, axis=1)
    return jnp.mean(predicted_class == target_class)

def value_and_multi_grad(fun, n_outputs, argnums=0, has_aux=False):
    # 计算函数fun的多个输出的值和梯度
    # select_output: 选择函数输出中的第index个输出
    # len(self.model_keys) = n_outputs = 1 真正的输出是一个元组 (output1, output2)
    def select_output(index):
        def wrapped(*args, **kwargs):
            if has_aux:
                x, *aux = fun(*args, **kwargs)
                return (x[index], *aux)
            else:
                # 调用 fun (计算出 y1, y2) -> 取 y1
                x = fun(*args, **kwargs)
                return x[index]
        return wrapped
    # 为每个输出创建一个计算值和梯度的函数
    # 具体来说 grad_fns是一个包含n_outputs个函数的元组，每个函数计算fun的第i个输出的值和梯度
    # grad_fns[i]：计算fun的第i个输出的值和梯度 e.g y = {f1(x), f2(x)}  
    # grad_fns[0]计算f1(x)的值和梯度，grad_fns[1]计算f2(x)的值和梯度 
    # has_aux表示是否返回辅助信息
    grad_fns = tuple(
        jax.value_and_grad(select_output(i), argnums=argnums, has_aux=has_aux)
        for i in range(n_outputs)
    )
    # 组合多个值和梯度计算函数
    # 入参是fun的入参，返回值是所有输出的值和梯度
    # args, kwargs：传递给fun的参数 他们的定义是不变的 args是位置参数，kwargs是关键字参数 
    # 就是两个参数类型 占位符
    def multi_grad_fn(*args, **kwargs):
        grads = []
        values = []
        for grad_fn in grad_fns:
            (value, *aux), grad = grad_fn(*args, **kwargs)
            values.append(value)
            grads.append(grad)
        return (tuple(values), *aux), tuple(grads)
    return multi_grad_fn


@jax.jit
def batch_to_jax(batch):
    return jax.tree_util.tree_map(jax.device_put, batch)
