from functools import partial

from ml_collections import ConfigDict

import jax
import jax.numpy as jnp

import optax
import numpy as np
from flax.training.train_state import TrainState

from .jax_utils import next_rng, value_and_multi_grad, mse_loss, cross_ent_loss, kld_loss


class PrefTransformer(object):
    """
    Preference Transformer类:用于从人类偏好中学习奖励函数
    这是论文的核心实现,使用Transformer建模非马尔可夫奖励
    """

    @staticmethod
    def get_default_config(updates=None):
        """获取默认配置参数"""
        config = ConfigDict()
        config.trans_lr = 1e-4  # Transformer学习率
        config.optimizer_type = 'adamw'  # 优化器类型
        config.scheduler_type = 'CosineDecay'  # 学习率调度器类型
        config.vocab_size = 1  # 词汇表大小(对RL无意义,保留GPT2兼容性)
        config.n_layer = 3  # Transformer层数
        config.embd_dim = 256  # 嵌入维度
        config.n_embd = config.embd_dim  # 同embd_dim
        config.n_head = 1  # 注意力头数
        config.n_positions = 1024  # 最大序列长度
        config.resid_pdrop = 0.1  # 残差连接dropout率
        config.attn_pdrop = 0.1  # 注意力dropout率
        config.pref_attn_embd_dim = 256  # 偏好注意力层的嵌入维度

        config.train_type = "mean"  # 聚合方式: mean/sum/last

        # 是否使用加权和(论文的核心创新:非马尔可夫奖励)
        config.use_weighted_sum = False

        if updates is not None:
            config.update(ConfigDict(updates).copy_and_resolve_references())
        return config

    def __init__(self, config, trans):
        """
        初始化Preference Transformer
        
        Args:
            config: 配置对象
            trans: TransRewardModel实例(Transformer奖励模型)
        """
        self.config = config
        self.trans = trans  # Transformer奖励模型
        self.observation_dim = trans.observation_dim
        self.action_dim = trans.action_dim

        self._train_states = {}  # 存储训练状态(参数、优化器状态等)

        # 选择优化器类型
        optimizer_class = {
            'adam': optax.adam,
            'adamw': optax.adamw,
            'sgd': optax.sgd,
        }[self.config.optimizer_type]

        # 配置学习率调度器
        scheduler_class = {
            'CosineDecay': optax.warmup_cosine_decay_schedule(
                init_value=self.config.trans_lr,
                peak_value=self.config.trans_lr * 10,
                warmup_steps=self.config.warmup_steps,
                decay_steps=self.config.total_steps,
                end_value=self.config.trans_lr
            ),
            "OnlyWarmup": optax.join_schedules(
                [
                    optax.linear_schedule(
                        init_value=0.0,
                        end_value=self.config.trans_lr,
                        transition_steps=self.config.warmup_steps,
                    ),
                    optax.constant_schedule(
                        value=self.config.trans_lr
                    )
                ],
                [self.config.warmup_steps]
            ),
            'none': None
        }[self.config.scheduler_type]

        # 根据调度器配置创建优化器
        if scheduler_class:
            tx = optimizer_class(scheduler_class)
        else:
            tx = optimizer_class(learning_rate=self.config.trans_lr)

        # 初始化Transformer参数(使用dummy输入)
        # ⚠️ .init() 会触发一次 TransRewardModel.__call__() 前向传播
        # 但这只是为了推断参数形状并初始化权重(lazy initialization)
        # 🔴 真正用于训练/推理的前向传播是通过 .apply() 调用的! (见下面的train/evaluation方法)
        trans_params = self.trans.init(
            {"params": next_rng(), "dropout": next_rng()},
            jnp.zeros((10, 25, self.observation_dim)),  # dummy states
            jnp.zeros((10, 25, self.action_dim)),  # dummy actions
            jnp.ones((10, 25), dtype=jnp.int32)  # dummy timesteps
        )
        # 创建训练状态(包含参数和优化器状态)
        self._train_states['trans'] = TrainState.create(
            params=trans_params,
            tx=tx,
            apply_fn=None
        )

        model_keys = ['trans']
        self._model_keys = tuple(model_keys)
        self._total_steps = 0  # 训练步数计数器
       
    def evaluation(self, batch):
        """评估模型性能(不更新参数)"""
        metrics = self._eval_pref_step(
            self._train_states, next_rng(), batch
        )
        return metrics

    def get_reward(self, batch):
        """获取奖励预测值(用于重新标注数据集)"""
        return self._get_reward_step(self._train_states, batch)

    @partial(jax.jit, static_argnames=('self'))
    def _get_reward_step(self, train_states, batch):
        """
        获取奖励预测(用于重新标注数据集)
        
        Returns:
            预测的奖励值和最后一层的注意力权重
        """
        obs = batch['observations']
        act = batch['actions']
        timestep = batch['timestep']
        attn_mask = batch['attn_mask']

        # 提取训练参数
        train_params = {key: train_states[key].params for key in self.model_keys}
        # 🔴 真正的前向传播! 通过 .apply() 调用 TransRewardModel.__call__()
        # 用于推理: 获取奖励预测值(用于重新标注数据集)
        trans_pred, attn_weights = self.trans.apply(train_params['trans'], obs, act, timestep, attn_mask=attn_mask, reverse=False)
        return trans_pred["value"], attn_weights[-1]
  
    @partial(jax.jit, static_argnames=('self'))
    def _eval_pref_step(self, train_states, rng, batch):
        """
        评估步骤:计算验证集上的偏好预测损失
        不更新参数,只用于监控训练进度
        """

        def loss_fn(train_params, rng):
            # 提取两个轨迹片段的数据
            obs_1 = batch['observations']  # 轨迹1的状态
            act_1 = batch['actions']  # 轨迹1的动作
            obs_2 = batch['observations_2']  # 轨迹2的状态
            act_2 = batch['actions_2']  # 轨迹2的动作
            timestep_1 = batch['timestep_1']
            timestep_2 = batch['timestep_2']
            labels = batch['labels']  # 人类偏好标签
          
            B, T, _ = batch['observations'].shape  # B=批次大小, T=序列长度
            B, T, _ = batch['actions'].shape

            rng, _ = jax.random.split(rng)
           
            # 🔴 真正的前向传播! 预测两个轨迹片段的奖励(用于验证)
            # .apply() 内部调用 TransRewardModel.__call__()
            trans_pred_1, _ = self.trans.apply(train_params['trans'], obs_1, act_1, timestep_1, training=False, attn_mask=None, rngs={"dropout": rng})
            trans_pred_2, _ = self.trans.apply(train_params['trans'], obs_2, act_2, timestep_2, training=False, attn_mask=None, rngs={"dropout": rng})
            
            # 根据配置提取奖励值
            if self.config.use_weighted_sum:
                trans_pred_1 = trans_pred_1["weighted_sum"]  # 加权和(非马尔可夫)
                trans_pred_2 = trans_pred_2["weighted_sum"]
            else:
                trans_pred_1 = trans_pred_1["value"]  # 直接值
                trans_pred_2 = trans_pred_2["value"]

            # 聚合序列奖励为累积奖励
            if self.config.train_type == "mean":
                sum_pred_1 = jnp.mean(trans_pred_1.reshape(B, T), axis=1).reshape(-1, 1)
                sum_pred_2 = jnp.mean(trans_pred_2.reshape(B, T), axis=1).reshape(-1, 1)
            elif self.config.train_type == "sum":
                sum_pred_1 = jnp.sum(trans_pred_1.reshape(B, T), axis=1).reshape(-1, 1)
                sum_pred_2 = jnp.sum(trans_pred_2.reshape(B, T), axis=1).reshape(-1, 1)
            elif self.config.train_type == "last":
                sum_pred_1 = trans_pred_1.reshape(B, T)[:, -1].reshape(-1, 1)
                sum_pred_2 = trans_pred_2.reshape(B, T)[:, -1].reshape(-1, 1)
          
            # 拼接为logits用于分类 [B, 2]
            logits = jnp.concatenate([sum_pred_1, sum_pred_2], axis=1)
         
            loss_collection = {}

            rng, split_rng = jax.random.split(rng)
          
            """ 奖励函数损失:交叉熵损失 """
            label_target = jax.lax.stop_gradient(labels)
            trans_loss = cross_ent_loss(logits, label_target)  # 预测偏好的交叉熵损失
            cse_loss = trans_loss
            loss_collection['trans'] = trans_loss
            return tuple(loss_collection[key] for key in self.model_keys), locals()

        train_params = {key: train_states[key].params for key in self.model_keys}
        # loss_fn返回多个损失值和辅助信息，具体是多少个损失值取决于model_keys的长度
        (_, aux_values), _ = value_and_multi_grad(loss_fn, len(self.model_keys), has_aux=True)(train_params, rng)

        metrics = dict(
            eval_cse_loss=aux_values['cse_loss'],
            eval_trans_loss=aux_values['trans_loss'],
        )

        return metrics
      
    def train(self, batch):
        """训练一步:从人类偏好中学习奖励函数"""
        self._total_steps += 1
        self._train_states, metrics = self._train_pref_step(
            self._train_states, next_rng(), batch
        )
        return metrics

    @partial(jax.jit, static_argnames=('self'))
    def _train_pref_step(self, train_states, rng, batch):
        """
        训练步骤:从人类偏好中学习奖励函数
        
        核心思想:
        给定两个轨迹片段,如果人类偏好片段1 > 片段2,
        那么模型预测的累积奖励应满足: sum(r1) > sum(r2)
        """

        def loss_fn(train_params, rng):
            # 提取两个轨迹片段的数据
            obs_1 = batch['observations']  # 轨迹1的状态
            act_1 = batch['actions']  # 轨迹1的动作
            obs_2 = batch['observations_2']  # 轨迹2的状态
            act_2 = batch['actions_2']  # 轨迹2的动作
            timestep_1 = batch['timestep_1']  # 轨迹1的时间步
            timestep_2 = batch['timestep_2']  # 轨迹2的时间步
            labels = batch['labels']  # 人类偏好标签 [1,0]表示偏好片段1, [0,1]表示偏好片段2
          
            B, T, _ = batch['observations'].shape
            B, T, _ = batch['actions'].shape

            rng, _ = jax.random.split(rng)
           
            trans_pred_1, _ = self.trans.apply(train_params['trans'], obs_1, act_1, timestep_1, training=True, attn_mask=None, rngs={"dropout": rng})
            trans_pred_2, _ = self.trans.apply(train_params['trans'], obs_2, act_2, timestep_2, training=True, attn_mask=None, rngs={"dropout": rng})

            if self.config.use_weighted_sum:
                trans_pred_1 = trans_pred_1["weighted_sum"]
                trans_pred_2 = trans_pred_2["weighted_sum"]
            else:
                trans_pred_1 = trans_pred_1["value"]
                trans_pred_2 = trans_pred_2["value"]

            if self.config.train_type == "mean":
                sum_pred_1 = jnp.mean(trans_pred_1.reshape(B, T), axis=1).reshape(-1, 1)
                sum_pred_2 = jnp.mean(trans_pred_2.reshape(B, T), axis=1).reshape(-1, 1)
            elif self.config.train_type == "sum":
                sum_pred_1 = jnp.sum(trans_pred_1.reshape(B, T), axis=1).reshape(-1, 1)
                sum_pred_2 = jnp.sum(trans_pred_2.reshape(B, T), axis=1).reshape(-1, 1)
            elif self.config.train_type == "last":
                sum_pred_1 = trans_pred_1.reshape(B, T)[:, -1].reshape(-1, 1)
                sum_pred_2 = trans_pred_2.reshape(B, T)[:, -1].reshape(-1, 1)
           
            logits = jnp.concatenate([sum_pred_1, sum_pred_2], axis=1)
           
            loss_collection = {}

            rng, split_rng = jax.random.split(rng)
           
            """ 奖励函数损失:使用交叉熵损失训练偏好分类器 """
            label_target = jax.lax.stop_gradient(labels)  # 停止梯度传播到标签
            # 交叉熵损失:让模型预测的偏好概率接近人类标注
            # logits=[sum_r1, sum_r2], labels=[1,0]表示人类偏好片段1
            trans_loss = cross_ent_loss(logits, label_target)
            cse_loss = trans_loss

            loss_collection['trans'] = trans_loss
            return tuple(loss_collection[key] for key in self.model_keys), locals()

        # 提取当前参数
        train_params = {key: train_states[key].params for key in self.model_keys}
        # 计算损失和梯度
        (_, aux_values), grads = value_and_multi_grad(loss_fn, len(self.model_keys), has_aux=True)(train_params, rng)

        # 应用梯度更新参数
        new_train_states = {
            key: train_states[key].apply_gradients(grads=grads[i][key])
            for i, key in enumerate(self.model_keys)
        }

        # 收集训练指标
        metrics = dict(
            cse_loss=aux_values['cse_loss'],  # 交叉熵损失
            trans_loss=aux_values['trans_loss'],  # Transformer损失
        )

        return new_train_states, metrics

    def train_semi(self, labeled_batch, unlabeled_batch, lmd, tau):
        """
        半监督训练:结合标注数据和未标注数据
        
        Args:
            labeled_batch: 有人类标注的偏好数据
            unlabeled_batch: 未标注的数据(用伪标签)
            lmd: 未标注数据损失的权重
            tau: 伪标签的置信度阈值
        """
        self._total_steps += 1
        self._train_states, metrics = self._train_semi_pref_step(
            self._train_states, labeled_batch, unlabeled_batch, lmd, tau, next_rng()
        )
        return metrics

    @partial(jax.jit, static_argnames=('self'))
    def _train_semi_pref_step(self, train_states, labeled_batch, unlabeled_batch, lmd, tau, rng):
        def compute_logits(train_params, batch, rng):
            obs_1 = batch['observations']
            act_1 = batch['actions']
            obs_2 = batch['observations_2']
            act_2 = batch['actions_2']
            timestep_1 = batch['timestep_1']
            timestep_2 = batch['timestep_2']
            labels = batch['labels']
         
            B, T, _ = batch['observations'].shape
            B, T, _ = batch['actions'].shape

            rng, _ = jax.random.split(rng)
           
            trans_pred_1, _ = self.trans.apply(train_params['trans'], obs_1, act_1, timestep_1, training=True, attn_mask=None, rngs={"dropout": rng})
            trans_pred_2, _ = self.trans.apply(train_params['trans'], obs_2, act_2, timestep_2, training=True, attn_mask=None, rngs={"dropout": rng})

            if self.config.use_weighted_sum:
                trans_pred_1 = trans_pred_1["weighted_sum"]
                trans_pred_2 = trans_pred_2["weighted_sum"]
            else:
                trans_pred_1 = trans_pred_1["value"]
                trans_pred_2 = trans_pred_2["value"]

            if self.config.train_type == "mean":
                sum_pred_1 = jnp.mean(trans_pred_1.reshape(B, T), axis=1).reshape(-1, 1)
                sum_pred_2 = jnp.mean(trans_pred_2.reshape(B, T), axis=1).reshape(-1, 1)
            elif self.config.train_type == "sum":
                sum_pred_1 = jnp.sum(trans_pred_1.reshape(B, T), axis=1).reshape(-1, 1)
                sum_pred_2 = jnp.sum(trans_pred_2.reshape(B, T), axis=1).reshape(-1, 1)
            elif self.config.train_type == "last":
                sum_pred_1 = trans_pred_1.reshape(B, T)[:, -1].reshape(-1, 1)
                sum_pred_2 = trans_pred_2.reshape(B, T)[:, -1].reshape(-1, 1)
           
            logits = jnp.concatenate([sum_pred_1, sum_pred_2], axis=1)
            return logits, labels

        def loss_fn(train_params, lmd, tau, rng):
            rng, _ = jax.random.split(rng)
            logits, labels = compute_logits(train_params, labeled_batch, rng)
            u_logits, _ = compute_logits(train_params, unlabeled_batch, rng)
                        
            loss_collection = {}

            rng, split_rng = jax.random.split(rng)
            
            """ 奖励函数损失:监督损失 + 半监督损失 """
            # 1. 标注数据的监督损失
            label_target = jax.lax.stop_gradient(labels)
            trans_loss = cross_ent_loss(logits, label_target)

            # 2. 未标注数据的伪标签损失
            # 计算模型对未标注数据预测的置信度
            u_confidence = jnp.max(jax.nn.softmax(u_logits, axis=-1), axis=-1)
            # 生成伪标签(模型自己的预测)
            pseudo_labels = jnp.argmax(u_logits, axis=-1)
            pseudo_label_target = jax.lax.stop_gradient(pseudo_labels)
            
            # 只使用高置信度的伪标签(置信度 > tau)        
            loss_ = optax.softmax_cross_entropy(logits=u_logits, labels=jax.nn.one_hot(pseudo_label_target, num_classes=2))
            u_trans_loss = jnp.sum(jnp.where(u_confidence > tau, loss_, 0)) / (jnp.count_nonzero(u_confidence > tau) + 1e-4)
            u_trans_ratio = jnp.count_nonzero(u_confidence > tau) / len(u_confidence) * 100  # 使用的伪标签比例

            # 计算伪标签准确率(与真实标签对比,用于监控)
            binarized_idx = jnp.where(unlabeled_batch["labels"][:, 0] != 0.5, 1., 0.)  # 排除中性标签
            real_label = jnp.argmax(unlabeled_batch["labels"], axis=-1)
            u_trans_acc = jnp.sum(jnp.where(pseudo_label_target == real_label, 1., 0.) * binarized_idx) / jnp.sum(binarized_idx) * 100

            # 总损失 = 监督损失 + λ * 半监督损失
            loss_collection['trans'] = last_loss = trans_loss + lmd * u_trans_loss
            return tuple(loss_collection[key] for key in self.model_keys), locals()

        train_params = {key: train_states[key].params for key in self.model_keys}
        (_, aux_values), grads = value_and_multi_grad(loss_fn, len(self.model_keys), has_aux=True)(train_params, lmd, tau, rng)

        new_train_states = {
            key: train_states[key].apply_gradients(grads=grads[i][key])
            for i, key in enumerate(self.model_keys)
        }

        metrics = dict(
            trans_loss=aux_values['trans_loss'],
            u_trans_loss=aux_values['u_trans_loss'],
            last_loss=aux_values['last_loss'],
            u_trans_ratio=aux_values['u_trans_ratio'],
            u_train_acc=aux_values['u_trans_acc']
        )

        return new_train_states, metrics
   
    def train_regression(self, batch):
        self._total_steps += 1
        self._train_states, metrics = self._train_regression_step(
            self._train_states, next_rng(), batch
        )
        return metrics
   
    @partial(jax.jit, static_argnames=('self'))
    def _train_regression_step(self, train_states, rng, batch):

        def loss_fn(train_params, rng):
            observations = batch['observations']
            next_observations = batch['next_observations']
            actions = batch['actions']
            rewards = batch['rewards']
           
            in_obs = jnp.concatenate([observations, next_observations], axis=-1)

            loss_collection = {}

            rng, split_rng = jax.random.split(rng)
           
            """ reward function loss """
            rf_pred = self.rf.apply(train_params['rf'], observations, actions)
            reward_target = jax.lax.stop_gradient(rewards)
            rf_loss = mse_loss(rf_pred, reward_target)

            loss_collection['rf'] = rf_loss
            return tuple(loss_collection[key] for key in self.model_keys), locals()

        train_params = {key: train_states[key].params for key in self.model_keys}
        (_, aux_values), grads = value_and_multi_grad(loss_fn, len(self.model_keys), has_aux=True)(train_params, rng)

        new_train_states = {
            key: train_states[key].apply_gradients(grads=grads[i][key])
            for i, key in enumerate(self.model_keys)
        }

        metrics = dict(
            rf_loss=aux_values['rf_loss'],
            average_rf=aux_values['rf_pred'].mean(),
        )

        return new_train_states, metrics

    @property
    def model_keys(self):
        return self._model_keys

    @property
    def train_states(self):
        return self._train_states

    @property
    def train_params(self):
        return {key: self.train_states[key].params for key in self.model_keys}

    @property
    def total_steps(self):
        return self._total_steps
