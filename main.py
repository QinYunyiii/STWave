import math
import os
import time
import csv
import copy
import torch
import random
import argparse
import numpy as np
import configparser
from tqdm import tqdm

from lib import utils
from model.models import STWave, SplitNodeSTWave, SharedTemporalSplitSTWave
from lib.graph_utils import loadGraph
from lib.utils import log_string, loadData, _compute_loss, metric, disentangle


def _optional_path(value):
    if value is None:
        return None
    value = str(value).strip()
    if value == "" or value.lower() in ("none", "null"):
        return None
    return value


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in ("true", "1", "yes", "y", "on"):
        return True
    if value in ("false", "0", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {value}.")


def freeze_module(module):
    for param in module.parameters():
        param.requires_grad = False


def clone_state_dict_to_cpu(module):
    state = copy.deepcopy(module.state_dict())
    return {
        key: value.detach().cpu().clone() if torch.is_tensor(value) else copy.deepcopy(value)
        for key, value in state.items()
    }


def _log_or_print(message):
    if "log" in globals():
        log_string(log, message)
    else:
        print(message)


def _is_split_model_type(model_type):
    return model_type in ("split_stwave", "shared_temporal_split_stwave", "shared_temporal_split")


def _compute_delta_loss(y_true, y_predicted):
    if y_true.shape[1] < 2:
        return torch.mean(torch.abs(y_predicted - y_true))
    true_delta = y_true[:, 1:, :, :] - y_true[:, :-1, :, :]
    pred_delta = y_predicted[:, 1:, :, :] - y_predicted[:, :-1, :, :]
    return torch.mean(torch.abs(pred_delta - true_delta))


def _parse_node_tokens(tokens):
    node_ids = []
    for token in tokens:
        token = str(token).strip()
        if token == "":
            continue
        node_ids.append(int(float(token)))
    return node_ids


def load_hard_nodes(hard_nodes_file, num_nodes):
    hard_nodes_file = _optional_path(hard_nodes_file)
    if hard_nodes_file is None:
        raise ValueError("model_type=split_stwave requires hard_nodes_file, but got None.")
    if not os.path.exists(hard_nodes_file):
        raise FileNotFoundError(f"hard_nodes_file does not exist: {hard_nodes_file}")

    ext = os.path.splitext(hard_nodes_file)[1].lower()
    if ext == ".npy":
        hard_idx = np.load(hard_nodes_file).reshape(-1).tolist()
    elif ext == ".txt":
        with open(hard_nodes_file, "r") as f:
            text = f.read().replace(",", " ")
        hard_idx = _parse_node_tokens(text.split())
    elif ext == ".csv":
        with open(hard_nodes_file, "r", newline="") as f:
            rows = [row for row in csv.reader(f) if len(row) > 0]
        if len(rows) == 0:
            hard_idx = []
        else:
            header = [col.strip() for col in rows[0]]
            lower_header = [col.lower() for col in header]
            has_named_col = "node_id" in lower_header or "node" in lower_header
            if has_named_col:
                col_idx = lower_header.index("node_id") if "node_id" in lower_header else lower_header.index("node")
                data_rows = rows[1:]
            else:
                try:
                    _parse_node_tokens([rows[0][0]])
                    data_rows = rows
                except ValueError:
                    data_rows = rows[1:]
                col_idx = 0
            hard_idx = _parse_node_tokens([row[col_idx] for row in data_rows if len(row) > col_idx])
    else:
        raise ValueError(f"Unsupported hard_nodes_file extension: {ext}. Use .npy, .txt, or .csv.")

    hard_idx = sorted(set(int(x) for x in hard_idx))
    invalid = [x for x in hard_idx if x < 0 or x >= num_nodes]
    if invalid:
        raise ValueError(f"hard_idx must be 0-based and in [0, {num_nodes - 1}], invalid examples: {invalid[:10]}")

    hard_set = set(hard_idx)
    easy_idx = [i for i in range(num_nodes) if i not in hard_set]

    _log_or_print(f'Hard-node split: num_nodes={num_nodes}, num_hard={len(hard_idx)}, num_easy={len(easy_idx)}')
    _log_or_print(f'Hard-node split: first 10 hard nodes={hard_idx[:10]}')
    _log_or_print(f'Hard-node split: first 10 easy nodes={easy_idx[:10]}')

    return easy_idx, hard_idx


class Solver(object):
    DEFAULTS = {}

    def __init__(self, config):
        self.run_config = dict(config)
        self.__dict__.update(Solver.DEFAULTS, **config)

        log_string(log, '\n------------ Loading Data -------------')
        self.trainX, self.trainY, self.trainTE, \
        self.valX, self.valY, self.valTE, \
        self.testX, self.testY, self.testTE, \
        self.mean, self.std, data = loadData(
                                        self.traffic_file, self.input_len, self.output_len,
                                        self.train_ratio, self.test_ratio, log)
        self.localadj, self.spawave, self.temwave = loadGraph(self.adj_file, self.tem_adj_file, self.heads*self.dims, data, log)
        log_string(log, '------------ End -------------\n')

        self.best_epoch = 0
        self.dataset_name = self._resolve_dataset_name(self.traffic_file)
        project_root = os.path.dirname(os.path.abspath(__file__))
        self.pred_save_file = os.path.join(project_root, f'STWave_{self.dataset_name}.npz')

        self.device = torch.device(f"cuda:{self.cuda}" if torch.cuda.is_available() else "cpu")
        self.build_model()
    
    @staticmethod
    def _resolve_dataset_name(traffic_file):
        traffic_path = os.path.normpath(traffic_file)
        stem = os.path.splitext(os.path.basename(traffic_path))[0]
        parent = os.path.basename(os.path.dirname(traffic_path))
        return stem if stem else parent

    @staticmethod
    def _count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def build_model(self):
        self.model_type = getattr(self, "model_type", "stwave")
        self.hard_branch = getattr(self, "hard_branch", "temporal_only")
        self.hard_loss_alpha = float(getattr(self, "hard_loss_alpha", 0.0))
        self.loss_mode = getattr(self, "loss_mode", "all_plus_hard")
        self.hard_loss_beta = float(getattr(self, "hard_loss_beta", 1.0))
        self.hard_spike_alpha = float(getattr(self, "hard_spike_alpha", 0.0))
        self.checkpoint_metric = getattr(self, "checkpoint_metric", "all")
        self.checkpoint_hard_weight = float(getattr(self, "checkpoint_hard_weight", 1.0))
        self.optimizer_mode = getattr(self, "optimizer_mode", "single")
        self.branch_wise_early_stop = str2bool(getattr(self, "branch_wise_early_stop", True))
        self.hard_patience = int(getattr(self, "hard_patience", 10))
        self.easy_patience = int(getattr(self, "easy_patience", 20))
        self.min_delta = float(getattr(self, "min_delta", 0.0))
        self.freeze_hard_after_stop = str2bool(getattr(self, "freeze_hard_after_stop", True))
        self.save_branch_best_ckpt = str2bool(getattr(self, "save_branch_best_ckpt", True))
        self.hard_nodes_file = _optional_path(getattr(self, "hard_nodes_file", None))
        self.result_file = _optional_path(getattr(self, "result_file", None))

        num_nodes = int(self.localadj.shape[0])
        self.easy_idx = None
        self.hard_idx = None

        log_string(log, f'model_type: {self.model_type}')
        log_string(log, f'hard_branch: {self.hard_branch}')
        log_string(log, f'hard_loss_alpha: {self.hard_loss_alpha}')
        log_string(log, f'loss_mode: {self.loss_mode}')
        log_string(log, f'hard_loss_beta: {self.hard_loss_beta}')
        log_string(log, f'hard_spike_alpha: {self.hard_spike_alpha}')
        log_string(log, f'checkpoint_metric: {self.checkpoint_metric}')
        log_string(log, f'checkpoint_hard_weight: {self.checkpoint_hard_weight}')
        log_string(log, f'optimizer_mode: {self.optimizer_mode}')
        log_string(log, f'branch_wise_early_stop: {self.branch_wise_early_stop}')
        log_string(log, f'hard_patience: {self.hard_patience}')
        log_string(log, f'easy_patience: {self.easy_patience}')
        log_string(log, f'min_delta: {self.min_delta}')
        log_string(log, f'freeze_hard_after_stop: {self.freeze_hard_after_stop}')
        log_string(log, f'save_branch_best_ckpt: {self.save_branch_best_ckpt}')
        log_string(log, f'hard_nodes_file: {self.hard_nodes_file}')
        log_string(log, f'result_file: {self.result_file}')

        if self.model_type == "stwave":
            self.model = STWave(self.heads, self.dims, self.layers, self.samples,
                                self.localadj, self.spawave, self.temwave,
                                self.input_len, self.output_len)
            log_string(log, f'num_nodes: {num_nodes}')
        elif self.model_type in ("split_stwave", "shared_temporal_split_stwave", "shared_temporal_split"):
            easy_idx, hard_idx = load_hard_nodes(self.hard_nodes_file, num_nodes)
            self.easy_idx = easy_idx
            self.hard_idx = hard_idx
            hard_context_graph = None
            if self.hard_branch in ("stwave_context", "stwave_neighbor_context", "stwave_with_context", "target_context", "target_context_spatial", "hard_target_context"):
                hard_context_graph = np.load(self.adj_file)
            if self.model_type == "split_stwave":
                self.model = SplitNodeSTWave(
                    self.heads, self.dims, self.layers, self.samples,
                    self.localadj, self.spawave, self.temwave,
                    self.input_len, self.output_len,
                    easy_idx, hard_idx,
                    hard_branch=self.hard_branch,
                    hard_context_graph=hard_context_graph)
            else:
                self.model = SharedTemporalSplitSTWave(
                    self.heads, self.dims, self.layers, self.samples,
                    self.localadj, self.spawave, self.temwave,
                    self.input_len, self.output_len,
                    easy_idx, hard_idx,
                    hard_branch=self.hard_branch,
                    hard_context_graph=hard_context_graph)
            log_string(log, f'num_nodes: {num_nodes}')
            log_string(log, f'num_easy_nodes: {len(easy_idx)}')
            log_string(log, f'num_hard_nodes: {len(hard_idx)}')
            if hasattr(self.model, "num_hard_context_nodes"):
                log_string(log, f'num_hard_context_nodes: {self.model.num_hard_context_nodes}')
                log_string(log, f'num_hard_easy_context_nodes: {self.model.num_hard_easy_context_nodes}')
            if hasattr(self.model, "easy_model"):
                log_string(log, f'easy_branch_params: {self._count_parameters(self.model.easy_model)}')
                log_string(log, f'hard_branch_params: {self._count_parameters(self.model.hard_model)}')
            else:
                shared_params = (self._count_parameters(self.model.start_emb_l)
                                 + self._count_parameters(self.model.start_emb_h)
                                 + self._count_parameters(self.model.te_emb)
                                 + self._count_parameters(self.model.temporal_att)
                                 + self._count_parameters(self.model.temporal_conv))
                easy_params = self._count_parameters(self.model.easy_spatial) + self._count_parameters(self.model.easy_head)
                hard_params = self._count_parameters(self.model.hard_spatial) + self._count_parameters(self.model.hard_head)
                log_string(log, f'shared_temporal_params: {shared_params}')
                log_string(log, f'easy_branch_params: {easy_params}')
                log_string(log, f'hard_branch_params: {hard_params}')
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

        log_string(log, f'total_params: {self._count_parameters(self.model)}')
        self.model = self.model.to(self.device)
        self._build_optimizers()

    def _adam(self, params, lr=None):
        params = [param for param in params if param.requires_grad]
        if len(params) == 0:
            return None
        return torch.optim.Adam(params, lr=self.learning_rate if lr is None else lr)

    def _build_optimizers(self, easy_lr=None, hard_lr=None, model_lr=None):
        optimizer_mode = str(self.optimizer_mode).lower()
        self.easy_optimizer = None
        self.hard_optimizer = None
        self.optimizer = None

        if optimizer_mode == "separate":
            if self.model_type != "split_stwave" or not hasattr(self.model, "easy_model") or not hasattr(self.model, "hard_model"):
                raise ValueError("optimizer_mode=separate requires model_type=split_stwave with easy_model and hard_model.")
            self.easy_optimizer = self._adam(self.model.easy_model.parameters(), easy_lr)
            self.hard_optimizer = self._adam(self.model.hard_model.parameters(), hard_lr)
            self.optimizers = [optimizer for optimizer in (self.easy_optimizer, self.hard_optimizer) if optimizer is not None]
            if len(self.optimizers) == 0:
                raise ValueError("No trainable parameters remain for optimizer_mode=separate.")
            log_string(log, "Using separate optimizers for easy_model and hard_model.")
        elif optimizer_mode == "single":
            self.optimizer = self._adam(self.model.parameters(), model_lr)
            if self.optimizer is None:
                raise ValueError("No trainable parameters remain for optimizer_mode=single.")
            self.optimizers = [self.optimizer]
            log_string(log, "Using one optimizer for the whole model.")
        else:
            raise ValueError(f"Unsupported optimizer_mode: {self.optimizer_mode}")

        self.lr_schedulers = [
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min', factor=0.1, patience=20,
                threshold=0.001, threshold_mode='rel',
                cooldown=0, min_lr=2e-6, eps=1e-08)
            for optimizer in self.optimizers
        ]
        self.easy_lr_scheduler = self.lr_schedulers[0] if self.easy_optimizer is not None else None
        if self.hard_optimizer is not None:
            hard_pos = 1 if self.easy_optimizer is not None else 0
            self.hard_lr_scheduler = self.lr_schedulers[hard_pos]
        else:
            self.hard_lr_scheduler = None
        self.lr_scheduler = self.lr_schedulers[0]

    def _optimizer_lr_text(self):
        if str(self.optimizer_mode).lower() == "separate":
            easy_lr = "stopped" if self.easy_optimizer is None else "%.6f" % self.easy_optimizer.param_groups[0]['lr']
            hard_lr = "stopped" if self.hard_optimizer is None else "%.6f" % self.hard_optimizer.param_groups[0]['lr']
            return f"easy {easy_lr}, hard {hard_lr}"
        return "%.6f" % self.optimizer.param_groups[0]['lr']

    def _branch_modules(self):
        if self.model_type != "split_stwave" or not hasattr(self.model, "easy_model") or not hasattr(self.model, "hard_model"):
            raise ValueError("Branch-wise early stopping requires split_stwave with easy_model and hard_model.")
        return self.model.easy_model, self.model.hard_model

    def _is_branchwise_active(self):
        return bool(self.branch_wise_early_stop) and self.model_type == "split_stwave"

    def _rebuild_optimizer_after_freeze(self):
        if str(self.optimizer_mode).lower() == "separate":
            easy_lr = self.easy_optimizer.param_groups[0]['lr'] if self.easy_optimizer is not None else self.learning_rate
            hard_lr = self.hard_optimizer.param_groups[0]['lr'] if self.hard_optimizer is not None else self.learning_rate
            self._build_optimizers(easy_lr=easy_lr, hard_lr=hard_lr)
        else:
            model_lr = self.optimizer.param_groups[0]['lr'] if self.optimizer is not None else self.learning_rate
            self._build_optimizers(model_lr=model_lr)

    def _step_schedulers(self, val_score, val_easy_mae=None, val_hard_mae=None, branchwise_active=False, hard_stopped=False):
        if branchwise_active and str(self.optimizer_mode).lower() == "separate":
            if self.easy_lr_scheduler is not None and val_easy_mae is not None:
                self.easy_lr_scheduler.step(val_easy_mae)
            if self.hard_lr_scheduler is not None and val_hard_mae is not None and not hard_stopped:
                self.hard_lr_scheduler.step(val_hard_mae)
            return
        for scheduler in self.lr_schedulers:
            scheduler.step(val_score)

    def _save_branchwise_checkpoint(self, best_easy_state, best_hard_state, best_easy_mae, best_hard_mae, best_all_mae, best_easy_epoch, best_hard_epoch):
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "easy_branch_state_dict": best_easy_state,
            "hard_branch_state_dict": best_hard_state,
            "best_easy_mae": best_easy_mae,
            "best_hard_mae": best_hard_mae,
            "best_all_mae": best_all_mae,
            "best_easy_epoch": best_easy_epoch,
            "best_hard_epoch": best_hard_epoch,
            "branch_wise_early_stop": True,
            "config": dict(getattr(self, "run_config", {})),
        }
        if self.save_branch_best_ckpt:
            torch.save(checkpoint, self.model_file)
        else:
            torch.save(self.model.state_dict(), self.model_file)

    def _split_metrics(self, pred, label, stage, log_metrics=True):
        mae_all, rmse_all, mape_all = metric(pred, label)

        if _is_split_model_type(self.model_type):
            if log_metrics:
                log_string(log, f'{stage} All, mae: {mae_all:.4f}, rmse: {rmse_all:.4f}, mape: {mape_all:.4f}')
            easy_idx = np.asarray(self.easy_idx, dtype=np.int64)
            hard_idx = np.asarray(self.hard_idx, dtype=np.int64)

            mae_easy, rmse_easy, mape_easy = metric(pred[:, :, easy_idx, :], label[:, :, easy_idx, :])
            mae_hard, rmse_hard, mape_hard = metric(pred[:, :, hard_idx, :], label[:, :, hard_idx, :])

            if log_metrics:
                log_string(log, f'{stage} Easy, mae: {mae_easy:.4f}, rmse: {rmse_easy:.4f}, mape: {mape_easy:.4f}')
                log_string(log, f'{stage} Hard, mae: {mae_hard:.4f}, rmse: {rmse_hard:.4f}, mape: {mape_hard:.4f}')

            return (np.array([mae_all, mae_easy, mae_hard]),
                    np.array([rmse_all, rmse_easy, rmse_hard]),
                    np.array([mape_all, mape_easy, mape_hard]))

        if log_metrics:
            log_string(log, 'average, mae: %.4f, rmse: %.4f, mape: %.4f' % (mae_all, rmse_all, mape_all))
        return np.array([mae_all]), np.array([rmse_all]), np.array([mape_all])

    def _checkpoint_score(self, mae):
        if not _is_split_model_type(self.model_type):
            return float(mae[0])
        metric_name = str(self.checkpoint_metric).lower()
        if metric_name == "all":
            return float(mae[0])
        if metric_name == "easy":
            return float(mae[1])
        if metric_name == "hard":
            return float(mae[2])
        if metric_name in ("easy_hard_weighted", "weighted"):
            return float(mae[1] + self.checkpoint_hard_weight * mae[2])
        if metric_name in ("mean_easy_hard", "weighted_mean"):
            return float((mae[1] + self.checkpoint_hard_weight * mae[2]) / (1.0 + self.checkpoint_hard_weight))
        raise ValueError(f"Unsupported checkpoint_metric: {self.checkpoint_metric}")

    def vali(self, log_metrics=True):
        self.model.eval()
        num_val = self.valX.shape[0]
        pred = []
        label = []

        num_batch = math.ceil(num_val / self.batch_size)
        with torch.no_grad():
            for batch_idx in range(num_batch):
                if isinstance(self.model, torch.nn.Module):
                    start_idx = batch_idx * self.batch_size
                    end_idx = min(num_val, (batch_idx + 1) * self.batch_size)

                    XL, XH = disentangle(self.valX[start_idx : end_idx], self.wave, self.level)
                    Y = self.valY[start_idx : end_idx]
                    TE = torch.from_numpy(self.valTE[start_idx : end_idx,:,0,:]).to(self.device)
                    XL, XH = torch.from_numpy((XL-self.mean)/self.std).float().to(self.device), torch.from_numpy((XH-self.mean)/self.std).float().to(self.device)

                    y_hat, _ = self.model(XL, XH, TE)

                    pred.append(y_hat.cpu().numpy()*self.std+self.mean)
                    label.append(Y)
        
        pred = np.concatenate(pred, axis = 0)
        label = np.concatenate(label, axis = 0)

        return self._split_metrics(pred, label, "Validation", log_metrics=log_metrics)

    def train(self):
        log_string(log, "======================TRAIN MODE======================")
        branchwise_active = self._is_branchwise_active()
        if bool(self.branch_wise_early_stop) and _is_split_model_type(self.model_type) and not branchwise_active:
            log_string(log, "[Branch-wise Early Stop] Disabled because this model does not expose independent easy_model/hard_model branches.")

        min_loss = float('inf')
        no_improve_epochs = 0
        patience = max(0, int(self.early_stop_patience))
        min_delta = float(self.early_stop_min_delta)
        branch_min_delta = float(self.min_delta)
        log_string(log, f'Early stopping: patience={patience}, min_delta={min_delta}')
        if branchwise_active:
            self._branch_modules()
            log_string(log, f'Branch-wise early stopping: hard_patience={self.hard_patience}, easy_patience={self.easy_patience}, min_delta={branch_min_delta}, freeze_hard_after_stop={self.freeze_hard_after_stop}')

        best_hard_mae = float("inf")
        best_easy_mae = float("inf")
        best_all_mae = float("inf")
        best_hard_epoch = -1
        best_easy_epoch = -1
        hard_bad_epochs = 0
        easy_bad_epochs = 0
        hard_stopped = False
        best_hard_state = None
        best_easy_state = None

        num_train = self.trainX.shape[0]
        train_start = time.time()

        for epoch in range(1, self.max_epoch + 1):
            self.model.train()
            train_l_sum, train_all_sum, train_low_sum = 0.0, 0.0, 0.0
            train_easy_sum, train_easy_low_sum, train_hard_sum, train_hard_low_sum = 0.0, 0.0, 0.0, 0.0
            train_spike_sum, n, batch_count, start = 0.0, 0, 0, time.time()
            permutation = np.random.permutation(num_train)
            self.trainX = self.trainX[permutation]
            self.trainY = self.trainY[permutation]
            self.trainTE = self.trainTE[permutation]
            num_batch = math.ceil(num_train / self.batch_size)

            for batch_idx in range(num_batch):
                start_idx = batch_idx * self.batch_size
                end_idx = min(num_train, (batch_idx + 1) * self.batch_size)

                XL, XH = disentangle(self.trainX[start_idx: end_idx], self.wave, self.level)
                YL, _ = disentangle(self.trainY[start_idx: end_idx], self.wave, self.level)
                Y = torch.from_numpy(self.trainY[start_idx: end_idx]).float().to(self.device)
                TE = torch.from_numpy(self.trainTE[start_idx: end_idx, :, 0, :]).to(self.device)
                XL = torch.from_numpy((XL - self.mean) / self.std).float().to(self.device)
                XH = torch.from_numpy((XH - self.mean) / self.std).float().to(self.device)
                YL = torch.from_numpy(YL).float().to(self.device)

                for optimizer in self.optimizers:
                    optimizer.zero_grad()

                y_hat, y_hat_l = self.model(XL, XH, TE)

                pred = y_hat * self.std + self.mean
                pred_l = y_hat_l * self.std + self.mean
                loss_all = _compute_loss(Y, pred)
                loss_low = _compute_loss(YL, pred_l)
                loss_easy = None
                loss_easy_low = None
                loss_hard = None
                loss_hard_low = None
                loss_spike = None

                use_branch_loss = _is_split_model_type(self.model_type) and (
                    self.loss_mode in ("branch_separate", "branch_separate_spike") or branchwise_active)

                if use_branch_loss:
                    easy_idx = torch.LongTensor(self.easy_idx).to(self.device)
                    hard_idx = torch.LongTensor(self.hard_idx).to(self.device)
                    loss_easy = _compute_loss(Y[:, :, easy_idx, :], pred[:, :, easy_idx, :])
                    loss_easy_low = _compute_loss(YL[:, :, easy_idx, :], pred_l[:, :, easy_idx, :])
                    loss_hard = _compute_loss(Y[:, :, hard_idx, :], pred[:, :, hard_idx, :])
                    loss_hard_low = _compute_loss(YL[:, :, hard_idx, :], pred_l[:, :, hard_idx, :])
                    hard_objective = loss_hard + loss_hard_low
                    if self.loss_mode == "branch_separate_spike" and self.hard_spike_alpha > 0:
                        loss_spike = _compute_delta_loss(Y[:, :, hard_idx, :], pred[:, :, hard_idx, :])
                        hard_objective = hard_objective + self.hard_spike_alpha * loss_spike
                    easy_objective = loss_easy + loss_easy_low
                    if branchwise_active and hard_stopped:
                        loss = easy_objective
                    else:
                        loss = easy_objective + self.hard_loss_beta * hard_objective
                else:
                    loss = loss_all + loss_low
                    if _is_split_model_type(self.model_type) and self.hard_loss_alpha > 0:
                        hard_idx = torch.LongTensor(self.hard_idx).to(self.device)
                        loss_hard = _compute_loss(Y[:, :, hard_idx, :], pred[:, :, hard_idx, :])
                        loss = loss + self.hard_loss_alpha * loss_hard

                loss.backward()
                trainable_params = [param for param in self.model.parameters() if param.requires_grad]
                if trainable_params:
                    torch.nn.utils.clip_grad_norm_(trainable_params, 5)
                for optimizer in self.optimizers:
                    optimizer.step()

                train_l_sum += loss.detach().cpu().item()
                train_all_sum += loss_all.detach().cpu().item()
                train_low_sum += loss_low.detach().cpu().item()
                if loss_easy is not None:
                    train_easy_sum += loss_easy.detach().cpu().item()
                if loss_easy_low is not None:
                    train_easy_low_sum += loss_easy_low.detach().cpu().item()
                if loss_hard is not None:
                    train_hard_sum += loss_hard.detach().cpu().item()
                if loss_hard_low is not None:
                    train_hard_low_sum += loss_hard_low.detach().cpu().item()
                if loss_spike is not None:
                    train_spike_sum += loss_spike.detach().cpu().item()

                n += Y.shape[0]
                batch_count += 1

            train_time = time.time() - start
            val_start = time.time()
            mae, rmse, mape = self.vali(log_metrics=False)
            val_time = time.time() - val_start
            val_score = self._checkpoint_score(mae)
            val_all_mae = float(mae[0])
            val_easy_mae = float(mae[1]) if _is_split_model_type(self.model_type) else val_all_mae
            val_hard_mae = float(mae[2]) if _is_split_model_type(self.model_type) else val_all_mae

            if branchwise_active:
                if val_all_mae < best_all_mae - branch_min_delta:
                    best_all_mae = val_all_mae

                easy_model, hard_model = self._branch_modules()
                if val_hard_mae < best_hard_mae - branch_min_delta:
                    best_hard_mae = val_hard_mae
                    best_hard_epoch = epoch
                    best_hard_state = clone_state_dict_to_cpu(hard_model)
                    hard_bad_epochs = 0
                else:
                    hard_bad_epochs += 1

                if val_easy_mae < best_easy_mae - branch_min_delta:
                    best_easy_mae = val_easy_mae
                    best_easy_epoch = epoch
                    best_easy_state = clone_state_dict_to_cpu(easy_model)
                    easy_bad_epochs = 0
                else:
                    easy_bad_epochs += 1

            self._step_schedulers(
                val_score,
                val_easy_mae=val_easy_mae,
                val_hard_mae=val_hard_mae,
                branchwise_active=branchwise_active,
                hard_stopped=hard_stopped)

            epoch_time = train_time + val_time
            avg_epoch_time = (time.time() - train_start) / epoch
            eta_finish = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time() + avg_epoch_time * (self.max_epoch - epoch)))
            lr_text = self._optimizer_lr_text()
            train_msg = ('epoch %d/%d, lr %s, loss_all %.4f, loss_low %.4f, total_loss %.4f'
                         % (epoch, self.max_epoch, lr_text,
                            train_all_sum / batch_count, train_low_sum / batch_count,
                            train_l_sum / batch_count))
            if _is_split_model_type(self.model_type) and (self.loss_mode in ("branch_separate", "branch_separate_spike") or branchwise_active):
                train_msg += ', loss_easy %.4f, loss_easy_low %.4f, loss_hard %.4f, loss_hard_low %.4f' % (
                    train_easy_sum / batch_count, train_easy_low_sum / batch_count,
                    train_hard_sum / batch_count, train_hard_low_sum / batch_count)
                if self.loss_mode == "branch_separate_spike" and self.hard_spike_alpha > 0:
                    train_msg += ', loss_hard_spike %.4f' % (train_spike_sum / batch_count)
            elif _is_split_model_type(self.model_type) and self.hard_loss_alpha > 0:
                train_msg += ', loss_hard %.4f' % (train_hard_sum / batch_count)
            train_msg += ', val_all_mae %.4f, val_all_rmse %.4f, val_all_mape %.4f' % (mae[0], rmse[0], mape[0])
            if _is_split_model_type(self.model_type):
                train_msg += ', val_easy_mae %.4f, val_hard_mae %.4f' % (mae[1], mae[2])

            if branchwise_active:
                train_msg += ', best_easy_mae %.4f at epoch %d, best_hard_mae %.4f at epoch %d' % (
                    best_easy_mae, best_easy_epoch, best_hard_mae, best_hard_epoch)
                train_msg += ', hard_bad_epochs %d, easy_bad_epochs %d, hard_stopped %s' % (
                    hard_bad_epochs, easy_bad_epochs, hard_stopped)
            train_msg += ', train_time %.1f sec, val_time %.1f sec, epoch_time %.1f sec, eta_finish %s' % (train_time, val_time, epoch_time, eta_finish)
            train_msg += ', checkpoint_score %.4f' % val_score

            if branchwise_active:
                log_string(log, train_msg)
                if (not hard_stopped) and hard_bad_epochs >= self.hard_patience:
                    if best_hard_state is None:
                        best_hard_state = clone_state_dict_to_cpu(self.model.hard_model)
                        best_hard_epoch = epoch
                        best_hard_mae = val_hard_mae
                    self.model.hard_model.load_state_dict(best_hard_state)
                    if self.freeze_hard_after_stop:
                        freeze_module(self.model.hard_model)
                        hard_stopped = True
                        self._rebuild_optimizer_after_freeze()
                    else:
                        hard_stopped = True
                    log_string(log, '[Branch-wise Early Stop] Hard branch stopped at epoch %d. Best hard epoch = %d, best hard MAE = %.6f' % (
                        epoch, best_hard_epoch, best_hard_mae))

                if easy_bad_epochs >= self.easy_patience:
                    log_string(log, '[Branch-wise Early Stop] Easy branch early stopped at epoch %d. Best easy epoch = %d, best easy MAE = %.6f' % (
                        epoch, best_easy_epoch, best_easy_mae))
                    break
                continue

            improved = val_score < (min_loss - min_delta)
            if improved:
                self.best_epoch = epoch
                min_loss = val_score
                no_improve_epochs = 0
                torch.save(self.model.state_dict(), self.model_file)
                train_msg += ', best yes'
            else:
                no_improve_epochs += 1
                train_msg += f', best no, no_improve {no_improve_epochs}, best_score {min_loss:.4f}'
            log_string(log, train_msg)
            if not improved:
                if patience > 0 and no_improve_epochs >= patience:
                    log_string(log, f'Early stopping at epoch {epoch}. Best epoch: {self.best_epoch}, best score: {min_loss:.4f}')
                    break

        if branchwise_active:
            easy_model, hard_model = self._branch_modules()
            if best_easy_state is None:
                best_easy_state = clone_state_dict_to_cpu(easy_model)
                best_easy_epoch = epoch
                best_easy_mae = val_easy_mae
            if best_hard_state is None:
                best_hard_state = clone_state_dict_to_cpu(hard_model)
                best_hard_epoch = epoch
                best_hard_mae = val_hard_mae
            hard_model.load_state_dict(best_hard_state)
            easy_model.load_state_dict(best_easy_state)
            self.best_epoch = best_easy_epoch
            self._save_branchwise_checkpoint(
                best_easy_state, best_hard_state,
                best_easy_mae, best_hard_mae, best_all_mae,
                best_easy_epoch, best_hard_epoch)
            log_string(log, 'Final Branch-wise Checkpoint:')
            log_string(log, f'Best Easy Epoch: {best_easy_epoch}')
            log_string(log, f'Best Easy MAE: {best_easy_mae:.6f}')
            log_string(log, f'Best Hard Epoch: {best_hard_epoch}')
            log_string(log, f'Best Hard MAE: {best_hard_mae:.6f}')
            log_string(log, f'Saved to: {self.model_file}')
        else:
            log_string(log, f'Best epoch is: {self.best_epoch}')

    def test(self):
        log_string(log, "======================TEST MODE======================")
        checkpoint = torch.load(self.model_file, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            log_string(log, "Loaded branch-wise checkpoint model_state_dict for TEST.")
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
        self.model.eval()
        num_val = self.testX.shape[0]
        pred = []
        label = []

        num_batch = math.ceil(num_val / self.batch_size)
        with torch.no_grad():
            for batch_idx in range(num_batch):
                if isinstance(self.model, torch.nn.Module):
                    start_idx = batch_idx * self.batch_size
                    end_idx = min(num_val, (batch_idx + 1) * self.batch_size)

                    XL, XH = disentangle(self.testX[start_idx : end_idx], self.wave, self.level)
                    Y = self.testY[start_idx : end_idx]
                    TE = torch.from_numpy(self.testTE[start_idx : end_idx,:,0,:]).to(self.device)
                    XL, XH = torch.from_numpy((XL-self.mean)/self.std).float().to(self.device), torch.from_numpy((XH-self.mean)/self.std).float().to(self.device)

                    y_hat, _ = self.model(XL, XH, TE)

                    pred.append(y_hat.cpu().numpy()*self.std+self.mean)
                    label.append(Y)
        
        pred = np.concatenate(pred, axis = 0)
        label = np.concatenate(label, axis = 0)

        pred_save_file = self.result_file if self.result_file is not None else self.pred_save_file
        np.savez(pred_save_file, preds=pred.astype(np.float32), trues=label.astype(np.float32))
        log_string(log, f'Saved TEST predictions to: {pred_save_file}')

        return self._split_metrics(pred, label, "Test")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help='configuration file')
    args, _ = parser.parse_known_args()
    config = configparser.ConfigParser()
    config.read(args.config)

    parser.add_argument('--cuda', type=str, default=config['train']['cuda'])
    parser.add_argument('--seed', type = int, default = config['train']['seed'])
    parser.add_argument('--batch_size', type = int, default = config['train']['batch_size'])
    parser.add_argument('--max_epoch', type = int, default = config['train']['max_epoch'])
    parser.add_argument('--learning_rate', type=float, default = config['train']['learning_rate'])
    parser.add_argument('--early_stop_patience', type=int, default=config.getint('train', 'early_stop_patience', fallback=20))
    parser.add_argument('--early_stop_min_delta', type=float, default=config.getfloat('train', 'early_stop_min_delta', fallback=0.0))

    parser.add_argument('--input_len', type = int, default = config['data']['input_len'])
    parser.add_argument('--output_len', type = int, default = config['data']['output_len'])
    parser.add_argument('--train_ratio', type = float, default = config['data']['train_ratio'])
    parser.add_argument('--val_ratio', type = float, default = config['data']['val_ratio'])
    parser.add_argument('--test_ratio', type = float, default = config['data']['test_ratio'])

    parser.add_argument('--dims', type = int, default = config['param']['dims'])
    parser.add_argument('--heads', type = int, default = config['param']['heads'])
    parser.add_argument('--layers', type = int, default = config['param']['layers'])
    parser.add_argument('--wave', default = config['param']['wave'])
    parser.add_argument('--level', type = int, default = config['param']['level'])
    parser.add_argument('--samples', type = float, default = config['param']['samples'])
    parser.add_argument('--model_type', default = config.get('param', 'model_type', fallback='stwave'))
    parser.add_argument('--hard_branch', default = config.get('param', 'hard_branch', fallback='temporal_only'))
    parser.add_argument('--hard_loss_alpha', type = float, default = config.getfloat('param', 'hard_loss_alpha', fallback=0.0))
    parser.add_argument('--loss_mode', default = config.get('param', 'loss_mode', fallback='all_plus_hard'))
    parser.add_argument('--hard_loss_beta', type = float, default = config.getfloat('param', 'hard_loss_beta', fallback=1.0))
    parser.add_argument('--hard_spike_alpha', type = float, default = config.getfloat('param', 'hard_spike_alpha', fallback=0.0))
    parser.add_argument('--checkpoint_metric', default = config.get('param', 'checkpoint_metric', fallback='all'))
    parser.add_argument('--checkpoint_hard_weight', type = float, default = config.getfloat('param', 'checkpoint_hard_weight', fallback=1.0))
    parser.add_argument('--optimizer_mode', default = config.get('param', 'optimizer_mode', fallback='single'))
    parser.add_argument('--branch_wise_early_stop', type = str2bool, default = config.getboolean('param', 'branch_wise_early_stop', fallback=True))
    parser.add_argument('--hard_patience', type = int, default = config.getint('param', 'hard_patience', fallback=10))
    parser.add_argument('--easy_patience', type = int, default = config.getint('param', 'easy_patience', fallback=20))
    parser.add_argument('--min_delta', type = float, default = config.getfloat('param', 'min_delta', fallback=0.0))
    parser.add_argument('--freeze_hard_after_stop', type = str2bool, default = config.getboolean('param', 'freeze_hard_after_stop', fallback=True))
    parser.add_argument('--save_branch_best_ckpt', type = str2bool, default = config.getboolean('param', 'save_branch_best_ckpt', fallback=True))

    parser.add_argument('--traffic_file', default = config['file']['traffic'])
    parser.add_argument('--adj_file', default = config['file']['adj'])
    parser.add_argument('--tem_adj_file', default = config['file']['temadj'])
    parser.add_argument('--model_file', default = config['file']['model'])
    parser.add_argument('--log_file', default = config['file']['log'])
    parser.add_argument('--hard_nodes_file', default = config.get('file', 'hard_nodes_file', fallback=None))
    parser.add_argument('--result_file', default = config.get('file', 'result_file', fallback=None))

    args = parser.parse_args()
    args.hard_nodes_file = _optional_path(args.hard_nodes_file)
    args.result_file = _optional_path(args.result_file)

    if args.input_len != 12 or args.output_len != 12:
        raise ValueError(f'Require input_len=12 and output_len=12, but got input_len={args.input_len}, output_len={args.output_len}.')
    if args.model_type == "split_stwave":
        if args.hard_nodes_file is None:
            raise ValueError("model_type=split_stwave requires hard_nodes_file.")
        if not os.path.exists(args.hard_nodes_file):
            raise FileNotFoundError(f"hard_nodes_file does not exist: {args.hard_nodes_file}")

    log = open(args.log_file, 'w')

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
    
    log_string(log, '------------ Options -------------')
    for k, v in vars(args).items():
        log_string(log, '%s: %s' % (str(k), str(v)))
    log_string(log, '-------------- End ----------------')

    solver = Solver(vars(args))

    solver.train()
    solver.test()
    
