import math
import os
import time
import torch
import random
import argparse
import numpy as np
import configparser
from tqdm import tqdm

from lib import utils
from model.models import STWave
from lib.graph_utils import loadGraph
from lib.utils import log_string, loadData, _compute_loss, metric, disentangle


class Solver(object):
    DEFAULTS = {}

    def __init__(self, config):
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

    def build_model(self):
        self.model = STWave(self.heads, self.dims, self.layers, self.samples,
                            self.localadj, self.spawave, self.temwave,
                            self.input_len, self.output_len).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(),
                                        lr=self.learning_rate)
        self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer,
                                        mode='min', factor=0.1, patience=20,    
                                        verbose=False, threshold=0.001, threshold_mode='rel',
                                        cooldown=0, min_lr=2e-6, eps=1e-08)

    def vali(self):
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

        maes = []
        rmses = []
        mapes = []

        # for i in range(pred.shape[1]):
        #     mae, rmse , mape = metric(pred[:,i,:], label[:,i,:])
        #     maes.append(mae)
        #     rmses.append(rmse)
        #     mapes.append(mape)
        #     log_string(log,'step %d, mae: %.4f, rmse: %.4f, mape: %.4f' % (i+1, mae, rmse, mape))
        
        mae, rmse, mape = metric(pred, label)
        maes.append(mae)
        rmses.append(rmse)
        mapes.append(mape)
        log_string(log, 'average, mae: %.4f, rmse: %.4f, mape: %.4f' % (mae, rmse, mape))
        
        return np.stack(maes, 0), np.stack(rmses, 0), np.stack(mapes, 0)

    def train(self):
        log_string(log, "======================TRAIN MODE======================")
        min_loss = float('inf')
        no_improve_epochs = 0
        patience = max(0, int(self.early_stop_patience))
        min_delta = float(self.early_stop_min_delta)
        log_string(log, f'Early stopping: patience={patience}, min_delta={min_delta}')
        num_train = self.trainX.shape[0]

        for epoch in tqdm(range(1,self.max_epoch+1)):
            self.model.train()
            train_l_sum, train_acc_sum, n, batch_count, start = 0.0, 0.0, 0, 0, time.time()
            permutation = np.random.permutation(num_train)
            self.trainX = self.trainX[permutation]
            self.trainY = self.trainY[permutation]
            self.trainTE = self.trainTE[permutation]
            num_batch = math.ceil(num_train / self.batch_size)
            with tqdm(total=num_batch) as pbar:
                for batch_idx in range(num_batch):
                    start_idx = batch_idx * self.batch_size
                    end_idx = min(num_train, (batch_idx + 1) * self.batch_size)

                    # disentangle x -> xl, xh
                    XL, XH = disentangle(self.trainX[start_idx : end_idx], self.wave, self.level)
                    YL, _ = disentangle(self.trainY[start_idx : end_idx], self.wave, self.level)
                    Y = torch.from_numpy(self.trainY[start_idx : end_idx]).float().to(self.device)
                    TE = torch.from_numpy(self.trainTE[start_idx : end_idx,:,0,:]).to(self.device)
                    XL, XH, YL = torch.from_numpy((XL-self.mean)/self.std).float().to(self.device), torch.from_numpy((XH-self.mean)/self.std).float().to(self.device), torch.from_numpy(YL).float().to(self.device)
                    
                    self.optimizer.zero_grad()

                    y_hat, y_hat_l = self.model(XL, XH, TE)

                    loss = _compute_loss(Y, y_hat*self.std+self.mean) + _compute_loss(YL, y_hat_l*self.std+self.mean)

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5)
                    self.optimizer.step()
                    
                    train_l_sum += loss.cpu().item()

                    n += Y.shape[0]
                    batch_count += 1
                    pbar.update(1)
            log_string(log, 'epoch %d, lr %.6f, loss %.4f, time %.1f sec'
                % (epoch, self.optimizer.param_groups[0]['lr'], train_l_sum / batch_count, time.time() - start))
            mae, rmse, mape = self.vali()
            val_mae = float(mae[-1])
            self.lr_scheduler.step(val_mae)
            if val_mae < (min_loss - min_delta):
                self.best_epoch = epoch
                min_loss = val_mae
                no_improve_epochs = 0
                torch.save(self.model.state_dict(), self.model_file)
            else:
                no_improve_epochs += 1
                log_string(log, f'No MAE improvement for {no_improve_epochs} epoch(s). Best: {min_loss:.4f}')
                if patience > 0 and no_improve_epochs >= patience:
                    log_string(log, f'Early stopping at epoch {epoch}. Best epoch: {self.best_epoch}, best MAE: {min_loss:.4f}')
                    break
        
        log_string(log, f'Best epoch is: {self.best_epoch}')

    def test(self):
        log_string(log, "======================TEST MODE======================")
        self.model.load_state_dict(torch.load(self.model_file))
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

        np.savez(self.pred_save_file, preds=pred.astype(np.float32), trues=label.astype(np.float32))
        log_string(log, f'Saved TEST predictions to: {self.pred_save_file}')

        maes = []
        rmses = []
        mapes = []

        # for i in range(pred.shape[1]):
        #     mae, rmse , mape = metric(pred[:,i,:], label[:,i,:])
        #     maes.append(mae)
        #     rmses.append(rmse)
        #     mapes.append(mape)
        #     log_string(log,'step %d, mae: %.4f, rmse: %.4f, mape: %.4f' % (i+1, mae, rmse, mape))
        
        mae, rmse, mape = metric(pred, label)
        maes.append(mae)
        rmses.append(rmse)
        mapes.append(mape)
        log_string(log, 'average, mae: %.4f, rmse: %.4f, mape: %.4f' % (mae, rmse, mape))
        
        return np.stack(maes, 0), np.stack(rmses, 0), np.stack(mapes, 0)
        
        return mae, rmse, mape

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help='configuration file')
    args = parser.parse_args()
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

    parser.add_argument('--traffic_file', default = config['file']['traffic'])
    parser.add_argument('--adj_file', default = config['file']['adj'])
    parser.add_argument('--tem_adj_file', default = config['file']['temadj'])
    parser.add_argument('--model_file', default = config['file']['model'])
    parser.add_argument('--log_file', default = config['file']['log'])

    args = parser.parse_args()

    if args.input_len != 12 or args.output_len != 12:
        raise ValueError(f'Require input_len=12 and output_len=12, but got input_len={args.input_len}, output_len={args.output_len}.')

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
    
