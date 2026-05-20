import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def build_group_localadj(full_localadj, group_idx):
    group_idx = np.asarray(group_idx, dtype=np.int64).reshape(-1)
    full_localadj = np.asarray(full_localadj, dtype=np.int64)
    if group_idx.size == 0:
        raise ValueError("group_idx must contain at least one node.")
    if full_localadj.ndim != 2:
        raise ValueError(f"full_localadj must be 2-D, got shape {full_localadj.shape}.")

    old_to_new = {int(old): new for new, old in enumerate(group_idx.tolist())}
    group_set = set(old_to_new.keys())
    K = full_localadj.shape[1]
    group_localadj = np.zeros((group_idx.size, K), dtype=full_localadj.dtype)

    for new_i, old_i in enumerate(group_idx.tolist()):
        neighbors = []
        for old_neighbor in full_localadj[int(old_i)].tolist():
            old_neighbor = int(old_neighbor)
            if old_neighbor in group_set:
                neighbors.append(old_to_new[old_neighbor])
        if len(neighbors) < K:
            neighbors.extend([new_i] * (K - len(neighbors)))
        group_localadj[new_i] = np.asarray(neighbors[:K], dtype=full_localadj.dtype)

    return group_localadj


def build_group_wave(wave, group_idx):
    group_idx = np.asarray(group_idx, dtype=np.int64).reshape(-1)
    eigvalue = _to_numpy(wave[0])
    eigvec = _to_numpy(wave[1])
    # This is an approximate subgraph positional encoding by slicing eigenvectors
    # from the full graph. For more rigorous experiments, recompute eigenvectors
    # on the induced subgraph.
    group_eigvec = eigvec[group_idx]
    return [eigvalue, group_eigvec]


def build_group_graph_inputs(localadj, spawave, temwave, group_idx):
    group_localadj = build_group_localadj(localadj, group_idx)
    group_spawave = build_group_wave(spawave, group_idx)
    group_temwave = build_group_wave(temwave, group_idx)
    return group_localadj, group_spawave, group_temwave


def build_context_idx_from_localadj(context_graph, target_idx):
    target_idx = np.asarray(target_idx, dtype=np.int64).reshape(-1)
    context_graph = np.asarray(context_graph)
    if target_idx.size == 0:
        raise ValueError("target_idx must contain at least one node.")
    if context_graph.ndim != 2:
        raise ValueError(f"context_graph must be 2-D, got shape {context_graph.shape}.")

    num_nodes = context_graph.shape[0]
    context_set = set(target_idx.tolist())
    use_adjacency_matrix = context_graph.shape[0] == context_graph.shape[1]
    if use_adjacency_matrix:
        for old_i in target_idx.tolist():
            if old_i < 0 or old_i >= num_nodes:
                raise ValueError(f"target node index {old_i} is out of range [0, {num_nodes - 1}].")
            row_neighbors = np.flatnonzero(context_graph[int(old_i)] != 0).tolist()
            col_neighbors = np.flatnonzero(context_graph[:, int(old_i)] != 0).tolist()
            context_set.update(int(old_neighbor) for old_neighbor in row_neighbors + col_neighbors)
    else:
        context_graph = context_graph.astype(np.int64)
        for old_i in target_idx.tolist():
            if old_i < 0 or old_i >= num_nodes:
                raise ValueError(f"target node index {old_i} is out of range [0, {num_nodes - 1}].")
            for old_neighbor in context_graph[int(old_i)].tolist():
                old_neighbor = int(old_neighbor)
                if 0 <= old_neighbor < num_nodes:
                    context_set.add(old_neighbor)

    target_set = set(target_idx.tolist())
    context_idx = list(target_idx.tolist())
    context_idx.extend(sorted(context_set - target_set))
    return np.asarray(context_idx, dtype=np.int64)


def build_target_context_graph_inputs(localadj, spawave, temwave, target_idx, context_graph=None):
    if context_graph is None:
        context_graph = localadj
    context_idx = build_context_idx_from_localadj(context_graph, target_idx)
    context_localadj, context_spawave, context_temwave = build_group_graph_inputs(
        localadj, spawave, temwave, context_idx)
    old_to_context = {int(old): new for new, old in enumerate(context_idx.tolist())}
    target_pos = np.asarray([old_to_context[int(old)] for old in target_idx], dtype=np.int64)
    return context_localadj, context_spawave, context_temwave, context_idx, target_pos


class Chomp1d(nn.Module):
    """
    extra dimension will be added by padding, remove it
    """
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :, :-self.chomp_size].contiguous()

class TemEmbedding(nn.Module):
    def __init__(self, D):
        super(TemEmbedding, self).__init__()
        self.ff_te = FeedForward([295,D,D])

    def forward(self, TE, T=288):
        '''
        TE: [B,T,2]
        return: [B,T,N,D]
        '''
        # temporal embedding
        dayofweek = torch.empty(TE.shape[0], TE.shape[1], 7).to(TE.device) # [B,T,7]
        timeofday = torch.empty(TE.shape[0], TE.shape[1], T).to(TE.device) # [B,T,288]
        for i in range(TE.shape[0]):
            dayofweek[i] = F.one_hot(TE[..., 0][i].to(torch.int64) % 7, 7)
        for j in range(TE.shape[0]):
            timeofday[j] = F.one_hot(TE[..., 1][j].to(torch.int64) % 288, T)
        TE = torch.cat((dayofweek, timeofday), dim=-1) # [B,T,295]
        TE = TE.unsqueeze(dim=2) # [B,T,1,295]
        TE = self.ff_te(TE) # [B,T,1,F]

        return TE # [B,T,N,F]

class FeedForward(nn.Module):
    def __init__(self, fea, res_ln=False):
        super(FeedForward, self).__init__()
        self.res_ln = res_ln
        self.L = len(fea) - 1
        self.linear = nn.ModuleList([nn.Linear(fea[i], fea[i+1]) for i in range(self.L)])
        self.ln = nn.LayerNorm(fea[self.L], elementwise_affine=False)

    def forward(self, inputs):
        x = inputs
        for i in range(self.L):
            x = self.linear[i](x)
            if i != self.L-1:
                x = F.relu(x)
        if self.res_ln:
            x += inputs
            x = self.ln(x)
        return x

class Sparse_Spatial_Attention(nn.Module):
    def __init__(self, heads, dims, samples, localadj):
        super(Sparse_Spatial_Attention, self).__init__()
        features = heads * dims
        self.h = heads
        self.d = dims
        self.s = samples
        self.la = localadj

        self.qfc = FeedForward([features, features])
        self.kfc = FeedForward([features, features])
        self.vfc = FeedForward([features, features])
        self.ofc = FeedForward([features, features])
        
        self.ln = nn.LayerNorm(features)
        self.ff = FeedForward([features,features,features], True)
        self.proj = nn.Linear(self.la.shape[1], 1)

    def forward(self, x, spa_eigvalue, spa_eigvec, tem_eigvalue, tem_eigvec):
        '''
        x: [B,T,N,D]
        spa_eigvalue, tem_eigvalue: [D]
        spa_eigvec, tem_eigvec: [N,D]
        return: [B,T,N,D]
        '''
        x_ = x + torch.matmul(spa_eigvec, torch.diag_embed(spa_eigvalue)) + torch.matmul(tem_eigvec, torch.diag_embed(tem_eigvalue))

        Q = self.qfc(x_)
        K = self.kfc(x_)
        V = self.vfc(x_)

        Q = torch.cat(torch.split(Q,self.d,-1), 0)
        K = torch.cat(torch.split(K,self.d,-1), 0)
        V = torch.cat(torch.split(V,self.d,-1), 0)

        B, T, N, D = K.shape
        # calculate the sampled Q_K
        K_expand = K.unsqueeze(-3).expand(B, T, N, N, D)
        K_sample = K_expand[:, :, torch.arange(N).unsqueeze(1), self.la, :]
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze()

        Sampled_Nodes = int(self.s * math.log(N, 2))
        M = self.proj(Q_K_sample).squeeze(-1)
        M_top = M.topk(Sampled_Nodes, sorted=False)[1]

        # use the reduced Q to calculate Q_K
        Q_reduce = Q[torch.arange(B)[:, None, None],
                     torch.arange(T)[None, :, None],
                     M_top, :]
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))

        Q_K /= (self.d ** 0.5)

        attn = torch.softmax(Q_K, dim=-1)

        # copy operation
        cp = attn.argmax(dim=-2, keepdim=True).transpose(-2,-1)

        value = torch.matmul(attn, V).unsqueeze(-3).expand(B, T, N, M_top.shape[-1], V.shape[-1])[torch.arange(B)[:, None, None, None],
                                                                                                 torch.arange(T)[None, :, None, None],
                                                                                                 torch.arange(N)[None, None, :, None],cp,:].squeeze(-2)

        value = torch.cat(torch.split(value, value.shape[0]//self.h, 0), -1)
        value = self.ofc(value)

        value = self.ln(value)

        return self.ff(value)

    
class TemporalAttention(nn.Module):
    def __init__(self, heads, dims):
        super(TemporalAttention, self).__init__()
        features = heads * dims
        self.h = heads
        self.d = dims

        self.qfc = FeedForward([features,features])
        self.kfc = FeedForward([features,features])
        self.vfc = FeedForward([features,features])
        self.ofc = FeedForward([features,features])
        
        self.ln = nn.LayerNorm(features, elementwise_affine=False)
        self.ff = FeedForward([features,features,features], True)

    def forward(self, x, te, Mask=True):
        '''
        x: [B,T,N,F]
        te: [B,T,N,F]
        return: [B,T,N,F]
        '''
        x += te

        query = self.qfc(x) #[B,T,N,F]
        key = self.kfc(x) #[B,T,N,F]
        value = self.vfc(x) #[B,T,N,F]

        query = torch.cat(torch.split(query, self.d, -1), 0).permute(0,2,1,3) # [k*B,T,N,d]
        key = torch.cat(torch.split(key, self.d, -1), 0).permute(0,2,3,1) # [k*B,N,d,T]
        value = torch.cat(torch.split(value, self.d, -1), 0).permute(0,2,1,3) # [k*B,N,T,d]

        attention = torch.matmul(query, key) # [k*B,N,T,T]
        attention /= (self.d ** 0.5) # scaled

        if Mask:
            batch_size = x.shape[0]
            num_steps = x.shape[1]
            num_vertexs = x.shape[2]
            mask = torch.ones(num_steps, num_steps).to(x.device) # [T,T]
            mask = torch.tril(mask) # [T,T]
            mask = torch.unsqueeze(torch.unsqueeze(mask, dim=0), dim=0) # [1,1,T,T]
            mask = mask.repeat(self.h * batch_size, num_vertexs, 1, 1) # [k*B,N,T,T]
            mask = mask.to(torch.bool)
            zero_vec = (-2 ** 15 + 1)*torch.ones_like(attention).to(x.device) # [k*B,N,T,T]
            attention = torch.where(mask, attention, zero_vec)

        attention = F.softmax(attention, -1) # [k*B,N,T,T]

        value = torch.matmul(attention, value) # [k*B,N,T,d]

        value = torch.cat(torch.split(value, value.shape[0]//self.h, 0), -1).permute(0,2,1,3) # [B,T,N,F]
        value = self.ofc(value)
        value += x

        value = self.ln(value)

        return self.ff(value)

class TemporalConvNet(nn.Module):
    def __init__(self, features, kernel_size=2, dropout=0.2, levels=1):
        super(TemporalConvNet, self).__init__()
        layers = []
        for i in range(levels):
            dilation_size = 2 ** i
            padding = (kernel_size - 1) * dilation_size
            self.conv = nn.Conv2d(features, features, (1, kernel_size), dilation=(1, dilation_size), padding=(0, padding))
            self.chomp = Chomp1d(padding)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(dropout)

            layers += [nn.Sequential(self.conv, self.chomp, self.relu, self.dropout)]
        self.tcn = nn.Sequential(*layers)
    
    def forward(self, xh):
        xh = self.tcn(xh.transpose(1,3)).transpose(1,3)
        return xh
    
class Dual_Enconder(nn.Module):
    def __init__(self, heads, dims, samples, localadj, spawave, temwave):
        super(Dual_Enconder, self).__init__()
        self.temporal_conv = TemporalConvNet(heads * dims)
        self.temporal_att = TemporalAttention(heads, dims)
        
        self.spatial_att_l = Sparse_Spatial_Attention(heads, dims, samples, localadj)
        self.spatial_att_h = Sparse_Spatial_Attention(heads, dims, samples, localadj)
        
        spa_eigvalue = torch.from_numpy(spawave[0].astype(np.float32))
        self.spa_eigvalue = nn.Parameter(spa_eigvalue, requires_grad=True)        
        self.spa_eigvec = torch.from_numpy(spawave[1].astype(np.float32))

        tem_eigvalue = torch.from_numpy(temwave[0].astype(np.float32))
        self.tem_eigvalue = nn.Parameter(tem_eigvalue, requires_grad=True)        
        self.tem_eigvec = torch.from_numpy(temwave[1].astype(np.float32))
        
    def forward(self, xl, xh, te):
        '''
        xl: [B,T,N,F]
        xh: [B,T,N,F]
        te: [B,T,N,F]
        return: [B,T,N,F]
        '''
        xl = self.temporal_att(xl, te) # [B,T,N,F]
        xh = self.temporal_conv(xh) # [B,T,N,F]
        
        spa_statesl = self.spatial_att_l(xl, self.spa_eigvalue, self.spa_eigvec.to(xl.device), self.tem_eigvalue, self.tem_eigvec.to(xl.device)) # [B,T,N,F]
        spa_statesh = self.spatial_att_h(xh, self.spa_eigvalue, self.spa_eigvec.to(xl.device), self.tem_eigvalue, self.tem_eigvec.to(xl.device)) # [B,T,N,F]
        xl = spa_statesl + xl
        xh = spa_statesh + xh
        
        return xl, xh

class Adaptive_Fusion(nn.Module):
    def __init__(self, heads, dims):
        super(Adaptive_Fusion, self).__init__()
        features = heads * dims
        self.h = heads
        self.d = dims

        self.qlfc = FeedForward([features,features])
        self.khfc = FeedForward([features,features])
        self.vhfc = FeedForward([features,features])
        self.ofc = FeedForward([features,features])
        
        self.ln = nn.LayerNorm(features, elementwise_affine=False)
        self.ff = FeedForward([features,features,features], True)

    def forward(self, xl, xh, te, Mask=True):
        '''
        xl: [B,T,N,F]
        xh: [B,T,N,F]
        te: [B,T,N,F]
        return: [B,T,N,F]
        '''
        xl += te
        xh += te

        query = self.qlfc(xl) # [B,T,N,F]
        keyh = torch.relu(self.khfc(xh)) # [B,T,N,F]
        valueh = torch.relu(self.vhfc(xh)) # [B,T,N,F]

        query = torch.cat(torch.split(query, self.d,-1), 0).permute(0,2,1,3) # [k*B,N,T,d]
        keyh = torch.cat(torch.split(keyh, self.d,-1), 0).permute(0,2,3,1) # [k*B,N,d,T]
        valueh = torch.cat(torch.split(valueh, self.d,-1), 0).permute(0,2,1,3) # [k*B,N,T,d]

        attentionh = torch.matmul(query, keyh) # [k*B,N,T,T]
        
        if Mask:
            batch_size = xl.shape[0]
            num_steps = xl.shape[1]
            num_vertexs = xl.shape[2]
            mask = torch.ones(num_steps, num_steps).to(xl.device) # [T,T]
            mask = torch.tril(mask) # [T,T]
            mask = torch.unsqueeze(torch.unsqueeze(mask, dim=0), dim=0) # [1,1,T,T]
            mask = mask.repeat(self.h * batch_size, num_vertexs, 1, 1) # [k*B,N,T,T]
            mask = mask.to(torch.bool)
            zero_vec = (-2 ** 15 + 1)*torch.ones_like(attentionh).to(xl.device) # [k*B,N,T,T]
            attentionh = torch.where(mask, attentionh, zero_vec)
        
        attentionh /= (self.d ** 0.5) # scaled
        attentionh = F.softmax(attentionh, -1) # [k*B,N,T,T]

        value = torch.matmul(attentionh, valueh) # [k*B,N,T,d]

        value = torch.cat(torch.split(value, value.shape[0]//self.h, 0), -1).permute(0,2,1,3) # [B,T,N,F]
        value = self.ofc(value)
        value = value + xl

        value = self.ln(value)

        return self.ff(value)
    
class STWave(nn.Module):
    def __init__(self, heads,
                dims, layers, samples,
                localadj, spawave, temwave,
                input_len, output_len):
        
        super(STWave, self).__init__()
        features = heads * dims
        I = torch.arange(localadj.shape[0]).unsqueeze(-1)
        localadj = torch.cat([I, torch.from_numpy(localadj)], -1)
        self.input_len = input_len

        self.dual_enc = nn.ModuleList([Dual_Enconder(heads, dims, samples, localadj, spawave, temwave) for i in range(layers)])
        self.adp_f = Adaptive_Fusion(heads, dims)
        
        self.pre_l = nn.Conv2d(input_len, output_len, (1,1))
        self.pre_h = nn.Conv2d(input_len, output_len, (1,1))
        self.pre = nn.Conv2d(input_len, output_len, (1,1))

        self.start_emb_l = FeedForward([1, features, features])
        self.start_emb_h = FeedForward([1, features, features])
        self.end_emb = FeedForward([features, features, 1])
        self.end_emb_l = FeedForward([features, features, 1])
        self.te_emb = TemEmbedding(features)

    def forward(self, XL, XH, TE):
        '''
        XL: [B,T,N,F]
        XH: [B,T,N,F]
        TE: [B,T,2]
        return: [B,T,N,1]
        '''
        xl, xh = self.start_emb_l(XL), self.start_emb_h(XH)
        te = self.te_emb(TE)
        
        for enc in self.dual_enc:
            xl, xh = enc(xl, xh, te[:,:self.input_len,:,:])
        
        hat_y_l = self.pre_l(xl)
        hat_y_h = self.pre_h(xh)
        hat_y = self.adp_f(hat_y_l, hat_y_h, te[:,self.input_len:,:,:])
        hat_y, hat_y_l = self.end_emb(hat_y), self.end_emb_l(hat_y_l)

        return hat_y, hat_y_l


class TemporalOnlySTWave(nn.Module):
    def __init__(self, heads, dims, layers, input_len, output_len):
        super(TemporalOnlySTWave, self).__init__()
        features = heads * dims
        self.input_len = input_len
        self.output_len = output_len

        self.temporal_att = nn.ModuleList([TemporalAttention(heads, dims) for _ in range(layers)])
        self.temporal_conv = nn.ModuleList([TemporalConvNet(features) for _ in range(layers)])
        self.adp_f = Adaptive_Fusion(heads, dims)

        self.pre_l = nn.Conv2d(input_len, output_len, (1,1))
        self.pre_h = nn.Conv2d(input_len, output_len, (1,1))

        self.start_emb_l = FeedForward([1, features, features])
        self.start_emb_h = FeedForward([1, features, features])
        self.end_emb = FeedForward([features, features, 1])
        self.end_emb_l = FeedForward([features, features, 1])
        self.te_emb = TemEmbedding(features)

    def forward(self, XL, XH, TE):
        '''
        XL: [B,T,N,1]
        XH: [B,T,N,1]
        TE: [B,T,2]
        return: [B,T,N,1]
        '''
        xl, xh = self.start_emb_l(XL), self.start_emb_h(XH)
        te = self.te_emb(TE)

        for temporal_att, temporal_conv in zip(self.temporal_att, self.temporal_conv):
            xl = temporal_att(xl, te[:, :self.input_len, :, :])
            xh = temporal_conv(xh)

        hat_y_l = self.pre_l(xl)
        hat_y_h = self.pre_h(xh)
        hat_y = self.adp_f(hat_y_l, hat_y_h, te[:, self.input_len:, :, :])
        hat_y, hat_y_l = self.end_emb(hat_y), self.end_emb_l(hat_y_l)

        return hat_y, hat_y_l


class SpatialOnly_Encoder(nn.Module):
    def __init__(self, heads, dims, samples, localadj, spawave, temwave):
        super(SpatialOnly_Encoder, self).__init__()
        self.spatial_att_l = Sparse_Spatial_Attention(heads, dims, samples, localadj)
        self.spatial_att_h = Sparse_Spatial_Attention(heads, dims, samples, localadj)

        spa_eigvalue = torch.from_numpy(spawave[0].astype(np.float32))
        self.spa_eigvalue = nn.Parameter(spa_eigvalue, requires_grad=True)
        self.spa_eigvec = torch.from_numpy(spawave[1].astype(np.float32))

        tem_eigvalue = torch.from_numpy(temwave[0].astype(np.float32))
        self.tem_eigvalue = nn.Parameter(tem_eigvalue, requires_grad=True)
        self.tem_eigvec = torch.from_numpy(temwave[1].astype(np.float32))

    def forward(self, xl, xh):
        spa_statesl = self.spatial_att_l(
            xl, self.spa_eigvalue, self.spa_eigvec.to(xl.device),
            self.tem_eigvalue, self.tem_eigvec.to(xl.device))
        spa_statesh = self.spatial_att_h(
            xh, self.spa_eigvalue, self.spa_eigvec.to(xh.device),
            self.tem_eigvalue, self.tem_eigvec.to(xh.device))
        return spa_statesl + xl, spa_statesh + xh


class SplitPredictionHead(nn.Module):
    def __init__(self, heads, dims, input_len, output_len):
        super(SplitPredictionHead, self).__init__()
        features = heads * dims
        self.pre_l = nn.Conv2d(input_len, output_len, (1, 1))
        self.pre_h = nn.Conv2d(input_len, output_len, (1, 1))
        self.adp_f = Adaptive_Fusion(heads, dims)
        self.end_emb = FeedForward([features, features, 1])
        self.end_emb_l = FeedForward([features, features, 1])

    def forward(self, xl, xh, te):
        hat_y_l = self.pre_l(xl)
        hat_y_h = self.pre_h(xh)
        hat_y = self.adp_f(hat_y_l, hat_y_h, te)
        hat_y, hat_y_l = self.end_emb(hat_y), self.end_emb_l(hat_y_l)
        return hat_y, hat_y_l


class SharedTemporalSplitSTWave(nn.Module):
    def __init__(self, heads, dims, layers, samples,
                 localadj, spawave, temwave,
                 input_len, output_len,
                 easy_idx, hard_idx,
                 hard_branch="stwave_context",
                 hard_context_graph=None):
        super(SharedTemporalSplitSTWave, self).__init__()
        features = heads * dims
        self.input_len = input_len
        self.output_len = output_len
        self.num_nodes = int(localadj.shape[0])
        self.hard_branch = hard_branch

        easy_idx = np.asarray(easy_idx, dtype=np.int64).reshape(-1)
        hard_idx = np.asarray(hard_idx, dtype=np.int64).reshape(-1)
        if easy_idx.size == 0:
            raise ValueError("easy_idx must contain at least one node.")
        if hard_idx.size == 0:
            raise ValueError("hard_idx must contain at least one node.")
        if np.intersect1d(easy_idx, hard_idx).size > 0:
            raise ValueError("easy_idx and hard_idx must not overlap.")
        covered = np.sort(np.concatenate([easy_idx, hard_idx]))
        expected = np.arange(self.num_nodes, dtype=np.int64)
        if covered.shape[0] != self.num_nodes or not np.array_equal(covered, expected):
            raise ValueError("easy_idx and hard_idx must cover all nodes exactly once.")

        self.register_buffer("easy_idx", torch.LongTensor(easy_idx))
        self.register_buffer("hard_idx", torch.LongTensor(hard_idx))

        easy_localadj, easy_spawave, easy_temwave = build_group_graph_inputs(
            localadj, spawave, temwave, easy_idx)

        hard_context_idx = hard_idx
        hard_target_pos = np.arange(hard_idx.size, dtype=np.int64)
        if hard_branch == "stwave":
            hard_localadj, hard_spawave, hard_temwave = build_group_graph_inputs(
                localadj, spawave, temwave, hard_idx)
        elif hard_branch in ("stwave_context", "stwave_neighbor_context", "stwave_with_context"):
            hard_localadj, hard_spawave, hard_temwave, hard_context_idx, hard_target_pos = \
                build_target_context_graph_inputs(
                    localadj, spawave, temwave, hard_idx, hard_context_graph)
        else:
            raise ValueError(
                "SharedTemporalSplitSTWave supports hard_branch='stwave' or 'stwave_context'.")

        easy_I = torch.arange(easy_localadj.shape[0]).unsqueeze(-1)
        hard_I = torch.arange(hard_localadj.shape[0]).unsqueeze(-1)
        easy_localadj = torch.cat([easy_I, torch.from_numpy(easy_localadj)], -1)
        hard_localadj = torch.cat([hard_I, torch.from_numpy(hard_localadj)], -1)

        self.start_emb_l = FeedForward([1, features, features])
        self.start_emb_h = FeedForward([1, features, features])
        self.te_emb = TemEmbedding(features)
        self.temporal_att = nn.ModuleList([TemporalAttention(heads, dims) for _ in range(layers)])
        self.temporal_conv = nn.ModuleList([TemporalConvNet(features) for _ in range(layers)])

        self.easy_spatial = nn.ModuleList([
            SpatialOnly_Encoder(heads, dims, samples, easy_localadj, easy_spawave, easy_temwave)
            for _ in range(layers)
        ])
        self.hard_spatial = nn.ModuleList([
            SpatialOnly_Encoder(heads, dims, samples, hard_localadj, hard_spawave, hard_temwave)
            for _ in range(layers)
        ])
        self.easy_head = SplitPredictionHead(heads, dims, input_len, output_len)
        self.hard_head = SplitPredictionHead(heads, dims, input_len, output_len)

        hard_target_set = set(hard_idx.tolist())
        hard_context_set = set(hard_context_idx.tolist())
        if not hard_target_set.issubset(hard_context_set):
            raise ValueError("hard_context_idx must contain every hard target node.")
        self.register_buffer("hard_context_idx", torch.LongTensor(hard_context_idx))
        self.register_buffer("hard_target_pos", torch.LongTensor(hard_target_pos))
        self.num_hard_context_nodes = int(hard_context_idx.size)
        self.num_hard_easy_context_nodes = int(len(hard_context_set - hard_target_set))

    def forward(self, XL, XH, TE):
        assert XL.shape[2] == self.num_nodes, \
            f"Expected XL node dim {self.num_nodes}, got {XL.shape[2]}"
        assert XH.shape[2] == self.num_nodes, \
            f"Expected XH node dim {self.num_nodes}, got {XH.shape[2]}"

        easy_idx = self.easy_idx.to(XL.device)
        hard_idx = self.hard_idx.to(XL.device)
        hard_context_idx = self.hard_context_idx.to(XL.device)
        hard_target_pos = self.hard_target_pos.to(XL.device)

        xl = self.start_emb_l(XL)
        xh = self.start_emb_h(XH)
        te = self.te_emb(TE)
        te_in = te[:, :self.input_len, :, :]
        te_out = te[:, self.input_len:, :, :]

        xl_easy = xl[:, :, easy_idx, :]
        xh_easy = xh[:, :, easy_idx, :]
        xl_hard = xl[:, :, hard_context_idx, :]
        xh_hard = xh[:, :, hard_context_idx, :]

        for temporal_att, temporal_conv, easy_spatial, hard_spatial in zip(
                self.temporal_att, self.temporal_conv, self.easy_spatial, self.hard_spatial):
            xl_easy = temporal_att(xl_easy, te_in)
            xh_easy = temporal_conv(xh_easy)
            xl_hard = temporal_att(xl_hard, te_in)
            xh_hard = temporal_conv(xh_hard)

            xl_easy, xh_easy = easy_spatial(xl_easy, xh_easy)
            xl_hard, xh_hard = hard_spatial(xl_hard, xh_hard)

        y_easy, y_easy_l = self.easy_head(xl_easy, xh_easy, te_out)
        y_hard_context, y_hard_l_context = self.hard_head(xl_hard, xh_hard, te_out)
        y_hard = y_hard_context[:, :, hard_target_pos, :]
        y_hard_l = y_hard_l_context[:, :, hard_target_pos, :]

        assert y_easy.shape[2] == easy_idx.numel(), \
            f"Expected easy output node dim {easy_idx.numel()}, got {y_easy.shape[2]}"
        assert y_hard_context.shape[2] == hard_context_idx.numel(), \
            f"Expected hard context output node dim {hard_context_idx.numel()}, got {y_hard_context.shape[2]}"
        assert y_hard.shape[2] == hard_idx.numel(), \
            f"Expected hard target output node dim {hard_idx.numel()}, got {y_hard.shape[2]}"

        B = XL.shape[0]
        y = torch.zeros(B, self.output_len, self.num_nodes, 1, device=XL.device, dtype=y_easy.dtype)
        y_l = torch.zeros(B, self.output_len, self.num_nodes, 1, device=XL.device, dtype=y_easy_l.dtype)
        y[:, :, easy_idx, :] = y_easy
        y[:, :, hard_idx, :] = y_hard
        y_l[:, :, easy_idx, :] = y_easy_l
        y_l[:, :, hard_idx, :] = y_hard_l

        assert list(y.shape) == [B, self.output_len, self.num_nodes, 1], \
            f"Unexpected split output shape: {list(y.shape)}"
        return y, y_l


class TargetContextSpatialAttention(nn.Module):
    def __init__(self, heads, dims, target_pos):
        super(TargetContextSpatialAttention, self).__init__()
        features = heads * dims
        self.h = heads
        self.d = dims
        self.register_buffer("target_pos", torch.LongTensor(np.asarray(target_pos, dtype=np.int64)))

        self.qfc = FeedForward([features, features])
        self.kfc = FeedForward([features, features])
        self.vfc = FeedForward([features, features])
        self.ofc = FeedForward([features, features])
        self.ln = nn.LayerNorm(features)
        self.ff = FeedForward([features, features, features], True)

    def forward(self, x, spa_eigvalue, spa_eigvec, tem_eigvalue, tem_eigvec):
        x_ = x + torch.matmul(spa_eigvec, torch.diag_embed(spa_eigvalue)) + torch.matmul(tem_eigvec, torch.diag_embed(tem_eigvalue))

        Q = self.qfc(x_)
        K = self.kfc(x_)
        V = self.vfc(x_)

        Q = torch.cat(torch.split(Q, self.d, -1), 0)
        K = torch.cat(torch.split(K, self.d, -1), 0)
        V = torch.cat(torch.split(V, self.d, -1), 0)

        target_pos = self.target_pos.to(x.device)
        Q_target = Q[:, :, target_pos, :]
        attention = torch.matmul(Q_target, K.transpose(-2, -1))
        attention /= (self.d ** 0.5)
        attention = torch.softmax(attention, dim=-1)

        value = torch.matmul(attention, V)
        value = torch.cat(torch.split(value, value.shape[0] // self.h, 0), -1)
        value = self.ofc(value)
        value = self.ln(value)
        return self.ff(value)


class TargetContext_Encoder(nn.Module):
    def __init__(self, heads, dims, target_pos, spawave, temwave):
        super(TargetContext_Encoder, self).__init__()
        self.temporal_conv = TemporalConvNet(heads * dims)
        self.temporal_att = TemporalAttention(heads, dims)
        self.spatial_att_l = TargetContextSpatialAttention(heads, dims, target_pos)
        self.spatial_att_h = TargetContextSpatialAttention(heads, dims, target_pos)
        self.register_buffer("target_pos", torch.LongTensor(np.asarray(target_pos, dtype=np.int64)))

        spa_eigvalue = torch.from_numpy(spawave[0].astype(np.float32))
        self.spa_eigvalue = nn.Parameter(spa_eigvalue, requires_grad=True)
        self.spa_eigvec = torch.from_numpy(spawave[1].astype(np.float32))

        tem_eigvalue = torch.from_numpy(temwave[0].astype(np.float32))
        self.tem_eigvalue = nn.Parameter(tem_eigvalue, requires_grad=True)
        self.tem_eigvec = torch.from_numpy(temwave[1].astype(np.float32))

    def forward(self, xl, xh, te):
        # Only hard target positions are spatially updated. Context nodes remain
        # temporal-only states and serve as read-only K/V context for targets.
        xl = self.temporal_att(xl, te)
        xh = self.temporal_conv(xh)

        target_pos = self.target_pos.to(xl.device)
        spa_statesl = self.spatial_att_l(
            xl, self.spa_eigvalue, self.spa_eigvec.to(xl.device),
            self.tem_eigvalue, self.tem_eigvec.to(xl.device))
        spa_statesh = self.spatial_att_h(
            xh, self.spa_eigvalue, self.spa_eigvec.to(xh.device),
            self.tem_eigvalue, self.tem_eigvec.to(xh.device))

        xl_out = xl.clone()
        xh_out = xh.clone()
        xl_out[:, :, target_pos, :] = xl[:, :, target_pos, :] + spa_statesl
        xh_out[:, :, target_pos, :] = xh[:, :, target_pos, :] + spa_statesh
        return xl_out, xh_out


class TargetContextSTWave(nn.Module):
    def __init__(self, heads, dims, layers, spawave, temwave, input_len, output_len, target_pos):
        super(TargetContextSTWave, self).__init__()
        features = heads * dims
        self.input_len = input_len
        self.output_len = output_len

        self.dual_enc = nn.ModuleList([
            TargetContext_Encoder(heads, dims, target_pos, spawave, temwave)
            for _ in range(layers)
        ])
        self.adp_f = Adaptive_Fusion(heads, dims)
        self.pre_l = nn.Conv2d(input_len, output_len, (1, 1))
        self.pre_h = nn.Conv2d(input_len, output_len, (1, 1))

        self.start_emb_l = FeedForward([1, features, features])
        self.start_emb_h = FeedForward([1, features, features])
        self.end_emb = FeedForward([features, features, 1])
        self.end_emb_l = FeedForward([features, features, 1])
        self.te_emb = TemEmbedding(features)

    def forward(self, XL, XH, TE):
        xl, xh = self.start_emb_l(XL), self.start_emb_h(XH)
        te = self.te_emb(TE)

        for enc in self.dual_enc:
            xl, xh = enc(xl, xh, te[:, :self.input_len, :, :])

        hat_y_l = self.pre_l(xl)
        hat_y_h = self.pre_h(xh)
        hat_y = self.adp_f(hat_y_l, hat_y_h, te[:, self.input_len:, :, :])
        hat_y, hat_y_l = self.end_emb(hat_y), self.end_emb_l(hat_y_l)
        return hat_y, hat_y_l


class SplitNodeSTWave(nn.Module):
    def __init__(self, heads, dims, layers, samples,
                 localadj, spawave, temwave,
                 input_len, output_len,
                 easy_idx, hard_idx,
                 hard_branch="temporal_only",
                 hard_context_graph=None):
        super(SplitNodeSTWave, self).__init__()
        self.input_len = input_len
        self.output_len = output_len
        self.num_nodes = int(localadj.shape[0])
        self.hard_branch = hard_branch

        easy_idx = np.asarray(easy_idx, dtype=np.int64).reshape(-1)
        hard_idx = np.asarray(hard_idx, dtype=np.int64).reshape(-1)
        if easy_idx.size == 0:
            raise ValueError("easy_idx must contain at least one node.")
        if hard_idx.size == 0:
            raise ValueError("hard_idx must contain at least one node.")
        if np.intersect1d(easy_idx, hard_idx).size > 0:
            raise ValueError("easy_idx and hard_idx must not overlap.")
        covered = np.sort(np.concatenate([easy_idx, hard_idx]))
        expected = np.arange(self.num_nodes, dtype=np.int64)
        if covered.shape[0] != self.num_nodes or not np.array_equal(covered, expected):
            raise ValueError("easy_idx and hard_idx must cover all nodes exactly once.")

        self.register_buffer("easy_idx", torch.LongTensor(easy_idx))
        self.register_buffer("hard_idx", torch.LongTensor(hard_idx))

        easy_localadj, easy_spawave, easy_temwave = build_group_graph_inputs(
            localadj, spawave, temwave, easy_idx)
        self.easy_model = STWave(heads, dims, layers, samples,
                                 easy_localadj, easy_spawave, easy_temwave,
                                 input_len, output_len)

        hard_context_idx = hard_idx
        hard_target_pos = np.arange(hard_idx.size, dtype=np.int64)
        if hard_branch == "temporal_only":
            self.hard_model = TemporalOnlySTWave(heads, dims, layers, input_len, output_len)
        elif hard_branch == "stwave":
            hard_localadj, hard_spawave, hard_temwave = build_group_graph_inputs(
                localadj, spawave, temwave, hard_idx)
            self.hard_model = STWave(heads, dims, layers, samples,
                                     hard_localadj, hard_spawave, hard_temwave,
                                     input_len, output_len)
        elif hard_branch in ("stwave_context", "stwave_neighbor_context", "stwave_with_context"):
            hard_localadj, hard_spawave, hard_temwave, hard_context_idx, hard_target_pos = \
                build_target_context_graph_inputs(
                    localadj, spawave, temwave, hard_idx, hard_context_graph)
            self.hard_model = STWave(heads, dims, layers, samples,
                                     hard_localadj, hard_spawave, hard_temwave,
                                     input_len, output_len)
        elif hard_branch in ("target_context", "target_context_spatial", "hard_target_context"):
            _, hard_spawave, hard_temwave, hard_context_idx, hard_target_pos = \
                build_target_context_graph_inputs(
                    localadj, spawave, temwave, hard_idx, hard_context_graph)
            self.hard_model = TargetContextSTWave(heads, dims, layers,
                                                  hard_spawave, hard_temwave,
                                                  input_len, output_len,
                                                  hard_target_pos)
        else:
            raise ValueError(f"Unsupported hard_branch: {hard_branch}")

        hard_target_set = set(hard_idx.tolist())
        hard_context_set = set(hard_context_idx.tolist())
        if not hard_target_set.issubset(hard_context_set):
            raise ValueError("hard_context_idx must contain every hard target node.")
        self.register_buffer("hard_context_idx", torch.LongTensor(hard_context_idx))
        self.register_buffer("hard_target_pos", torch.LongTensor(hard_target_pos))
        self.num_hard_context_nodes = int(hard_context_idx.size)
        self.num_hard_easy_context_nodes = int(len(hard_context_set - hard_target_set))

    def forward(self, XL, XH, TE):
        '''
        XL: [B,T,N,1]
        XH: [B,T,N,1]
        TE: [B,T,2]
        return: [B,T,N,1]
        '''
        assert XL.shape[2] == self.num_nodes, \
            f"Expected XL node dim {self.num_nodes}, got {XL.shape[2]}"
        assert XH.shape[2] == self.num_nodes, \
            f"Expected XH node dim {self.num_nodes}, got {XH.shape[2]}"

        easy_idx = self.easy_idx.to(XL.device)
        hard_idx = self.hard_idx.to(XL.device)
        hard_context_idx = self.hard_context_idx.to(XL.device)
        hard_target_pos = self.hard_target_pos.to(XL.device)

        XL_easy = XL[:, :, easy_idx, :]
        XH_easy = XH[:, :, easy_idx, :]
        XL_hard = XL[:, :, hard_context_idx, :]
        XH_hard = XH[:, :, hard_context_idx, :]

        y_easy, y_easy_l = self.easy_model(XL_easy, XH_easy, TE)
        y_hard_context, y_hard_l_context = self.hard_model(XL_hard, XH_hard, TE)
        y_hard = y_hard_context[:, :, hard_target_pos, :]
        y_hard_l = y_hard_l_context[:, :, hard_target_pos, :]

        assert y_easy.shape[2] == easy_idx.numel(), \
            f"Expected easy output node dim {easy_idx.numel()}, got {y_easy.shape[2]}"
        assert y_hard_context.shape[2] == hard_context_idx.numel(), \
            f"Expected hard context output node dim {hard_context_idx.numel()}, got {y_hard_context.shape[2]}"
        assert y_hard.shape[2] == hard_idx.numel(), \
            f"Expected hard target output node dim {hard_idx.numel()}, got {y_hard.shape[2]}"

        B = XL.shape[0]
        y = torch.zeros(B, self.output_len, self.num_nodes, 1, device=XL.device, dtype=y_easy.dtype)
        y_l = torch.zeros(B, self.output_len, self.num_nodes, 1, device=XL.device, dtype=y_easy_l.dtype)

        y[:, :, easy_idx, :] = y_easy
        y[:, :, hard_idx, :] = y_hard
        y_l[:, :, easy_idx, :] = y_easy_l
        y_l[:, :, hard_idx, :] = y_hard_l

        assert list(y.shape) == [B, self.output_len, self.num_nodes, 1], \
            f"Unexpected split output shape: {list(y.shape)}"

        return y, y_l
