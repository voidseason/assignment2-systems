import torch
from torch import einsum
class FlashAttention2Pytorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,is_causal=False):
        B, seq_len, d_model = q.shape
        scale = 1.0 / (d_model ** 0.5)
        # choose thhe tile size of Bq and Bk
        Bq = 16
        Bk = 16
        
        q_flat = q.reshape(-1, d_model)   # (B*seq_len, d_model)
        k_flat = k.reshape(-1, d_model)
        v_flat = v.reshape(-1, d_model)
        n_queries = q_flat.shape[0]
        n_keys = k_flat.shape[0]

        O_tiles = []
        L_tiles = []

        for q_start in range(0, n_queries, Bq):
            q_tile = q_flat[q_start:q_start + Bq]          # (Bq, d_model)
            tile_rows = q_tile.shape[0]

            o = torch.zeros(tile_rows, d_model, device=q.device, dtype=torch.float32)
            l = torch.zeros(tile_rows, device=q.device, dtype=torch.float32)
            m = torch.full((tile_rows,), float("-inf"), device=q.device, dtype=torch.float32)

            for k_start in range(0, n_keys, Bk):
                k_tile = k_flat[k_start:k_start + Bk]      # (Bk, d_model)
                v_tile = v_flat[k_start:k_start + Bk]      # (Bk, d_model)

                # 当前 tile 的注意力分数
                s = q_tile @ k_tile.transpose(-1, -2) * scale          # (tile_rows, Bk)

                # 更新运行最大值
                m_new = torch.maximum(m, s.max(dim=-1).values)          # (tile_rows,)

                # 未归一化 softmax（减去 max 防溢出）
                p = torch.exp(s - m_new[:, None])                       # (tile_rows, Bk)

                # 旧尺度 -> 新尺度的缩放因子
                rescale = torch.exp(m - m_new)                          # (tile_rows,)

                # 更新分母和输出
                l = rescale * l + p.sum(dim=-1)                         # (tile_rows,)
                o = rescale[:, None] * o + p @ v_tile                   # (tile_rows, d_model)

                m = m_new

            o = o / l[:, None]                            # (tile_rows, d_model)
            L = m + torch.log(l)                          # (tile_rows,)

            O_tiles.append(o)
            L_tiles.append(L)

        O = torch.cat(O_tiles, dim=0).reshape(B, seq_len, d_model)
        L = torch.cat(L_tiles, dim=0).reshape(B, seq_len)

        ctx.save_for_backward(L, q, k, v, O)
        return O

    @staticmethod
    def backward(ctx, grad_output):
        raise NotImplementedError

