# EN: Neural network used by text_strokes.py. Only the prediction part is included, not the
# training.
"""Mạng tách nét chữ, chỉ giữ phần suy luận.

Rút gọn từ Hi-SAM (https://github.com/ymy-k/Hi-SAM) và Segment Anything của Meta,
cả hai dùng giấy phép Apache 2.0: http://www.apache.org/licenses/LICENSE-2.0
Đã thay đổi so với bản gốc: bỏ phần huấn luyện và phần nhận diện đoạn văn, chỉ tính những hàng
có ảnh thay vì cả khung vuông 1024 điểm ảnh, dùng phép chú ý có sẵn của PyTorch.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

GRID = 64
PATCH = 16
WINDOW = 14


class _Norm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        return F.layer_norm(x.permute(0,2,3,1).float(),self.weight.shape,self.weight.float(),self.bias.float(),
                            1e-6).permute(0,3,1,2).to(x.dtype)


class _Mlp(nn.Module):
    def __init__(self, size, hidden, act):
        super().__init__()
        self.lin1,self.lin2,self.act = nn.Linear(size,hidden),nn.Linear(hidden,size),act()

    def forward(self, x):
        return self.lin2(self.act(self.lin1(x)))


class _Layers(nn.Module):
    def __init__(self, size, out):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(size,size),nn.Linear(size,size),nn.Linear(size,out)])

    def forward(self, x):
        return self.layers[2](F.relu(self.layers[1](F.relu(self.layers[0](x)))))


class _Adapter(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.D_fc1,self.D_fc2 = nn.Linear(size,size//4),nn.Linear(size//4,size)

    def forward(self, x):
        return self.D_fc2(F.gelu(self.D_fc1(x)))


class _ImageAttention(nn.Module):
    def __init__(self, size, heads, grid):
        super().__init__()
        self.heads,self.grid = heads,grid
        self.qkv,self.proj = nn.Linear(size,size*3),nn.Linear(size,size)
        self.rel_pos_h = nn.Parameter(torch.zeros(2*grid-1,size//heads))
        self.rel_pos_w = nn.Parameter(torch.zeros(2*grid-1,size//heads))

    def _between(self, table, n):
        at = torch.arange(n,device=table.device)
        return table[at[:,None]-at[None]+self.grid-1]

    def forward(self, x):
        b,h,w,_ = x.shape
        q,k,v = self.qkv(x).reshape(b,h*w,3,self.heads,-1).permute(2,0,3,1,4)
        r = q.reshape(b*self.heads,h,w,-1)
        rows = torch.einsum("bhwc,hkc->bhwk",r,self._between(self.rel_pos_h,h))
        cols = torch.einsum("bhwc,wkc->bhwk",r,self._between(self.rel_pos_w,w))
        bias = (rows[...,:,None]+cols[...,None,:]).reshape(b,self.heads,h*w,h*w)
        x = F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
        return self.proj(x.transpose(1,2).reshape(b,h,w,-1))


class _Block(nn.Module):
    def __init__(self, size, heads, window):
        super().__init__()
        self.window = window
        self.norm1,self.norm2 = nn.LayerNorm(size,eps=1e-6),nn.LayerNorm(size,eps=1e-6)
        self.attn = _ImageAttention(size,heads,window or GRID)
        self.mlp = _Mlp(size,size*4,nn.GELU)
        self.Space_Adapter,self.MLP_Adapter = _Adapter(size),_Adapter(size)

    def forward(self, x):
        y = self.norm1(x)
        b,h,w,c = y.shape
        n = self.window
        if n:
            rows,cols = -(-h//n),-(-w//n)
            y = F.pad(y,(0,0,0,cols*n-w,0,rows*n-h)).view(b,rows,n,cols,n,c).transpose(2,3).reshape(-1,n,n,c)
        y = self.attn(y)
        y = y+self.Space_Adapter(y)
        if n:
            y = y.view(b,rows,cols,n,n,c).transpose(2,3).reshape(b,rows*n,cols*n,c)[:,:h,:w]
        x = x+y
        y = self.norm2(x)
        return x+self.mlp(y)+0.5*self.MLP_Adapter(y)


class _Encoder(nn.Module):
    def __init__(self, size=768, heads=12, out=256):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3,size,PATCH,PATCH)
        self.pos_embed = nn.Parameter(torch.zeros(1,GRID,GRID,size))
        self.blocks = nn.ModuleList(_Block(size,heads,0 if i in (2,5,8,11) else WINDOW) for i in range(12))
        self.neck = nn.Sequential(nn.Conv2d(size,out,1,bias=False),_Norm2d(out),
                                  nn.Conv2d(out,out,3,padding=1,bias=False),_Norm2d(out))

    def forward(self, x):
        x = self.patch_embed.proj(x).permute(0,2,3,1)
        x = x+self.pos_embed[:,:x.shape[1],:x.shape[2]]
        for block in self.blocks:
            x = block(x)
        return self.neck(x.permute(0,3,1,2))


class _AlignLayer(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(size,8,batch_first=True)
        self.cross_attn = nn.MultiheadAttention(size,8,batch_first=True)
        self.norm1,self.norm2 = nn.LayerNorm(size),nn.LayerNorm(size)
        self.ffn = nn.Sequential(nn.Linear(size,size*4),nn.GELU(),nn.Linear(size*4,size))

    def forward(self, x, image):
        x = self.norm1(x+self.self_attn(x,x,x,need_weights=False)[0])
        x = x+self.cross_attn(x,image,image,need_weights=False)[0]
        return x+self.ffn(self.norm2(x))


class _Aligner(nn.Module):
    def __init__(self, size, count=12):
        super().__init__()
        layers = [nn.Conv2d(size,count,3,padding=1,bias=False)]
        for _ in range(3):
            layers += [nn.GELU(),nn.Conv2d(count,count,3,padding=1,bias=False)]
        self.conv = nn.Sequential(*layers)
        self.transformer_layers = nn.ModuleList([_AlignLayer(size)])

    def forward(self, image):
        weight = torch.sigmoid(self.conv(image).flatten(2))
        flat = image.flatten(2).transpose(1,2)
        return self.transformer_layers[0](weight @ flat/flat.shape[1],flat)


class _Attention(nn.Module):
    def __init__(self, size, inner, heads=8):
        super().__init__()
        self.heads = heads
        self.q_proj,self.k_proj,self.v_proj = (nn.Linear(size,inner) for _ in range(3))
        self.out_proj = nn.Linear(inner,size)

    def forward(self, q, k, v):
        q,k,v = (p(x).unflatten(-1,(self.heads,-1)).transpose(1,2)
                 for p,x in ((self.q_proj,q),(self.k_proj,k),(self.v_proj,v)))
        return self.out_proj(F.scaled_dot_product_attention(q,k,v).transpose(1,2).flatten(2))


class _TwoWay(nn.Module):
    def __init__(self, size, first):
        super().__init__()
        self.first = first
        self.self_attn = _Attention(size,size)
        self.cross_attn_token_to_image = _Attention(size,size//2)
        self.cross_attn_image_to_token = _Attention(size,size//2)
        self.mlp = _Mlp(size,2048,nn.ReLU)
        self.norm1,self.norm2,self.norm3,self.norm4 = (nn.LayerNorm(size) for _ in range(4))

    def forward(self, queries, keys, query_pe, key_pe):
        # The first layer of the original replaces the queries instead of adding to them.
        if self.first:
            queries = self.self_attn(queries,queries,queries)
        else:
            q = queries+query_pe
            queries = queries+self.self_attn(q,q,queries)
        queries = self.norm1(queries)
        queries = self.norm2(queries+self.cross_attn_token_to_image(queries+query_pe,keys+key_pe,keys))
        queries = self.norm3(queries+self.mlp(queries))
        keys = self.norm4(keys+self.cross_attn_image_to_token(keys+key_pe,queries+query_pe,queries))
        return queries,keys


class _Decoder(nn.Module):
    def __init__(self, size=256):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList([_TwoWay(size,True),_TwoWay(size,False)])
        self.transformer.final_attn_token_to_image = _Attention(size,size//2)
        self.transformer.norm_final_attn = nn.LayerNorm(size)
        self.iou_token,self.mask_tokens = nn.Embedding(1,size),nn.Embedding(4,size)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(size,size//4,2,2),_Norm2d(size//4),nn.GELU(),
            nn.ConvTranspose2d(size//4,size//8,2,2),nn.GELU())
        thin = size//16
        layers = [nn.ConvTranspose2d(size//8,thin,2,2),_Norm2d(thin),nn.GELU(),
                  nn.ConvTranspose2d(thin,thin,2,2),_Norm2d(thin),nn.GELU()]
        for _ in range(3):
            layers += [nn.Conv2d(thin,thin,3,padding=1),_Norm2d(thin),nn.GELU()]
        self.output_upscaling_hr = nn.Sequential(*layers,nn.Conv2d(thin,thin,3,padding=1),nn.GELU())
        self.output_hypernetworks_mlps_hr = _Layers(size,thin)

    def forward(self, image, place, prompts):
        b,c,h,w = image.shape
        start = torch.cat([self.iou_token.weight,self.mask_tokens.weight]).expand(b,-1,-1)
        tokens = torch.cat([start,prompts],1)
        keys,place = image.flatten(2).transpose(1,2),place.flatten(2).transpose(1,2)
        queries = tokens
        for layer in self.transformer.layers:
            queries,keys = layer(queries,keys,tokens,place)
        queries = queries+self.transformer.final_attn_token_to_image(queries+tokens,keys+place,keys)
        queries = self.transformer.norm_final_attn(queries)
        fine = self.output_upscaling_hr(self.output_upscaling(keys.transpose(1,2).reshape(b,c,h,w)))
        return torch.einsum("bc,bchw->bhw",self.output_hypernetworks_mlps_hr(queries[:,1]).float(),fine.float())


class StrokeNet(nn.Module):
    """RGB crops of at most 1024 pixels a side to the likelihood of a text stroke at every pixel."""

    def __init__(self):
        super().__init__()
        self.image_encoder,self.modal_aligner,self.mask_decoder = _Encoder(),_Aligner(256),_Decoder()
        self.register_buffer("gaussian",torch.zeros(2,128))

    def _place(self, h, w, like):
        y = (torch.arange(h,device=like.device,dtype=torch.float32)+0.5)/GRID*2-1
        x = (torch.arange(w,device=like.device,dtype=torch.float32)+0.5)/GRID*2-1
        grid = torch.stack(torch.meshgrid(y,x,indexing="ij")[::-1],-1)
        angle = 2*math.pi*(grid @ self.gaussian.float())
        return torch.cat([angle.sin(),angle.cos()],-1).permute(2,0,1)[None].to(like.dtype)

    def forward(self, x):
        image = self.image_encoder(x)
        return self.mask_decoder(image,self._place(*image.shape[-2:],image),self.modal_aligner(image))
