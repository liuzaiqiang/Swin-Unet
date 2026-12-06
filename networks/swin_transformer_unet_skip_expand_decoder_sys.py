import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from einops import rearrange
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


# 该类是当前公开源码中定义的专家门控前馈网络。应检查调用链而不是仅凭类名判断它是否属于模型：默认 SwinTransformerBlock 使用 Mlp，不能把这个额外定义的 MoE 类直接描述为原论文贡献。若自行改为使用该类，将改变参数量与训练行为，属于新模型实验。
# 这个类定义了一个带门控的多专家前馈模块。它不是当前 SwinTransformerBlock 中实际构造的 Mlp，不要仅凭类存在就认为实验使用了 MoE。阅读时需要追踪实例化位置和 forward 调用。这里的 gat
# ing_network 输出维度是 dim 而不是 num_experts，因此 softmax 在特征维归一化，不能直接解读为每个专家的概率；本次仅解释原代码，不修正潜在设计问题。
class MoEFFNGating(nn.Module):
    def __init__(self, dim, hidden_dim, num_experts):
        super(MoEFFNGating, self).__init__()
        # Linear(dim, dim) 作用在输入最后一维上，每个 token 共享同一组权重。输入若为 [B,L,C] 且 C=dim，输出仍为 [B,L,C]。门控值的最后一维对应通道而非专家编号，和常见 MoE 的 [B
        # ,L,E] 路由形式不同。
        self.gating_network = nn.Linear(dim, dim)
        # ModuleList 会注册其中的子网络，因而 model.parameters()、state_dict()、cuda() 和 train()/eval() 都能遍历它们。每个专家有独立的两个线性层及 GELU，不是复
        # 用同一个实例；列表推导式执行 num_experts 次。每个专家保持输出通道 dim，便于后面堆叠。
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)) for _ in range(num_experts)])

    def forward(self, x):
        # 对 x 计算门控原始分数，形状与 x 相同；这一步是可学习的通道线性变换。
        weights = self.gating_network(x)
        # softmax 在最后一个维度归一化，得到非负且和为1的通道权重；不在专家轴上归一化。
        weights = torch.nn.functional.softmax(weights, dim=-1)
        # 每个专家均执行完整的前向传播，没有稀疏路由或 Top-K 专家选择，因此计算量随专家数增加。
        outputs = [expert(x) for expert in self.experts]
        # stack 新增第0维作为专家维，若 x 为 [B,L,C]，outputs 变成 [E,B,L,C]。
        outputs = torch.stack(outputs, dim=0)
        # weights.unsqueeze(0) 插入可广播的专家维，所有专家共享同一个通道权重；sum(dim=0) 消去专家维得到 [B,L,C]。请注意这里不是通常的按专家概率加权求和。
        outputs = (weights.unsqueeze(0) * outputs).sum(dim=0)
        return outputs


# Transformer 的逐 token 前馈网络，第一层线性变换扩展特征通道，经过 GELU 非线性和 Dropout 后，第二层线性变换恢复原通道数。与注意力不同，它不会在 token 位置之间直接交换信息。输入和输出最后一维保持一致才能进行残差相加。
# 标准 Transformer FFN（前馈网络）负责在每个 token 内混合通道，而窗口注意力负责 token 之间的信息交互。两者互补：注意力可从邻居获取语义，MLP 对获取的信息做非线性变换。这里通常采用 C→4C
# →C 的通道扩张与压缩，中间 GELU，引入非线性表达能力。由于所有 token 共用同一组 Linear 权重，不会改变 token 数 L，也不会改变 H、W。以第一级 [B,3136,96] 为例，第一层输出 [B
# ,3136,384]，第二层恢复 [B,3136,96]，所以外部残差能够直接相加。不要把此处的隐藏维度当成图像分辨率。
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        # 未指定输出维度时回退为输入维度，保证标准残差分支的输入输出通道一致。
        out_features = out_features or in_features
        # 未指定隐藏层宽度时采用输入维度；实际 Swin block 显式传入 int(dim*mlp_ratio)。
        hidden_features = hidden_features or in_features
        # 第一个全连接层只改变最后一个通道维度，权重形状为 [hidden_features,in_features]，偏置默认为开启。
        self.fc1 = nn.Linear(in_features, hidden_features)
        # 实例化激活函数而非直接调用类名，默认 GELU；它平滑地抑制部分负值，不像 ReLU 那样把所有负值直接置零。
        self.act = act_layer()
        # 第二个线性层将扩展后的隐藏特征投影回输出维度，便于与原 token 做残差加法。
        self.fc2 = nn.Linear(hidden_features, out_features)
        # Dropout 训练时随机置零元素并缩放剩余元素，eval 模式不执行随机丢弃。本代码前向中复用同一个 Dropout 实例两次，但两次随机掩膜不必相同。
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        # 将每个 token 的 C 维特征映射到隐藏空间；B 与 L 不变。
        x = self.fc1(x)
        # 非线性激活使两层线性投影不再等价于一个线性矩阵乘法。
        x = self.act(x)
        # 对激活后的隐藏特征施加 Dropout；默认 drop=0 时等价于恒等映射。
        x = self.drop(x)
        # 压缩通道至 out_features，通常恢复原始 C，以适配外层残差。
        x = self.fc2(x)
        # 输出投影后再次施加 Dropout，不改变形状。
        x = self.drop(x)
        return x


# 窗口划分是 Swin 降低注意力计算开销的关键。输入是 BHWC，而非 PyTorch 卷积常见的 BCHW。以 224×224 CT 经 4×4 PatchEmbed 得到 56×56 token 网格为例，windo
# w_size=7，每边可分成8个窗口，共64个窗口；每个窗口49个 token。全局注意力要建立 3136×3136 的相关矩阵，而窗口注意力只建立64份49×49的矩阵。这里没有卷积、学习参数、平均池化或信息丢弃，仅重
# 排元素。H、W 必须能被窗口边长整除；默认分辨率序列56、28、14、7均满足。划分前后的 token 总量保持 B×H×W，后续 window_reverse 能恢复原来坐标顺序。
def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    # 从 BHWC 张量解包四个维度：B 是 batch，H/W 是 token 网格尺寸，C 是每个 token 的嵌入维数。
    B, H, W, C = x.shape
    # view 把 H 拆成窗口行数与窗口内部行号，把 W 拆成窗口列数与窗口内部列号；56×56 对应 [B,8,7,8,7,C]。元素总数不变。
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    # permute 交换窗口内部行和窗口列维度，使每个窗口内部像素相邻；contiguous 保证后续 view 兼容连续存储；最后合并 B 与窗口行列成为 [B*64,7,7,C]。
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    # 返回窗口张量，后续 reshape 为 [B*64,49,C]，每个窗口独立计算注意力。
    return windows


# window_reverse 是 window_partition 的逆变换。它不做上采样，不改变通道数，也不把不同窗口的特征求平均。输入已经经过注意力，数值发生变化，但几何位置仍可根据窗口排列恢复。恢复之后仍处于可能循
# 环移位的坐标系，SwinTransformerBlock 会根据 shift_size 再执行反向 roll。
def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    # 窗口第一维包含 B×nW，nW=H*W/window_size²，因此除回窗口数推得原 batch；不能把第一维直接当作病例数。
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    # 按 batch、窗口行、窗口列、窗口内行、窗口内列、通道恢复六维结构。
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    # 交换内部行和窗口列轴，恢复图像行列顺序，然后合并对应维度为 [B,H,W,C]。
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# 窗口内多头自注意力。输入为每个窗口的 token 序列，QKV 线性映射后按 head 拆分，注意力矩阵描述窗口内部不同位置的关联。相对位置偏置在 softmax 前加入，移位窗口的 mask 阻止循环移位造成的虚假跨边界连接。
# 窗口多头自注意力实现公式 Softmax(QK^T/√d + relative_bias + mask)V。W-MSA 与 SW-MSA 使用同一个注意力类；是否传入 mask 由外层 block 决定。多头将 C 分成
#  num_heads 个子空间，各头分别学习 token 关系，输出再拼回 C。默认第一级 C=96、3头，每头32维；后续192/6、384/12、768/24也都是32维。7×7窗口内 N=49，注意力权重形状为 [
# B*nW,heads,49,49]。相对位置偏置不是固定绝对坐标，而是以两个 token 的行列差作为索引，共享相同相对位移的参数。这样既保留局部空间关系，也避免为每个位置对单独学习一组参数。mask 只处理移位窗口的边
# 界连接，不是器官真值 mask。
class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        # 保存特征维度 C，后续用于构造 QKV 投影、输出投影和计算复杂度。
        self.dim = dim
        # 窗口大小为二元组 (Wh,Ww)，支持以行列分别描述窗口尺寸。
        self.window_size = window_size  # Wh, Ww
        # 保存注意力头数；dim 应可整除 num_heads 才能 reshape 成等宽子空间。
        self.num_heads = num_heads
        # 每头通道数 d=C/heads，默认各 stage 均为32。
        head_dim = dim // num_heads
        # 缩放系数默认为 d 的负二分之一次方；QK 点积随维度增大方差会增加，缩放可避免 softmax 过早饱和。若提供非零 qk_scale 则使用它。
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        # 相对偏置表是 nn.Parameter，会参与反向传播并随权重文件保存。7×7窗口内相对行差与列差分别取 -6..6，因此有13×13=169种位移，每种位移为每个头学习一个标量。参数量为169×heads，而不是49×
        # 49×heads。表在构造时为零，后面用截断正态重新初始化。注意它在注意力 logits 上相加，而不是加到 token embedding 上。
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        # 生成窗口内行坐标 0..Wh-1，不需要梯度。
        coords_h = torch.arange(self.window_size[0])
        # 生成窗口内列坐标 0..Ww-1。
        coords_w = torch.arange(self.window_size[1])
        # meshgrid 构造二维坐标网格，stack 后第0维区分行坐标与列坐标，形状 [2,Wh,Ww]。
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        # flatten 从第1维开始将网格展平成 N 个 token，形状 [2,N]。
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        # 利用广播分别计算每个查询 token 和键 token 的坐标差，得到 [2,N,N]；正负差不能被直接当作表的数组索引。
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        # 调整为 [N,N,2]，让最后一维存放相对行差和列差。
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        # 相对行差加 Wh-1，从有符号区间平移到非负索引区间。
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        # 相对列差加 Ww-1，处理方式与行差相同。
        relative_coords[:, :, 1] += self.window_size[1] - 1
        # 行索引乘以列方向的位移种类数，相当于把二维表按行展开。
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        # 把调整后的行、列索引求和得到唯一的一维偏置表索引；同一位移对应同一编号。
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        # register_buffer 注册非训练张量，会随模块迁移到 GPU 并默认写入 state_dict，但不被优化器当作参数更新。
        self.register_buffer("relative_position_index", relative_position_index)

        # 一次 Linear 将 C 映射为3C，等价于三个独立的 Q、K、V 线性投影拼接。bias 是否开启由 qkv_bias 决定。
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # 对 softmax 之后的注意力概率执行 Dropout，而不是对 Q/K/V 输入直接执行。
        self.attn_drop = nn.Dropout(attn_drop)
        # 多头输出拼接后用 Linear(C,C) 混合各头信息，保持残差所需维度。
        self.proj = nn.Linear(dim, dim)
        # 输出投影后的 Dropout，由 proj_drop 控制。
        self.proj_drop = nn.Dropout(proj_drop)

        # 截断正态分布初始化相对位置偏置，std=0.02；后续训练将学习器官边缘、纹理等局部关系需要的位置偏置。
        trunc_normal_(self.relative_position_bias_table, std=.02)
        # softmax 在最后一维即键 token 维度归一化，每个查询在当前窗口内得到一组权重。
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        # B_ 表示窗口批次 B*nW，不是原图 batch；N 是窗口 token 数，7×7 时49；C 是嵌入通道。
        B_, N, C = x.shape
        # QKV 投影后形状 [B_,N,3C]，reshape 成 [B_,N,3,heads,d]，permute 成 [3,B_,heads,N,d]，便于取出三类张量并在每个头独立矩阵乘法。每个 token 的特征被分头而
        # 非把 token 序列分给不同头。
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        # 沿最前面的 QKV 轴分别取得 q、k、v，各为 [B_,heads,N,d]；显式索引兼容 TorchScript。
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        # 将缩放系数乘到 q 上，等价于对之后的点积整体除以 √d。
        q = q * self.scale
        # q 与 k 的最后两维转置做矩阵乘法，得到 [B_,heads,N,N]。第 i 行第 j 列表示第 i 个 token 对第 j 个 token 的未归一化关联分数，而非最终概率。这里仅在每个窗口内部计算，窗口之间不会
        # 直接建立相关矩阵。
        attn = (q @ k.transpose(-2, -1))

        # 把 [N,N] 的相对位移索引展平，从可训练表中查出每对 token 对应的多头偏置，再 reshape 为 [N,N,heads]。
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        # 将头轴放到前面，得到 [heads,N,N]，以便广播到所有窗口。
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        # unsqueeze(0) 增加窗口轴，所有窗口共享同一种位移对应的偏置参数；加在 softmax 前。
        attn = attn + relative_position_bias.unsqueeze(0)

        # 有 mask 表示该窗口注意力需要阻止循环移位导致的错误跨边界连接；普通窗口 mask 为 None。
        if mask is not None:
            # mask 第一维为一张图内的窗口数，用来将窗口批次拆回真实 batch。
            nW = mask.shape[0]
            # 把 logits 恢复为 [B,nW,heads,N,N]，mask 扩展为 [1,nW,1,N,N]，因此同一张图的窗口掩膜可广播到所有样本和所有注意力头。mask 的 -100 使非法位置 softmax 权重接近零
            # ，但不是对 CT 图像裁剪。
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            # 合并 B 与窗口轴回 [B_,heads,N,N]，后面的代码与普通窗口保持相同接口。
            attn = attn.view(-1, self.num_heads, N, N)
            # 带 mask 的 logits 归一化；每行对应一个查询 token。
            attn = self.softmax(attn)
        else:
            # 不需要屏蔽的普通窗口直接归一化。
            attn = self.softmax(attn)

        # 在训练模式对注意力权重随机丢弃；若为0或eval则不改变其值。
        attn = self.attn_drop(attn)

        # 将每个查询的权重向量与 V 相乘，形状由 [B_,heads,N,N]×[B_,heads,N,d] 变为 [B_,heads,N,d]，再交换 token 与头轴并合并 heads*d=C，恢复 [B_,N,C]。每个
        # 输出 token 是窗口内 value 的加权组合，不是分类概率。
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        # 用输出 Linear 在通道维度融合多个注意力头的结果。
        x = self.proj(x)
        # 输出投影后施加 Dropout，形状不变。
        x = self.proj_drop(x)
        # 返回窗口内经过注意力更新的 token，外层负责恢复二维位置与残差连接。
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.window_size}, num_heads={self.num_heads}'

    # 理论计算量函数只根据 N、C 和头数计数，不会执行实际前向，不等同于 GPU 推理耗时或整个模型 FLOPs。
    def flops(self, N):
        # calculate flops for 1 window with token length of N
        flops = 0
        # qkv = self.qkv(x)
        # QKV 三次 C→C 的线性投影，每个 token 约3C²个乘加。
        flops += N * self.dim * 3 * self.dim
        # attn = (q @ k.transpose(-2, -1))
        # QK 点积为每个头的 N×d 与 d×N 相乘，头数乘以 N²d。
        flops += self.num_heads * N * (self.dim // self.num_heads) * N
        #  x = (attn @ v)
        # 注意力概率与 V 的乘法同样约 heads×N²×d。
        flops += self.num_heads * N * N * (self.dim // self.num_heads)
        # x = self.proj(x)
        # 最终输出投影约 N×C² 个乘加；统计口径通常不逐一计入 softmax、偏置和 dropout。
        flops += N * self.dim * self.dim
        return flops


# 核心 Swin block，将 LayerNorm、窗口注意力和 MLP 以两条残差路径连接。相邻 block 交替采用普通窗口与移位窗口，扩大跨窗口信息传播范围而不直接构造全图注意力矩阵。输入序列长度必须与当前分辨率一致。
# SwinTransformerBlock 是完整的注意力残差单元。输入为 [B,L,C]，其中 L=H×W；先 LayerNorm，再 reshape 为二维网格；普通 block 直接窗口划分，移位 block 先 r
# oll；局部注意力完成后还原窗口并逆移位；最后用两次残差更新，第一条是注意力分支，第二条是 MLP 分支。W-MSA 与 SW-MSA 在同一 stage 交替，使原本处于不同窗口的相邻 token 有机会在下一 blo
# ck 交互。空间分辨率与通道数在 block 内保持不变，真正的降采样在 PatchMerging。以第一级为例，56×56×96 经过两个 block 后仍然是56×56×96；因此可以连续堆叠。这里的 LayerNo
# rm 是对每个 token 的最后 C 维标准化，不依赖 batch 的统计量。
class SwinTransformerBlock(nn.Module):
    r""" Swin Transformer Block.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        # 若特征图某一边不大于预设窗口，当前实现将窗口缩小至最短边并关闭移位；例如最深7×7 stage 的窗口已经覆盖全图，再移动没有必要。
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            # 关闭移位使最深层不生成不必要的移位掩膜。
            self.shift_size = 0
            # 设置实际窗口边长为较小空间维度，避免超出特征尺寸。
            self.window_size = min(self.input_resolution)
        # 断言 shift_size 必须非负且小于窗口尺寸，否则 roll 和切片掩膜无法按设计工作。
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        # 第一个 LayerNorm 对 token 通道归一化，是 pre-norm 残差结构。
        self.norm1 = norm_layer(dim)
        # 建立窗口自注意力子模块，参数包含实际窗口大小、头数、QKV 偏置及 dropout；不负责整图窗口划分。
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        # DropPath 在训练时以样本为单位随机丢弃残差分支并缩放保留分支，与逐元素 Dropout 不同；0时使用 Identity，不改变计算图接口。
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        # 第二个 LayerNorm 位于 MLP 之前，独立于第一层的可学习缩放与偏置。
        self.norm2 = norm_layer(dim)
        # MLP 隐藏维度为 dim×mlp_ratio 的整数，常见比例4。
        mlp_hidden_dim = int(dim * mlp_ratio)
        # 建立 token 通道前馈网络，输出维度默认恢复 dim。
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        # 只有移位窗口需要 mask。循环 roll 会把图像左边移动到右边、上边移动到底部；若直接做注意力，物理上相距很远的 token 会被错误视为相邻。下面把图像边界切为3×3区域并分配编号，窗口内比较编号，只允许来自同一合
        # 法区域的 token 建立连接。该 mask 与图像内容及分割标签无关，尺寸由当前 stage 的 H、W、window_size、shift_size 唯一确定，可在构造时算好并保存。注意它屏蔽的是注意力矩阵的某些位置
        # 对，而不是把器官预测删除。普通窗口不需要该限制。
        if self.shift_size > 0:
            # calculate attention mask for SW-MSA
            # 取当前 stage 固定的 token 网格大小，用于构造注意力区域编号。
            H, W = self.input_resolution
            # 创建 [1,H,W,1] 的辅助区域图，初始全零；它不是输入 CT，也不是分割标签。
            img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
            # 将高度划分为前部、靠近尾部的窗口带和最后 shift_size 行，负索引从尾部计数。
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            # 宽度方向同样划为三段，与高度组合得到九块区域。
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            # 区域计数器从0开始，每遍历一个区域就递增。
            cnt = 0
            # 遍历行区间；内层循环遍历列区间。
            for h in h_slices:
                # 当前 h、w 组合指定辅助图中的一块矩形区域。
                for w in w_slices:
                    # 将矩形内所有位置填同一个区域编号，之后靠编号差判断连接是否合法。
                    img_mask[:, h, w, :] = cnt
                    # 区域计数递增，保证不同区域具有不同标识。
                    cnt += 1

            # 使用真实特征相同的窗口划分规则处理辅助图，从而让 mask 的窗口顺序与特征窗口严格一致。
            mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
            # 把窗口内行列合成 N 个编号，得到 [nW,N]。
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            # 广播相减得到 [nW,N,N]，编号差为0说明两个 token 属于同一区域。
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            # 不同区域填 -100，相同区域填0。加入 attention logits 后非法位置的 exp 值极小，防止循环移位引入虚假邻接。
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            # 普通窗口不构造 mask，减少额外内存和计算。
            attn_mask = None

        # 将 mask 注册为 buffer，随模块移动设备及权重保存，不作为学习参数。
        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x):
        # 取得构造阶段记录的当前分辨率，而不是从 token 序列长度猜测 H、W。
        H, W = self.input_resolution
        # 解包 B、L、C，L 应与空间网格位置数一致。
        B, L, C = x.shape
        # 用断言提前检查 L=H×W，避免错误分辨率引发无法解释的 reshape 异常。
        assert L == H * W, "input feature has wrong size"

        # 保留原始输入作为第一条残差捷径；没有 clone，也没有修改原始张量的值。
        shortcut = x
        # 先在 token 的通道维归一化，使注意力分支输入尺度更稳定。
        x = self.norm1(x)
        # 从 [B,L,C] 恢复到 [B,H,W,C]，为二维移位和窗口划分准备。
        x = x.view(B, H, W, C)

        # cyclic shift
        # shift_size>0 时使用移位窗口，否则使用普通窗口。
        if self.shift_size > 0:
            # torch.roll 沿 H、W 轴分别循环移动 -shift_size 个位置；例如窗口7、移位3，把原窗口边界内部的 token 重新组合，使相邻旧窗口之间产生信息交互。roll 不会插入或删除元素，越过边界的元素从
            # 另一端回卷，因此必须结合前面构造的 attention mask，避免边缘误连接。
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            # 普通窗口直接使用原二维特征，不进行循环移位。
            shifted_x = x

        # partition windows
        # 将移位后的二维特征分割成小窗口，[B,H,W,C] 变成 [B*nW,M,M,C]。
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
        # 将窗口的 M×M 网格展平为长度 M² 的 token 序列，进入 WindowAttention。
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA
        # 在每个窗口内调用多头注意力，mask 为预计算的合法关系约束；输出仍为 [B*nW,M²,C]。
        attn_windows = self.attn(x_windows, mask=self.attn_mask)  # nW*B, window_size*window_size, C

        # merge windows
        # 还原每个窗口的二维行列维度，为 window_reverse 提供输入。
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        # 将窗口恢复成完整移位特征网格 [B,H,W,C]，保持窗口顺序。
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C

        # reverse cyclic shift
        # 若前面做过循环移位，现在必须使用相反方向恢复空间坐标。
        if self.shift_size > 0:
            # 沿 H、W 正向 roll 相同步长，精确逆转先前的坐标变换。
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            # 未移位时直接使用 window_reverse 的结果。
            x = shifted_x
        # 再次展平成 [B,H*W,C]，与 shortcut 的形状一致。
        x = x.view(B, H * W, C)

        # FFN
        # 第一条残差将原 token 与注意力更新量相加。DropPath 只作用于新分支，不丢弃 shortcut。它能让信息和梯度跨越注意力层直接传递，缓解深层优化困难。这里不是把两个张量在通道上拼接，也不是跳连 U-Net 
        # 的 encoder/decoder 融合；它属于一个 block 内部的局部残差。
        x = shortcut + self.drop_path(x)
        # 第二条残差先对更新后的 x 做 LayerNorm，再通过 MLP 和 DropPath，最后与 x 相加。两次残差都保持 [B,L,C]。注意力负责跨 token 的空间语义交互，MLP 负责每个 token 内的通道
        # 变换。顺序是注意力在前、MLP 在后，两个归一化层分别训练。
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        # 返回当前 block 的输出；空间尺寸和通道维度未变化。
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, " \
               f"window_size={self.window_size}, shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"

    def flops(self):
        flops = 0
        H, W = self.input_resolution
        # norm1
        flops += self.dim * H * W
        # W-MSA/SW-MSA
        nW = H * W / self.window_size / self.window_size
        flops += nW * self.attn.flops(self.window_size * self.window_size)
        # mlp
        flops += 2 * H * W * self.dim * self.dim * self.mlp_ratio
        # norm2
        flops += self.dim * H * W
        return flops


# 编码器阶段之间的下采样。将相邻2×2 token 按通道拼接为4C，随后归一化与线性降维到2C，空间宽高各减半。它不是 MaxPooling；局部信息通过可训练线性映射压缩，后续需要跳连恢复空间细节。
# PatchMerging 是编码器 stage 之间的下采样，不是最大池化。每2×2相邻 token 按固定顺序取出四组子网格，在通道维拼接为4C，再用 LayerNorm 和线性层投影为2C。举例 [B,3136,96
# ] 即56×56×96，先得到28×28×384，最后输出 [B,784,192]。空间位置数变为原来的1/4，通道数变为2倍，因此每层整体元素数约减半。四个邻域 token 先全部参与拼接再学习压缩，与直接抽样丢弃三组
#  token 不同。输入 H、W 必须是偶数。经过三个合并层后，224×224输入的 token 网格从56变到28、14、7。保留的高分辨率 encoder 特征随后通过 U 型跳连补充解码细节。
class PatchMerging(nn.Module):
    r""" Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        # Linear(4C,2C) 学习融合四个空间邻居；bias=False 是源码设定，不能为了加注释改变它。
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        # 在拼接的4C通道上进行 LayerNorm，再执行降维。
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        # 获取固定的 token 网格 H、W。
        H, W = self.input_resolution
        # 读取实际 batch、token 数和通道数。
        B, L, C = x.shape
        # 保证 token 序列能重新排列为 H×W。
        assert L == H * W, "input feature has wrong size"
        # 检查两个空间维均为偶数，否则四种步长切片的大小不一致，无法拼接。
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        # 将序列恢复为二维 BHWC，方便按行列奇偶取样。
        x = x.view(B, H, W, C)

        # 取偶数行偶数列，对应每个2×2邻域左上角，大小 [B,H/2,W/2,C]。
        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        # 取奇数行偶数列，对应左下角；与 x0 尺寸一致。
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        # 取偶数行奇数列，对应右上角。
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        # 取奇数行奇数列，对应右下角。
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        # 将四个位置的特征按源码固定顺序沿通道拼接，每个新 token 含4C维信息。
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        # 把低分辨率二维网格展平成 H/2×W/2 个 token，每个 token 4C维。
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        # 先对4C维特征归一化，稳定邻域融合时的数值尺度。
        x = self.norm(x)
        # 将4C压缩至2C，完成可学习的下采样输出。
        x = self.reduction(x)

        return x

    def extra_repr(self) -> str:
        return f"input_resolution={self.input_resolution}, dim={self.dim}"

    def flops(self):
        H, W = self.input_resolution
        flops = H * W * self.dim
        flops += (H // 2) * (W // 2) * 4 * self.dim * 2 * self.dim
        return flops


# 解码器2倍上采样模块。先对每个 token 做线性通道扩张，再通过重排把通道信息分配到更细的空间网格，最后归一化。与双线性插值不同，特征扩张包含可学习参数，但重排本身不增加可学习参数。
# PatchExpand 是解码器中学习式上采样，原理类似通道到空间的 PixelShuffle，但操作在 token 序列与 BHWC 表示上。对于输入 [B,H*W,C]，Linear 先扩展到2C，再把每个 toke
# n 的通道拆为2×2个空间子位置，每个位置保留 (2C)/4=C/2 通道；输出 [B,4HW,C/2]。例如7×7×768 经此层变成14×14×384。相比普通双线性插值，它通过训练学习四个子位置的不同特征，不只是对
# 已有像素数值做固定加权。这里的 rearrange 本身没有学习参数，真正可学习的是前面的 Linear。需要保证扩展后的 C 能被4整除。源码主要使用 dim_scale=2 的分支，不要误以为任意倍率均可直接套用。
class PatchExpand(nn.Module):
    def __init__(self, input_resolution, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        # 当 dim_scale=2 时将通道扩展至2dim；Identity 分支不做投影。后续重排固定使用2×2，因此不是任意倍率通用上采样。
        self.expand = nn.Linear(dim, 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()
        # 上采样之后每个 token 的通道数为 dim/2，因此 LayerNorm 按 dim//dim_scale 建立。
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        # 取输入 token 网格原来的高宽。
        H, W = self.input_resolution
        # 先做线性通道扩展，为随后在空间维创建四个子位置提供足够信息。
        x = self.expand(x)
        # 此处 C 指扩展后的通道数，不再是构造参数 dim。
        B, L, C = x.shape
        # 检查 token 数能否恢复为原 H×W 网格。
        assert L == H * W, "input feature has wrong size"

        # 恢复 BHWC，便于 einops 拆分通道。
        x = x.view(B, H, W, C)
        # rearrange 将最后一维按 p1=2、p2=2、c=C/4 分解，分别把 p1 并入高度、p2 并入宽度。输出 [B,2H,2W,C/4]；这是确定性重排，输入输出元素总数相同。
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=2, p2=2, c=C // 4)
        # 将新的空间网格合并为长度4HW的序列，通道为原始 dim/2。
        x = x.view(B, -1, C // 4)
        # 对新 token 的通道归一化，输出可与同分辨率 encoder skip 拼接。
        x = self.norm(x)

        return x


# 最终4倍扩张模块，恢复 PatchEmbed 时降低的空间分辨率。对于224输入，最后阶段56×56的 token 网格被恢复到224×224。随后分割头将特征映射为每像素类别 logits，不在这里执行 argmax。
# FinalPatchExpand_X4 用于恢复原始图像分辨率。最浅解码特征为56×56×96，仍是输入224×224的四分之一边长。先使用 Linear 将每个 token 的96维扩展为1536维，即16×96，再按
# 4×4子位置重新排列，得到224×224×96。它不会直接输出9类 logits，之后还要经过1×1卷积把96通道映射至9类。该步骤区别于前面倍率2、通道减半的 PatchExpand：这里空间面积扩大16倍但最终通道维
# 仍为96。注意构造的 expand 固定为16dim，因此它是为4倍上采样设计，dim_scale 并不是随意设置的通用倍率开关。
class FinalPatchExpand_X4(nn.Module):
    def __init__(self, input_resolution, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.dim_scale = dim_scale
        # 将每个 token 的 dim 维变成16dim，为4×4位置各分配 dim 个通道。
        self.expand = nn.Linear(dim, 16 * dim, bias=False)
        # 记录最终输出通道 dim；上采样4倍后保持通道宽度。
        self.output_dim = dim
        # LayerNorm 对恢复后的每个 token 的 dim 维归一化。
        self.norm = norm_layer(self.output_dim)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        # 执行通道扩展，数值通过可训练矩阵生成。
        x = self.expand(x)
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        # 将扩展后的序列恢复至原始低分辨率二维网格。
        x = x.view(B, H, W, C)
        # 把通道分解为4×4子位置与输出通道，再将子位置并入 H、W，得到4H×4W。
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=self.dim_scale, p2=self.dim_scale,
                      c=C // (self.dim_scale ** 2))
        # 将高分辨率图展平为序列，最后一维恢复 output_dim。
        x = x.view(B, -1, self.output_dim)
        # 对每个高分辨率 token 进行归一化，交给外部分类卷积。
        x = self.norm(x)

        return x


# 编码器 stage 容器，依次执行多个 SwinTransformerBlock，普通窗口和移位窗口交替配置。若不是最后一个 stage，还通过 PatchMerging 进行下采样。use_checkpoint 可以通过重新计算部分前向来节省激活显存，但不是默认的训练优化。
# BasicLayer 管理编码器一个 stage 的多个 SwinTransformerBlock 和可选 PatchMerging。一个 stage 内所有 block 的分辨率与 dim 相同，末尾才下采样。默认每 
# stage 两个 block，分别使用普通窗口和移位窗口。ModuleList 确保子模块参数被 PyTorch 注册。最深 stage 不执行下采样，避免7×7继续折半。use_checkpoint 控制梯度检查点技术
# ，只在反向传播时重新计算部分中间激活以换取显存；它不是磁盘上的训练权重 checkpoint。
class BasicLayer(nn.Module):
    """ A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        # 构造 depth 个独立 block，所有 block 参数由当前 stage 配置提供，列表中各层不共享权重。
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 # 偶数索引 shift=0，奇数索引 shift=window_size//2，实现 W-MSA 与 SW-MSA 交替；底层仍可能因特征图太小关闭移位。
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 # 若传入各层 drop_path 列表则按当前 block 索引取值，否则所有 block 使用同一个标量。
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])

        # patch merging layer
        # 若 stage 提供下采样类，实例化 PatchMerging，当前分辨率及 dim 是其输入参数。
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        # 按顺序遍历 stage 内的 block，使前一层输出作为下一层输入。
        for blk in self.blocks:
            # 开启梯度检查点时使用 checkpoint.checkpoint，训练反向过程中重算前向中间量以减少激活显存；并不保存模型文件。
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            # stage 最末尾按需下采样；不是每个 block 都执行降采样。
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"

    def flops(self):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.downsample is not None:
            flops += self.downsample.flops()
        return flops


# 解码器 stage 容器，先执行相应深度的 Swin block，再按构造配置调用 PatchExpand。与编码器不同，其空间分辨率沿解码逐渐增大。源码实际深度由 depths 的反向索引控制，并非 YAML 的 DECODER_DEPTHS 独立字段。
class BasicLayer_up(nn.Module):
    """ A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        # 解码 stage 与编码 stage 对称地使用 Swin block，区别是末尾可选 PatchExpand 而非 PatchMerging。实际构造使用 depths 的反向索引，不能把 YAML 中 DECODER
        # _DEPTHS 的存在误解为它一定控制实际层数。
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        upsample (nn.Module | None, optional): upsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, upsample=None, use_checkpoint=False):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList([
            # 构造解码器同分辨率的注意力 block 序列；在同一 stage 内保持 token 网格与 dim 不变。
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])

        # patch merging layer
        if upsample is not None:
            # 需要进入更浅尺度时实例化2倍 PatchExpand；最后的56×56 stage 不再在此处上采样。
            self.upsample = PatchExpand(input_resolution, dim=dim, dim_scale=2, norm_layer=norm_layer)
        else:
            self.upsample = None

    def forward(self, x):
        # 依次执行当前尺度的解码 block，之后再恢复空间分辨率。
        for blk in self.blocks:
            if self.use_checkpoint:
                # 梯度检查点与编码器用法相同，只改变反向时的激活保存策略。
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.upsample is not None:
            # 将当前解码特征边长翻倍、通道减半，与下一层 encoder skip 对齐。
            x = self.upsample(x)
        return x


# 将输入图像划分为不重叠的4×4 patch，并映射为96维 token。代码以 kernel_size=stride=patch_size 的卷积实现这一线性投影，所以论文所称纯 Transformer 并不表示实现中绝对不存在卷积算子。
# PatchEmbed 将原图转换成 Transformer 可处理的 token。实现采用 kernel_size=stride=4 的 Conv2d，相当于每4×4非重叠 patch 做可学习的线性投影。输入默认 [B
# ,3,224,224]，输出 [B,96,56,56]，展平空间后转置为 [B,3136,96]。医学灰度 CT 在外部包装类重复为3通道，是为了匹配 ImageNet 预训练卷积的输入通道，重复不代表新增了三个不同模态
# 。每个 patch 的16个空间位置和3个通道共同映射到96维特征。这里没有额外池化，空间缩小4倍来自卷积 stride。输入高宽必须匹配构造时的 img_size，后面的相对位置索引与 stage 分辨率也依赖此配置。
class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        # 将整数图像尺寸转换为 (H,W)，便于统一处理行列。
        img_size = to_2tuple(img_size)
        # 将 patch 边长转换成 (Ph,Pw)，默认(4,4)。
        patch_size = to_2tuple(patch_size)
        # 由整除运算求 patch 网格大小，默认56×56。
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        # 计算 patch token 总数，56×56=3136。
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        # 创建无重叠 patch 投影卷积。kernel_size 与 stride 相同，每个输出位置覆盖一个完整 patch，输出通道数为 embed_dim。
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            # 如果启用 patch_norm，建立输出通道上的 LayerNorm。
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        # 原始卷积输入为 BCHW，此处与后续 Transformer 内部 BHWC 表示不同。
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        # 明确要求输入尺寸等于模型配置值；外部数据预处理负责 resize，不能在此默默修改。
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        # 卷积得到 [B,96,56,56]，flatten(2) 合并空间成 [B,96,3136]，transpose(1,2) 转成 [B,3136,96]，Linear 与 LayerNorm 接下来作用于最后一维。
        x = self.proj(x).flatten(2).transpose(1, 2)  # B Ph*Pw C
        if self.norm is not None:
            # 对每个 patch token 的嵌入通道归一化；未启用 patch_norm 时跳过。
            x = self.norm(x)
        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops


# 完整 U 形 Swin 分割网络。构造阶段建立 patch embedding、encoder、bottleneck、decoder、跳连通道投影和最终扩张及分割输出层。训练与测试共享该类，不允许为了对齐 EMCAD 改动其核心结构。
# SwinTransformerSys 是完整 U 型分割核心。以默认 Synapse 配置为例：输入224×224，PatchEmbed→56×56×96，编码器三个 PatchMerging 依次产生28×28×192
# 、14×14×384、7×7×768；底层保持7×7。解码器第一级直接 PatchExpand 到14×14×384，然后与同尺度 encoder 跳连拼接，通过 Linear 将通道压回384，再做注意力和上采样；接下
# 来28×28×192、56×56×96 重复同类流程，最后 FinalPatchExpand_X4 得到224×224×96，并使用1×1卷积产生 [B,9,224,224] logits。注意本文件的模型类可能保留原作
# 者未实际启用的参数或工具函数，只有构造与 forward 调用链决定真实运行结构。分割输出不在网络内部 softmax，因为 CrossEntropyLoss 需要原始 logits；推理时由外部 softmax/arg
# max 得到类别图。跳连是跨 stage 的特征拼接，与 block 内残差加法不同。
class SwinTransformerSys(nn.Module):
    r""" Swin Transformer
        A PyTorch impl of : `Swin Transformer: Hierarchical Vision Transformer using Shifted Windows`  -
          https://arxiv.org/pdf/2103.14030

    Args:
        img_size (int | tuple(int)): Input image size. Default 224
        patch_size (int | tuple(int)): Patch size. Default: 4
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        embed_dim (int): Patch embedding dimension. Default: 96
        depths (tuple(int)): Depth of each Swin Transformer layer.
        num_heads (tuple(int)): Number of attention heads in different layers.
        window_size (int): Window size. Default: 7
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float): Override default qk scale of head_dim ** -0.5 if set. Default: None
        drop_rate (float): Dropout rate. Default: 0
        attn_drop_rate (float): Attention dropout rate. Default: 0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
        ape (bool): If True, add absolute position embedding to the patch embedding. Default: False
        patch_norm (bool): If True, add normalization after patch embedding. Default: True
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dim=96, depths=[2, 2, 2, 2], depths_decoder=[1, 2, 2, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, final_upsample="expand_first", **kwargs):
        super().__init__()

        print(
            "SwinTransformerSys expand initial----depths:{};depths_decoder:{};drop_path_rate:{};num_classes:{}".format(
                depths,
                depths_decoder, drop_path_rate, num_classes))

        # 保存最终类别数，Synapse 为9（背景0和8个器官）。
        self.num_classes = num_classes
        # stage 数量由 depths 长度确定，默认4。
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        # 最深编码特征维度为 embed_dim×2^(num_layers-1)，默认768。
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        # 记录上采样相关特征宽度；不要将未在 forward 中使用的属性当作额外网络层。
        self.num_features_up = int(embed_dim * 2)
        self.mlp_ratio = mlp_ratio
        self.final_upsample = final_upsample

        # split image into non-overlapping patches
        # 构造 patch embedding，使用图像尺寸、patch 尺寸、输入通道、嵌入宽度及可选归一化。
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        # 读取 token 数，用于可选绝对位置参数的形状。
        num_patches = self.patch_embed.num_patches
        # 读取 patch 网格尺寸，后续每个 stage 的尺寸都由它按2的幂推导。
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # absolute position embedding
        # ape=True 才创建绝对位置嵌入。当前标准配置通常关闭，不能把此可选分支写成实际已启用。
        if self.ape:
            # 可学习绝对位置参数形状为 [1,num_patches,embed_dim]，对 batch 广播。
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            # 初始化位置参数，随后由训练优化器更新。
            trunc_normal_(self.absolute_pos_embed, std=.02)

        # 对 patch 特征（及可选绝对位置嵌入）执行 dropout。
        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        # 用 linspace 产生从0到 drop_path_rate 的随机深度概率序列，长度为所有编码 block 数。不同深度拥有不同丢弃概率，解码器按源码反向阶段索引取用同一序列。
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build encoder and bottleneck layers
        # 创建可注册的 encoder stage 容器。
        self.layers = nn.ModuleList()
        # 遍历四个尺度，i_layer 从0到3，对应96、192、384、768通道。
        for i_layer in range(self.num_layers):
            # BasicLayer 的 dim 随 stage 翻倍，空间边长按2的幂缩小；depth 和 heads 取对应索引。除最后 stage 外设置 PatchMerging。此处实际决定 encoder 的结构。
            layer = BasicLayer(dim=int(embed_dim * 2 ** i_layer),
                               input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                                 patches_resolution[1] // (2 ** i_layer)),
                               depth=depths[i_layer],
                               num_heads=num_heads[i_layer],
                               window_size=window_size,
                               mlp_ratio=self.mlp_ratio,
                               qkv_bias=qkv_bias, qk_scale=qk_scale,
                               drop=drop_rate, attn_drop=attn_drop_rate,
                               drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                               norm_layer=norm_layer,
                               # 非最深层才执行 PatchMerging，最深层保持7×7 token 网格。
                               downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                               use_checkpoint=use_checkpoint)
            # 把当前 stage 加入 ModuleList，参数可被优化器、state_dict 和设备迁移识别。
            self.layers.append(layer)

        # build decoder layers
        # 创建解码器 stage 容器，顺序由深到浅。
        self.layers_up = nn.ModuleList()
        # 独立保存每次跳连拼接后的通道压缩 Linear；不是空间上采样层。
        self.concat_back_dim = nn.ModuleList()
        # 以解码器顺序遍历四个尺度，索引与编码器顺序相反。
        for i_layer in range(self.num_layers):
            # 除第一解码层外，decoder 特征与 encoder 同尺度特征各有 C 通道，concat 后为2C，因此使用 Linear(2C,C) 进行可学习融合。第一个解码层没有拼接，用 Identity 保持接口。
            concat_linear = nn.Linear(2 * int(embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                                      int(embed_dim * 2 ** (
                                                  self.num_layers - 1 - i_layer))) if i_layer > 0 else nn.Identity()
            # 第一个解码层直接对底层特征做2倍 PatchExpand，不重复最深编码器的 Swin block。
            if i_layer == 0:
                # 从7×7×768 上采样到14×14×384，为第一次 skip concat 做准备。
                layer_up = PatchExpand(
                    input_resolution=(patches_resolution[0] // (2 ** (self.num_layers - 1 - i_layer)),
                                      patches_resolution[1] // (2 ** (self.num_layers - 1 - i_layer))),
                    dim=int(embed_dim * 2 ** (self.num_layers - 1 - i_layer)), dim_scale=2, norm_layer=norm_layer)
            else:
                # 之后的解码 stage 使用 BasicLayer_up，输入分辨率和通道按反向编码层索引确定；实际 depth 取 depths 而不是 depths_decoder。最后一层不做2倍上采样，因为最终独立的4倍扩展负责
                # 恢复原图。
                layer_up = BasicLayer_up(dim=int(embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                                         input_resolution=(
                                         patches_resolution[0] // (2 ** (self.num_layers - 1 - i_layer)),
                                         patches_resolution[1] // (2 ** (self.num_layers - 1 - i_layer))),
                                         # 请注意这里实际索引的是 depths，而不是构造签名中的 depths_decoder；只改变后者不一定改变实际网络深度。
                                         depth=depths[(self.num_layers - 1 - i_layer)],
                                         num_heads=num_heads[(self.num_layers - 1 - i_layer)],
                                         window_size=window_size,
                                         mlp_ratio=self.mlp_ratio,
                                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                                         drop=drop_rate, attn_drop=attn_drop_rate,
                                         drop_path=dpr[sum(depths[:(self.num_layers - 1 - i_layer)]):sum(
                                             depths[:(self.num_layers - 1 - i_layer) + 1])],
                                         norm_layer=norm_layer,
                                         # 非最后解码 stage 末尾使用 PatchExpand；最后 stage 维持56×56。
                                         upsample=PatchExpand if (i_layer < self.num_layers - 1) else None,
                                         use_checkpoint=use_checkpoint)
            # 注册当前解码 stage。
            self.layers_up.append(layer_up)
            # 注册相应的拼接后 Linear 或 Identity，与解码 stage 的索引保持一致。
            self.concat_back_dim.append(concat_linear)

        # 对最深编码序列进行 LayerNorm，通道宽度为768。
        self.norm = norm_layer(self.num_features)
        # 对最浅解码序列进行 LayerNorm，通道宽度恢复96。
        self.norm_up = norm_layer(self.embed_dim)

        if self.final_upsample == "expand_first":
            print("---final upsample expand_first---")
            # 构造最后的4倍 PatchExpand，将 patch 网格恢复至输入图像的像素网格。
            self.up = FinalPatchExpand_X4(input_resolution=(img_size // patch_size, img_size // patch_size),
                                          dim_scale=4, dim=embed_dim)
            # 1×1卷积不改变空间分辨率，只将每像素96维特征映射成 num_classes 个 logits。Synapse 输出9通道；bias=False 是原作者设定。
            self.output = nn.Conv2d(in_channels=embed_dim, out_channels=self.num_classes, kernel_size=1, bias=False)

        # 递归调用 _init_weights 初始化所有注册子模块。之后训练入口会加载可匹配的 ImageNet 预训练参数，覆盖其中一部分。
        self.apply(self._init_weights)

    def _init_weights(self, m):
        # 仅针对 Linear 模块执行下面的权重初始化，卷积不在此分支中。
        if isinstance(m, nn.Linear):
            # 线性权重使用标准差0.02的截断正态初始化。
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                # 如果线性层有偏置，则初始化为0。
                nn.init.constant_(m.bias, 0)
        # LayerNorm 的可学习缩放与平移采用另一初始化规则。
        elif isinstance(m, nn.LayerNorm):
            # 归一化平移偏置初始为0。
            nn.init.constant_(m.bias, 0)
            # 归一化缩放权重初始为1。
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    # Encoder and Bottleneck
    # 编码器 forward_features 返回两项：底层经过归一化的 token 序列，以及每个 stage 开始前保存的多尺度特征。为什么在 layer(x) 之前 append？因为 BasicLayer 的末尾可能
    # 执行 PatchMerging，若在之后保存，浅层特征就已经缩小，解码器同尺度拼接会不匹配。默认保存的四个张量分别对应56×56×96、28×28×192、14×14×384和7×7×768；后续 decoder 使用前
    # 面三个高分辨率跳连，最深特征由主路径传递。保存张量引用而非 detach，训练时梯度可以从解码器沿跳连回到编码器。不要在这里为了降低显存随意 detach，这会改变训练梯度。
    def forward_features(self, x):
        # 将 BCHW 输入映射为初始 patch token [B,3136,96]。
        x = self.patch_embed(x)
        # 只在 ape 启用时加绝对位置参数，默认路径不额外加入。
        if self.ape:
            # 对每个位置的 token 加上对应的可学习位置向量，batch 共享该向量。
            x = x + self.absolute_pos_embed
        # 应用输入 dropout，不改变 token 数。
        x = self.pos_drop(x)
        # 建立 encoder 多尺度跳连缓存，存放各 stage 输入。
        x_downsample = []

        # 按编码器顺序遍历 stage。
        for layer in self.layers:
            # 在 stage 执行前保存当前尺度 token，供解码器同分辨率拼接。
            x_downsample.append(x)
            # 执行当前 stage 的注意力 block 及可选 PatchMerging，得到下一尺度特征。
            x = layer(x)

        # 对最深7×7×768序列作归一化。
        x = self.norm(x)  # B L C

        # 同时返回深层语义特征及多尺度缓存，二者都参与解码。
        return x, x_downsample

    # Dencoder and Skip connection
    # 解码器 forward_up_features 从最深层开始逐尺度恢复。inx=0 时只做 PatchExpand；之后 inx=1、2、3 分别读取 x_downsample[2]、[1]、[0]，对应14、28、56
    # 三个尺度。每次在最后通道维 concat，因此 token 数保持不变，但通道翻倍。紧接着 concat_back_dim 将2C压回C，使注意力 block 的预设维度成立。U 型跳连让解码器同时利用深层语义与浅层空间
    # 定位，尤其有助于细小器官和边界恢复。这里的索引3-inx是当前四级结构的硬编码约定，若自行修改 stage 数就不能假定它自动适配；本次不改变它。
    def forward_up_features(self, x, x_downsample):
        # 遍历解码 stage，enumerate 同时提供位置索引，用于选择相应跳连与 Linear。
        for inx, layer_up in enumerate(self.layers_up):
            # 第0层已经拿到底层编码特征，不再重复拼接自身。
            if inx == 0:
                # 底层直接上采样为下一尺度的 token。
                x = layer_up(x)
            else:
                # 在最后通道维拼接 decoder 与对应 encoder 特征，要求 B 和 L 相同；不是逐元素相加。14×14尺度下 [B,196,384] 拼成 [B,196,768]。
                x = torch.cat([x, x_downsample[3 - inx]], -1)
                # 线性层将拼接后的2C压缩为C，为当前 decoder block 输入恢复正确宽度。
                x = self.concat_back_dim[inx](x)
                # 执行该尺度 decoder block 和可能的 PatchExpand；最后一个 stage 不再做2倍扩展。
                x = layer_up(x)

        # 对56×56×96的最终解码 token 执行 LayerNorm。
        x = self.norm_up(x)  # B L C

        return x

    # up_x4 恢复像素级空间分辨率并产生分割 logits；它不是简单地把类别索引插值到原尺寸，而是先在特征层进行可学习4倍扩展，再进行逐像素类别映射。
    def up_x4(self, x):
        # 取最初 patch 网格大小，默认56×56。
        H, W = self.patches_resolution
        # 读取 batch、token 数和通道数。
        B, L, C = x.shape
        # 检查 decoder 最后 token 数等于 patch 网格位置数。
        assert L == H * W, "input features has wrong size"

        if self.final_upsample == "expand_first":
            # 执行 FinalPatchExpand_X4，得到 [B,224*224,96]。
            x = self.up(x)
            # 还原高分辨率 BHWC 网格 [B,224,224,96]。
            x = x.view(B, 4 * H, 4 * W, -1)
            # 转成卷积要求的 BCHW 格式 [B,96,224,224]。
            x = x.permute(0, 3, 1, 2)  # B,C,H,W
            # 通过1×1卷积生成9类 logits；每个像素有9个未归一化分数。训练 CE 直接接收它，DiceLoss 按配置内部 softmax，测试外部再做 argmax。
            x = self.output(x)

        return x

    # 完整 forward 串联编码、解码和最终像素分类三个阶段；输入是单张或一批二维 CT 切片，并非完整3D病例。独立测试外部循环逐切片预测并重新堆叠成3D标签，再计算病例级指标。
    def forward(self, x):
        # 先执行编码器，返回深层 token 与跳连缓存。
        x, x_downsample = self.forward_features(x)
        # 融合多尺度跳连并逐级恢复空间分辨率。
        x = self.forward_up_features(x, x_downsample)
        # 最终4倍上采样与1×1卷积生成像素级 logits。
        x = self.up_x4(x)

        # 返回原始 logits，不在网络内部进行阈值化、argmax 或损失计算。
        return x

    # 理论复杂度函数累计 patch embedding 和 encoder 各层等项。它没有完整遍历全部解码器计算，不能直接当作整个分割网络的精确 FLOPs。论文对比应使用统一统计工具和输入尺寸。
    def flops(self):
        flops = 0
        flops += self.patch_embed.flops()
        for i, layer in enumerate(self.layers):
            flops += layer.flops()
        flops += self.num_features * self.patches_resolution[0] * self.patches_resolution[1] // (2 ** self.num_layers)
        flops += self.num_features * self.num_classes
        return flops
