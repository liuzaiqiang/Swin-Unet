import logging
import time
import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom
import torch.nn as nn


# 可微 soft Dice 损失，使用概率与 one-hot 目标计算重叠；不等同于测试时离散掩膜的病例级 Dice。
# 训练 DiceLoss 与独立测试的离散 Dice 不能混淆。训练使用网络连续概率，保留梯度；对真实标签 one-hot 后逐类别计算平滑重叠损失。当前公式分母使用预测和标签的平方和而非简单概率和，并对整个 batch 
# 的类别张量求和。测试则先 argmax 得到离散标签，在三维病例内计算每个器官，再进行跨病例、跨器官平均。两者即使数值形式类似也不是同一个统计量。
class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    # 将整数标签 [B,H,W] 转换为 [B,C,H,W] 的 one-hot 表示，每个类别都有独立0/1掩膜。
    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        # 遍历全部类别，包括背景0。
        for i in range(self.n_classes):
            # 比较每个像素是否属于第 i 类，生成布尔掩膜。
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            # 在通道位置插入维度，得到 [B,1,H,W]，便于拼接。
            tensor_list.append(temp_prob.unsqueeze(1))
        # 在类别通道上拼接全部掩膜，不改变空间大小。
        output_tensor = torch.cat(tensor_list, dim=1)
        # 转为浮点张量，便于与预测概率相乘及求梯度。
        return output_tensor.float()

    # 计算单个类别的 soft Dice loss。输入 score 是连续概率，而不是 argmax 后的离散类别图；target 是该类 one-hot 掩膜。
    def _dice_loss(self, score, target):
        # 确保真实标签是浮点数，用于平方及乘积。
        target = target.float()
        # 平滑项1e-5避免分母为0，提高数值稳定性；保留原作者设置。
        smooth = 1e-5
        # 预测概率与真值逐像素相乘再求和，是真值前景内的预测概率质量。
        intersect = torch.sum(score * target)
        # 标签平方和；one-hot 标签只有0/1，平方后等于前景元素数。
        y_sum = torch.sum(target * target)
        # 预测概率平方和，不是简单求和；这是本实现 Dice loss 公式的重要细节。
        z_sum = torch.sum(score * score)
        # 计算 (2×交集+epsilon)/(预测平方和+标签平方和+epsilon)，得到软重叠系数。
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        # 用1减去软 Dice 转成最小化目标。
        loss = 1 - loss
        return loss

    # 对全部类别计算平均损失，可选择是否先 softmax 和传入类别权重。
    def forward(self, inputs, target, weight=None, softmax=False):
        # 若调用者传入原始 logits，应设置 softmax=True；本 trainer 正是这种调用。
        if softmax:
            # 沿类别轴归一化，各像素的9类概率和为1。
            inputs = torch.softmax(inputs, dim=1)
        # 将整数真值转换成与预测概率同形状的 one-hot 张量。
        target = self._one_hot_encoder(target)
        if weight is None:
            # 默认每个类别损失权重相同。
            weight = [1] * self.n_classes
        # 严格检查预测与标签 one-hot 形状一致，防止不正确广播。
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        class_wise_dice = []
        loss = 0.0
        # 遍历0..C-1，训练 Dice 包含背景，不能直接与测试前景8类 Dice 等同。
        for i in range(0, self.n_classes):
            # 只选当前类别通道，计算该类别的可微损失。
            dice = self._dice_loss(inputs[:, i], target[:, i])
            # item() 提取数值用于内部列表，不影响返回 loss 的计算图。
            class_wise_dice.append(1.0 - dice.item())
            # 将类别损失乘权重后累加，梯度仍然保留。
            loss += dice * weight[i]
        # 按类别数取平均；若自定义权重，分母仍是类别数，不是权重和。
        return loss / self.n_classes


# Dice/HD95 保留原作者空掩膜约定；扩展 ASSD 在空表面时保持 NaN。
# 独立测试使用二值掩膜计算 Dice/HD95/IoU/ASSD。先判断前景是否存在，再避免对空表面调用距离函数。当前保留作者特殊空掩膜 Dice 约定：预测有前景而真值为空时 Dice=1，其他空情形为0；这不是通用数学
# 定义，跨模型比较时必须核对口径。HD95 的空值分支返回0，ASSD 无双侧表面时为NaN。不要在阅读注释时误以为这些是所有论文通用的处理规则。
def calculate_metric_percase(pred, gt, full_metrics=False, dice_only=False):
    # 将预测正值原地改为1；通常调用者已传入 prediction==i 的布尔掩膜。
    pred[pred > 0] = 1
    # 真值同样二值化；每次只评价一个前景类别。
    gt[gt > 0] = 1
    # 原作者 utils.py：假阳性（预测非空、GT空）Dice=1/HD95=0；
    # 预测为空（包括双方空）Dice=0/HD95=0。此约定不代表通用临床评价标准。
    # 分别判断两个掩膜有没有任何非零体素。
    pred_present, gt_present = bool(pred.any()), bool(gt.any())
    # 双方都存在前景才具有常规的双向表面距离。
    both = pred_present and gt_present
    # 双方非空时使用 MedPy Dice；空分支保留作者特殊约定，不是对所有空掩膜统一返回NaN。
    dice = float(metric.binary.dc(pred, gt)) if both else float(pred_present and not gt_present)
    # 每轮轻量评估只需要 Dice，因此直接返回，避免高成本三维距离变换。
    if dice_only:
        return dice
    # 缓存 ASSD，以便完整评价时复用同一次双向距离。
    cached_asd = None
    # 非空三维掩膜采用共同前景包围盒裁剪的精确计算；二维路径仍沿用原 MedPy。
    if both and pred.ndim == 3:
        from synapse_surface import surface_metrics
        # 从同一组双向表面距离计算 HD95 与 pooled ASSD，不对掩膜缩放，也不忽略离群假阳性。
        hd95, cached_asd = surface_metrics(pred, gt)
    else:
        # 对于非三维或空掩膜保留原 HD95 计算或零值规则。
        hd95 = float(metric.binary.hd95(pred, gt)) if both else 0.0
    # 完整独立测试才输出4项指标，候选权重命名路径只要求 Dice 和 HD95。
    if full_metrics:
        # IoU/ASSD 是扩展指标，原作者未定义空掩膜规则。
        # 双方非空时计算交并比；空情况下采用当前分支既定 IoU 常量规则。
        iou = float(metric.binary.jc(pred, gt)) if both else (0.0 if pred_present or gt_present else 1.0)
        # 非空时使用缓存的三维 ASSD，或二维 MedPy；空表面返回 NaN，不伪造有效距离。
        asd = (cached_asd if cached_asd is not None else float(metric.binary.assd(pred, gt))) if both else float("nan")
        return dice, hd95, iou, asd
    return dice, hd95


# 将完整三维病例拆为二维切片进行模型推理，再将预测恢复到原始空间尺寸并拼回三维数组。最终指标以病例三维掩膜为单位，而非先对每张切片求 Dice 再平均。
# test_single_volume 实现二维网络的三维病例级评价。输入 DataLoader batch=1，形状通常 [1,D,H,W]。去掉 batch 后遍历 D 个轴向切片；每张图缩放为网络224×224，得到
# 离散预测后以最近邻恢复原 H×W，并堆回 [D,H,W]。这样模型仍为2D，但 Dice 与表面距离基于完整病例，而不是先计算每张切片 Dice 再平均。Dice-only 用于每轮观察，完整候选评估计算 Dice/HD
# 95，独立测试额外计算 IoU/ASSD 并可保存预测。输出和日志选择不应改变网络前向或指标定义。
def test_single_volume(image, label, net, classes, patch_size=[256, 256], test_save_path=None, case=None, z_spacing=1, save_png=False, full_metrics=False, dice_only=False, confusion_out=None, research_report=None):
    # 记录开始时间，统计病例推理及指标阶段耗时。
    started = time.perf_counter()
    # 去掉 batch 轴、迁移 CPU、断开 autograd 后转 NumPy。不能随意 squeeze 所有维度，否则深度为1时可能丢失病例轴。
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    # 三维体积进入逐切片推理分支。
    from research_diagnostics import Confidence,case_matrices,counts_from_matrix,surface_bundle
    confidence=Confidence(classes) if research_report is not None else None
    if len(image.shape) == 3:
        # 创建与真值同形状的病例级预测缓存。
        prediction = np.zeros_like(label)
        # 遍历深度轴，每次处理一个二维切片，不把完整3D体积送入2D网络。
        for ind in range(image.shape[0]):
            # 按当前深度位置取得原始 H×W 图像。
            slice = image[ind, :, :]
            # 记录原始高宽，预测后要恢复到这个尺寸。
            x, y = slice.shape[0], slice.shape[1]
            # 若尺寸不是模型要求的 patch_size，则先缩放图像。
            if x != patch_size[0] or y != patch_size[1]:
                # 使用三阶样条插值缩放连续 CT 灰度；order=3 是原代码设定。
                slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)  # previous using 0
            # NumPy 图像转换成 Tensor，再插入 batch 和 channel 两个轴得到 [1,1,H,W]，float() 确保浮点输入，cuda() 迁移GPU。
            input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
            # 切换 eval 模式，关闭训练时 Dropout、DropPath 等随机行为。
            net.eval()
            # 不记录 autograd，降低推理显存，且不会执行反向更新。
            with torch.no_grad():
                # 网络对单个二维切片输出 [1,C,224,224] logits。
                outputs = net(input)
                # 沿类别维做 softmax，再 argmax 得到每像素类别索引 [1,H,W]，去掉 batch 得 [H,W]。argmax 只用于推理，不用于训练可微损失。
                prob=torch.softmax(outputs,dim=1)
                out = torch.argmax(prob, dim=1).squeeze(0)
                # 将类别图移回 CPU，转换成 NumPy。
                out = out.cpu().detach().numpy()
                if x != patch_size[0] or y != patch_size[1]:
                    # 预测标签必须使用 order=0 最近邻插值，保持整数类别；不能用双线性或三次插值直接缩放类别 ID。
                    pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                else:
                    pred = out
                # 把当前原尺寸二维预测写回病例相应深度位置，最终得到与真值对齐的3D预测。
                prediction[ind] = pred
                if confidence is not None:
                    conf=prob.amax(1)[0].cpu().numpy()
                    if x != patch_size[0] or y != patch_size[1]:
                        conf=zoom(conf,(x/patch_size[0],y/patch_size[1]),order=0)
                    confidence.add(pred,label[ind],conf)
            # 独立完整测试每50张及最后一张输出一次推理进度，便于定位是否仍运行。
            if full_metrics and ((ind + 1) % 50 == 0 or ind + 1 == image.shape[0]):
                logging.info("CASE_INFERENCE %s slices=%d/%d", case, ind+1, image.shape[0])
    else:
        # 二维输入备用分支同样添加 batch/channel 维，不是3D模型。
        input = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            # 对二维图像执行网络前向、softmax 和 argmax，输出类别索引。
            prob=torch.softmax(net(input),dim=1)
            out = torch.argmax(prob, dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
            if confidence is not None:confidence.add(prediction,label,prob.amax(1)[0].cpu().numpy())
    # 完整独立测试记录网络推理完成、开始CPU指标阶段。
    if full_metrics:
        logging.info("CASE_METRICS_START %s inference_seconds=%.3f", case, time.perf_counter()-started)
    # 创建列表存放各前景器官指标，顺序与标签1..8一致。
    metric_list = []
    diag_rows=[]
    matrices=case_matrices(prediction,label,classes) if research_report is not None else None
    # 背景0不参与病例8器官平均值。
    for i in range(1, classes):
        if full_metrics:
            logging.info("CASE_METRIC_ORGAN %s label=%d", case, i)
        # 每次将多类别预测与真值变成某一类的3D二值掩膜，再按指定模式计算指标。
        if matrices is not None:
            counts=counts_from_matrix(matrices[0],i)
            if confusion_out is not None:confusion_out.append(counts)
            tp,tn,fp,fn=counts
            if tp+fp and tp+fn:
                da,db,extra=surface_bundle(prediction==i,label==i)
                values=(2.*tp/(2*tp+fp+fn),extra["hd95_grid"],tp/(tp+fp+fn),float(np.concatenate([da,db]).mean()))
                del da,db
            else:
                extra={}
                values=(float(bool(tp+fp) and not(tp+fn)),0.,0. if tp+fp+fn else 1.,float("nan"))
            metric_list.append(values)
            diag_rows.append(dict(dice=values[0],hd95=values[1],surface_diagnostics=extra))
            continue
        if confusion_out is not None:
            from confusion_counts import confusion_counts
            confusion_out.append(confusion_counts(prediction == i, label == i))
        metric_list.append(calculate_metric_percase(prediction == i, label == i, full_metrics=full_metrics, dice_only=dice_only))

    if full_metrics:
        logging.info("CASE_METRICS_END %s total_seconds=%.3f", case, time.perf_counter()-started)
    if research_report is not None:research_report.add_case(case,prediction,label,diag_rows,matrices,confidence)
    # 有测试输出目录才保存预测数据，不影响返回的指标。
    if test_save_path is not None:
        if full_metrics:
            logging.info("CASE_SAVE_START %s", case)
        # 仅有数组而无物理坐标元数据，保存无损 NPZ，不伪造 NIfTI 空间信息。
        from pathlib import Path
        # 保存原始图像、真值及预测为压缩 NPZ，后续可以离线绘图和复核，不需要重新GPU推理。该语句实际写 NPZ，不是 NIfTI。
        np.savez_compressed(Path(test_save_path) / (case + '.npz'), image=image, label=label, prediction=prediction)
        # PNG 导出只在开启 save_png 且有3D输入时执行。
        if save_png and image.ndim == 3:
            logging.info("CASE_PNG_START %s slices=%d", case, image.shape[0])
            # 逐切片输出 GT 和 Pred 两张叠加图，完整病例可能生成数百文件，耗时主要在CPU绘图与磁盘IO。
            for index in range(image.shape[0]):
                # 每25张切片打印一次导出进度。
                if index and index % 25 == 0:
                    logging.info("CASE_PNG_PROGRESS %s slices=%d/%d", case, index, image.shape[0])
                # 同一个灰度图分别叠加真值及预测，便于对比误分区域。
                for name, slice_labels in (("gt", label[index]), ("pred", prediction[index])):
                    save_synapse_overlay(image[index], slice_labels, classes,
                        Path(test_save_path) / f"{case}_{index}_{name}.png")
            logging.info("CASE_PNG_END %s", case)
    # 返回按前景类别顺序排列的指标列表，由 test.py 或在线评价器聚合。
    return metric_list


# 保存单张掩膜叠加图。沿用原有 CSS4 调色板、器官列表、0.5透明度和300DPI；绘图操作与分割模型预测相互独立。
def save_synapse_overlay(image, slice_labels, classes, output):
    """Use the original EMCAD palette and PNG settings in a headless renderer."""
    import matplotlib
    # 使用 Agg 无窗口后端，服务器无桌面环境也能生成 PNG。
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    # 仅在需要绘图时导入第三方叠加模块，关闭 PNG 时不会因为该库缺失而失败。
    from segmentation_mask_overlay import overlay_masks
    from project_paths import ORGAN_NAMES
    my_colors = ['red', 'darkorange', 'yellow', 'forestgreen', 'blue', 'purple', 'magenta', 'cyan', 'deeppink', 'chocolate', 'olive', 'deepskyblue', 'darkviolet']
    cmaps = mcolors.CSS4_COLORS
    # 对 CSS4 名称排序后筛选预设颜色，顺序以实际字典传入第三方库为准；不能根据未排序 my_colors 直接推断类别颜色。
    cmap = {k: cmaps[k] for k in sorted(cmaps.keys()) if k in my_colors[:classes - 1]}
    # 构造每个前景类别的独立布尔掩膜，不染背景。
    masks = [slice_labels == i for i in range(1, classes)]
    # 将多类掩膜叠加到同一灰度图，图例使用 ORGAN_NAMES，透明度0.5。
    fig = overlay_masks(image, masks, labels=list(ORGAN_NAMES), colors=cmap, mask_alpha=0.5)
    try:
        # 按300DPI编码 PNG，tight bbox 裁去多余边缘；图片分辨率并非原始模型输入尺寸。
        fig.savefig(output, bbox_inches="tight", dpi=300)
    finally:
        # 无论保存是否异常都关闭 figure，防止数千张图累积绘图对象和内存。
        plt.close(fig)


# 正式 GPU 推理前先用8×8合成图测试真实绘图链路，尽早发现依赖/API/编码异常。它不是医学样本，也不参与任何评价。
def check_synapse_png():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    # 生成小尺寸浮点灰度图，不读取真实数据。
    image = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
    # 生成0..8标签覆盖各前景类别。
    labels = np.arange(64, dtype=np.uint8).reshape(8, 8) % 9
    try:
        # 使用临时目录，检查结束后自动删除合成 PNG。
        with TemporaryDirectory() as directory:
            path = Path(directory) / "preflight.png"
            # 调用与正式测试相同的渲染函数，而不是仅检查 import 是否成功。
            save_synapse_overlay(image, labels, 9, path)
            if not path.is_file():
                raise RuntimeError("Expected PNG was not created")
    except Exception as exc:
        # 预检失败保留原异常链并给出关闭 PNG 的替代方式，不静默吞掉错误。
        raise RuntimeError("Synapse PNG preflight failed: check segmentation-mask-overlay and Matplotlib, or explicitly use SAVE_PNG=0") from exc
