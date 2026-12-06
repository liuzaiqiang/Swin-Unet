import logging
import time
import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom
import torch.nn as nn


# 学习注释：可微 soft Dice 损失，使用概率与 one-hot 目标计算重叠；不等同于测试时离散掩膜的病例级 Dice。
class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


# 学习注释：Dice/HD95 保留原作者空掩膜约定；扩展 ASSD 在空表面时保持 NaN。
def calculate_metric_percase(pred, gt, full_metrics=False, dice_only=False):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    # 原作者 utils.py：假阳性（预测非空、GT空）Dice=1/HD95=0；
    # 预测为空（包括双方空）Dice=0/HD95=0。此约定不代表通用临床评价标准。
    pred_present, gt_present = bool(pred.any()), bool(gt.any())
    both = pred_present and gt_present
    dice = float(metric.binary.dc(pred, gt)) if both else float(pred_present and not gt_present)
    if dice_only:
        return dice
    cached_asd = None
    if both and pred.ndim == 3:
        from synapse_surface import surface_metrics
        hd95, cached_asd = surface_metrics(pred, gt)
    else:
        hd95 = float(metric.binary.hd95(pred, gt)) if both else 0.0
    if full_metrics:
        # IoU/ASSD 是扩展指标，原作者未定义空掩膜规则。
        iou = float(metric.binary.jc(pred, gt)) if both else (0.0 if pred_present or gt_present else 1.0)
        asd = (cached_asd if cached_asd is not None else float(metric.binary.assd(pred, gt))) if both else float("nan")
        return dice, hd95, iou, asd
    return dice, hd95


# 学习注释：将完整三维病例拆为二维切片进行模型推理，再将预测恢复到原始空间尺寸并拼回三维数组。最终指标以病例三维掩膜为单位，而非先对每张切片求 Dice 再平均。
def test_single_volume(image, label, net, classes, patch_size=[256, 256], test_save_path=None, case=None, z_spacing=1, save_png=False, full_metrics=False, dice_only=False):
    started = time.perf_counter()
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]
            if x != patch_size[0] or y != patch_size[1]:
                slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)  # previous using 0
            input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
            net.eval()
            with torch.no_grad():
                outputs = net(input)
                out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                if x != patch_size[0] or y != patch_size[1]:
                    pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                else:
                    pred = out
                prediction[ind] = pred
            if full_metrics and ((ind + 1) % 50 == 0 or ind + 1 == image.shape[0]):
                logging.info("CASE_INFERENCE %s slices=%d/%d", case, ind+1, image.shape[0])
    else:
        input = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            out = torch.argmax(torch.softmax(net(input), dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
    if full_metrics:
        logging.info("CASE_METRICS_START %s inference_seconds=%.3f", case, time.perf_counter()-started)
    metric_list = []
    for i in range(1, classes):
        if full_metrics:
            logging.info("CASE_METRIC_ORGAN %s label=%d", case, i)
        metric_list.append(calculate_metric_percase(prediction == i, label == i, full_metrics=full_metrics, dice_only=dice_only))

    if full_metrics:
        logging.info("CASE_METRICS_END %s total_seconds=%.3f", case, time.perf_counter()-started)
    if test_save_path is not None:
        if full_metrics:
            logging.info("CASE_SAVE_START %s", case)
        # 仅有数组而无物理坐标元数据，保存无损 NPZ，不伪造 NIfTI 空间信息。
        from pathlib import Path
        np.savez_compressed(Path(test_save_path) / (case + '.npz'), image=image, label=label, prediction=prediction)
        if save_png and image.ndim == 3:
            logging.info("CASE_PNG_START %s slices=%d", case, image.shape[0])
            for index in range(image.shape[0]):
                if index and index % 25 == 0:
                    logging.info("CASE_PNG_PROGRESS %s slices=%d/%d", case, index, image.shape[0])
                for name, slice_labels in (("gt", label[index]), ("pred", prediction[index])):
                    save_synapse_overlay(image[index], slice_labels, classes,
                        Path(test_save_path) / f"{case}_{index}_{name}.png")
            logging.info("CASE_PNG_END %s", case)
    return metric_list


def save_synapse_overlay(image, slice_labels, classes, output):
    """Use the original EMCAD palette and PNG settings in a headless renderer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from segmentation_mask_overlay import overlay_masks
    from project_paths import ORGAN_NAMES
    my_colors = ['red', 'darkorange', 'yellow', 'forestgreen', 'blue', 'purple', 'magenta', 'cyan', 'deeppink', 'chocolate', 'olive', 'deepskyblue', 'darkviolet']
    cmaps = mcolors.CSS4_COLORS
    cmap = {k: cmaps[k] for k in sorted(cmaps.keys()) if k in my_colors[:classes - 1]}
    masks = [slice_labels == i for i in range(1, classes)]
    fig = overlay_masks(image, masks, labels=list(ORGAN_NAMES), colors=cmap, mask_alpha=0.5)
    try:
        fig.savefig(output, bbox_inches="tight", dpi=300)
    finally:
        plt.close(fig)


def check_synapse_png():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    image = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
    labels = np.arange(64, dtype=np.uint8).reshape(8, 8) % 9
    try:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "preflight.png"
            save_synapse_overlay(image, labels, 9, path)
            if not path.is_file():
                raise RuntimeError("Expected PNG was not created")
    except Exception as exc:
        raise RuntimeError("Synapse PNG preflight failed: check segmentation-mask-overlay and Matplotlib, or explicitly use SAVE_PNG=0") from exc
