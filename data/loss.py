from torch import autograd
from data.utils import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp

l1loss = nn.L1Loss()
l2loss = nn.MSELoss()


def loss_tv_1p_edge_ref_w(pred, vmodels, edges):
    """

    :param pred:
    :param vmodel_ideal:
    :return:
    """
    pred_x, pred_y = total_variation_loss_xy(pred)
    vmodel_ideal_x, vmodel_ideal_y = total_variation_loss_xy(vmodels)
    total_variation = torch.abs(pred_x - vmodel_ideal_x) + torch.abs(pred_y - vmodel_ideal_y)
    edge_weight = dilate_tv(edges)

    ref = reflection_coe(vmodels)
    ref_weight = reflection_weight(ref, edges)
    ref_variation = total_variation * ref_weight

    loss = torch.sum(ref_variation)
    loss = loss / (vmodels.size(0) * torch.sum(edge_weight))
    return loss


def loss_tv1(pred, vmodels, edges):
    """

    :param pred:
    :param vmodel_ideal:
    :return:
    """
    pred_x, pred_y = total_variation_loss_xy(pred)
    vmodel_ideal_x, vmodel_ideal_y = total_variation_loss_xy(vmodels)
    total_variation = torch.abs(pred_x - vmodel_ideal_x) + torch.abs(pred_y - vmodel_ideal_y)
    edge_weight = dilate_tv(edges)

    ref = reflection_coe(vmodels)
    ref_weight = reflection_weight(ref, edges)
    ref_variation = total_variation * ref_weight

    loss = torch.sum(ref_variation)
    loss = loss / (vmodels.size(0) * torch.sum(edge_weight))
    return loss


def dilate_tv(loss_out_w):
    kernel = torch.ones((1, 1, 3, 3), dtype=torch.float).to('cuda')
    loss_out_w = loss_out_w.to(torch.float)
    dilated_tensor = F.conv2d(loss_out_w, kernel,
                              padding=1, stride=1)
    result = torch.zeros_like(dilated_tensor)
    result[dilated_tensor != 0 ] = 1
    return result


def reflection_coe(vmodels):

    x_deltas = vmodels[:, :, 1:, :] - vmodels[:, :, :-1, :]
    x_sum = vmodels[:, :, 1:, :] + vmodels[:, :, :-1, :]
    ref = x_deltas / x_sum

    ref[torch.isnan(ref)] = 0
    result = torch.zeros_like(vmodels)


    result[:, :, 1:, :] = torch.abs(ref)
    return result


def reflection_weight(ref, edges):
    """

    :param ref:
    :return:
    """
    #
    max_pool = torch.nn.MaxPool2d(kernel_size=3, stride=1, padding=1)


    ref_max = max_pool(ref)
    edge_dilate = dilate_tv(edges)
    ref_ideal = ref_max * edge_dilate
    ref_result = torch.where((ref_ideal != 0) & (ref_ideal < 0.05), 2, 1) * edge_dilate

    return ref_result


def total_variation_loss_xy(vmodel_ideal):
    """
    :param vmodel_ideal:   vmodels  tensor  [none, 1, 70, 70]
    :return: tensor  [none, 1, 70, 70]
    """

    x_deltas = vmodel_ideal[:, :, 1:, :] - vmodel_ideal[:, :, :-1, :]
    y_deltas = vmodel_ideal[:, :, :, 1:] - vmodel_ideal[:, :, :, :-1]

    x_deltas_padded_matrix = torch.zeros_like(vmodel_ideal)
    y_deltas_padded_matrix = torch.zeros_like(vmodel_ideal)

    x_deltas_padded_matrix[:, :, 1:, :] = x_deltas
    y_deltas_padded_matrix[:, :, :, 1:] = y_deltas

    return x_deltas_padded_matrix, y_deltas_padded_matrix


def calculate_edge(edges):
    kernel = torch.ones((1, 1, 3, 3), dtype=torch.float).to('cuda')
    loss_out_w = edges.to(torch.float)
    dilated_tensor = F.conv2d(loss_out_w, kernel, padding=1, stride=1)
    result = torch.zeros_like(dilated_tensor)
    result[dilated_tensor != 0] = 1
    return result


def criterion_inv(outputs, vmodels):
    loss_g2v = l2loss(outputs, vmodels)
    return loss_g2v


def criterion_fcn(outputs, vmodels):
    loss_g1v = l1loss(outputs, vmodels)
    return loss_g1v


def criterion_MMT_SEG(pred, gt, lambda_tv=0.001, epsilon=1e-6):
    # 基础损失项
    l1loss = nn.L1Loss()
    l2loss = nn.MSELoss()

    loss_g1v = l1loss(pred, gt)
    loss_g2v = l2loss(pred, gt)
    base_loss = loss_g1v + loss_g2v


    if pred.dim() == 4:

        diff_x = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        diff_y = pred[:, :, 1:, :] - pred[:, :, :-1, :]


        diff_x = F.pad(diff_x, (0, 1, 0, 0))
        diff_y = F.pad(diff_y, (0, 0, 1, 0))
    else:
        raise ValueError("Unsupported input shape")
    tv_loss = torch.sqrt(diff_x.pow(2) + diff_y.pow(2) + epsilon).sum()
    tv_loss = tv_loss / pred.size(0)


    total_loss = base_loss + lambda_tv * tv_loss
    return total_loss, base_loss, tv_loss


def criterion_MMT_Open(pred, gt, lambda_tv=0.00001, epsilon=1e-6):

    l1loss = nn.L1Loss()
    l2loss = nn.MSELoss()


    loss_g1v = l1loss(pred, gt)
    loss_g2v = l2loss(pred, gt)
    base_loss = loss_g1v + loss_g2v


    if pred.dim() == 4:

        diff_x = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        diff_y = pred[:, :, 1:, :] - pred[:, :, :-1, :]


        diff_x = F.pad(diff_x, (0, 1, 0, 0))
        diff_y = F.pad(diff_y, (0, 0, 1, 0))
    else:
        raise ValueError("Unsupported input shape")


    tv_loss = torch.sqrt(diff_x.pow(2) + diff_y.pow(2) + epsilon).sum()
    tv_loss = tv_loss / pred.size(0)


    total_loss = base_loss + lambda_tv * tv_loss

    return total_loss, base_loss, tv_loss

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


class LossDDNet:
    def __init__(self, weights=[1, 1], entropy_weight=[1, 1]):
        '''
        Define the loss function of DDNet
        :param weights:         The weights of the two decoders in the calculation of the loss value.
        :param entropy_weight:  The weights of the two output channels in the second decoder.
        '''

        self.criterion1 = nn.MSELoss()
        ew = torch.from_numpy(np.array(entropy_weight).astype(np.float32)).cuda()
        self.criterion2 = nn.CrossEntropyLoss(weight=ew)    # For multi-classification, the current issue is a binary problem (either black or white).
        self.weights = weights

    def __call__(self, outputs1, outputs2, targets1, targets2):
        '''
        :param outputs1: Output of the first decoder
        :param outputs2: Velocity model
        :param targets1: Output of the second decoder
        :param targets2: Profile of the speed model
        :return:
        '''
        mse = self.criterion1(outputs1, targets1)
        cross = self.criterion2(outputs2, torch.squeeze(targets2).long())
        criterion = (self.weights[0] * mse + self.weights[1] * cross)

        return criterion

class SSIM(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()
        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)
            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)
            self.window = window
            self.channel = channel
        return _ssim(img1, img2, window, self.window_size, channel, self.size_average)

class Wasserstein_GP(nn.Module):
    def __init__(self, device, lambda_gp):
        super(Wasserstein_GP, self).__init__()
        self.device = device
        self.lambda_gp = lambda_gp

    def forward(self, real, fake, model):
        gradient_penalty = self.compute_gradient_penalty(model, real, fake)
        loss_real = torch.mean(model(real))
        loss_fake = torch.mean(model(fake))
        loss = -loss_real + loss_fake + gradient_penalty * self.lambda_gp
        return loss, loss_real-loss_fake, gradient_penalty

    def compute_gradient_penalty(self, model, real_samples, fake_samples):
        alpha = torch.rand(real_samples.size(0), 1, 1, 1, device=self.device)
        interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
        d_interpolates = model(interpolates)
        gradients = autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones(real_samples.size(0), d_interpolates.size(1)).to(self.device),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradients = gradients.view(gradients.size(0), -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        return gradient_penalty


def criterion_g(pred, gt, net_d=None):
    l1loss = nn.L1Loss()
    l2loss = nn.MSELoss()
    loss_g1v = l1loss(pred, gt)
    loss_g2v = l2loss(pred, gt)
    loss = 100 * loss_g1v + 100 * loss_g2v
    if net_d is not None:
        loss_adv = -torch.mean(net_d(pred))
        loss += loss_adv
    return loss, loss_g1v, loss_g2v

def criterion_tu(outputs, vmodels, edges):
    loss_glv = l1loss(outputs, vmodels)
    loss_g2v = l2loss(outputs, vmodels)
    loss_pixel = 0.5 * loss_glv + 0.5 * loss_g2v
    edge_weight = calculate_edge(edges)
    loss_edge = torch.sum(edge_weight * torch.abs(outputs-vmodels)) / (vmodels.size(0) * torch.sum(edge_weight))
    result_loss = 0.7 * loss_pixel + 0.3 * loss_edge
    return result_loss

IS_HIGH_VERSION = tuple(map(int, torch.__version__.split('+')[0].split('.'))) > (1, 7, 1)
if IS_HIGH_VERSION:
    import torch.fft
class FocalFrequencyLoss(nn.Module):
    """The torch.nn.Module class that implements focal frequency loss - a
    frequency domain loss function for optimizing generative models.

    Ref:
    Focal Frequency Loss for Image Reconstruction and Synthesis. In ICCV 2021.
    <https://arxiv.org/pdf/2012.12821.pdf>

    Args:
        loss_weight (float): weight for focal frequency loss. Default: 1.0
        alpha (float): the scaling factor alpha of the spectrum weight matrix for flexibility. Default: 1.0
        patch_factor (int): the factor to crop image patches for patch-based focal frequency loss. Default: 1
        ave_spectrum (bool): whether to use minibatch average spectrum. Default: False
        log_matrix (bool): whether to adjust the spectrum weight matrix by logarithm. Default: False
        batch_matrix (bool): whether to calculate the spectrum weight matrix using batch-based statistics. Default: False
    """

    def __init__(self, loss_weight=1.0, alpha=1.0, patch_factor=1, ave_spectrum=False, log_matrix=False, batch_matrix=False):
        super(FocalFrequencyLoss, self).__init__()
        self.loss_weight = loss_weight
        self.alpha = alpha
        self.patch_factor = patch_factor
        self.ave_spectrum = ave_spectrum
        self.log_matrix = log_matrix
        self.batch_matrix = batch_matrix

    def tensor2freq(self, x):
        # crop image patches
        patch_factor = self.patch_factor
        _, _, h, w = x.shape
        assert h % patch_factor == 0 and w % patch_factor == 0, (
            'Patch factor should be divisible by image height and width')
        patch_list = []
        patch_h = h // patch_factor
        patch_w = w // patch_factor
        for i in range(patch_factor):
            for j in range(patch_factor):
                patch_list.append(x[:, :, i * patch_h:(i + 1) * patch_h, j * patch_w:(j + 1) * patch_w])

        # stack to patch tensor
        y = torch.stack(patch_list, 1)

        # perform 2D DFT (real-to-complex, orthonormalization)
        if IS_HIGH_VERSION:
            freq = torch.fft.fft2(y, norm='ortho')
            freq = torch.stack([freq.real, freq.imag], -1)
        else:
            freq = torch.rfft(y, 2, onesided=False, normalized=True)
        return freq

    def loss_formulation(self, recon_freq, real_freq, matrix=None):
        # spectrum weight matrix
        if matrix is not None:
            # if the matrix is predefined
            weight_matrix = matrix.detach()
        else:
            # if the matrix is calculated online: continuous, dynamic, based on current Euclidean distance
            matrix_tmp = (recon_freq - real_freq) ** 2
            matrix_tmp = torch.sqrt(matrix_tmp[..., 0] + matrix_tmp[..., 1]) ** self.alpha

            # whether to adjust the spectrum weight matrix by logarithm
            if self.log_matrix:
                matrix_tmp = torch.log(matrix_tmp + 1.0)

            # whether to calculate the spectrum weight matrix using batch-based statistics
            if self.batch_matrix:
                matrix_tmp = matrix_tmp / matrix_tmp.max()
            else:
                matrix_tmp = matrix_tmp / matrix_tmp.max(-1).values.max(-1).values[:, :, :, None, None]

            matrix_tmp[torch.isnan(matrix_tmp)] = 0.0
            matrix_tmp = torch.clamp(matrix_tmp, min=0.0, max=1.0)
            weight_matrix = matrix_tmp.clone().detach()

        assert weight_matrix.min().item() >= 0 and weight_matrix.max().item() <= 1, (
            'The values of spectrum weight matrix should be in the range [0, 1], '
            'but got Min: %.10f Max: %.10f' % (weight_matrix.min().item(), weight_matrix.max().item()))

        # frequency distance using (squared) Euclidean distance
        tmp = (recon_freq - real_freq) ** 2
        freq_distance = tmp[..., 0] + tmp[..., 1]

        # dynamic spectrum weighting (Hadamard product)
        loss = weight_matrix * freq_distance
        return torch.mean(loss)

    def forward(self, pred, target, matrix=None, **kwargs):
        """Forward function to calculate focal frequency loss.

        Args:
            pred (torch.Tensor): of shape (N, C, H, W). Predicted tensor.
            target (torch.Tensor): of shape (N, C, H, W). Target tensor.
            matrix (torch.Tensor, optional): Element-wise spectrum weight matrix.
                Default: None (If set to None: calculated online, dynamic).
        """
        pred_freq = self.tensor2freq(pred)
        target_freq = self.tensor2freq(target)

        # whether to use minibatch average spectrum
        if self.ave_spectrum:
            pred_freq = torch.mean(pred_freq, 0, keepdim=True)
            target_freq = torch.mean(target_freq, 0, keepdim=True)

        # calculate focal frequency loss
        return self.loss_formulation(pred_freq, target_freq, matrix) * self.loss_weight