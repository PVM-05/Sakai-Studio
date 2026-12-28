import torch
import torch.nn as nn


class AdversarialLoss(nn.Module):
    """
    EN: Adversarial loss, see https://arxiv.org/abs/1711.10337
    VI: Hàm mất mát đối kháng, xem https://arxiv.org/abs/1711.10337
    """

    def __init__(self, type='nsgan', target_real_label=1.0, target_fake_label=0.0):
        """
        EN: type: 'nsgan', 'lsgan' or 'hinge'. target_real_label and target_fake_label are the
        target values of real and generated images.
        VI: type: 'nsgan', 'lsgan' hoặc 'hinge'. target_real_label và target_fake_label là giá
        trị đích của ảnh thật và ảnh sinh ra.
        """
        super(AdversarialLoss, self).__init__()
        self.type = type
        # EN: Buffers are saved and loaded together with the model
        # VI: Buffer được lưu và nạp cùng mô hình
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))

        if type == 'nsgan':
            # EN: Binary cross-entropy (non-saturating GAN)
            # VI: Entropy chéo nhị phân (GAN không bão hòa)
            self.criterion = nn.BCELoss()
        elif type == 'lsgan':
            # EN: Mean squared error (least squares GAN)
            # VI: Sai số bình phương trung bình (GAN bình phương tối thiểu)
            self.criterion = nn.MSELoss()
        elif type == 'hinge':
            self.criterion = nn.ReLU()

    def __call__(self, outputs, is_real, is_disc=None):
        """
        EN: Compute the loss. is_real: the sample is real; is_disc: the discriminator is being
        trained.
        VI: Tính mất mát. is_real: mẫu là ảnh thật; is_disc: đang huấn luyện bộ phân biệt.
        """
        if self.type == 'hinge':
            if is_disc:
                if is_real:
                    outputs = -outputs
                return self.criterion(1 + outputs).mean()
            else:
                return (-outputs).mean()
        else:
            labels = (self.real_label if is_real else self.fake_label).expand_as(
                outputs)
            loss = self.criterion(outputs, labels)
            return loss
