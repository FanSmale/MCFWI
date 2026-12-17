import os
import time
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from path_config import *
from data.read_data import *
from data.utils import *


from model.MCFWI import MCFWI, MCFWILoss

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def extract_tensor(data):
    if isinstance(data, (list, tuple)):
        return data[0]
    return data


class WarmupCosineAnnealingLR(torch.optim.lr_scheduler._LRScheduler):

    def __init__(self, optimizer, warmup_epochs, max_epochs, warmup_start_lr=1e-5, min_lr=1e-6, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.warmup_start_lr = warmup_start_lr
        self.min_lr = min_lr
        super(WarmupCosineAnnealingLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            alpha = self.last_epoch / max(1, self.warmup_epochs)
            return [self.warmup_start_lr + (base_lr - self.warmup_start_lr) * alpha for base_lr in self.base_lrs]
        else:
            progress = (self.last_epoch - self.warmup_epochs) / max(1, self.max_epochs - self.warmup_epochs)
            return [self.min_lr + 0.5 * (base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress)) for base_lr in self.base_lrs]


def main():
    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")
    print(f"Using device: {device}")


    net = MCFWI(in_channels=InChannel, out_channels=OutChannel).to(device)


    optimizer = torch.optim.AdamW(net.parameters(), lr=LearnRate, weight_decay=1e-4, betas=(0.9, 0.999))
    scheduler = WarmupCosineAnnealingLR(optimizer, warmup_epochs=5, max_epochs=Epochs, warmup_start_lr=1e-5, min_lr=1e-6)


    if ReUse:
        premodel_file = os.path.join(train_result_dir, PreModelname)
        if os.path.exists(premodel_file):
            print(f'***************** Loading pre-trained model: {premodel_file} *****************')
            net.load_state_dict(torch.load(premodel_file, map_location=device))
        else:
            print(f'Pretrained weight not found at {premodel_file}, train from scratch.')


    print('***************** Loading dataset *****************')
    trainSet = Dataset_train_edge(Data_path, TrainSize, 1, "seismic", "train")
    train_loader = DataLoader(trainSet, batch_size=BatchSize, shuffle=True, pin_memory=cuda_available, num_workers=0)

    valSet = Dataset_test_edge(Data_path, ValSize, 1, "seismic", "test")
    val_loader = DataLoader(valSet, batch_size=BatchSize, shuffle=False, pin_memory=cuda_available, num_workers=0)

    print()
    print('==================================================')
    print('           MCFWI SOTA Training Pipeline           ')
    print('==================================================')
    print(f'Seismic Dim: {DataDim} | Velocity Dim: {ModelDim}')
    print(f'Train Samples: {TrainSize} | Val Samples: {ValSize}')
    print(f'Batch Size: {BatchSize} | Epochs: {Epochs} | Base LR: {LearnRate:.5f}')


    criterion = MCFWILoss(l1_weight=1.0, l2_weight=1.0, ssim_weight=0.2, grad_weight=0.5).to(device)

    def train_epoch():
        net.train()
        total_loss = 0.0
        for i, batch_data in enumerate(train_loader):
            seismic_datas = extract_tensor(batch_data[0]).to(device).to(torch.float32)
            velocity_models = extract_tensor(batch_data[1]).to(device).to(torch.float32)

            optimizer.zero_grad()
            outputs = net(seismic_datas)
            pred = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

            loss = criterion(pred, velocity_models)
            if torch.isnan(loss):
                raise ValueError('Loss turned NaN! Please reduce learning rate.')

            loss.backward()

            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=0.5)

            optimizer.step()
            total_loss += loss.item()

        return total_loss / len(train_loader)

    def validate_epoch():
        net.eval()
        total_loss = 0.0
        total_mae = 0.0
        with torch.no_grad():
            for i, batch_data in enumerate(val_loader):
                seismic_datas = extract_tensor(batch_data[0]).to(device).to(torch.float32)
                velocity_models = extract_tensor(batch_data[1]).to(device).to(torch.float32)

                outputs = net(seismic_datas)
                pred = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

                loss = criterion(pred, velocity_models)
                total_loss += loss.item()
                total_mae += F.l1_loss(pred, velocity_models).item()

        return total_loss / len(val_loader), total_mae / len(val_loader)


    train_loss_list = np.array([])
    val_loss_list = np.array([])
    best_val_loss = float('inf')
    start_time = time.time()

    for epoch in range(Epochs):
        since = time.time()

        train_loss = train_epoch()
        val_loss, val_mae = validate_epoch()

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        time_elapsed = time.time() - since

        print(f"Epoch [{epoch + 1:03d}/{Epochs:03d}] "
              f"Train Loss: {train_loss:.5f} | "
              f"Val Loss: {val_loss:.5f} | "
              f"Val MAE: {val_mae:.5f} | "
              f"LR: {current_lr:.6f} | "
              f"Time: {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")

        os.makedirs(train_result_dir, exist_ok=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_save_path = os.path.join(train_result_dir, f"{ModelName}_best.pkl")
            torch.save(net.state_dict(), best_save_path)
            print(f"  >>> Best model saved at Epoch {epoch + 1} (Val Loss: {best_val_loss:.5f})")

        if (epoch + 1) % SaveEpoch == 0:
            periodic_path = os.path.join(train_result_dir, f"{ModelName}_epoch{epoch + 1}.pkl")
            torch.save(net.state_dict(), periodic_path)
            print(f"  >>> Periodic checkpoint saved: {periodic_path}")

        train_loss_list = np.append(train_loss_list, train_loss)
        val_loss_list = np.append(val_loss_list, val_loss)

    total_time = time.time() - start_time
    print('Training completed in {:.0f}m {:.0f}s'.format(total_time // 60, total_time % 60))


    SaveTrainResults(train_loss=train_loss_list,
                     val_loss=val_loss_list,
                     SavePath=train_result_dir,
                     ModelName=ModelName,
                     font2=font2,
                     font3=font3)


if __name__ == '__main__':
    main()