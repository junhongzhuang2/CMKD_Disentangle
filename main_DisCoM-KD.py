
import torch
import torch.nn as nn
import sys
from torch.utils.data import TensorDataset, DataLoader,Dataset
import numpy as np
from sklearn.utils import shuffle
from model_pytorch import DisCoMKD_Physio
import time
from sklearn.metrics import f1_score
from functions import TRAIN_BATCH_SIZE, LEARNING_RATE, EPOCHS, transform, MyDataset
import os
import warnings
warnings.filterwarnings('ignore')


class PairedPhysioDataset(Dataset):
    def __init__(self, ecg_data, ppg_data, labels, transform=None):
        self.ecg_data = torch.tensor(ecg_data, dtype=torch.float32)
        self.ppg_data = torch.tensor(ppg_data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.int64)
        self.transform = transform # 如果需要对信号做增强，可以在这里加
        
    def __getitem__(self, index):
        x_ecg = self.ecg_data[index]
        x_ppg = self.ppg_data[index]
        y = self.labels[index]
        return x_ecg, x_ppg, y
    
    def __len__(self):
        return len(self.labels)
    
def createPairedDataLoader(ecg, ppg, y, tobeshuffled, BATCH_SIZE):
    dataset = PairedPhysioDataset(ecg, ppg, y)
    dataloader = DataLoader(dataset, shuffle=tobeshuffled, batch_size=BATCH_SIZE, drop_last=True)
    return dataloader

def evaluation(model, dataloader, device):
    model.eval()
    tot_pred_ecg = []
    tot_pred_ppg = []
    tot_labels = []
    
    # DataLoader 现在返回三个值
    with torch.no_grad():
        for x_batch_ecg, x_batch_ppg, y_batch in dataloader:
            x_batch_ecg = x_batch_ecg.to(device)
            x_batch_ppg = x_batch_ppg.to(device)
            y_batch = y_batch.to(device)
            
            # 调用新的预测方法
            pred_ecg = model.pred_ecgEnc(x_batch_ecg)
            pred_ppg = model.pred_ppgEnc(x_batch_ppg)
            
            pred_npy_ecg = np.argmax(pred_ecg.cpu().detach().numpy(), axis=1)
            tot_pred_ecg.append(pred_npy_ecg)

            pred_npy_ppg = np.argmax(pred_ppg.cpu().detach().numpy(), axis=1)
            tot_pred_ppg.append(pred_npy_ppg)

            tot_labels.append(y_batch.cpu().detach().numpy())
            
    tot_pred_ecg = np.concatenate(tot_pred_ecg)
    tot_pred_ppg = np.concatenate(tot_pred_ppg)
    tot_labels = np.concatenate(tot_labels)
    return tot_pred_ecg, tot_pred_ppg, tot_labels



def infoNCE_loss(ecg_features, ppg_features, temperature=0.5):
    batch_size = ecg_features.size(0)
    #对向量进行归一化，1DCNN输出的是（N*C），每一行是一个样本的特征向量
    ecg_features = nn.functional.normalize(ecg_features, dim=1)
    ppg_features = nn.functional.normalize(ppg_features, dim=1)

    logits = torch.matmul(ecg_features, ppg_features.T) / temperature
    labels = torch.arange(batch_size).to(ecg_features.device)#生成一个从 0 到 batch_size-1 的一维张量。并将其移动到与 ecg_features 相同的设备上（CPU 或 GPU）
    loss_fn = nn.CrossEntropyLoss()
    loss1 = loss_fn(logits, labels)
    loss2 = loss_fn(logits.T, labels)
    loss = (loss1 + loss2) / 2
    return loss


def main():
    if len(sys.argv) < 4:
        print("Usage: python main.py <data_dir> <ecg_prefix> <ppg_prefix>")
        dir_ = "./data"       
        ecg_prefix = "ECG"
        ppg_prefix = "PPG"
    else:
        dir_ = sys.argv[1]
        ecg_prefix = sys.argv[2] # 对应 Model 中的 First
        ppg_prefix = sys.argv[3] # 对应 Model 中的 Second

    prefix_method = "DisCoM-KD-Physio"

    #CREATE FOLDER TO STORE RESULTS
    dir_name = dir_+"/OUR-%s"%(prefix_method)
    if not os.path.exists(dir_name):
        os.mkdir(dir_name)
    output_file_ecg = dir_name+"/WEIGHTS_ECG.pth"
    output_file_ppg = dir_name+"/WEIGHTS_PPG.pth"



    print("Loading Data...")
    ecg_data = np.load("%s/%s_data_normalized.npy"%(dir_, ecg_prefix))
    ppg_data = np.load("%s/%s_data_normalized.npy"%(dir_, ppg_prefix))
    labels = np.load("%s/labels.npy"%dir_)
    
    #为了适应模型输入，增加一个通道维度
    if ecg_data.ndim == 2:
        ecg_data = np.expand_dims(ecg_data, axis=1)
    if ppg_data.ndim == 2:
        ppg_data = np.expand_dims(ppg_data, axis=1)


    # THESE ARE THE IDX (ROW NUMBER) CORRESPONDING TO THE TRAINING, VALIDATION AND TEST SET
    train_idx = np.load("%s/train_idx.npy"%(dir_))
    valid_idx = np.load("%s/valid_idx.npy"%(dir_)) 
    test_idx = np.load("%s/test_idx.npy"%(dir_))

    train_ecg = ecg_data[train_idx]
    train_ppg = ppg_data[train_idx]
    train_labels = labels[train_idx]

    valid_ecg = ecg_data[valid_idx]
    valid_ppg = ppg_data[valid_idx]
    valid_labels = labels[valid_idx]

    test_ecg = ecg_data[test_idx]
    test_ppg = ppg_data[test_idx]
    test_labels = labels[test_idx]

    n_classes = len(np.unique(labels))
    #同步 Shuffle,以保证 ECG 和 PPG 数据的对应关系
    train_ecg, train_ppg, train_labels = shuffle(train_ecg, train_ppg, train_labels, random_state=42)

    dataloader_train = createPairedDataLoader(train_ecg, train_ppg, train_labels, True, TRAIN_BATCH_SIZE)
    dataloader_valid = createPairedDataLoader(valid_ecg, valid_ppg, valid_labels, False, 512)
    dataloader_test = createPairedDataLoader(test_ecg, test_ppg, test_labels, False, 512)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    #DisCoMKD_Physio
    model = DisCoMKD_Physio(num_classes=n_classes, proj_dim=128)
    model = model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params=model.parameters(), lr=LEARNING_RATE)

    global_valid_ecg = 0
    global_valid_ppg = 0

    for epoch in range(EPOCHS):
        start = time.time()
        model.train()
        tot_loss = 0.0
        den = 0
        lambda_ = 1.0

        for x_batch_ecg, x_batch_ppg, y_batch in dataloader_train:
            optimizer.zero_grad()
            x_batch_ecg = x_batch_ecg.to(device)
            x_batch_ppg = x_batch_ppg.to(device)
            y_batch = y_batch.to(device)
            
            (ecg_inv, ppg_inv, 
             ecg_inf, ecg_irr, 
             ppg_inf, ppg_irr,
             pred_ecg_emb_dom, pred_ppg_emb_dom,
             pred_task_ecg, pred_task_ppg,  # Attention 融合后的主任务预测
             discr_ecg, discr_ppg,          # 对抗判别器输出
             pred_aux_inv_ecg, pred_aux_inv_ppg, # 辅助任务 (inv)
             pred_aux_inf_ecg, pred_aux_inf_ppg  # 辅助任务 (inf)
            ) = model([x_batch_ecg, x_batch_ppg], lambda_val=lambda_)

             # 1. 主任务损失 L_{CL} (Attention 融合后的)
            loss_pred = loss_fn(pred_task_ecg, y_batch) + loss_fn(pred_task_ppg, y_batch)

            # 2. 对抗性损失 L_{ADV} (强制 inv 特征不包含模态信息)
            # Label: ECG设为1, PPG设为0
            y_dom_ecg = torch.ones(x_batch_ecg.size(0), dtype=torch.long).to(device)
            y_dom_ppg = torch.zeros(x_batch_ppg.size(0), dtype=torch.long).to(device)

            loss_adv = loss_fn(discr_ecg, y_dom_ecg) + loss_fn(discr_ppg, y_dom_ppg)

            # 模态分类损失L_{MOD}
            y_mod_ecg_full = torch.cat([y_dom_ecg, y_dom_ecg]) # 全是 1
            y_mod_ppg_full = torch.cat([y_dom_ppg, y_dom_ppg]) # 全是 0
            loss_mod = loss_fn(pred_ecg_emb_dom, y_mod_ecg_full) + \
                       loss_fn(pred_ppg_emb_dom, y_mod_ppg_full)

            # L_{AUX}辅助任务损失
            loss_aux = loss_fn(pred_aux_inv_ecg, y_batch) + loss_fn(pred_aux_inv_ppg, y_batch) + \
                       loss_fn(pred_aux_inf_ecg, y_batch) + loss_fn(pred_aux_inf_ppg, y_batch)
            
            # L_{\perp}正交性约束
            emb_ecg_inf = nn.functional.normalize(ecg_inf)
            emb_ecg_irr = nn.functional.normalize(ecg_irr)
            emb_ecg_inv = nn.functional.normalize(ecg_inv)
            
            emb_ppg_inf = nn.functional.normalize(ppg_inf)
            emb_ppg_irr = nn.functional.normalize(ppg_irr)
            emb_ppg_inv = nn.functional.normalize(ppg_inv)

            loss_ortho = torch.mean(torch.sum(emb_ecg_inf * emb_ecg_irr, dim=1)) + \
                         torch.mean(torch.sum(emb_ecg_inf * emb_ecg_inv, dim=1)) + \
                         torch.mean(torch.sum(emb_ppg_inf * emb_ppg_irr, dim=1)) + \
                         torch.mean(torch.sum(emb_ppg_inf * emb_ppg_inv, dim=1))
            loss_infoNCE = infoNCE_loss(ecg_inv, ppg_inv, temperature=0.1)
            #这里可以给 infoNCE 损失加一个权重
            Info_loss_weight = 1.0
            loss_infoNCE = Info_loss_weight * loss_infoNCE
            loss = loss_pred + loss_adv + loss_mod + loss_aux + loss_ortho + loss_infoNCE

            
            loss.backward() # backward pass: backpropagate the prediction loss
            optimizer.step() # gradient descent: adjust the parameters by the gradients collected in the backward pass
            tot_loss += loss.item()
            den+=1.

        end = time.time()
        # 验证 ECG 分支
        pred_valid_ecg, _, labels_valid = evaluation(model, dataloader_valid, device)
        f1_val_ecg = f1_score(labels_valid, pred_valid_ecg, average="weighted")

        # 验证 PPG 分支 
        _, pred_valid_ppg, _ = evaluation(model, dataloader_valid, device)
        f1_val_ppg = f1_score(labels_valid, pred_valid_ppg, average="weighted")

        #测试集上评估
        pred_test_ecg, pred_test_ppg, labels_test = evaluation(model, dataloader_test, device)
        f1_test_ecg = f1_score(labels_test, pred_test_ecg, average="weighted")
        f1_test_ppg = f1_score(labels_test, pred_test_ppg, average="weighted")

        final_string = "TRAIN LOSS at Epoch %d: %.4f"%(epoch, tot_loss/den)

        if f1_val_ecg > global_valid_ecg:
            global_valid_ecg = f1_val_ecg
            torch.save(model.state_dict(), output_file_ecg)
            final_string += " || BEST ECG (Test F1: %.2f)"%(100*f1_test_ecg)
        
        if f1_val_ppg > global_valid_ppg:
            global_valid_ppg = f1_val_ppg
            torch.save(model.state_dict(), output_file_ppg)
            final_string += " || BEST PPG (Test F1: %.2f)"%(100*f1_test_ppg)
        
        print(final_string + " Time: %d s"%(end-start))
        sys.stdout.flush()


if __name__ == "__main__":
    main()