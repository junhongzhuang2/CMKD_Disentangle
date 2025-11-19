import torch
import torch.nn as nn
import os
import torch.nn.functional as F
from torch.autograd import Function
from torchvision.models import resnet18#, resnet50
import numpy as np


class FC_Classifier(torch.nn.Module):
    def __init__(self,in_dim, n_classes):
        super(FC_Classifier, self).__init__()
        self.block = nn.Sequential(
            nn.Linear(in_dim, n_classes)
        )
    def forward(self,x):
        return  self.block(x)

       
class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output * -ctx.alpha
        return output, None

def grad_reverse(x,alpha):
    return GradReverse.apply(x,alpha)


    
class ProjHead(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super(ProjHead, self).__init__()
        self.l1 = nn.Linear(in_dim, out_dim)
        self.bn1 = nn.BatchNorm1d(out_dim)
    def forward(self,x):
        proj = self.l1(x)
        proj = self.bn1(proj)
        proj = F.relu(proj)        
        return proj
    
#添加1-DCNN提取器类
class CNN1DExtractor(nn.Module):
    """
    一个基于 IEEE TIFS 2021 (Hwang et al.) 论文中CNN架构的1D特征提取器。
    """
   
    def __init__(self, in_channels=1):
        super(CNN1DExtractor, self).__init__()
        
        # --- 卷积块 1 ---
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # --- 卷积块 2 ---
        self.block2 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # --- 卷积块 3 ---
        self.block3 = nn.Sequential(
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)#一维自适应平均池化，不需要指定 kernel_size，只需要输入需要的输出长度。它会自动计算出合适的池化窗口大小和步长，来得到想要的输出尺寸。比如这里输入是 (batch_size, channels, length)，输出就是 (batch_size, channels, 1)

    def forward(self, x):
        
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        x = self.global_pool(x)
        
        x = torch.flatten(x, 1)
        
        return x
    
#自主意力机制模块
class MultiHeadSelfAttentionFuser(nn.Module):
    def __init__(self, embed_dim, num_heads=8,aggregation='concat'):
        super(MultiHeadSelfAttentionFuser, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads,batch_first=True)
        self.aggregation = aggregation

    def forward(self, z_task_fused):
        attended_values,attention_weights = self.attention(z_task_fused, z_task_fused, z_task_fused)
        if self.aggregation == 'mean':
            fused_vector = torch.mean(attended_values, dim=1)#沿着序列长度的维度取平均，输出形状为(batch_size, embed_dim)
        elif self.aggregation == 'concat':
            fused_vector = attended_values.reshape(attended_values.size(0), -1)
        else:
            raise ValueError("Unsupported aggregation method，Choose 'mean' or 'concat'")
     
        return fused_vector, attention_weights


class DisCoMKD_Physio(torch.nn.Module):
    def __init__(self, num_classes,proj_dim=128,num_heads=4):
        super(DisCoMKD_Physio, self).__init__()
        self.ecg_enc_inv = CNN1DExtractor(in_channels=1)
        self.ecg_enc_spec = CNN1DExtractor(in_channels=1)

        self.ppg_enc_inv = CNN1DExtractor(in_channels=1)
        self.ppg_enc_spec = CNN1DExtractor(in_channels=1)


        self.proj_ecg = ProjHead(in_dim=256, out_dim=proj_dim)
        self.proj_ppg = ProjHead(in_dim=256, out_dim=proj_dim)

        #用于提取出specific特征
        self.domain_discriminator_inf= FC_Classifier(proj_dim, 2)
        self.domain_discriminator_irr = FC_Classifier(proj_dim,2)
        #对抗训练的判别器，用于z_inv，计算L_adv
        self.discr_adv = FC_Classifier(in_dim=proj_dim,n_classes=2)
        #自注意力融合模块
        fused_dim = proj_dim * 2

        self.fuser_ecg = MultiHeadSelfAttentionFuser(embed_dim=proj_dim, num_heads=4, aggregation='concat')
        self.fuser_ppg = MultiHeadSelfAttentionFuser(embed_dim=proj_dim, num_heads=4, aggregation='concat')
        
        #输入融合z_inv和z_inf的特征
        self.task_cl_ecg = FC_Classifier(in_dim=fused_dim, n_classes=num_classes)
        self.task_cl_ppg = FC_Classifier(in_dim=fused_dim, n_classes=num_classes)
        #辅助任务分类器，强制学习更通用的判别特征，共用一个分类器，z_inv 和 z_inf 虽然来源不同，一个代表共享信息，一个代表特定信息，但它们最终都必须对下游任务有贡献。
        self.task_cl3 = FC_Classifier(in_dim=proj_dim,n_classes=num_classes)


    def forward(self, x,lambda_val=1.0):
        ecg_x, ppg_x = x
        ecg_emb_inv_raw  = self.ecg_enc_inv(ecg_x)
        ecg_emb_spec_raw  = self.ecg_enc_spec(ecg_x)
        ppg_emb_inv_raw  = self.ppg_enc_inv(ppg_x)
        ppg_emb_spec_raw  = self.ppg_enc_spec(ppg_x)

        nfeat = ecg_emb_spec_raw .shape[1]//2

        ecg_inv= self.proj_ecg(ecg_emb_inv_raw )
        ppg_inv= self.proj_ppg(ppg_emb_inv_raw )

        ecg_inf = ecg_emb_spec_raw [:,0:nfeat]
        ppg_inf = ppg_emb_spec_raw [:,0:nfeat]
        ecg_irr = ecg_emb_spec_raw [:,nfeat::]
        ppg_irr = ppg_emb_spec_raw [:,nfeat::]


        ecg_task_feat_for_selfattention = torch.stack( [ecg_inv, ecg_inf], dim=1)  
        ppg_task_feat_for_selfattention = torch.stack( [ppg_inv, ppg_inf], dim=1) 
        #输入到自主意力模块中
        ecg_task_feat, ecg_attention_weights = self.fuser_ecg(ecg_task_feat_for_selfattention)
        ppg_task_feat, ppg_attention_weights = self.fuser_ppg(ppg_task_feat_for_selfattention)

        #将z_inv和z_inf分别送入各自的任务分类器，将得分拼接作为最终的任务预测
        pred_ecg_emb_dom = torch.cat( [self.domain_discriminator_inf(ecg_inf), self.domain_discriminator_irr(ecg_irr)], dim=0)
        pred_ppg_emb_dom = torch.cat( [self.domain_discriminator_inf(ppg_inf), self.domain_discriminator_irr(ppg_irr)], dim=0)

        return ecg_inv, ppg_inv, ecg_inf, ecg_irr, ppg_inf, ppg_irr, \
                pred_ecg_emb_dom, pred_ppg_emb_dom, \
                self.task_cl_ecg(ecg_task_feat), self.task_cl_ppg(ppg_task_feat), \
                self.discr_adv(grad_reverse(ecg_inv,lambda_val)), self.discr_adv(grad_reverse(ppg_inv,lambda_val)), \
                self.task_cl3(ecg_inv), self.task_cl3(ppg_inv), \
                self.task_cl3(ecg_inf),  self.task_cl3(ppg_inf)
    
    #返回身份识别的预测结果，格式为(batch_size, num_classes)，每个元素表示对应类别的得分
    def pred_ecgEnc(self, x):        
        emb_inv = self.ecg_enc_inv(x)
        nfeat = emb_inv.shape[1]//2
        emb_inv = self.proj_ecg(emb_inv)
        emb_spec = self.ecg_enc_spec(x)

        task_feat = torch.stack([emb_inv,emb_spec[:,0:nfeat]],dim=1)
        task_feat,_  = self.fuser_ecg(task_feat)
        return self.task_cl_ecg(task_feat)
        

    def pred_ppgEnc(self, x):        
        emb_inv = self.ppg_enc_inv(x)
        nfeat = emb_inv.shape[1]//2
        emb_inv = self.proj_ppg(emb_inv)
        emb_spec = self.ppg_enc_spec(x)

        task_feat = torch.stack([emb_inv,emb_spec[:,0:nfeat]],dim=1)
        task_feat,_  = self.fuser_ppg(task_feat)   
        return self.task_cl_ppg(task_feat)