"""Portable copies of the two trained architectures; no torch-geometric needed."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ObjectMLP(nn.Module):
    def __init__(self,in_dim,num_classes,hidden1=64,hidden2=32,dropout=.2):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(in_dim,hidden1),nn.ReLU(inplace=True),nn.Dropout(dropout),
            nn.Linear(hidden1,hidden2),nn.ReLU(inplace=True),nn.Dropout(dropout),nn.Linear(hidden2,num_classes))
    def forward(self,x):return self.net(x)


class SparseGraphConvolution(nn.Module):
    def __init__(self,input_channels,output_channels):
        super().__init__();self.linear=nn.Linear(input_channels,output_channels)
    def forward(self,features,adjacency):return self.linear(torch.sparse.mm(adjacency,features))


class QuadtreeGCN(nn.Module):
    def __init__(self,input_channels,hidden_channels=64,dropout=.35):
        super().__init__();self.first=SparseGraphConvolution(input_channels,hidden_channels)
        self.second=SparseGraphConvolution(hidden_channels,hidden_channels)
        self.classifier=nn.Linear(hidden_channels,2);self.dropout=dropout
    def forward(self,features,adjacency):
        h=F.relu(self.first(features,adjacency));h=F.dropout(h,self.dropout,training=self.training)
        residual=h;h=F.relu(self.second(h,adjacency))
        return self.classifier(F.dropout(h+residual,self.dropout,training=self.training))


def normalized_adjacency(edge,node_count,device='cpu'):
    nodes=np.arange(node_count,dtype=np.int64)
    indices=torch.from_numpy(np.concatenate([edge,np.stack([nodes,nodes])],axis=1)).long()
    values=torch.ones(indices.shape[1],dtype=torch.float32)
    adjacency=torch.sparse_coo_tensor(indices,values,(node_count,node_count)).coalesce()
    indices=adjacency.indices();values=adjacency.values()
    degree=torch.zeros(node_count);degree.scatter_add_(0,indices[0],values)
    inv=degree.clamp_min(1).pow(-.5)
    return torch.sparse_coo_tensor(indices,values*inv[indices[0]]*inv[indices[1]],
                                  (node_count,node_count),device=device).coalesce()
