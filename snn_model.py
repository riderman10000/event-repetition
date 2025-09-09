import math

import torch, torchvision
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
from snntorch import surrogate


#============classes===================

class Sims(nn.Module):
    def __init__(self):
        super(Sims, self).__init__()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.bn = nn.BatchNorm2d(1)
        
    def forward(self, x):
        '''(N, S, E)  --> (N, 1, S, S)'''
        f = x.shape[1]
        
        I = torch.ones(f).to(self.device)
        xr = torch.einsum('bfe,h->bhfe', (x, I))   #[x, x, x, x ....]  =>  xr[:,0,:,:] == x
        xc = torch.einsum('bfe,h->bfhe', (x, I))   #[x x x x ....]     =>  xc[:,:,0,:] == x
        diff = xr - xc
        out = torch.einsum('bfge,bfge->bfg', (diff, diff))
        out = out.unsqueeze(1)
        #out = self.bn(out)
        out = F.softmax(-out/13.544, dim = -1)
        return out

#-------------------- encoders -------------------------------------------------------

class ResNet50Bottom(nn.Module): # initial code approach 
    def __init__(self):
        super(ResNet50Bottom, self).__init__()
        self.original_model = torchvision.models.resnet50(pretrained=True, progress=True)
        self.activation = {}
        h = self.original_model.layer3[2].register_forward_hook(self.getActivation('comp'))
        
    def getActivation(self, name):
        def hook(model, input, output):
            self.activation[name] = output
        return hook

    def forward(self, x):
        self.original_model(x)
        output = self.activation['comp']
        return output
    
class SNNBackbone(nn.Module):    
    def __init__(self):
        super(SNNBackbone, self).__init__()
        beta = 0.9
        spike_grad = surrogate.fast_sigmoid()   # surrogate gradient
        
        # Conv layers
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1)  # (B, 64, 64, 64)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1) # (B, 128, 32, 32)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1) # (B, 256, 16, 16)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1) # (B, 512, 8, 8)
        self.lif4 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x):
        mem1 = self.lif1.init_leaky()  # reset states
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem4 = self.lif4.init_leaky()

        # SNN forward
        spk1, mem1 = self.lif1(self.conv1(x), mem1)
        spk2, mem2 = self.lif2(self.conv2(spk1), mem2)
        spk3, mem3 = self.lif3(self.conv3(spk2), mem3)
        spk4, mem4 = self.lif4(self.conv4(spk3), mem4)

        # return feature map
        return spk4   # shape (B, 512, 8, 8)

#---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        x = self.dropout(x)
        return x 

class TransEncoder(nn.Module):
    def __init__(self, d_model, n_head, dim_ff, dropout=0.0, num_layers = 1):
        super(TransEncoder, self).__init__()
        self.pos_encoder = PositionalEncoding(d_model, 0.1, 64)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model = d_model,
                                                    nhead = n_head,
                                                    dim_feedforward = dim_ff,
                                                    dropout = dropout,
                                                    activation = 'relu')
        encoder_norm = nn.LayerNorm(d_model)
        self.trans_encoder = nn.TransformerEncoder(encoder_layer, num_layers, encoder_norm)
                
    def forward(self, src):
        src = self.pos_encoder(src)
        e_op = self.trans_encoder(src)
        return e_op

class RepNet_SNN(nn.Module):
    def __init__(self, num_frames):
        super(RepNet_SNN, self).__init__()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.num_frames = num_frames
        
        # self.resnetBase = ResNet50Bottom()
        # self.conv3D = nn.Conv3d(in_channels = 1024,
        #                         out_channels = 512,
        #                         kernel_size = 3,
        #                         padding = (3,1,1),
        #                         dilation = (3,1,1))
        
        self.resnetBase = SNNBackbone()
        self.conv3D = nn.Conv3d(
            in_channels=512, 
            out_channels=512, 
            kernel_size=3, 
            padding= (3, 1, 1),
            dilation=(3, 1, 1)
        )
        
        self.bn1 = nn.BatchNorm3d(512)
        self.pool = nn.MaxPool3d(kernel_size = (1, 7, 7))
        
        self.sims = Sims()
        self.mha_sim = nn.MultiheadAttention(embed_dim=512, num_heads=4)

        
        self.conv3x3 = nn.Conv2d(in_channels = 2,
                                 out_channels = 32,
                                 kernel_size = 3,
                                 padding = 1)
        
        self.bn2 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(0.25)
        self.input_projection = nn.Linear(self.num_frames * 32, 512)
        self.ln1 = nn.LayerNorm(512)
        
        self.transEncoder1 = TransEncoder(d_model=512, n_head=4, dropout = 0.2, dim_ff=512, num_layers = 1)
        self.transEncoder2 = TransEncoder(d_model=512, n_head=4, dropout = 0.2, dim_ff=512, num_layers = 1)
        
        #period length prediction
        self.fc1_1 = nn.Linear(512, 512)
        self.ln1_2 = nn.LayerNorm(512)
        self.fc1_2 = nn.Linear(512, self.num_frames//2)
        self.fc1_3 = nn.Linear(self.num_frames//2, 1)


        #periodicity prediction
        self.fc2_1 = nn.Linear(512, 512)
        self.ln2_2 = nn.LayerNorm(512)
        self.fc2_2 = nn.Linear(512, self.num_frames//2)
        self.fc2_3 = nn.Linear(self.num_frames//2, 1)

    def forward(self, x, ret_sims = False):
        print("shape of x ", x.shape)
        batch_size, _ , h, w = x.shape
        x = x.view(-1, h, w)
        x = self.resnetBase(x)
        x = x.view(batch_size, self.num_frames, x.shape[1],  x.shape[2])
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv3D(x)))
                        
        x = x.view(batch_size, 512, self.num_frames, 7, 7)
        x = self.pool(x).squeeze(3).squeeze(3)
        x = x.transpose(1, 2)                           #batch, num_frame, 512
        x = x.reshape(batch_size, self.num_frames, -1)

        x1 = F.relu(self.sims(x))
        
        
        x = x.transpose(0, 1)
        _, x2 = self.mha_sim(x, x, x)
        x2 = F.relu(x2.unsqueeze(1))
        x = torch.cat([x1, x2], dim = 1)
        
        xret = x
        print(xret.shape)
        
        x = F.relu(self.bn2(self.conv3x3(x)))     #batch, 32, num_frame, num_frame
        #print(x.shape)
        x = self.dropout1(x)

        x = x.permute(0, 2, 3, 1)
        x = x.reshape(batch_size, self.num_frames, -1)  #batch, num_frame, 32*num_frame
        x = self.ln1(F.relu(self.input_projection(x)))  #batch, num_frame, d_model=512
        
        x = x.transpose(0, 1)                          #num_frame, batch, d_model=512
        
        #period
        x1 = self.transEncoder1(x)
        y1 = x1.transpose(0, 1)
        y1 = F.relu(self.ln1_2(self.fc1_1(y1)))
        y1 = F.relu(self.fc1_2(y1))
        y1 = F.relu(self.fc1_3(y1))

        #periodicity
        x2 = self.transEncoder2(x)
        y2 = x2.transpose(0, 1)
        y2 = F.relu(self.ln2_2(self.fc2_1(y2)))
        y2 = F.relu(self.fc2_2(y2))
        y2 = F.relu(self.fc2_3(y2)) 
        
        #y1 = y1.transpose(1, 2)                         #Cross enropy wants (minbatch*classes*dimensions)
        if ret_sims:
            return y1, y2, xret
        return y1, y2
