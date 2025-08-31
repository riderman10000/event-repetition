import torch
import torch.nn as nn
import numpy as np
import time
import glob
import snntorch as snn
from snntorch import surrogate
from repnet.model import RepNet
import event_tools.tools as tl
import event_tools.e2v as e2v

# ----------------------------- Configs -------------------------------- #
event_class = "class2"
event_user = "user02_lab"
event_csv_file_name = f"./event_csv/split_data/{event_class}/{event_user}.csv"

weights_path = './ssn.pth'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
strides = [1, 2, 3, 4, 8]

width = height = 128
fps = 120
frame_interval = 1 / fps
decay = 0.9  # Standardized decay factor
threshold = 0.8
spike_amplitude = 1.0
stdp_learning_rate = 0.001  # STDP learning rate for weights
stdp_window = 10  # STDP time window

class SNNEncoder(nn.Module):
    def __init__(self, input_size=256, hidden_size=64, decay=0.9):
        super(SNNEncoder, self).__init__()
        self.lif = snn.Leaky(beta=decay, learn_beta=False)
        self.fc = nn.Linear(input_size, hidden_size)
        self.spike_grad = surrogate.fast_sigmoid()
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, x):
        print(f"[+] Input shape to SNNEncoder: {x.shape}")
        if x.dim() == 4:
            x = x.squeeze(2)
        batch_size, time_steps, features = x.shape
        mem = self.lif.init_leaky()
        spk_out = []
        for t in range(time_steps):
            x_t = x[:, t, :]
            spk, mem = self.lif(self.fc(x_t), mem)
            spk_out.append(spk)
        return torch.stack(spk_out, dim=1)

def load_model(path, device):
    model = RepNet(encoder=False)
    model.load_state_dict(torch.load(path, weights_only=True))  # Fix FutureWarning
    model.eval()
    return model.to(device)

def encode_spikes_from_frames(frames, decay=0.9, threshold=0.8, spike_amplitude=1.0, stdp_lr=0.001, stdp_window=10):
    N, H, W = frames.shape
    device = frames.device
    
    # Initialize learnable weights
    w_horiz = nn.Parameter(torch.full((1, H), 0.5, dtype=torch.float32, device=device))
    w_vert = nn.Parameter(torch.full((1, H), 0.5, dtype=torch.float32, device=device))
    
    horiz_potential = torch.zeros((1, W), device=device)
    vert_potential = torch.zeros((1, H), device=device)
    spikes = []
    pre_spikes_h = []  # Pre-synaptic inputs for horizontal [N, H]
    post_spikes_h = []  # Post-synaptic spikes for horizontal [N, W]
    pre_spikes_v = []  # Pre-synaptic inputs for vertical [N, W]
    post_spikes_v = []  # Post-synaptic spikes for vertical [N, H]

    for frame in frames:
        frame_tensor = frame.float()
        # Store pre-synaptic input (frame row sums for horizontal, column sums for vertical)
        pre_spikes_h.append(frame_tensor.sum(dim=1, keepdim=True).t())  # [1, H]
        pre_spikes_v.append(frame_tensor.sum(dim=0, keepdim=True))  # [1, W]

        # Update membrane potentials
        horiz_potential.mul_(decay).add_(w_horiz @ frame_tensor)
        vert_potential.mul_(decay).add_(w_vert @ frame_tensor.T)

        # Generate spikes
        spike_h = horiz_potential > (spike_amplitude * threshold)
        spike_v = vert_potential > (spike_amplitude * threshold)
        spikes.append(torch.cat([spike_h.float(), spike_v.float()], dim=-1))
        post_spikes_h.append(spike_h.float().squeeze(0))  # [W]
        post_spikes_v.append(spike_v.float().squeeze(0))  # [H]

        # Reset potentials
        horiz_potential.masked_fill_(spike_h, 0).relu_()
        vert_potential.masked_fill_(spike_v, 0).relu_()

    # Apply STDP to update weights
    _apply_stdp_to_weights(pre_spikes_h, post_spikes_h, w_horiz, stdp_lr, stdp_window)
    _apply_stdp_to_weights(pre_spikes_v, post_spikes_v, w_vert, stdp_lr, stdp_window)

    return torch.stack(spikes)  # [N, H+W]

def _apply_stdp_to_weights(pre_spikes, post_spikes, weight, lr, window):
    pre_spikes = torch.stack(pre_spikes, dim=0)  # [N, 1, H] or [N, 1, W]
    post_spikes = torch.stack(post_spikes, dim=0)  # [N, W] or [N, H]
    N = pre_spikes.size(0)
    H_or_W = post_spikes.size(1)  # W or H

    # Initialize grad to match weight shape [1, H] or [1, W]
    grad = torch.zeros_like(weight, device=device)  # [1, H] or [1, W]
    for t in range(N):
        for tp in range(max(0, t - window), min(N, t + window + 1)):
            delta_t = t - tp
            if delta_t == 0:
                continue
            stdp_factor = lr * np.exp(-abs(delta_t) / window) * np.sign(delta_t)
            pre = pre_spikes[tp, 0, :].squeeze()  # [H] or [W]
            post = post_spikes[t, :]  # [W] or [H]
            # Outer product and reduce to match weight shape
            temp_grad = stdp_factor * torch.outer(post, pre)  # [W, H] or [H, W]
            grad += temp_grad.mean(dim=0, keepdim=True)  # Reduce to [1, H] or [1, W]

    with torch.no_grad():
        weight.add_(grad)

# ----------------------------- Inference ----------------------------- #
def run_stride_inference(spikes, model, stride):
    stride_frames = spikes[::stride]
    stride_frames = stride_frames[:(len(stride_frames) // 64) * 64]
    if len(stride_frames) < 64:
        return None

    period_lengths, periodicities, embeddings = [], [], []
    for i in range(0, len(stride_frames) - 63, 64):
        chunk = stride_frames[i:i+64].view(-1, 64, 256).to(device)
        with torch.no_grad():
            p_len, p_score, emb = model(chunk)
            period_lengths.append(p_len[0].cpu())
            periodicities.append(p_score[0].cpu())
            embeddings.append(emb[0].cpu())

    period_lengths = torch.cat(period_lengths)
    periodicities = torch.cat(periodicities)
    embeddings = torch.cat(embeddings)
    confidence, period_length, period_count, periodicity_score = model.get_counts(period_lengths, periodicities, stride)
    return confidence, period_length, period_count, periodicity_score, embeddings

def main(model, event_class, event_user, file_path=None): 
    event_csv_file_name = f"./event_csv/split_data/{event_class}/{event_user}"
    if file_path:
        event_csv_file_name = file_path
    
    start_time = time.time()
    events = tl.load_event_data(event_csv_file_name)
    events_tensor = torch.tensor(events, dtype=torch.float32, device=device)
    
    # Generate frames and encode spikes with learnable weights
    frames = e2v.get_event_frames_vectorized_mod(events_tensor, width=width, height=height, decay=decay)
    spikes = encode_spikes_from_frames(frames, decay=decay, threshold=threshold, spike_amplitude=spike_amplitude,
                                      stdp_lr=stdp_learning_rate, stdp_window=stdp_window)
    spikes = spikes.unsqueeze(0)  # Add batch dimension [1, N, 256]
    
    best_result = None
    for stride in strides:
        result = run_stride_inference(spikes.squeeze(0), model, stride)  # Remove batch dim
        if result:
            confidence, period_length, period_count, periodicity_score, embeddings = result
            if not best_result or confidence > best_result[0]:
                best_result = (confidence, period_length, period_count, stride, periodicity_score, embeddings)

    if not best_result:
        raise RuntimeError("No valid 64-frame window found. Try smaller stride values.")

    confidence, period_length, period_count, best_stride, periodicity_score, _ = best_result
    print(f"{event_class}, {event_user}, {round(period_count.tolist()[-1])}")

# ----------------------------- Visualization (Unchanged) ---------------------------- #
def test_event(event_class, event_user): 
    import matplotlib.pyplot as plt
    event_csv_file_name = f"./event_csv/split_data/{event_class}/{event_user}"
    events = tl.load_event_data(event_csv_file_name)
    frame_per_second = 1/120
    for idx, frame_image in enumerate(e2v.get_event_frame(events, frame_per_second=frame_per_second, decay=0.009, event_time_include=True)):
        plt.imshow(frame_image, cmap='gray')
        plt.title(f"Frame {idx}")
        plt.pause(0.1)

def test_event_1(event_class, event_user): 
    import matplotlib.pyplot as plt
    event_csv_file_name = f"./event_csv/split_data/{event_class}/{event_user}"
    events = tl.load_event_data(event_csv_file_name)
    events_tensor = torch.tensor(events, dtype=torch.float32, device='cuda')
    frame_per_second = 1/120
    for idx, frame_image in enumerate(e2v.get_event_frames_vectorized_mod(events_tensor, width=128, height=128, decay=0.9)):
        plt.imshow(frame_image.cpu().numpy(), cmap='gray')
        plt.title(f"Frame {idx}")
        plt.pause(0.1)

if __name__ == "__main__":
    files = sorted(glob.glob(f"./event_csv/split_data/class6/*.csv"))
    model = load_model(weights_path, device)
    for file in files:
        event_class = file.split('/')[-2]
        event_user = file.split('/')[-1]
        main(model, event_class, event_user, file)