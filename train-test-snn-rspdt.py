import torch
import torch.nn as nn
import numpy as np
import time
import glob

from repnet.model import RepNet
import event_tools.tools as tl
import event_tools.e2v as e2v

# ----------------------------- Configs -------------------------------- #
event_class = "class2"
event_user = "user02_lab"
event_csv_file_name = f"./event_csv/split_data/{event_class}/{event_user}.csv"

weights_path = './ssn.pth'  # './pytorch_weights.pth'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
strides = [1, 2, 3, 4, 8]

width = height = 128
fps = 120
frame_interval = 1 / fps
decay = 0.009
threshold = 0.8
spike_amplitude = 1.0
stdp_learning_rate = 0.001  # STDP learning rate
stdp_window = 10  # STDP time window
num_iterations = 5  # Number of R-STDP iterations

# ----------------------------- Load Model ----------------------------- #
def load_model(path, device):
    model = RepNet(encoder=False)
    model.load_state_dict(torch.load(path, weights_only=True))  # Fix FutureWarning
    model.eval()
    return model.to(device)

# ------------------------ Spiking Encoder with R-STDP ---------------------------- #
def encode_spikes_from_frames(frames, decay=0.009, threshold=0.8, spike_amplitude=1.0, stdp_lr=0.001, stdp_window=10):
    N, H, W = frames.shape
    device = frames.device
    
    # Initialize learnable weights
    w_horiz = nn.Parameter(torch.full((1, H), 0.5, dtype=torch.float32, device=device), requires_grad=True)
    w_vert = nn.Parameter(torch.full((1, H), 0.5, dtype=torch.float32, device=device), requires_grad=True)
    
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

    # Apply R-STDP (placeholder for iterative reward application)
    return torch.stack(spikes), w_horiz, w_vert, pre_spikes_h, post_spikes_h, pre_spikes_v, post_spikes_v

def _apply_rstdp_to_weights(pre_spikes, post_spikes, weight, lr, window, reward):
    pre_spikes = torch.stack(pre_spikes, dim=0)  # [N, 1, H] or [N, 1, W]
    post_spikes = torch.stack(post_spikes, dim=0)  # [N, W] or [N, H]
    N = pre_spikes.size(0)
    H_or_W = post_spikes.size(1)

    grad = torch.zeros_like(weight, device=device)
    for t in range(N):
        for tp in range(max(0, t - window), min(N, t + window + 1)):
            delta_t = t - tp
            if delta_t == 0:
                continue
            stdp_factor = lr * np.exp(-abs(delta_t) / window) * np.sign(delta_t)
            rstdp_factor = stdp_factor * reward  # Modulate with reward
            pre = pre_spikes[tp, 0, :].squeeze()  # [H] or [W]
            post = post_spikes[t, :]  # [W] or [H]
            temp_grad = rstdp_factor * torch.outer(post, pre)  # [W, H] or [H, W]
            grad += temp_grad.mean(dim=0, keepdim=True)  # Reduce to [1, H] or [1, W]

    with torch.no_grad():
        weight.add_(grad)

# ----------------------------- Inference with R-STDP ----------------------------- #
def run_stride_inference(spikes, model, stride, w_horiz, w_vert, pre_spikes_h, post_spikes_h, pre_spikes_v, post_spikes_v):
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
    
    # Aggregate periodicity_score to a single value for reward
    avg_periodicity_score = periodicity_score.mean().item()  # Use mean as a scalar reward
    reward = 1.0 if avg_periodicity_score > 0.8 else (-0.5 if avg_periodicity_score < 0.5 else 0.0)
    
    # Apply R-STDP to update weights
    _apply_rstdp_to_weights(pre_spikes_h, post_spikes_h, w_horiz, stdp_learning_rate, stdp_window, reward)
    _apply_rstdp_to_weights(pre_spikes_v, post_spikes_v, w_vert, stdp_learning_rate, stdp_window, reward)

    return confidence, period_length, period_count, periodicity_score, embeddings

# ----------------------------- Main Logic ---------------------------- #
def main(model, event_class, event_user, file_path=None): 
    event_csv_file_name = f"./event_csv/split_data/{event_class}/{event_user}"
    if file_path:
        event_csv_file_name = file_path
    
    start_time = time.time()
    events = tl.load_event_data(event_csv_file_name)
    events_tensor = torch.tensor(events, dtype=torch.float32, device=device)
    
    # Generate frames and encode spikes with R-STDP
    frames = e2v.get_event_frames_vectorized_mod(events_tensor, width=width, height=height, decay=decay)
    for _ in range(num_iterations):
        spikes, w_horiz, w_vert, pre_spikes_h, post_spikes_h, pre_spikes_v, post_spikes_v = encode_spikes_from_frames(frames, decay=decay, threshold=threshold, spike_amplitude=spike_amplitude, stdp_lr=stdp_learning_rate, stdp_window=stdp_window)
        best_result = None
        for stride in strides:
            result = run_stride_inference(spikes, model, stride, w_horiz, w_vert, pre_spikes_h, post_spikes_h, pre_spikes_v, post_spikes_v)
            if result:
                confidence, period_length, period_count, periodicity_score, embeddings = result
                if not best_result or confidence > best_result[0]:
                    best_result = (confidence, period_length, period_count, stride, periodicity_score, embeddings)

        if not best_result:
            raise RuntimeError("No valid 64-frame window found. Try smaller stride values.")

    confidence, period_length, period_count, best_stride, periodicity_score, _ = best_result
    print(f"{event_class}, {event_user}, {round(period_count.tolist()[-1])}")
    print(f"Encoding time: {time.time() - start_time:.2f}s")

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