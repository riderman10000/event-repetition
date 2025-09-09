import torch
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

weights_path =  './ssn.pth' # './pytorch_weights.pth'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
strides = [1, 2, 3, 4, 8]

width = height = 128
fps = 120
frame_interval = 1 / fps
decay = 0.009
threshold = 0.8
spike = 1

stdp_state = None


import torch
import math

def layer1_lif_spikes(events, width=128, height=128, decay=0.9, threshold=0.8, device='cuda'):
    """
    Processes events through a true LIF neuron layer.
    Returns the spike train of the input layer neurons.

    Parameters:
        events: torch.Tensor of shape [N, 3] (timestamp [µs], x, y)
        decay: The decay factor for the membrane potential (leak).
        threshold: The firing threshold for the neurons.
    """
    # Initialize membrane potential for all pixels
    membrane_potential = torch.zeros((height, width), device=device)
    # We'll store spikes as a list of (timestamp_index, y, x) or a dense tensor
    all_spikes = [] # This could be a list of spike events for efficiency

    # Normalize timestamps and compute discrete time bins
    timestamps = events[:, 0]
    min_time = timestamps.min()
    max_time = timestamps.max()
    time_scale = 1000.0 # Convert µs to a coarser time scale (e.g., milliseconds)
    time_bins = ((timestamps - min_time) / time_scale).long()
    num_timesteps = time_bins.max().item() + 1

    xs = events[:, 1].long()
    ys = events[:, 2].long()

    # Create a tensor to hold the spike history for all timesteps
    # This is memory-intensive but simple. For large data, keep it as a list.
    spike_history = torch.zeros((num_timesteps, height, width), device=device)

    current_time = 0
    for event_idx in range(len(events)):
        t_bin = time_bins[event_idx].item()
        y = ys[event_idx]
        x = xs[event_idx]

        # Time has advanced: apply leak to all neurons for the elapsed timesteps
        # This is a simplification. A more precise method would leak at each bin.
        if t_bin > current_time:
            time_steps_elapsed = t_bin - current_time
            membrane_potential.mul_(decay ** time_steps_elapsed)
            current_time = t_bin

        # Add input current from the event to the neuron's potential
        membrane_potential[y, x] += 1.0  # Each event adds a fixed current

        # Check for spikes
        spiked = membrane_potential > threshold
        if spiked.any():
            # Record the spikes
            spike_history[current_time][spiked] = 1.0
            # Reset the neurons that spiked
            membrane_potential.masked_fill_(spiked, 0.0)

    # spike_history is now a tensor of shape [T, H, W]
    return spike_history

def layer2_stdp(spike_history, decay=0.9, threshold=0.8, 
                A_plus=0.01, A_minus=0.012, tau_plus=20.0, tau_minus=20.0,
                w_init=0.5, wmin=0.0, wmax=1.0):
    """
    Processes Layer 1 spikes through a STDP-enabled LIF layer for feature extraction.

    Parameters:
        spike_history: Tensor of shape [Timesteps, Height, Width] from Layer 1.
    """
    T, H, W = spike_history.shape
    device = spike_history.device

    # Initialize Layer 2 neurons
    horiz_potential = torch.zeros((1, W), device=device)
    vert_potential = torch.zeros((1, H), device=device)
    
    # Initialize PLASTIC weights for Layer 2
    w_horiz = torch.full((1, H), w_init, requires_grad=False, device=device)
    w_vert = torch.full((1, H), w_init, requires_grad=False, device=device) # Note: shape for matrix mult

    # Initialize STDP trace memories
    # Trace for pre-synaptic activity (Layer 1 neurons)
    trace_pre_horiz = torch.zeros((H, W), device=device) 
    trace_pre_vert = torch.zeros((H, W), device=device)
    # Trace for post-synaptic activity (Layer 2 neurons)
    trace_post_h = torch.zeros((1, W), device=device)   # For horizontal neurons
    trace_post_v = torch.zeros((1, H), device=device)   # For vertical neurons

    # Output spike trains
    output_spikes_h = []
    output_spikes_v = []
    
    decay_factor_pre = torch.exp(torch.tensor(-1.0 / tau_plus, device=device))
    decay_factor_post = torch.exp(torch.tensor(-1.0 / tau_minus, device=device))

    for t in range(T):
        # Get the current frame of spikes from Layer 1
        l1_spikes = spike_history[t] # Shape: [H, W]

        # --- Update STDP Traces (Decay first) ---
        trace_pre_horiz.mul_(decay_factor_pre)
        trace_pre_vert.mul_(decay_factor_pre)
        trace_post_h.mul_(decay_factor_post)
        trace_post_v.mul_(decay_factor_post)
        
        # --- Add current spikes to the pre-synaptic trace ---
        trace_pre_horiz += l1_spikes 
        trace_pre_vert += l1_spikes

        # --- Update L2 Membrane Potentials & Check for Spikes ---
        # Decay
        horiz_potential.mul_(decay)
        vert_potential.mul_(decay)
        # Integrate inputs from L1, weighted by plastic weights
        horiz_potential += w_horiz @ l1_spikes # [1, H] @ [H, W] = [1, W]
        vert_potential += w_vert @ l1_spikes.T # [1, H] @ [H, W]' = [1, H] (approx.)

        # Check for spikes in Layer 2
        spike_h = (horiz_potential > threshold)
        spike_v = (vert_potential > threshold)
        
        # --- APPLY STDP WEIGHT UPDATE ---
        # This is a vectorized update for all weights at once

        # 1. LTP: For each horizontal neuron j that spiked, strengthen weights from
        #         all L1 neurons i that were recently active (trace_pre_horiz)
        if spike_h.any():
            # Add to post-synaptic trace
            trace_post_h += spike_h.float()
            # Update weights: w += A_plus * trace_pre_horiz * spike_h
            # We need to align dimensions for broadcasting
            ltp_update_h = A_plus * trace_pre_horiz.unsqueeze(0) * spike_h.unsqueeze(1).float()
            w_horiz += ltp_update_h.sum(dim=2) # Sum over W dimension

        # 2. LTD: For each recently active L2 horizontal neuron (trace_post_h),
        #         weaken weights from L1 neurons that are firing *right now*
        if l1_spikes.any():
            # ltd_update_h = -A_minus * trace_post_h.permute(1,0) * l1_spikes
            ltd_update_h = -A_minus * trace_post_h.unsqueeze(1) * l1_spikes.unsqueeze(0)
            w_horiz += ltd_update_h.sum(dim=2)

        # Repeat LTP/LTD for vertical pathway
        if spike_v.any():
            trace_post_v += spike_v.float()
            ltp_update_v = A_plus * trace_pre_vert.unsqueeze(0) * spike_v.unsqueeze(1).float()
            w_vert += ltp_update_v

        if l1_spikes.any():
            ltd_update_v = -A_minus * trace_post_v.unsqueeze(1) * l1_spikes.T.unsqueeze(0)
            w_vert += ltd_update_v

        # Clamp weights to bounds
        w_horiz.clamp_(wmin, wmax)
        w_vert.clamp_(wmin, wmax)

        # --- Reset neurons that spiked & record output ---
        horiz_potential.masked_fill_(spike_h, 0)
        vert_potential.masked_fill_(spike_v, 0)
        
        output_spikes_h.append(spike_h.float())
        output_spikes_v.append(spike_v.float())

    # Stack the output spike trains
    output_spikes_h = torch.stack(output_spikes_h).squeeze() # [T, W]
    output_spikes_v = torch.stack(output_spikes_v).squeeze() # [T, H]
    
    # Concatenate along the feature dimension for the final output
    final_output = torch.cat([output_spikes_h, output_spikes_v], dim=-1) # [T, W + H]

    return final_output, w_horiz, w_vert


# ----------------------------- Load Model ----------------------------- #
def load_model(path, device):
    model = RepNet(encoder=False)
    model.load_state_dict(torch.load(path))
    model.eval()
    return model.to(device)

# ------------------------ Spiking Encoder ---------------------------- #
def process_events_to_spikes(events, decay, frame_interval, width=128, height=128, device='cuda', spike=1.0, threshold=0.8):
    horiz_potential = torch.zeros((1, width), device=device)
    vert_potential = torch.zeros((1, height), device=device)
    spikes = []

    # Predefined fixed weights
    w_horiz = torch.full((1, height), 0.5, dtype=torch.float32, device=device)
    w_vert = torch.full((1, height), 0.5, dtype=torch.float32, device=device)

    for frame in e2v.get_event_frame(events, frame_per_second=frame_interval, decay=decay):
        frame_tensor = torch.as_tensor(frame, dtype=torch.float32, device=device)

        horiz_potential.mul_(decay).add_(w_horiz @ frame_tensor)
        vert_potential.mul_(decay).add_(w_vert @ frame_tensor.T)

        spike_h = horiz_potential > (spike * threshold)
        spike_v = vert_potential > (spike * threshold)

        spikes.append(torch.cat([spike_h.float(), spike_v.float()], dim=-1))

        horiz_potential.masked_fill_(spike_h, 0).relu_()
        vert_potential.masked_fill_(spike_v, 0).relu_()

    return spikes


def encode_spikes_from_frames(frames, decay = 0.009, threshold=0.8, spike=1.0):
    N, H, W = frames.shape
    device = frames.device
    
    horiz_potential = torch.zeros((1, W), device=device)
    vert_potential = torch.zeros((1, H), device=device)
    
    # Fixed weights (same as before)
    w_horiz = torch.full((1, H), 0.5, dtype=torch.float32, device=device)
    w_vert = torch.full((1, H), 0.5, dtype=torch.float32, device=device)

    spikes = []

    for frame in frames:
        frame_tensor = frame.float()

        # Update membrane potentials
        horiz_potential.mul_(decay).add_(w_horiz @ frame_tensor)
        vert_potential.mul_(decay).add_(w_vert @ frame_tensor.T)

        # Thresholding to generate spikes
        spike_h = horiz_potential > (spike * threshold)
        spike_v = vert_potential > (spike * threshold)

        # Concatenate spikes
        spikes.append(torch.cat([spike_h.float(), spike_v.float()], dim=-1))

        # Reset neurons that spiked
        horiz_potential.masked_fill_(spike_h, 0).relu_()
        vert_potential.masked_fill_(spike_v, 0).relu_()

    return torch.stack(spikes)  # [N, H+W]


# ----------------------------- Inference ----------------------------- #
def run_stride_inference(spikes, model, stride):
    stride_frames = spikes[::stride]
    stride_frames = stride_frames[:(len(stride_frames) // 64) * 64]
    if len(stride_frames) < 64:
        return None

    period_lengths, periodicities, embeddings = [], [], []

    for i in range(0, len(stride_frames) - 63, 64):
        # chunk = torch.stack(stride_frames[i:i+64]).view(-1, 64, 256).to(device)
        chunk = stride_frames[i:i+64].view(-1, 64, 256).to(device)
        with torch.no_grad():
            p_len, p_score, emb = model(chunk)
            period_lengths.append(p_len[0].cpu())
            periodicities.append(p_score[0].cpu())
            embeddings.append(emb[0].cpu())

    period_lengths = torch.cat(period_lengths)
    periodicities = torch.cat(periodicities)
    embeddings = torch.cat(embeddings)

    confidence, period_length, period_count, periodicity_score = model.get_counts(
        period_lengths, periodicities, stride
    )
    return confidence, period_length, period_count, periodicity_score, embeddings

# ----------------------------- Main Logic ---------------------------- #
def main(model, event_class, event_user, file_path=None): 
    global stdp_state 
    event_csv_file_name = f"./event_csv/split_data/{event_class}/{event_user}"
    if file_path:
        event_csv_file_name = file_path
    
    start_time = time.time()
    
    events = tl.load_event_data(event_csv_file_name)
    events_tensor = torch.tensor(events, dtype=torch.float32, device='cuda')

    decay = 0.9 
    layer1_spike_train = layer1_lif_spikes(
        events_tensor, 
        width=128, height=128, decay=0.9, threshold=0.8)
    spikes, w_horiz, w_vert = layer2_stdp(
        layer1_spike_train,
        decay=0.9, threshold=0.8,
        A_plus=0.01, A_minus=0.012
    )
    
    
    best_result = None
    for stride in strides:
        result = run_stride_inference(spikes, model, stride)
        if result:
            confidence, period_length, period_count, periodicity_score, embeddings = result
            if not best_result or confidence > best_result[0]:
                best_result = (confidence, period_length, period_count, stride, periodicity_score, embeddings)

    if not best_result:
        raise RuntimeError("No valid 64-frame window found. Try smaller stride values.")

    confidence, period_length, period_count, best_stride, periodicity_score, best_embeddings = best_result
    print(f"Predicted period length: {period_length / fps:.1f} sec (~{int(period_length)} frames), "
          f"confidence: {confidence:.2f}, using stride: {best_stride}")
    # print(f"Predicted period count: {round(period_count.tolist()[-1])}")
    print(f"{event_class}, {event_user}, {round(period_count.tolist()[-1])}")
    # print("Total time taken: {:.2f} seconds".format(time.time() - start_time))
    
    print("Embedding stats: mean=", best_embeddings.mean(), "std=", best_embeddings.std(), 
      "min=", best_embeddings.min(), "max=", best_embeddings.max())

    import os 
    import cv2 
    from repnet import plots    
    # Generate plots and videos
    OUT_VISUALIZATIONS_DIR = "./visuals"
    print(f'Save plots and video with counts to ...')
    os.makedirs(OUT_VISUALIZATIONS_DIR, exist_ok=True)
    dist = torch.cdist(best_embeddings, best_embeddings, p=2)**2
    tsm_img = plots.plot_heatmap(dist.numpy(), log_scale=True)
    pca_img = plots.plot_pca(best_embeddings.numpy())
    print("size of the tsm : ", tsm_img.shape )
    cv2.imwrite(os.path.join(OUT_VISUALIZATIONS_DIR, 'tsm.png'), tsm_img)
    cv2.imwrite(os.path.join(OUT_VISUALIZATIONS_DIR, 'pca.png'), pca_img)


def test_event(event_class, event_user): 
    import matplotlib.pyplot as plt
    event_csv_file_name = f"./event_csv/split_data/{event_class}/{event_user}"
    events = tl.load_event_data(event_csv_file_name)
    frame_per_second = 1/120
    for idx, frame_image in enumerate(
        e2v.get_event_frame(events, frame_per_second = frame_per_second,
        decay=0.009, event_time_include=True)):
        
        plt.imshow(frame_image, cmap='gray')
        plt.title(f"Frame {idx}")
        plt.pause(0.1)
        
        

def test_event_1(event_class, event_user): 
    import matplotlib.pyplot as plt
    event_csv_file_name = f"./event_csv/split_data/{event_class}/{event_user}"
    events = tl.load_event_data(event_csv_file_name)
    events_tensor = torch.tensor(events, dtype=torch.float32, device='cuda')
    frame_per_second = 1/120
    for idx, frame_image in enumerate(
        e2v.get_event_frames_vectorized_mod(events_tensor, width=128, height=128, decay=0.9)):
        
        plt.imshow(frame_image.cpu().numpy(), cmap='gray')
        plt.title(f"Frame {idx}")
        plt.pause(0.1)


if __name__ == "__main__":
    # files = sorted(glob.glob(f"./event_csv/split_data/class6/*_natural.csv"))
    files = sorted(glob.glob(f"./event_csv/split_data/class6/*.csv"))
    
    # file_path = "/home/rlwagun/Files/action_count_in_events3/all_code/time_series/artificial_data/individual/class2/*.csv"
    # file_path = "/home/rlwagun/Files/action_count_in_events3/all_code/time_series/artificial_data/combined_same_class/*.csv"
    # files = sorted(glob.glob(file_path))
    
    model = load_model(weights_path, device)
    for i in range(10):
        for file in files:
            event_class = file.split('/')[-2]
            event_user = file.split('/')[-1]
            # inference(model, class_name, user_name)
            main(model, event_class, event_user, file)
            # test_event(event_class, event_user)
            # test_event_1(event_class, event_user)