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

import torch

def encode_spikes_over_time(frames, decay=0.9, threshold=0.8, lr=0.01,
                            tau_plus=20.0, tau_minus=20.0, A_plus=0.01, A_minus=0.012):
    """
    Encode frames with LIF neurons and timing-based STDP.
    
    frames: [N,H,W] torch.Tensor (spike inputs over time)
    decay: leak factor for membrane potential
    threshold: spike threshold
    lr: learning rate
    tau_plus: time constant for LTP
    tau_minus: time constant for LTD
    A_plus: scaling for LTP
    A_minus: scaling for LTD
    """

    N, H, W = frames.shape
    device = frames.device

    # --- Membrane potentials ---
    horiz_potential = torch.zeros((1, W), device=device)
    vert_potential = torch.zeros((1, H), device=device)

    # --- Synaptic weights ---
    w_horiz = torch.rand((H, W), device=device) * 0.5
    w_vert = torch.rand((W, H), device=device) * 0.5

    # --- Last spike times (initialized to very negative) ---
    last_pre_h = torch.full((H, 1), -1e9, device=device)
    last_post_h = torch.full((1, W), -1e9, device=device)
    last_pre_v = torch.full((W, 1), -1e9, device=device)
    last_post_v = torch.full((1, H), -1e9, device=device)

    spikes_list = []

    # --- Loop over frames (time steps) ---
    for t in range(N):
        frame_tensor = frames[t].float()  # [H,W]

        # Horizontal integration
        horiz_in = frame_tensor.mean(dim=1, keepdim=True)  # [H,1]
        horiz_potential = horiz_potential * decay + (horiz_in.T @ w_horiz)  # [1,W]
        spike_h = (horiz_potential > threshold).float()    # [1,W]

        # Vertical integration
        vert_in = frame_tensor.mean(dim=0, keepdim=True).T  # [W,1]
        vert_potential = vert_potential * decay + (vert_in.T @ w_vert)  # [1,H]
        spike_v = (vert_potential > threshold).float()      # [1,H]

        spikes_list.append(torch.cat([spike_h, spike_v], dim=-1))

        # --- STDP Horizontal ---
        for i in range(H):
            for j in range(W):
                dt = last_post_h[0, j] - last_pre_h[i, 0]
                if dt > 0:  # pre before post → LTP
                    dw = A_plus * torch.exp(-dt / tau_plus)
                    w_horiz[i, j] += lr * dw
                elif dt < 0:  # post before pre → LTD
                    dw = -A_minus * torch.exp(dt / tau_minus)
                    w_horiz[i, j] += lr * dw

        # --- STDP Vertical ---
        for i in range(W):
            for j in range(H):
                dt = last_post_v[0, j] - last_pre_v[i, 0]
                if dt > 0:  # pre before post → LTP
                    dw = A_plus * torch.exp(-dt / tau_plus)
                    w_vert[i, j] += lr * dw
                elif dt < 0:  # post before pre → LTD
                    dw = -A_minus * torch.exp(dt / tau_minus)
                    w_vert[i, j] += lr * dw

        # --- Update last spike times ---
        if (horiz_in > threshold).any():
            idxs = (horiz_in > threshold).nonzero(as_tuple=True)[0]
            last_pre_h[idxs, 0] = t
        if spike_h.any():
            idxs = (spike_h > 0).nonzero(as_tuple=True)[1]
            last_post_h[0, idxs] = t

        if (vert_in > threshold).any():
            idxs = (vert_in > threshold).nonzero(as_tuple=True)[0]
            last_pre_v[idxs, 0] = t
        if spike_v.any():
            idxs = (spike_v > 0).nonzero(as_tuple=True)[1]
            last_post_v[0, idxs] = t

        # --- Reset spiking neurons ---
        horiz_potential.masked_fill_(spike_h.bool(), 0).relu_()
        vert_potential.masked_fill_(spike_v.bool(), 0).relu_()

        # Clamp weights
        w_horiz.clamp_(0, 1)
        w_vert.clamp_(0, 1)

    return torch.cat(spikes_list, dim=0), w_horiz, w_vert


def encode_spikes_lif_stdp(frames, decay=0.9, threshold=0.8, lr=0.01, tau=10.0):
    """
    Encode event frames with LIF neurons and apply STDP updates.
    
    Args:
        frames: [N, H, W] torch.Tensor
        decay: membrane potential leak factor
        threshold: spike threshold
        lr: learning rate for STDP
        tau: time constant for pre/post traces
    Returns:
        spikes_out: [N, H+W] spikes (concat horizontal + vertical neurons)
    """
    N, H, W = frames.shape
    device = frames.device

    # Membrane potentials
    horiz_potential = torch.zeros((1, W), device=device)
    vert_potential = torch.zeros((1, H), device=device)

    # Synaptic weights (full 2D matrices)
    w_horiz = torch.rand((H, W), device=device) * 0.5  # input H → output W
    w_vert  = torch.rand((W, H), device=device) * 0.5  # input W → output H

    # Pre/post traces
    pre_trace_h = torch.zeros((H, 1), device=device)
    post_trace_h = torch.zeros((1, W), device=device)
    pre_trace_v = torch.zeros((W, 1), device=device)
    post_trace_v = torch.zeros((1, H), device=device)

    # Decay factor for traces
    decay_trace = torch.exp(torch.tensor(-1.0/tau, device=device))

    spikes_list = []

    for frame in frames:
        frame_tensor = frame.float()  # [H, W]

        # --- LIF membrane update ---
        horiz_input = (frame_tensor.T @ w_horiz).sum(dim=0, keepdim=True)  # [1,W]
        vert_input  = (frame_tensor @ w_vert).sum(dim=0, keepdim=True)     # [1,H]

        horiz_potential = horiz_potential * decay + horiz_input
        vert_potential  = vert_potential * decay + vert_input

        # --- Spike generation ---
        spike_h = (horiz_potential > threshold).float()  # [1,W]
        spike_v = (vert_potential > threshold).float()   # [1,H]
        spikes_list.append(torch.cat([spike_h, spike_v], dim=-1))

        # --- Update pre/post traces ---
        pre_trace_h = pre_trace_h * decay_trace + frame_tensor.mean(dim=1, keepdim=True)  # [H,1]
        post_trace_h = post_trace_h * decay_trace + spike_h                               # [1,W]

        pre_trace_v = pre_trace_v * decay_trace + frame_tensor.mean(dim=0, keepdim=True).T  # [W,1]
        post_trace_v = post_trace_v * decay_trace + spike_v                                 # [1,H]

        # --- STDP weight updates (Hebbian outer product) ---
        dw_h = lr * (pre_trace_h @ spike_h)      # [H,1] @ [1,W] = [H,W]
        dw_v = lr * (pre_trace_v @ spike_v)      # [W,1] @ [1,H] = [W,H]

        w_horiz += dw_h
        w_vert  += dw_v

        w_horiz.clamp_(0, 1)
        w_vert.clamp_(0, 1)

        # --- Reset neurons that spiked ---
        horiz_potential.masked_fill_(spike_h.bool(), 0)
        vert_potential.masked_fill_(spike_v.bool(), 0)

    return torch.cat(spikes_list, dim=0)  # [N, H+W]

def encode_spikes_lif_stdp_bak(frames, decay=0.9, threshold=0.8, lr=0.01, tau=10.0, spike=1.0):
    """
    Encode frames with LIF neurons and STDP weight updates.
    """
    N, H, W = frames.shape
    device = frames.device

    # Membrane potentials
    horiz_potential = torch.zeros((1, W), device=device)
    vert_potential = torch.zeros((1, H), device=device)

    # Weights: input(H) → output(W) for horiz, input(W) → output(H) for vert
    w_horiz = torch.rand((W, H), device=device) * 0.5  # [W,H]
    w_vert = torch.rand((H, W), device=device) * 0.5   # [H,W]

    # Traces
    pre_trace_h = torch.zeros((H, W), device=device)  # pre for horiz
    post_trace_h = torch.zeros((H, W), device=device) # post for horiz
    pre_trace_v = torch.zeros((H, W), device=device)  # pre for vert
    post_trace_v = torch.zeros((H, W), device=device) # post for vert

    decay_factor = torch.exp(torch.tensor(-1.0/tau, device=device))

    spikes_list = []

    for frame in frames:
        frame_tensor = frame.float()  # [H,W]

        # --- LIF update ---
        horiz_potential = horiz_potential * decay + (frame_tensor.T @ w_horiz.T).T  # [1,W]
        vert_potential = vert_potential * decay + (frame_tensor @ w_vert.T).T        # [1,H]

        # --- Spike generation ---
        spike_h = (horiz_potential > threshold).float()  # [1,W]
        spike_v = (vert_potential > threshold).float()   # [1,H]
        spikes_list.append(torch.cat([spike_h, spike_v], dim=-1))

        # --- Update traces ---
        pre_trace_h = pre_trace_h * decay_factor + frame_tensor.mean(dim=1, keepdim=True).T  # [1,H]
        post_trace_h = post_trace_h * decay_factor + spike_h  # [1,W]
        pre_trace_v = pre_trace_v * decay_factor + frame_tensor.mean(dim=0, keepdim=True)  # [1,W]
        post_trace_v = post_trace_v * decay_factor + spike_v  # [1,H]

        # --- STDP updates (outer products) ---
        w_horiz += lr * (spike_h @ pre_trace_h.T) - lr * (post_trace_h.T @ frame_tensor.mean(dim=1, keepdim=True).T)
        w_vert  += lr * (spike_v.T @ pre_trace_v) - lr * (post_trace_v.T @ frame_tensor.mean(dim=0, keepdim=True))

        # Clamp weights
        w_horiz.clamp_(0, 1)
        w_vert.clamp_(0, 1)

        # --- Reset neurons that spiked ---
        horiz_potential.masked_fill_(spike_h.bool(), 0).relu_()
        vert_potential.masked_fill_(spike_v.bool(), 0).relu_()

    return torch.cat(spikes_list, dim=0)  # [N, H+W]


def encode_spikes_with_stdp(frames, decay=0.009, threshold=0.8, spike=1.0, lr=0.01):
    """
    Encode frames to spikes with STDP weight updates.
    
    Parameters:
        frames: torch.Tensor [N, H, W] - event frames
        decay: float - membrane potential decay
        threshold: float - spike threshold
        spike: float - spike scaling factor
        lr: float - STDP learning rate
    Returns:
        spikes: torch.Tensor [N, H+W] - horizontal + vertical spike vectors
    """
    N, H, W = frames.shape
    device = frames.device

    # Membrane potentials
    horiz_potential = torch.zeros((1, W), device=device)
    vert_potential = torch.zeros((1, H), device=device)

    # Initialize weights
    w_horiz = torch.full((1, H), 0.5, dtype=torch.float32, device=device)
    w_vert = torch.full((1, H), 0.5, dtype=torch.float32, device=device)

    spikes_list = []

    for frame in frames:
        frame_tensor = frame.float()  # [H, W]

        # --- Update membrane potentials ---
        horiz_potential.mul_(decay).add_(w_horiz @ frame_tensor)  # [1,H] @ [H,W] -> [1,W]
        vert_potential.mul_(decay).add_(w_vert @ frame_tensor.T)  # [1,H] @ [W,H] -> [1,H]

        # --- Generate spikes ---
        spike_h = (horiz_potential > (spike * threshold)).float()  # [1, W]
        spike_v = (vert_potential > (spike * threshold)).float()   # [1, H]

        # --- Append concatenated spikes ---
        spikes_list.append(torch.cat([spike_h, spike_v], dim=-1))  # [1, W+H]

        # --- STDP weight updates ---
        # Horizontal: w_horiz [1, H], pre = frame_tensor.mean(dim=1) [H], post = spike_h [1,W]
        pre_h = frame_tensor.mean(dim=1, keepdim=True).T  # [1,H]
        post_h = spike_h  # [1,W]
        # Update weights element-wise (broadcasting)
        w_horiz += lr * pre_h  # simple Hebbian potentiation
        w_horiz.clamp_(0,1)

        # Vertical: w_vert [1,H], pre = frame_tensor.mean(dim=0) [W], post = spike_v [1,H]
        pre_v = frame_tensor.mean(dim=0, keepdim=True)  # [1,W]
        post_v = spike_v  # [1,H]
        w_vert += lr * post_v  # simple Hebbian potentiation
        w_vert.clamp_(0,1)

        # --- Reset neurons that spiked ---
        horiz_potential.masked_fill_(spike_h.bool(), 0).relu_()
        vert_potential.masked_fill_(spike_v.bool(), 0).relu_()

    # Stack spikes to [N, H+W]
    return torch.cat(spikes_list, dim=0)  # [N, H+W]


@torch.no_grad()
def encode_spikes_with_stdp_test(
    frames,                  # [N, H, W], float or uint8 on CUDA/CPU
    *,
    device=None,
    decay=0.5,               # membrane decay per step (0<decay<1)
    threshold=0.8,           # spike threshold (relative to "spike" scale)
    spike=1.0,               # scaling of input → potential
    # STDP hyperparams
    stdp_enable=True,
    A_plus=0.00001, A_minus=0.000012,   # LTP/LTD magnitudes
    tau_plus=20.0, tau_minus=20.0,# time constants (in steps)
    w_init=0.5, wmin=0.0, wmax=1.0,
    # Optional persistent state (to continue learning across clips)
    state=None
):
    """
    Returns:
      spikes: [N, H+W] float tensor {0,1}
      new_state: dict with learned weights and traces to carry across calls
    """
    assert frames.ndim == 3, "frames must be [N, H, W]"
    N, H, W = frames.shape
    device = device or frames.device 

    # --- Initialize / restore state ---
    if state is None:
        w_horiz = torch.full((1, H), w_init, dtype=torch.float32, device=device)  # rows → horiz
        w_vert  = torch.full((1, H), w_init, dtype=torch.float32, device=device)  # cols → vert (kept as H for symmetry)
        # last spike times; initialize to -inf so first spikes don't cause artificial updates
        last_pre_row  = torch.full((H,), -1e9, dtype=torch.float32, device=device)  # pre for rows
        last_pre_col  = torch.full((W,), -1e9, dtype=torch.float32, device=device)  # pre for cols
        last_post_h   = torch.full((W,), -1e9, dtype=torch.float32, device=device)  # post horiz units (W targets)
        last_post_v   = torch.full((H,), -1e9, dtype=torch.float32, device=device)  # post vert  units (H targets)
    else:
        w_horiz = state["w_horiz"]
        w_vert  = state["w_vert"]
        last_pre_row = state["last_pre_row"]
        last_pre_col = state["last_pre_col"]
        last_post_h  = state["last_post_h"]
        last_post_v  = state["last_post_v"]

    # Membrane potentials for post units
    V_h = torch.zeros((1, W), device=device)  # horizontal postsynaptic neurons (one per column)
    V_v = torch.zeros((1, H), device=device)  # vertical   postsynaptic neurons (one per row)

    out_spikes = [] 

    # Time index in discrete steps
    t = 0.0

    for frame in frames:
        # normalize/scale input
        x = frame.float().to(device) * spike  # [H, W]
        # --- Pre-synaptic activations per row/col ---
        # Consider rows and cols "pre-synaptic" populations
        pre_row = x.mean(dim=1)  # [H] average activity per row  (you can choose sum/mean/max)
        pre_col = x.mean(dim=0)  # [W] average activity per col

        # --- Postsynaptic update (integrate & decay) ---
        # Horizontal posts receive weighted sum of row activity broadcast across columns:
        # Shape-align: w_horiz: [1,H], pre_row: [H] → dot product gives scalar; we instead
        # broadcast row contributions equally to all columns for simplicity.
        V_h.mul_(decay).add_( (w_horiz @ pre_row.view(H,1)).T )  # [1, W]
        # Vertical posts receive from columns; broadcast equally across rows
        # We keep w_vert as [1,H] to mirror your original code’s shape;
        # use pre_col.mean() to build a simple drive across vertical units.
        V_v.mul_(decay).add_( w_vert * pre_col.mean() )          # [1, H]

        # --- Spike generation ---
        spk_h = (V_h > threshold).squeeze(0)   # [W] bool
        spk_v = (V_v > threshold).squeeze(0)   # [H] bool

        # --- STDP updates ---
        if stdp_enable:
            # ROW→HORIZ synapses: pre indices are rows (H), post indices are columns (W)
            # We implement a simple “population STDP” using mean timing of active units.
            if spk_h.any(): 
                # Post spikes at time t for columns that fired
                last_post_h[spk_h] = t
            if pre_row.any(): 
                # Treat rows with activity > 0 as "pre spikes"
                active_rows = pre_row > 0
                last_pre_row[active_rows] = t

            # Compute Δt stats and do a coarse update (more efficient than full H×W per step)
            # LTP: pre before post 
            dt_h_ltp = (last_post_h.mean() - last_pre_row.mean()).clamp(min=0.0).item()
            ltp = A_plus * math.exp(-dt_h_ltp / tau_plus) if math.isfinite(dt_h_ltp) else 0.0
            # LTD: post before pre
            dt_h_ltd = (last_pre_row.mean() - last_post_h.mean()).clamp(min=0.0).item()
            ltd = A_minus * math.exp(-dt_h_ltd / tau_minus) if math.isfinite(dt_h_ltd) else 0.0
            w_horiz.add_(ltp).sub_(ltd).clamp_(wmin, wmax)

            # COL→VERT synapses: pre indices are columns (W), post are rows (H)
            if spk_v.any():
                last_post_v[spk_v] = t
            if pre_col.any():
                active_cols = pre_col > 0
                last_pre_col[active_cols] = t

            dt_v_ltp = (last_post_v.mean() - last_pre_col.mean()).clamp(min=0.0).item()
            ltp_v = A_plus * math.exp(-dt_v_ltp / tau_plus) if math.isfinite(dt_v_ltp) else 0.0
            dt_v_ltd = (last_pre_col.mean() - last_post_v.mean()).clamp(min=0.0).item()
            ltd_v = A_minus * math.exp(-dt_v_ltd / tau_minus) if math.isfinite(dt_v_ltd) else 0.0
            w_vert.add_(ltp_v).sub_(ltd_v).clamp_(wmin, wmax)

        # Reset potentials where spikes occurred
        if spk_h.any(): V_h[:, spk_h] = 0.0
        if spk_v.any(): V_v[:, spk_v] = 0.0

        # Concatenate [H + W] to stay compatible with your [N, 256] interface
        out_spikes.append(torch.cat([spk_h.float(), spk_v.float()], dim=0))  # [W + H] = 256

        t += 1.0

    spikes = torch.stack(out_spikes, dim=0) # .unsqueeze(dim=1)  # [N, H+W]

    new_state = {
        "w_horiz": w_horiz,
        "w_vert":  w_vert,
        "last_pre_row": last_pre_row,
        "last_pre_col": last_pre_col,
        "last_post_h": last_post_h,
        "last_post_v": last_post_v,
    }
    return spikes, new_state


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
    # print('time taken to load event data: {:.2f} seconds'.format(time.time() - start_time))
    # print("Processing spikes...")
    # spikes = process_events_to_spikes(events, decay, frame_interval)
    # events_np = np.array(events)  # shape [N, 3]
    events_tensor = torch.tensor(events, dtype=torch.float32, device='cuda')

    decay = 0.9 
    frames = e2v.get_event_frames_vectorized_mod(
        events_tensor, width=128, height=128, visualize=0, decay=decay
    )
    
    
    # spikes = e2v.get_event_frames_vectorized_mod(
    #     events_tensor, width=128, height=128, visualize=0, decay=decay)
    # spikes = e2v.get_event_frames_decay(events_tensor)
    
    # spikes = encode_spikes_from_frames(frames, decay=decay)
    
    
    # time_interval = 1/60  # 10 ms per frame (time interval in microseconds)
    # decay = 0.009         # Decay factor for potential
    # spikes = e2v.process_events_to_spikes_by_time(events, decay, time_interval)
    
    # print('time taken to process spikes: {:.2f} seconds'.format(time.time() - start_time))
    
    
    
    # ---------------- new 

    # Keep a persistent STDP state across files if you want continual learning
    if "stdp_state" not in globals():
        print('inside the global check')
        
        stdp_state = None

    # spikes, stdp_state = encode_spikes_with_stdp(
    #     frames,
    #     device=frames.device,
    #     decay=decay,
    #     threshold=0.8,
    #     spike=1.0,
    #     stdp_enable=True,      # set False for inference-only
    #     A_plus=0.01, A_minus=0.012,
    #     tau_plus=20.0, tau_minus=20.0,
    #     w_init=0.5, wmin=0.0, wmax=1.0,
    #     state=stdp_state
    # )

    # spikes = encode_spikes_with_stdp(frames, decay=decay)
    # spikes = encode_spikes_with_stdp(frames, decay=decay, lr=0.01)
    # spikes = encode_spikes_lif_stdp(frames, decay=decay, lr=0.01)
    spikes = encode_spikes_over_time(frames, decay=decay, lr=0.01)


    # print()
    # print('spikes size: ', spikes.shape, type(spikes))
    # print('spikes and stdp state ', spikes.shape, stdp_state)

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