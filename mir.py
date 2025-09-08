import librosa
import torch
import numpy as np
import sys
from tslearn.metrics import soft_dtw

# -----------------------------
# Detect device
# -----------------------------
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# -----------------------------
# Feature Extraction Function (Updated)
# -----------------------------
def extract_features(file_path, sample_rate=16000, device=device):
    """
    Extracts time-series features from a music file.
    
    Includes debugging prints.
    """
    print(f"\n--- Extracting features from: {file_path} ---")
    try:
        y, sr = librosa.load(file_path, sr=sample_rate)
        y_mono = librosa.to_mono(y)
        print(f"Successfully loaded audio file. Shape: {y_mono.shape}")
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

    hop_length = 512

    # 1. MFCC & Chroma
    mfccs = librosa.feature.mfcc(y=y_mono, sr=sr, n_mfcc=40, hop_length=hop_length)
    chroma = librosa.feature.chroma_stft(y=y_mono, sr=sr, hop_length=hop_length)
    
    mfcc_tensor = torch.tensor(mfccs.T, dtype=torch.float32, device=device)
    chroma_tensor = torch.tensor(chroma.T, dtype=torch.float32, device=device)
    
    print(f"RAW MFCC tensor shape: {mfcc_tensor.shape}")
    print(f"RAW Chroma tensor shape: {chroma_tensor.shape}")
    print(f"RAW MFCC tensor (first row): {mfcc_tensor[0, :5].flatten()}")
    print(f"RAW Chroma tensor (first row): {chroma_tensor[0, :5].flatten()}")
    
    # 2. Pitch (Chroma CQT - A more robust pitch representation)
    # The old CREPE code has been replaced with this.
    pitch_cqt = librosa.feature.chroma_cqt(y=y_mono, sr=sr, hop_length=hop_length)
    pitch_tensor = torch.tensor(pitch_cqt.T, dtype=torch.float32, device=device)
    
    print(f"RAW CQT Pitch tensor shape: {pitch_tensor.shape}")
    print(f"RAW CQT Pitch tensor (first 5 values): {pitch_tensor[:5].flatten()}")

    # 3. Onset Strength
    onset_env = librosa.onset.onset_strength(y=y_mono, sr=sr, hop_length=hop_length)
    onset_tensor = torch.tensor(onset_env, dtype=torch.float32, device=device).unsqueeze(1)
    
    print(f"RAW Onset tensor shape: {onset_tensor.shape}")
    print(f"RAW Onset tensor (first 5 values): {onset_tensor[:5].flatten()}")

    return {
        'mfcc': mfcc_tensor,
        'chroma': chroma_tensor,
        'pitch': pitch_tensor,
        'onset': onset_tensor,
        'lyrics': "Lyrics unavailable"
    }

def normalize_features(features):
    """
    Normalizes each feature tensor using standard scaling (mean=0, std=1).
    """
    normalized_features = {}
    print("\n--- Normalizing Features ---")
    for key, tensor in features.items():
        if key == 'lyrics':
            normalized_features[key] = tensor
            continue
            
        if tensor.nelement() == 0 or tensor.dim() == 1:
            print(f"Skipping normalization for {key} due to shape/size.")
            normalized_features[key] = tensor
            continue
        
        # Standard Scaling: (x - mean) / std_dev
        mean = tensor.mean(dim=0, keepdim=True)
        std = tensor.std(dim=0, keepdim=True)
        normalized_tensor = (tensor - mean) / (std + 1e-6)
        
        print(f"  {key} tensor normalized. Original mean: {mean.mean():.4f}, std: {std.mean():.4f}")
        print(f"  Normalized {key} tensor shape: {normalized_tensor.shape}")
        print(f"  Normalized {key} tensor (first row): {normalized_tensor[0, :5].flatten()}")
        
        normalized_features[key] = normalized_tensor
        
    return normalized_features

# -----------------------------
# Soft-DTW Distance Calculation
# -----------------------------
def soft_dtw_distance(tensor_a, tensor_b, gamma=0.1, facet_name=""):
    """
    Calculates the length-normalized Soft-DTW divergence between two tensors.
    """
    np_a = tensor_a.detach().cpu().numpy()
    np_b = tensor_b.detach().cpu().numpy()

    if np_a.size == 0 or np_b.size == 0:
        print(f"Warning: One of the {facet_name} tensors is empty. Returning max distance.")
        return sys.float_info.max
    
    # Calculate the raw divergence
    dist_ab = soft_dtw(np_a, np_b, gamma=gamma)
    dist_aa = soft_dtw(np_a, np_a, gamma=gamma)
    dist_bb = soft_dtw(np_b, np_b, gamma=gamma)
    divergence = dist_ab - 0.5 * (dist_aa + dist_bb)
    
    # Normalize by the average sequence length to make it independent of song duration.
    avg_length = (len(np_a) + len(np_b)) / 2
    if avg_length > 0:
        normalized_divergence = divergence / avg_length
    else:
        normalized_divergence = sys.float_info.max
    
    print(f"\n--- DTW Debug for {facet_name} ---")
    print(f"  Raw Divergence: {divergence:.6f}")
    print(f"  Avg Length: {avg_length:.2f}")
    print(f"  Normalized Divergence: {normalized_divergence:.6f}")
    
    return normalized_divergence

# -----------------------------
# Originality / Similarity Score with tanh mapping
# -----------------------------
def calculate_originality_score_weighted(features_a, features_b, weights=None):
    """
    Calculates an originality score (0-100) based on a weighted average
    of Soft-DTW divergences, using a tanh mapping for stability.
    """
    if features_a is None or features_b is None:
        return 0.0

    if weights is None:
        weights = {
            'mfcc': 0.0,    # Ignore timbre
            'chroma': 0.0,  # Ignore STFT Chroma
            'pitch': 0.8,   # Use new, robust CQT Pitch
            'onset': 0.2    # Use onset for rhythm
        }

    total_weight = sum(weights.values())
    if total_weight == 0:
        return 0.0
    normalized_weights = {k: v / total_weight for k, v in weights.items()}

    total_dissimilarity = 0
    
    features_a_norm = normalize_features(features_a)
    features_b_norm = normalize_features(features_b)

    for facet, weight in normalized_weights.items():
        if facet in features_a_norm and facet in features_b_norm:
            tensor_a = features_a_norm[facet]
            tensor_b = features_b_norm[facet]
            
            dissimilarity = soft_dtw_distance(tensor_a, tensor_b, facet_name=facet)
            total_dissimilarity += weight * dissimilarity
    
    k = 0.05
    
    similarity_score = 1 - np.tanh(k * total_dissimilarity)
    
    print(f"\n--- Final Score Calculation ---")
    print(f"Total weighted dissimilarity: {total_dissimilarity:.6f}")
    print(f"Similarity score (pre-scaling): {similarity_score:.6f}")
    
    final_score = max(0.0, min(100.0, similarity_score * 100))
    
    return final_score

# -----------------------------
# Example Usage
# -----------------------------
if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python mir_debug_final.py <file1_path> <file2_path>")
        sys.exit(1)

    file1 = sys.argv[1]
    file2 = sys.argv[2]

    print(f"Comparing {file1} and {file2}...")

    features1 = extract_features(file1)
    features2 = extract_features(file2)

    if features1 is not None and features2 is not None:
        score = calculate_originality_score_weighted(features1, features2)
        print(f"\nWeighted Originality Score (Soft-DTW) between {file1} and {file2}: {score:.2f}")