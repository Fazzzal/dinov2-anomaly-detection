import time
import torch
import timm

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=True,
        dynamic_img_size=True,
    ).to(device).eval()

    # 448 is divisible by patch size 14 -> 32 x 32 = 1024 patches
    dummy_img = torch.randn(1, 3, 448, 448, device=device)

    t0 = time.perf_counter()
    with torch.no_grad():
        features = model.forward_features(dummy_img)
        patch_tokens = features[:, model.num_prefix_tokens :, :]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"Raw output shape:   {tuple(features.shape)}")
    print(f"Patch tokens shape: {tuple(patch_tokens.shape)}  # Expected: (1, 1024, 384)")
    print(f"Forward pass time:  {elapsed_ms:.1f} ms")

if __name__ == "__main__":
    main()
