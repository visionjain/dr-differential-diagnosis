#!/usr/bin/env python3
"""
Carbon measurement test log for one training epoch.
Sustainability requirement: Review 1 deliverable 12.
"""

import torch
import time
from codecarbon import EmissionsTracker

def run_carbon_test(data_dir="dataset/aptos", epochs=1, batch_size=32, num_workers=4):
    import sys
    sys.path.insert(0, "src")
    from dataset import get_dataloaders
    from models.backbone import HybridDRModel
    from models.ordinal import corn_loss

    tracker = EmissionsTracker(
        project_name="dr-diagnosis-pilot",
        output_dir="results/",
        output_file="carbon_emissions.csv",
        log_level="warning"
    )

    print("=== Carbon Measurement Test — One Training Epoch ===")
    print(f"Dataset: {data_dir}")
    print(f"Epochs: {epochs}\n")

    train_loader, val_loader, test_loader, _ = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        img_size=224
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = HybridDRModel(num_classes=5, use_ordinal=True, backbone_type='resnet18').to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    tracker.start()
    start_time = time.time()

    model.train()
    total_batches = 0
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits, _, _, _ = model(images)
        loss = corn_loss(logits, labels, num_classes=5)
        loss.backward()
        optimizer.step()
        total_batches += 1
        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx}/{len(train_loader)}", flush=True)

    elapsed = time.time() - start_time
    emissions = tracker.stop()

    print(f"\n=== Carbon Measurement Results ===")
    print(f"Duration: {elapsed:.1f} seconds")
    print(f"CO2 emissions: {emissions:.6f} kg CO2eq")
    print(f"Equivalent: {emissions * 1000:.4f} grams CO2eq")
    print(f"Results saved to: results/carbon_emissions.csv")
    print("\nNote: This is the baseline measurement for Sprint 1.")
    print("Full experiment measurements will be logged at Review 2.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset/aptos")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    run_carbon_test(data_dir=args.data_dir, batch_size=args.batch_size)
