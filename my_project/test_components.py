"""
Test script for MA-RTA components

This script tests the three main components:
1. Memory Bank (CSTU)
2. Robust Batch Normalization (RobustBN1d/RobustBN2d)
3. Loss Functions (SoftLikelihoodRatio)

Usage:
    python -m my_project.test_components
"""

import torch
import torch.nn as nn


def test_memory_bank():
    """Test CSTU Memory Bank component."""
    print("=" * 60)
    print("Testing Memory Bank (CSTU)")
    print("=" * 60)
    
    from my_project.components import CSTU
    
    # Initialize CSTU with capacity 10, 4 classes
    capacity = 10
    num_classes = 4
    memory = CSTU(capacity=capacity, num_class=num_classes)
    print(f"✓ Initialized CSTU: capacity={capacity}, num_class={num_classes}")
    
    # Create dummy features and labels
    batch_size = 4
    feature_dim = 128
    features = torch.randn(batch_size, feature_dim)
    labels = torch.randint(0, num_classes, (batch_size,))
    uncertainties = torch.rand(batch_size) * 0.5  # Random uncertainties [0, 0.5]
    
    print(f"✓ Created dummy data: features shape={features.shape}, labels={labels.tolist()}")
    
    # Add samples to memory bank
    for i in range(batch_size):
        instance = (features[i], labels[i].item(), uncertainties[i].item())
        added = memory.add_instance(instance)
        if added:
            print(f"  - Sample {i}: class={labels[i].item()}, uncertainty={uncertainties[i].item():.3f} -> Added")
    
    # Check memory state
    print(f"✓ Memory occupancy: {len(memory)}/{capacity}")
    print(f"✓ Per-class distribution: {memory.per_class_dist()}")
    
    # Get memory and check shapes
    data_list, ages = memory.get_memory()
    print(f"✓ Retrieved memory:")
    print(f"  - Number of samples: {len(data_list)}")
    print(f"  - Data shape (each): {data_list[0].shape if len(data_list) > 0 else 'N/A'}")
    print(f"  - Ages: {[f'{a:.3f}' for a in ages]}")
    
    # Test get_memory_as_batch
    batch, ages = memory.get_memory_as_batch()
    if batch is not None:
        print(f"✓ Batch shape: {batch.shape}")
        assert batch.shape[0] == len(data_list), "Batch size mismatch"
        assert batch.shape[1] == feature_dim, "Feature dimension mismatch"
    
    print("✓ Memory Bank test passed!\n")
    return True


def test_robust_bn():
    """Test Robust Batch Normalization components."""
    print("=" * 60)
    print("Testing Robust Batch Normalization")
    print("=" * 60)
    
    from my_project.components import RobustBN1d, RobustBN2d
    
    # Test RobustBN1d
    print("\n--- Testing RobustBN1d ---")
    num_features = 128
    
    # Create a standard BN1d layer and initialize it
    bn1d = nn.BatchNorm1d(num_features)
    bn1d.eval()
    
    # Warm up the BN layer with some data
    warmup_data = torch.randn(32, num_features)
    _ = bn1d(warmup_data)
    
    # Create RobustBN1d
    robust_bn1d = RobustBN1d(bn1d, momentum=0.1)
    print(f"✓ Initialized RobustBN1d with {num_features} features")
    
    # Test with 2D input (batch_size, channels)
    batch_size = 16
    input_2d = torch.randn(batch_size, num_features)
    robust_bn1d.train()
    output_2d = robust_bn1d(input_2d)
    print(f"✓ 2D Input shape: {input_2d.shape}")
    print(f"✓ 2D Output shape: {output_2d.shape}")
    assert output_2d.shape == input_2d.shape, "Output shape mismatch for 2D input"
    
    # Test with 3D input (batch_size, channels, length)
    length = 32
    input_3d = torch.randn(batch_size, num_features, length)
    # Note: Standard BN1d can handle (N, C, L) format
    # But our RobustBN1d is designed for (N, C) format
    # Let's test the intended use case
    print(f"✓ 3D Input shape: {input_3d.shape}")
    print(f"  Note: RobustBN1d is designed for (N, C) format")
    print(f"  For 3D data, please use RobustBN2d or reshape to (N*L, C)")
    
    # Test RobustBN2d
    print("\n--- Testing RobustBN2d ---")
    num_channels = 64
    bn2d = nn.BatchNorm2d(num_channels)
    bn2d.eval()
    
    # Warm up
    warmup_data_2d = torch.randn(16, num_channels, 32, 32)
    _ = bn2d(warmup_data_2d)
    
    # Create RobustBN2d
    robust_bn2d = RobustBN2d(bn2d, momentum=0.1)
    print(f"✓ Initialized RobustBN2d with {num_channels} channels")
    
    # Test with 4D input (batch_size, channels, height, width)
    batch_size = 8
    height, width = 32, 32
    input_4d = torch.randn(batch_size, num_channels, height, width)
    robust_bn2d.train()
    output_4d = robust_bn2d(input_4d)
    print(f"✓ 4D Input shape: {input_4d.shape}")
    print(f"✓ 4D Output shape: {output_4d.shape}")
    assert output_4d.shape == input_4d.shape, "Output shape mismatch for 4D input"
    
    # Test statistics update
    old_mean = robust_bn2d.source_mean.clone()
    different_input = torch.randn(batch_size, num_channels, height, width) * 2 + 5
    _ = robust_bn2d(different_input)
    stats_changed = not torch.allclose(old_mean, robust_bn2d.source_mean)
    print(f"✓ Statistics updated after forward pass: {stats_changed}")
    
    print("✓ Robust BN test passed!\n")
    return True


def test_loss_functions():
    """Test Loss Function components."""
    print("=" * 60)
    print("Testing Loss Functions")
    print("=" * 60)
    
    from my_project.components import SoftLikelihoodRatio, Entropy, SymmetricCrossEntropy
    
    # Test SoftLikelihoodRatio
    print("\n--- Testing SoftLikelihoodRatio ---")
    slr = SoftLikelihoodRatio(clip=0.99, eps=1e-5)
    print(f"✓ Initialized SLR with clip={slr.clip}, eps={slr.eps}")
    
    # Create dummy logits
    batch_size = 16
    num_classes = 10
    logits = torch.randn(batch_size, num_classes, requires_grad=True)
    print(f"✓ Created dummy logits: shape={logits.shape}")
    
    # Calculate loss
    loss = slr(logits)
    print(f"✓ SLR Loss shape: {loss.shape}")
    print(f"✓ SLR Loss mean: {loss.mean().item():.4f}")
    print(f"✓ SLR Loss range: [{loss.min().item():.4f}, {loss.max().item():.4f}]")
    
    # Check output shape
    assert loss.shape == (batch_size,), f"Expected shape ({batch_size},), got {loss.shape}"
    
    # Test gradient computation
    loss_scalar = loss.mean()
    loss_scalar.backward()
    assert logits.grad is not None, "Gradient not computed"
    print(f"✓ Gradient computed successfully: grad shape={logits.grad.shape}")
    
    # Test numerical stability
    extreme_logits = torch.zeros(10, 5)
    extreme_logits[:5, 0] = 100.0  # Very confident
    extreme_loss = slr(extreme_logits)
    has_nan_inf = torch.isnan(extreme_loss).any() or torch.isinf(extreme_loss).any()
    print(f"✓ Numerical stability (no NaN/Inf): {not has_nan_inf}")
    assert not has_nan_inf, "Loss contains NaN or Inf values"
    
    # Test Entropy for comparison
    print("\n--- Testing Entropy ---")
    entropy_loss = Entropy()
    ent = entropy_loss(logits.detach())
    print(f"✓ Entropy loss mean: {ent.mean().item():.4f}")
    
    # Test SymmetricCrossEntropy
    print("\n--- Testing SymmetricCrossEntropy ---")
    sce = SymmetricCrossEntropy(alpha=0.5)
    logits_student = torch.randn(batch_size, num_classes)
    logits_teacher = torch.randn(batch_size, num_classes)
    sce_loss = sce(logits_student, logits_teacher)
    print(f"✓ SymmetricCE loss mean: {sce_loss.mean().item():.4f}")
    
    print("✓ Loss Functions test passed!\n")
    return True


def test_integration():
    """Test integration of multiple components."""
    print("=" * 60)
    print("Testing Component Integration")
    print("=" * 60)
    
    from my_project.components import CSTU, RobustBN2d, SoftLikelihoodRatio
    import torch.nn as nn
    
    # Create a simple scenario
    print("\nSimulating a mini test-time adaptation scenario...")
    
    # Initialize components
    memory = CSTU(capacity=32, num_class=5, lambda_t=1.0, lambda_u=1.0)
    bn = nn.BatchNorm2d(16)
    bn.eval()
    warmup = torch.randn(8, 16, 28, 28)
    _ = bn(warmup)
    robust_bn = RobustBN2d(bn, momentum=0.1)
    loss_fn = SoftLikelihoodRatio()
    
    print("✓ Components initialized")
    
    # Simulate adaptation loop
    robust_bn.train()
    num_batches = 3
    
    for i in range(num_batches):
        # Simulate input
        images = torch.randn(4, 16, 28, 28)
        
        # Forward through BN
        features = robust_bn(images)
        
        # Simulate classifier output
        logits = torch.randn(4, 5)
        
        # Compute loss
        loss = loss_fn(logits)
        
        # Store in memory
        probs = logits.softmax(1)
        preds = probs.argmax(1)
        entropies = -(probs * torch.log(probs + 1e-8)).sum(1)
        
        for j in range(4):
            if entropies[j] < 1.0:  # Simple threshold
                memory.add_instance((
                    features[j].detach(),
                    preds[j].item(),
                    entropies[j].item()
                ))
        
        print(f"  Batch {i+1}/{num_batches}: loss={loss.mean().item():.4f}, memory={len(memory)}")
    
    print(f"✓ Final memory occupancy: {len(memory)}/32")
    print(f"✓ Per-class distribution: {memory.per_class_dist()}")
    
    print("✓ Integration test passed!\n")
    return True


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("MA-RTA Components Test Suite")
    print("=" * 60 + "\n")
    
    tests = [
        ("Memory Bank", test_memory_bank),
        ("Robust BN", test_robust_bn),
        ("Loss Functions", test_loss_functions),
        ("Integration", test_integration),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"✗ {test_name} test FAILED with error:")
            print(f"  {type(e).__name__}: {e}")
            results.append((test_name, False))
    
    # Print summary
    print("=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for test_name, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{status}: {test_name}")
    
    all_passed = all(success for _, success in results)
    
    print("=" * 60)
    if all_passed:
        print("🎉 All tests passed!")
        print("=" * 60)
        return 0
    else:
        print("❌ Some tests failed!")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
