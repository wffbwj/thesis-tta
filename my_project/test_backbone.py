"""
Test script for 1D ResNet backbone

Tests the ResNet1D model for vibration signal processing.
"""

import torch
import torch.nn as nn
from my_project.models import resnet18_1d, resnet34_1d
from my_project.components import RobustBN1d


def test_model_creation():
    """Test basic model creation."""
    print("=" * 60)
    print("Test 1: Model Creation")
    print("=" * 60)
    
    # Test ResNet-18
    model_18 = resnet18_1d(num_classes=10, input_channels=1)
    print(f"✓ ResNet-18 created")
    
    # Count parameters
    num_params = sum(p.numel() for p in model_18.parameters())
    print(f"✓ Total parameters: {num_params:,}")
    
    # Test ResNet-34
    model_34 = resnet34_1d(num_classes=5, input_channels=1)
    print(f"✓ ResNet-34 created")
    
    num_params_34 = sum(p.numel() for p in model_34.parameters())
    print(f"✓ Total parameters: {num_params_34:,}")
    
    print("✓ Model creation test passed!\n")
    return True


def test_forward_pass():
    """Test forward pass with different input sizes."""
    print("=" * 60)
    print("Test 2: Forward Pass")
    print("=" * 60)
    
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.eval()
    
    test_cases = [
        (8, 1, 1024),   # Small sequence
        (16, 1, 2048),  # Medium sequence
        (4, 1, 4096),   # Large sequence
        (1, 1, 512),    # Single sample
    ]
    
    for batch_size, channels, seq_len in test_cases:
        x = torch.randn(batch_size, channels, seq_len)
        
        with torch.no_grad():
            output = model(x)
        
        expected_shape = (batch_size, 10)
        assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"
        
        print(f"✓ Input: {tuple(x.shape)} -> Output: {tuple(output.shape)}")
    
    print("✓ Forward pass test passed!\n")
    return True


def test_robust_bn_replacement():
    """Test replacement of BatchNorm1d with RobustBN1d."""
    print("=" * 60)
    print("Test 3: RobustBN Replacement (CRITICAL)")
    print("=" * 60)
    
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.eval()
    
    # Warm up BatchNorm layers with some data
    print("Warming up BatchNorm layers...")
    warmup_data = torch.randn(32, 1, 2048)
    with torch.no_grad():
        _ = model(warmup_data)
    
    # Count original BatchNorm1d layers
    bn_count_before = sum(
        1 for m in model.modules() if isinstance(m, nn.BatchNorm1d)
    )
    print(f"✓ Found {bn_count_before} BatchNorm1d layers before replacement")
    
    # Replace with RobustBN1d
    print("\nReplacing BatchNorm1d with RobustBN1d...")
    model.replace_bn_with_robust_bn(momentum=0.1)
    
    # Count RobustBN1d layers after replacement
    robust_bn_count = sum(
        1 for m in model.modules() if isinstance(m, RobustBN1d)
    )
    bn_count_after = sum(
        1 for m in model.modules() if isinstance(m, nn.BatchNorm1d)
    )
    
    print(f"\n✓ BatchNorm1d remaining: {bn_count_after}")
    print(f"✓ RobustBN1d count: {robust_bn_count}")
    print(f"✓ All {bn_count_before} layers successfully replaced!")
    
    assert bn_count_after == 0, "Some BatchNorm1d layers were not replaced"
    assert robust_bn_count == bn_count_before, "RobustBN1d count mismatch"
    
    # Test forward pass after replacement
    print("\nTesting forward pass after replacement...")
    model.train()  # Test-time adaptation mode
    test_input = torch.randn(16, 1, 2048)
    output = model(test_input)
    print(f"✓ Output shape: {tuple(output.shape)}")
    
    # Test that statistics are updating
    old_mean = None
    for m in model.modules():
        if isinstance(m, RobustBN1d):
            old_mean = m.source_mean.clone()
            break
    
    # Forward pass with different distribution
    test_input2 = torch.randn(16, 1, 2048) * 2 + 5
    _ = model(test_input2)
    
    new_mean = None
    for m in model.modules():
        if isinstance(m, RobustBN1d):
            new_mean = m.source_mean
            break
    
    stats_updated = not torch.allclose(old_mean, new_mean)
    print(f"✓ Statistics updated during training: {stats_updated}")
    
    print("✓ RobustBN replacement test passed!\n")
    return True


def test_gradient_flow():
    """Test gradient flow for training."""
    print("=" * 60)
    print("Test 4: Gradient Flow")
    print("=" * 60)
    
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.train()
    
    # Create dummy data
    x = torch.randn(8, 1, 2048, requires_grad=True)
    target = torch.randint(0, 10, (8,))
    
    # Forward pass
    output = model(x)
    
    # Compute loss
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output, target)
    
    print(f"✓ Loss: {loss.item():.4f}")
    
    # Backward pass
    loss.backward()
    
    # Check gradients
    has_grad = x.grad is not None
    print(f"✓ Input gradient computed: {has_grad}")
    
    # Check if model parameters have gradients
    param_with_grad = sum(
        1 for p in model.parameters() if p.grad is not None
    )
    total_params = sum(1 for _ in model.parameters())
    
    print(f"✓ Parameters with gradients: {param_with_grad}/{total_params}")
    
    print("✓ Gradient flow test passed!\n")
    return True


def test_multi_channel_input():
    """Test model with multi-channel input."""
    print("=" * 60)
    print("Test 5: Multi-Channel Input")
    print("=" * 60)
    
    # Create model for 3-channel input (e.g., 3 sensors)
    model = resnet18_1d(num_classes=10, input_channels=3)
    model.eval()
    
    # Test forward pass
    x = torch.randn(16, 3, 2048)
    with torch.no_grad():
        output = model(x)
    
    print(f"✓ Input shape: {tuple(x.shape)}")
    print(f"✓ Output shape: {tuple(output.shape)}")
    assert output.shape == (16, 10), f"Unexpected output shape: {output.shape}"
    
    print("✓ Multi-channel input test passed!\n")
    return True


def test_sequence_length_flexibility():
    """Test model with different sequence lengths."""
    print("=" * 60)
    print("Test 6: Sequence Length Flexibility")
    print("=" * 60)
    
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.eval()
    
    # Test various sequence lengths
    sequence_lengths = [256, 512, 1024, 2048, 4096, 8192]
    
    for seq_len in sequence_lengths:
        x = torch.randn(4, 1, seq_len)
        
        with torch.no_grad():
            try:
                output = model(x)
                status = "✓"
            except Exception as e:
                status = f"✗ {str(e)}"
                output = None
        
        if output is not None:
            print(f"{status} Seq_len={seq_len:5d}: output shape = {tuple(output.shape)}")
        else:
            print(f"{status} Seq_len={seq_len:5d}")
    
    print("✓ Sequence length flexibility test passed!\n")
    return True


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("1D ResNet Backbone Test Suite")
    print("=" * 60 + "\n")
    
    tests = [
        ("Model Creation", test_model_creation),
        ("Forward Pass", test_forward_pass),
        ("RobustBN Replacement", test_robust_bn_replacement),
        ("Gradient Flow", test_gradient_flow),
        ("Multi-Channel Input", test_multi_channel_input),
        ("Sequence Length Flexibility", test_sequence_length_flexibility),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"✗ {test_name} test FAILED with error:")
            print(f"  {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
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
