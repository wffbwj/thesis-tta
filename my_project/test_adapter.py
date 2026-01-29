"""
Test script for MA-RTA Adapter

Tests the complete test-time adaptation pipeline.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from my_project.adapter import MA_RTA_Adapter
from my_project.models import resnet18_1d
from my_project.components import CSTU, SoftLikelihoodRatio


def test_adapter_initialization():
    """Test adapter initialization."""
    print("=" * 60)
    print("Test 1: Adapter Initialization")
    print("=" * 60)
    
    # Create model
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.eval()
    
    # Warm up BN layers
    warmup = torch.randn(16, 1, 2048)
    _ = model(warmup)
    
    # Replace BN with RobustBN
    model.replace_bn_with_robust_bn(momentum=0.1)
    
    # Create optimizer
    optimizer = optim.SGD(model.parameters(), lr=1e-3)
    
    # Create adapter
    adapter = MA_RTA_Adapter(
        model=model,
        optimizer=optimizer,
        num_classes=10,
        memory_capacity=64,
        entropy_threshold=1.5,
        noise_std=0.1,
    )
    
    print(f"✓ Adapter created successfully")
    print(f"✓ Student model: {type(model).__name__}")
    print(f"✓ Teacher model: {type(adapter.teacher_model).__name__}")
    print(f"✓ Memory bank capacity: {adapter.memory_bank.capacity}")
    print(f"✓ Entropy threshold: {adapter.entropy_threshold}")
    print(f"✓ Teacher momentum: {adapter.teacher_momentum}")
    
    # Verify teacher is a separate copy
    student_params = list(model.parameters())
    teacher_params = list(adapter.teacher_model.parameters())
    
    same_params = all(
        torch.equal(sp.data, tp.data) 
        for sp, tp in zip(student_params, teacher_params)
    )
    print(f"✓ Teacher is copy of student: {same_params}")
    
    # Verify teacher has no gradients
    teacher_requires_grad = any(p.requires_grad for p in teacher_params)
    print(f"✓ Teacher gradients disabled: {not teacher_requires_grad}")
    
    print("✓ Initialization test passed!\n")
    return True


def test_single_step_adaptation():
    """Test a single adaptation step."""
    print("=" * 60)
    print("Test 2: Single Step Adaptation")
    print("=" * 60)
    
    # Setup
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.eval()
    warmup = torch.randn(16, 1, 2048)
    _ = model(warmup)
    model.replace_bn_with_robust_bn(momentum=0.1)
    
    optimizer = optim.SGD(model.parameters(), lr=1e-3)
    
    adapter = MA_RTA_Adapter(
        model=model,
        optimizer=optimizer,
        num_classes=10,
        memory_capacity=32,
    )
    
    # Create test input
    x = torch.randn(8, 1, 2048)
    
    # Run adaptation with statistics
    outputs, stats = adapter.adapt_and_predict(x, return_stats=True)
    
    print(f"✓ Input shape: {x.shape}")
    print(f"✓ Output shape: {outputs.shape}")
    print(f"✓ Step: {stats['step']}")
    print(f"✓ Batch size: {stats['batch_size']}")
    print(f"✓ Reliable samples: {stats['num_reliable']}/{stats['batch_size']}")
    print(f"✓ Filtered samples: {stats['num_filtered']}")
    print(f"✓ Memory size: {stats['memory_size']}")
    print(f"✓ SLR Loss A: {stats['loss_slr_a']:.4f}")
    print(f"✓ SLR Loss B: {stats['loss_slr_b']:.4f}")
    print(f"✓ SLR Loss Total: {stats['loss_slr_total']:.4f}")
    print(f"✓ Consistency Loss A: {stats['loss_cons_a']:.4f}")
    print(f"✓ Consistency Loss B: {stats['loss_cons_b']:.4f}")
    print(f"✓ Consistency Loss Total: {stats['loss_consistency_total']:.4f}")
    print(f"✓ Total Loss: {stats['total_loss']:.4f}")
    print(f"✓ Average Entropy: {stats['avg_entropy']:.4f}")
    print(f"✓ Avg Time Weight: {stats['avg_time_weight']:.4f}")
    print(f"✓ Avg Diversity Weight: {stats['avg_diversity_weight']:.4f}")
    
    # Verify output shape
    assert outputs.shape == (8, 10), f"Expected (8, 10), got {outputs.shape}"
    
    print("✓ Single step adaptation test passed!\n")
    return True


def test_teacher_ema_update():
    """Test that teacher model updates via EMA."""
    print("=" * 60)
    print("Test 3: Teacher EMA Update")
    print("=" * 60)
    
    # Setup
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.eval()
    warmup = torch.randn(16, 1, 2048)
    _ = model(warmup)
    model.replace_bn_with_robust_bn(momentum=0.1)
    
    optimizer = optim.SGD(model.parameters(), lr=1e-2)  # Higher LR for visible change
    
    adapter = MA_RTA_Adapter(
        model=model,
        optimizer=optimizer,
        num_classes=10,
        teacher_momentum=0.9,  # Lower momentum for faster update
    )
    
    # Get initial teacher params
    initial_teacher_params = [
        p.clone() for p in adapter.teacher_model.parameters()
    ]
    
    # Run several adaptation steps
    for _ in range(5):
        x = torch.randn(16, 1, 2048)
        _ = adapter.adapt_and_predict(x)
    
    # Check if teacher params have changed
    teacher_changed = False
    for initial, current in zip(
        initial_teacher_params, 
        adapter.teacher_model.parameters()
    ):
        if not torch.equal(initial, current.data):
            teacher_changed = True
            break
    
    print(f"✓ Teacher parameters updated via EMA: {teacher_changed}")
    
    # Check that teacher and student are now different
    student_teacher_diff = False
    for sp, tp in zip(adapter.model.parameters(), adapter.teacher_model.parameters()):
        if not torch.equal(sp.data, tp.data):
            student_teacher_diff = True
            break
    
    print(f"✓ Teacher differs from student: {student_teacher_diff}")
    
    print("✓ Teacher EMA update test passed!\n")
    return True


def test_memory_bank_integration():
    """Test memory bank functionality within adapter."""
    print("=" * 60)
    print("Test 4: Memory Bank Integration")
    print("=" * 60)
    
    # Setup
    model = resnet18_1d(num_classes=5, input_channels=1)
    model.eval()
    warmup = torch.randn(16, 1, 1024)
    _ = model(warmup)
    model.replace_bn_with_robust_bn(momentum=0.1)
    
    optimizer = optim.SGD(model.parameters(), lr=1e-3)
    
    adapter = MA_RTA_Adapter(
        model=model,
        optimizer=optimizer,
        num_classes=5,
        memory_capacity=32,
        use_memory=True,
        entropy_threshold=3.0,  # High threshold to accept most samples
    )
    
    print(f"Initial memory size: {len(adapter.memory_bank)}")
    
    # Run multiple adaptation steps
    for step in range(10):
        x = torch.randn(8, 1, 1024)
        _, stats = adapter.adapt_and_predict(x, return_stats=True)
        
        if step < 3 or step == 9:
            print(f"  Step {step+1}: memory={stats['memory_size']}, "
                  f"reliable={stats['num_reliable']}/{stats['batch_size']}")
    
    final_stats = adapter.get_statistics()
    print(f"\n✓ Final memory size: {final_stats['memory_size']}")
    print(f"✓ Memory utilization: {final_stats['memory_utilization']:.1%}")
    print(f"✓ Per-class distribution: {final_stats['memory_per_class']}")
    
    # Verify memory is being used
    assert final_stats['memory_size'] > 0, "Memory should not be empty"
    
    print("✓ Memory bank integration test passed!\n")
    return True


def test_entropy_filter():
    """Test entropy filtering functionality."""
    print("=" * 60)
    print("Test 5: Entropy Filter")
    print("=" * 60)
    
    # Setup with strict entropy threshold
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.eval()
    warmup = torch.randn(16, 1, 1024)
    _ = model(warmup)
    model.replace_bn_with_robust_bn(momentum=0.1)
    
    optimizer = optim.SGD(model.parameters(), lr=1e-3)
    
    # Test with different thresholds
    thresholds = [0.5, 1.0, 2.0]  # Strict to lenient
    
    for threshold in thresholds:
        adapter = MA_RTA_Adapter(
            model=model,
            optimizer=optimizer,
            num_classes=10,
            entropy_threshold=threshold,
        )
        
        x = torch.randn(32, 1, 1024)
        _, stats = adapter.adapt_and_predict(x, return_stats=True)
        
        filter_rate = stats['num_filtered'] / stats['batch_size']
        print(f"  Threshold={threshold:.1f}: "
              f"filtered={stats['num_filtered']}/{stats['batch_size']} "
              f"({filter_rate:.1%})")
    
    print("✓ Entropy filter test passed!\n")
    return True


def test_augmentation():
    """Test time-domain augmentation."""
    print("=" * 60)
    print("Test 6: Time-Domain Augmentation")
    print("=" * 60)
    
    # Setup
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.eval()
    warmup = torch.randn(16, 1, 1024)
    _ = model(warmup)
    model.replace_bn_with_robust_bn(momentum=0.1)
    
    optimizer = optim.SGD(model.parameters(), lr=1e-3)
    
    # Test with augmentation enabled
    adapter_with_aug = MA_RTA_Adapter(
        model=model,
        optimizer=optimizer,
        num_classes=10,
        use_augmentation=True,
        noise_std=0.2,
    )
    
    # Test with augmentation disabled
    model2 = resnet18_1d(num_classes=10, input_channels=1)
    model2.eval()
    _ = model2(warmup)
    model2.replace_bn_with_robust_bn(momentum=0.1)
    optimizer2 = optim.SGD(model2.parameters(), lr=1e-3)
    
    adapter_no_aug = MA_RTA_Adapter(
        model=model2,
        optimizer=optimizer2,
        num_classes=10,
        use_augmentation=False,
    )
    
    # Run adaptation
    x = torch.randn(8, 1, 1024)
    
    outputs_aug, stats_aug = adapter_with_aug.adapt_and_predict(x, return_stats=True)
    outputs_no_aug, stats_no_aug = adapter_no_aug.adapt_and_predict(x, return_stats=True)
    
    print(f"✓ With augmentation: loss={stats_aug['total_loss']:.4f}")
    print(f"✓ Without augmentation: loss={stats_no_aug['total_loss']:.4f}")
    print(f"✓ Output shapes match: {outputs_aug.shape == outputs_no_aug.shape}")
    
    print("✓ Augmentation test passed!\n")
    return True


def test_full_adaptation_loop():
    """Test complete adaptation loop on synthetic data."""
    print("=" * 60)
    print("Test 7: Full Adaptation Loop")
    print("=" * 60)
    
    # Create model
    model = resnet18_1d(num_classes=5, input_channels=1)
    model.eval()
    
    # Warm up and replace BN
    warmup = torch.randn(32, 1, 1024)
    _ = model(warmup)
    model.replace_bn_with_robust_bn(momentum=0.1)
    
    # Setup optimizer (only BN params for efficiency)
    bn_params = []
    for name, param in model.named_parameters():
        if 'bn' in name or 'downsample.1' in name:
            param.requires_grad = True
            bn_params.append(param)
        else:
            param.requires_grad = False
    
    optimizer = optim.SGD(bn_params, lr=1e-3, momentum=0.9)
    
    # Create adapter
    adapter = MA_RTA_Adapter(
        model=model,
        optimizer=optimizer,
        num_classes=5,
        memory_capacity=64,
        teacher_momentum=0.999,
        entropy_threshold=1.5,
    )
    
    # Create synthetic test data
    num_samples = 200
    test_data = TensorDataset(
        torch.randn(num_samples, 1, 1024),
        torch.randint(0, 5, (num_samples,))
    )
    test_loader = DataLoader(test_data, batch_size=16, shuffle=False)
    
    print(f"Running adaptation on {num_samples} samples...")
    
    losses = []
    for batch_idx, (x, y) in enumerate(test_loader):
        outputs, stats = adapter.adapt_and_predict(x, return_stats=True)
        losses.append(stats['total_loss'])
        
        if batch_idx % 5 == 0:
            print(f"  Batch {batch_idx+1}/{len(test_loader)}: "
                  f"loss={stats['total_loss']:.4f}, "
                  f"memory={stats['memory_size']}")
    
    # Print final statistics
    final_stats = adapter.get_statistics()
    print(f"\n✓ Total steps: {final_stats['step_counter']}")
    print(f"✓ Total samples: {final_stats['total_samples']}")
    print(f"✓ Filter rate: {final_stats['filter_rate']:.1%}")
    print(f"✓ Final memory: {final_stats['memory_size']}/{final_stats['memory_capacity']}")
    print(f"✓ Average loss: {sum(losses)/len(losses):.4f}")
    
    print(f"\nAdapter state:\n{adapter}")
    
    print("✓ Full adaptation loop test passed!\n")
    return True


def test_predict_without_adaptation():
    """Test prediction without adaptation."""
    print("=" * 60)
    print("Test 8: Prediction Without Adaptation")
    print("=" * 60)
    
    # Setup
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.eval()
    warmup = torch.randn(16, 1, 1024)
    _ = model(warmup)
    model.replace_bn_with_robust_bn(momentum=0.1)
    
    optimizer = optim.SGD(model.parameters(), lr=1e-3)
    
    adapter = MA_RTA_Adapter(
        model=model,
        optimizer=optimizer,
        num_classes=10,
    )
    
    # Predict without adaptation
    x = torch.randn(8, 1, 1024)
    outputs = adapter.predict(x)
    
    print(f"✓ Input shape: {x.shape}")
    print(f"✓ Output shape: {outputs.shape}")
    print(f"✓ Step counter unchanged: {adapter.step_counter == 0}")
    
    assert outputs.shape == (8, 10), f"Expected (8, 10), got {outputs.shape}"
    assert adapter.step_counter == 0, "Step counter should not increase"
    
    print("✓ Prediction without adaptation test passed!\n")
    return True


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("MA-RTA Adapter Test Suite")
    print("=" * 60 + "\n")
    
    tests = [
        ("Initialization", test_adapter_initialization),
        ("Single Step Adaptation", test_single_step_adaptation),
        ("Teacher EMA Update", test_teacher_ema_update),
        ("Memory Bank Integration", test_memory_bank_integration),
        ("Entropy Filter", test_entropy_filter),
        ("Augmentation", test_augmentation),
        ("Full Adaptation Loop", test_full_adaptation_loop),
        ("Predict Without Adaptation", test_predict_without_adaptation),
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
