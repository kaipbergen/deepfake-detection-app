from deepfake_model import UNFROZEN_BLOCKS, build_model


def test_only_top_blocks_head_and_norm_are_trainable():
    model = build_model(pretrained=False)

    for name, param in model.named_parameters():
        should_be_trainable = (
            any(f"blocks.{i}" in name for i in UNFROZEN_BLOCKS)
            or "head" in name
            or "norm" in name
        )
        assert param.requires_grad == should_be_trainable, name


def test_most_parameters_stay_frozen():
    model = build_model(pretrained=False)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    assert 0 < trainable < total
