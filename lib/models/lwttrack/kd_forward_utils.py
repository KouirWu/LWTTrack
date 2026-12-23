from contextlib import contextmanager


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def _main_encoder_blocks(model):
    model = unwrap_model(model)
    body = model.encoder.body
    if not hasattr(body, "blocks") or not hasattr(body, "num_main_blocks"):
        raise TypeError(
            "KD intermediate capture requires an encoder body with blocks and "
            "num_main_blocks"
        )
    return list(body.blocks[-body.num_main_blocks:])


@contextmanager
def capture_encoder_features(model, kd_layers):
    """Capture configured 0-based Fast-iTPN main-block outputs for one forward."""
    layers = list(kd_layers or [])
    if len(layers) != len(set(layers)):
        raise ValueError("KD feature layers contain duplicates: {}".format(layers))
    blocks = _main_encoder_blocks(model)
    invalid = [
        layer
        for layer in layers
        if not isinstance(layer, int)
        or isinstance(layer, bool)
        or layer < 0
        or layer >= len(blocks)
    ]
    if invalid:
        raise ValueError(
            "Invalid KD main-block layer(s) {} for {} blocks".format(
                invalid, len(blocks)
            )
        )

    captured = {}
    handles = []

    def make_hook(layer):
        def hook(_module, _inputs, output):
            if isinstance(output, (tuple, list)):
                if len(output) != 1:
                    raise TypeError(
                        "KD block {} returned unsupported sequence output".format(
                            layer
                        )
                    )
                output = output[0]
            captured[layer] = output

        return hook

    try:
        for layer in layers:
            handles.append(blocks[layer].register_forward_hook(make_hook(layer)))
        yield captured
    finally:
        for handle in handles:
            handle.remove()
