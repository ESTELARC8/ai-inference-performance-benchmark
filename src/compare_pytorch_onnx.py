import numpy as np
import onnxruntime as ort
import torch

ort.preload_dlls()

from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


def main():
    # -------------------------
    # PyTorch model
    # -------------------------
    weights = MobileNet_V3_Small_Weights.DEFAULT

    pytorch_model = mobilenet_v3_small(weights=weights)
    pytorch_model.eval()

    # Same input for both backends
    torch.manual_seed(42)

    x = torch.randn(1, 3, 224, 224)

    # PyTorch inference
    with torch.inference_mode():
        pytorch_output = pytorch_model(x)

    pytorch_output = pytorch_output.numpy()

    # -------------------------
    # ONNX Runtime
    # -------------------------
    model_path = "models/onnx/mobilenet_v3_small.onnx"

    print("Available ONNX Runtime providers:")
    print(ort.get_available_providers())

    session = ort.InferenceSession(
        model_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    print("\nActive providers:")
    print(session.get_providers())

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print("\nInput name:", input_name)
    print("Output name:", output_name)

    # ONNX Runtime expects NumPy arrays
    onnx_input = x.numpy()

    onnx_output = session.run(
        [output_name],
        {input_name: onnx_input},
    )[0]

    # -------------------------
    # Comparison
    # -------------------------
    max_abs_diff = np.max(
        np.abs(pytorch_output - onnx_output)
    )

    mean_abs_diff = np.mean(
        np.abs(pytorch_output - onnx_output)
    )

    print("\n----- PyTorch vs ONNX -----")
    print(f"Max absolute difference : {max_abs_diff:.8f}")
    print(f"Mean absolute difference: {mean_abs_diff:.8f}")

    np.testing.assert_allclose(
        pytorch_output,
        onnx_output,
        rtol=1e-3,
        atol=1e-5,
    )

    print("\nEquivalence test: PASSED")


if __name__ == "__main__":
    main()