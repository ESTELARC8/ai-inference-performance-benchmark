import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


def main():
    weights = MobileNet_V3_Small_Weights.DEFAULT

    model = mobilenet_v3_small(weights=weights)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)

    output_path = "models/onnx/mobilenet_v3_small.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
    )

    print(f"ONNX model exported successfully to: {output_path}")


if __name__ == "__main__":
    main()