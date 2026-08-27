import onnx


def main():
    model_path = "models/onnx/mobilenet_v3_small.onnx"

    print(f"Loading ONNX model: {model_path}")

    model = onnx.load(model_path)

    print("Validating ONNX model...")

    onnx.checker.check_model(model)

    print("ONNX model is valid.")

    print("\nModel information:")
    print("IR version:", model.ir_version)
    print("Opset version:", model.opset_import[0].version)

    print("\nInputs:")
    for input_tensor in model.graph.input:
        print("-", input_tensor.name)

    print("\nOutputs:")
    for output_tensor in model.graph.output:
        print("-", output_tensor.name)


if __name__ == "__main__":
    main()