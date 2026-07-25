import os
import hls4ml
import tf_keras as keras

def convert_to_hls():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.abspath(os.path.join(base_dir, "..", "data", "autoencoder_model.h5"))
    output_dir = os.path.abspath(os.path.join(base_dir, "..", "hls_output", "fpga_trigger_prj"))

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Please run src/model.py first!")

    print(f"[+] Loading trained model from: {model_path}")
    model = keras.models.load_model(model_path)

    # Configure hls4ml
    config = hls4ml.utils.config_from_keras_model(model, granularity='name')
    for layer in config['LayerName']:
        config['LayerName'][layer]['Precision']['result'] = 'ap_fixed<16,6>'

    print("[+] Converting Keras model to synthesizable C++ HLS project...")
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=output_dir,
        backend='Vivado'
    )

    # Write files without running local macOS clang++ C-simulation
    hls_model.write()

    print("\n" + "="*60)
    print(f"[✓] C++ HLS Firmware successfully generated at:")
    print(f"    {output_dir}")
    print(f"[✓] Main synthesizable entry point:")
    print(f"    {os.path.join(output_dir, 'firmware', 'myproject.cpp')}")
    print("="*60)

if __name__ == "__main__":
    convert_to_hls()