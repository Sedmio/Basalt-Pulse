# Muse Glimmer 1.5 EXL3 on Ada

This experimental build runs the text side of Muse Glimmer 1.5 30B on a single Ada GPU with one active sequence. It needs the converter and engine from this branch. See [building](../building.md) for the toolkit and Python setup. Use the Muse-only build to shorten compilation.

~~~sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=museglimmer -DBUILD_TESTING=ON
cmake --build build --target basalt basalt-bench museglimmer_exl3_test
build/museglimmer_exl3_test
~~~

## Convert

The input directories hold the original EXL3 safetensors, model configuration and quantization metadata. The target directory also needs the tokenizer and template. Use the matching five-layer EXL3 assistant. The pack includes the token table on disk, so the file size exceeds the required VRAM.

~~~sh
python tools/convert/convert.py --exl3 "$TARGET" --drafter "$DRAFT" --out muse.basalt --dry-run
python tools/convert/convert.py --exl3 "$TARGET" --drafter "$DRAFT" --out muse.basalt
python tools/convert/convert.py --exl3 "$TARGET" --drafter "$DRAFT" --verify muse.basalt
~~~

Omit the drafter on all three commands to produce a target-only pack. Verification reads the entire file and compares the sections and tensors with the input checkpoints.

## Serve

Start the local server with the standard Basalt CLI. Select a context size that leaves room for generation and a small runtime margin.

~~~sh
bin/basalt serve muse.basalt --host 127.0.0.1 --port 8874 --kv int8 --max-context 4096 --max-running 1 --spec 16 --prompt-cache 0
~~~

Use `--spec 0` for target-only decoding. Speculative verification accepts proposals only after the target checks them. For long greedy copies the server can also propose matching text from the request history, up to 64 rows per pass. The standalone token CLI uses a different generation loop. Measure coding and file-edit performance separately. A short prompt inside a large allocation does not measure a filled context.

## Data path

The pack uses the separate attention projections and folded normalization factors of the native text path. Metadata marks it with `museglimmer.native_exl3`. The loader accepts dense MUL1 trellises at half-bit increments from 1.5 through 4 bits. Each projection keeps the checkpoint tile order and both scales. The last output block computes the padded rows before cropping to the vocabulary. The drafter slices its feature projection along the input axis.

The input token table stays in a read-only file mapping. Each step gathers only the required BF16 rows into pinned staging space. When the weights exceed the available device memory, the model can map selector tables and stage down projections while resident layers run. Host RAM, PCIe bandwidth, driver allocations and the context all affect speed.

This path computes the full output projection. Its activation rounding, attention cache, sampling implementation and draft selection differ from the original ExLlamaV3 runner. Evaluate generated answers again before transferring any quality score. Vision, adapters and multi-GPU inference are outside the tested configuration.
