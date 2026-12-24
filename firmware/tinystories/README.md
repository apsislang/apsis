# TinyStories on bare-metal RV64

[Download a bootable image or set your prompt](https://apsislang.org/tour/#tinystories).
The guest runs Apsis in machine mode on QEMU virt. It needs no kernel, SBI runtime,
filesystem or network. QEMU emulates the hardware. This image targets its UART,
memory map and shutdown device.

The [stories260K checkpoint and tok512 vocabulary](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K)
come from Andrej Karpathy’s TinyLlamas project. The image includes the
[MIT notice](LICENSE-tinyllamas.txt). See [llama2.c](https://github.com/karpathy/llama2.c)
for the checkpoint format. The model has 260,032 learned parameters, five
transformer layers and a context of 512 tokens. Expect simple English stories
and repetition. This is a text continuation model.

## Reproduce from the compiler repository root

Use Python 3, curl, the Apsis CLI and qemu-system-riscv64 on the host.

```sh
cargo build -p apsis-cli
base=https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K
for file in stories260K.bin tok512.bin; do
  curl -fL "$base/$file" -o "target/$file"
done
dir=firmware/tinystories
python3 "$dir/pack.py" target/stories260K.bin target/tok512.bin target/story.rom
target/debug/apsis build "$dir/story.apsis" --board qemu-virt --rom target/story.rom -o target/story.bin
qemu-system-riscv64 -machine virt -m 128M -nographic -bios target/story.bin
```

The default generates up to 48 tokens starting with “Once upon a time”.
The last line is the integer exit value from Apsis. To try a prompt and check
both serial streams against reference predictions, run the following.

```sh
python3 "$dir/pack.py" target/stories260K.bin target/tok512.bin target/prompt.rom --prompt "A small robot" --tokens 40
target/debug/apsis build "$dir/story.apsis" --board qemu-virt --rom target/prompt.rom -o target/prompt.bin
python3 "$dir/smoke.py"
```

## Where inference runs

The host packer checks both input hashes and encodes the prompt using byte-pair
merging. It strips the 28-byte header and stores weights and rotary tables,
512 length-prefixed vocabulary entries of eight bytes each, two little-endian
16-bit counts, space for 512 prompt token IDs and the license. The browser
uses the same layout and changes only the counts and token IDs.

The guest starts from the beginning-of-sequence token, processes the prompt
and predicts each continuation token greedily. It computes RMS normalization,
rotary embeddings, grouped-query attention with a key/value cache and SwiGLU
in [story.apsis](story.apsis). It reads float32 weights from the embedded
data, computes in float64 and stores activations in an integer arena at
2^30 scale. The exponential is approximate. The two smoke checks cover token
choices on those inputs, not numerical equivalence for all prompts.
